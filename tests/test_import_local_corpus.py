from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from brain.data import prepare_corpus
from brain.import_local_corpus import (
    LocalCorpusError,
    import_local_corpus,
    iter_document_chunks,
)


def valid_paragraph(label: str) -> str:
    return (
        f"{label}: Jarvis is a local assistant. It can read approved project documents, "
        "preserve source metadata, prepare a training corpus and evaluate its own model. "
        "This paragraph is intentionally long enough to be retained as a training chunk. "
        "A second sentence adds more context about reliable software tests and reproducible results."
    )


def import_args(inputs, output, **overrides):
    options = {
        "inputs": inputs,
        "output_path": output,
        "license_name": "CC-BY-4.0",
        "rights_note": "The operator confirmed the right to use these local documents for training.",
        "confirm_rights": True,
        "language": "en",
        "max_chars": 600,
        "min_chars": 80,
    }
    options.update(overrides)
    return options


def test_imports_local_markdown_and_text_with_hashes_and_rights_provenance(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    first_text = valid_paragraph("Jarvis")
    second_text = valid_paragraph("Offline curriculum")
    (source_dir / "first.md").write_text(
        "# Project notes\n\n" + first_text + "\n\n" + second_text,
        encoding="utf-8",
    )
    (source_dir / "second.txt").write_text(valid_paragraph("Tests"), encoding="utf-8")
    (source_dir / "ignored.pdf").write_bytes(b"%PDF-ignored")

    output = tmp_path / "generated" / "local.jsonl"
    summary = import_local_corpus(**import_args([source_dir], output))
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert summary["files_seen"] == 2
    assert summary["files_imported"] == 2
    assert summary["chunks_accepted"] == len(records)
    assert len(records) >= 3
    assert all(record["approved"] is True for record in records)
    assert all(record["license"] == "CC-BY-4.0" for record in records)
    assert all(record["rights_note"] for record in records)
    assert all(record["source"] == "user-supplied-local-documents" for record in records)
    assert all(record["language"] == "en" for record in records)
    assert all(record["source_file_sha256"] for record in records)
    assert all(record["source_name"] in {"first.md", "second.txt"} for record in records)
    assert all(len(record["text"]) <= 600 for record in records)

    expected_hash = hashlib.sha256(
        ( "# Project notes\n\n" + first_text + "\n\n" + second_text).encode("utf-8")
    ).hexdigest()
    assert any(record["source_file_sha256"] == expected_hash for record in records)


def test_local_import_streams_and_deduplicates_repeated_chunks(tmp_path):
    source = tmp_path / "source.txt"
    paragraph = valid_paragraph("Repeated paragraph")
    source.write_text(paragraph + "\n\n" + paragraph + "\n\n" + valid_paragraph("Unique paragraph"), encoding="utf-8")
    output = tmp_path / "corpus.jsonl"

    summary = import_local_corpus(**import_args([source], output))
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert summary["chunks_seen"] >= 3
    assert summary["chunks_duplicate"] >= 1
    assert summary["chunks_accepted"] == len(records)
    assert len({hashlib.sha256(record["text"].casefold().encode()).hexdigest() for record in records}) == len(records)


def test_local_import_requires_explicit_rights_confirmation_and_license(tmp_path):
    source = tmp_path / "file.txt"
    source.write_text(valid_paragraph("Rights"), encoding="utf-8")
    output = tmp_path / "corpus.jsonl"

    with pytest.raises(LocalCorpusError, match="rights confirmation"):
        import_local_corpus(**import_args([source], output, confirm_rights=False))
    with pytest.raises(LocalCorpusError, match="Unknown or unlicensed"):
        import_local_corpus(**import_args([source], output, license_name="unknown"))
    with pytest.raises(LocalCorpusError, match="rights_note"):
        import_local_corpus(**import_args([source], output, rights_note=""))

    assert not output.exists()


def test_local_import_refuses_to_overwrite_existing_output(tmp_path):
    source = tmp_path / "file.txt"
    source.write_text(valid_paragraph("No overwrite"), encoding="utf-8")
    output = tmp_path / "corpus.jsonl"
    output.write_text("original data\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        import_local_corpus(**import_args([source], output))
    assert output.read_text(encoding="utf-8") == "original data\n"


def test_local_import_rejects_bad_utf8_and_nul_binary_text(tmp_path):
    invalid_utf8 = tmp_path / "invalid.txt"
    invalid_utf8.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(LocalCorpusError, match="not valid UTF-8"):
        import_local_corpus(**import_args([invalid_utf8], tmp_path / "bad.jsonl"))

    nul_text = tmp_path / "binary.txt"
    nul_text.write_text(valid_paragraph("Text") + "\x00", encoding="utf-8")
    with pytest.raises(LocalCorpusError, match="NUL bytes"):
        import_local_corpus(**import_args([nul_text], tmp_path / "nul.jsonl"))


def test_local_import_enforces_file_and_output_size_limits_and_cleans_temp_files(tmp_path):
    small_source = tmp_path / "small.txt"
    small_source.write_text("\n\n".join(valid_paragraph(f"Large {index}") for index in range(10)), encoding="utf-8")
    output = tmp_path / "corpus.jsonl"

    with pytest.raises(LocalCorpusError, match="per-file limit"):
        import_local_corpus(
            **import_args([small_source], output, max_file_bytes=1_024)
        )

    large_source = tmp_path / "many-paragraphs.txt"
    large_source.write_text(
        "\n\n".join(valid_paragraph(f"Unique record {index}") for index in range(10_000)),
        encoding="utf-8",
    )
    with pytest.raises(LocalCorpusError, match="output-size limit"):
        import_local_corpus(
            **import_args(
                [large_source],
                output,
                max_chars=200,
                max_output_bytes=1_000_000,
            )
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".corpus.jsonl.*.tmp"))
    assert not list(tmp_path.glob(".jarvis-corpus-dedupe-*.sqlite3"))

def test_local_import_rejects_symlink_input_and_skips_nested_symlink_files(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    good_file = real_dir / "good.txt"
    good_file.write_text(valid_paragraph("Good"), encoding="utf-8")
    external = tmp_path / "external.txt"
    external.write_text(valid_paragraph("External"), encoding="utf-8")

    linked_dir = tmp_path / "linked-dir"
    try:
        linked_dir.symlink_to(real_dir, target_is_directory=True)
        (real_dir / "link.txt").symlink_to(external)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation not supported")

    with pytest.raises(LocalCorpusError, match="Symbolic links"):
        import_local_corpus(
            **import_args([linked_dir], tmp_path / "link-output.jsonl")
        )

    output = tmp_path / "good-output.jsonl"
    import_local_corpus(**import_args([real_dir], output))
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert all(record["source_name"] == "good.txt" for record in records)


def test_local_importer_output_is_compatible_with_training_preparer(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "one.md").write_text(valid_paragraph("One"), encoding="utf-8")
    (source / "two.md").write_text(valid_paragraph("Two"), encoding="utf-8")
    corpus = tmp_path / "local-corpus.jsonl"
    import_local_corpus(**import_args([source], corpus))
    prepared = tmp_path / "prepared"

    manifest = prepare_corpus([corpus], prepared, validation_percent=10)
    assert manifest["counts"]["records_seen"] >= 2
    assert manifest["counts"]["records_accepted"] >= 2
    assert (prepared / "train.txt").stat().st_size > 0
    assert (prepared / "validation.txt").stat().st_size > 0


def test_document_chunking_preserves_content_order_and_respects_limits():
    text = (
        "Paragraph one contains a meaningful project sentence. " * 10
        + "\n\n"
        + "Paragraph two contains a second section. " * 10
    )
    chunks = list(iter_document_chunks(text, max_chars=300, min_chars=40))
    assert len(chunks) >= 2
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert "Paragraph one" in chunks[0]
    assert "Paragraph two" in chunks[-1]


def test_local_import_enforces_total_source_bytes_limit(tmp_path):
    source = tmp_path / "large-source.txt"
    source.write_text("A" * 1_500_000, encoding="utf-8")
    output = tmp_path / "limited.jsonl"

    with pytest.raises(LocalCorpusError, match="total input-size limit"):
        import_local_corpus(
            **import_args(
                [source],
                output,
                max_file_bytes=2_000_000,
                max_total_source_bytes=1_000_000,
            )
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".limited.jsonl.*.tmp"))

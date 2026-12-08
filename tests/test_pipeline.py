from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from brain.pipeline import ensure_fresh_output, fingerprint_files, quality_warnings, sha256_file


def test_sha256_and_input_fingerprint_are_reproducible(tmp_path: Path) -> None:
    source = tmp_path / "approved.jsonl"
    source.write_text('{"source":"manual","license":"CC0-1.0","approved":true}\n', encoding="utf-8")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    assert sha256_file(source) == expected
    assert fingerprint_files([source]) == [{
        "name": "approved.jsonl",
        "size_bytes": source.stat().st_size,
        "sha256": expected,
    }]


def test_fingerprint_rejects_missing_or_non_jsonl_inputs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fingerprint_files([tmp_path / "missing.jsonl"])
    invalid = tmp_path / "corpus.txt"
    invalid.write_text("not provenance-aware JSONL", encoding="utf-8")
    with pytest.raises(ValueError, match="JSONL"):
        fingerprint_files([invalid])


def test_experiment_output_never_overwrites_existing_files(tmp_path: Path) -> None:
    output = tmp_path / "run"
    ensure_fresh_output(output)
    assert output.is_dir()
    (output / "important.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        ensure_fresh_output(output)
    assert (output / "important.txt").read_text(encoding="utf-8") == "keep"


def test_pipeline_labels_tiny_corpora_as_experiments_not_a_capable_assistant() -> None:
    warnings = quality_warnings(record_count=24, token_count=4_000)
    assert len(warnings) == 2
    assert any("10,000" in warning for warning in warnings)
    assert any("100,000" in warning for warning in warnings)
    assert quality_warnings(record_count=20_000, token_count=2_000_000) == []

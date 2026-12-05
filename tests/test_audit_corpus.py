from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.audit_corpus import audit_corpus, write_audit_report


def _write(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n",
        encoding="utf-8",
    )


def test_audit_counts_approval_licenses_sources_duplicates_and_languages(
    tmp_path: Path,
) -> None:
    source = tmp_path / "training.jsonl"
    shared = {
        "prompt": "Почему вода важна для жизни?",
        "answer": (
            "Вода участвует в обмене веществ, переносе питательных веществ "
            "и поддержании температуры живых организмов."
        ),
        "source": "reviewed-book",
        "license": "CC0-1.0",
        "approved": True,
        "language": "ru",
    }
    _write(
        source,
        [
            shared,
            shared,
            {
                "prompt": "What does a local model need?",
                "answer": "It needs reviewed examples and a reliable validation set.",
                "source": "project-written",
                "license": "CC0-1.0",
                "approved": True,
                "language": "en",
            },
            {
                "text": "This row was explicitly rejected and must not enter counts.",
                "source": "rejected",
                "license": "CC0-1.0",
                "approved": False,
            },
            {
                "text": "This row has no explicit approval decision.",
                "source": "ambiguous",
                "license": "CC0-1.0",
            },
        ],
    )

    report = audit_corpus([source], min_chars=20)

    assert report["counts"]["rows_seen"] == 5
    assert report["counts"]["rows_approved"] == 3
    assert report["counts"]["rows_explicitly_unapproved"] == 1
    assert report["counts"]["rows_missing_approval"] == 1
    assert report["counts"]["duplicate_samples"] == 1
    assert report["counts"]["unique_sources"] == 2
    assert report["counts"]["unique_licenses"] == 1
    assert report["language_counts"] == {"en": 1, "ru": 2}
    assert report["files"][0]["rows"] == 5
    assert len(report["files"][0]["sha256"]) == 64
    assert "records_missing_explicit_approval" in report["warnings"]


def test_audit_detects_conflicting_answers_for_same_prompt(tmp_path: Path) -> None:
    source = tmp_path / "conflicts.jsonl"
    _write(
        source,
        [
            {
                "prompt": "What is the capital of Germany?",
                "answer": "Berlin is the capital of Germany.",
                "source": "source-a",
                "license": "CC0-1.0",
                "approved": True,
            },
            {
                "prompt": "What is the capital of Germany?",
                "answer": "Munich is the capital of Germany.",
                "source": "source-b",
                "license": "CC0-1.0",
                "approved": True,
            },
        ],
    )

    report = audit_corpus([source], min_chars=10)
    assert report["counts"]["conflicting_prompt_groups"] == 1
    assert "same_prompt_has_multiple_answers" in report["warnings"]


def test_audit_flags_possible_personal_data_without_echoing_content(
    tmp_path: Path,
) -> None:
    source = tmp_path / "privacy.jsonl"
    private_email = "person@example.org"
    private_phone = "+49 151 12345678"
    _write(
        source,
        [
            {
                "text": (
                    f"Contact {private_email} or call {private_phone} for private details."
                ),
                "source": "reviewed-source",
                "license": "CC0-1.0",
                "approved": True,
            },
            {
                "text": (
                    "Another approved passage discusses privacy and secure storage "
                    "without identifying anyone."
                ),
                "source": "second-source",
                "license": "CC0-1.0",
                "approved": True,
            },
        ],
    )

    report = audit_corpus([source], min_chars=10)
    rendered = json.dumps(report, ensure_ascii=False)
    assert report["possible_personal_data_rows"]["email_pattern"] == 1
    assert report["possible_personal_data_rows"]["phone_pattern"] == 1
    assert "possible_personal_data_requires_manual_review" in report["warnings"]
    assert private_email not in rendered
    assert private_phone not in rendered
    assert "Contact " not in rendered


def test_audit_flags_source_concentration_and_out_of_range_lengths(
    tmp_path: Path,
) -> None:
    source = tmp_path / "concentrated.jsonl"
    _write(
        source,
        [
            {
                "text": "short",
                "source": "one-source",
                "license": "CC0-1.0",
                "approved": True,
            },
            {
                "text": "X" * 300,
                "source": "one-source",
                "license": "CC0-1.0",
                "approved": True,
            },
        ],
    )

    report = audit_corpus([source], min_chars=20, max_chars=200)
    assert report["counts"]["short_samples"] == 1
    assert report["counts"]["oversized_samples"] == 1
    assert "low_source_diversity" in report["warnings"]
    assert "single_source_dominates" in report["warnings"]


def test_audit_rejects_unlicensed_approved_records_in_report(tmp_path: Path) -> None:
    source = tmp_path / "unlicensed.jsonl"
    _write(
        source,
        [
            {
                "text": "This sample must be reviewed before training.",
                "source": "source-a",
                "license": "All rights reserved",
                "approved": True,
            },
            {
                "text": "This record has a source but no license metadata.",
                "source": "source-b",
                "approved": True,
            },
        ],
    )

    report = audit_corpus([source], min_chars=10)
    assert report["counts"]["approved_rows_rejected_license"] == 1
    assert report["counts"]["approved_rows_missing_license"] == 1
    assert "approved_records_with_invalid_license_metadata" in report["warnings"]
    assert report["counts"].get("unique_samples", 0) == 0


def test_audit_report_cannot_overwrite_a_source_dataset(tmp_path: Path) -> None:
    source = tmp_path / "training.jsonl"
    original = (
        json.dumps(
            {
                "text": "An approved record long enough for an audit report test.",
                "source": "fixture",
                "license": "CC0-1.0",
                "approved": True,
            }
        )
        + "\n"
    )
    source.write_text(original, encoding="utf-8")
    report = audit_corpus([source], min_chars=10)

    with pytest.raises(ValueError, match="must not overwrite"):
        write_audit_report(report, source, [source])
    assert source.read_text(encoding="utf-8") == original

    destination = tmp_path / "reports" / "audit.json"
    write_audit_report(report, destination, [source])
    saved = json.loads(destination.read_text(encoding="utf-8"))
    assert saved == report


def test_audit_does_not_change_source_file(tmp_path: Path) -> None:
    source = tmp_path / "training.jsonl"
    _write(
        source,
        [
            {
                "text": "A sufficiently long approved sample for an immutable audit.",
                "source": "source-a",
                "license": "CC0-1.0",
                "approved": True,
            },
            {
                "text": "Another sufficiently long approved sample for validation.",
                "source": "source-b",
                "license": "CC0-1.0",
                "approved": True,
            },
        ],
    )
    before = source.read_bytes()
    audit_corpus([source], min_chars=10)
    assert source.read_bytes() == before


def test_audit_requires_jsonl_and_rejects_malformed_rows(tmp_path: Path) -> None:
    not_jsonl = tmp_path / "input.txt"
    not_jsonl.write_text("not JSONL", encoding="utf-8")
    with pytest.raises(ValueError, match="Only JSONL"):
        audit_corpus([not_jsonl])

    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text('{"broken": true\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSONL"):
        audit_corpus([malformed])


def test_audit_reports_empty_approved_set_without_approving_anything(
    tmp_path: Path,
) -> None:
    source = tmp_path / "all-rejected.jsonl"
    _write(
        source,
        [
            {
                "text": "Rejected row with no training approval.",
                "source": "source-a",
                "license": "CC0-1.0",
                "approved": False,
            }
        ],
    )
    report = audit_corpus([source])
    assert report["counts"]["rows_approved"] == 0
    assert report["warnings"].count("no_approved_records") == 1
    assert report["source_counts"] == {}

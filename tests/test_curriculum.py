from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.curriculum import (
    _CATEGORIES,
    build_curriculum,
    iter_examples,
    verify_example,
)


def test_curriculum_generates_verified_balanced_bilingual_examples() -> None:
    records = list(iter_examples(900, seed=2026))
    assert len(records) == 900
    assert {record["category"] for record in records} == set(_CATEGORIES)
    assert {record["language"] for record in records} == {"ru", "en"}
    counts = {
        category: sum(record["category"] == category for record in records)
        for category in _CATEGORIES
    }
    assert max(counts.values()) - min(counts.values()) <= 1

    prompts = [record["prompt"] for record in records]
    assert len(prompts) == len(set(prompts))

    for record in records:
        verify_example(record)
        assert record["approved"] is True
        assert record["license"] == "CC0-1.0"
        assert record["source"]
        assert record["source_id"]
        assert record["group_id"] == record["source_id"]


def test_curriculum_is_deterministic_for_a_fixed_seed() -> None:
    first = list(iter_examples(180, seed=17))
    second = list(iter_examples(180, seed=17))
    assert first == second


def test_curriculum_rejects_modified_arithmetic_answer() -> None:
    record = next(
        item for item in iter_examples(9, seed=9)
        if item["category"] == "arithmetic"
    )
    record["answer"] = str(int(record["answer"]) + 1)
    with pytest.raises(ValueError, match="answer verification failed"):
        verify_example(record)


def test_curriculum_rejects_modified_equation_answer() -> None:
    record = next(
        item for item in iter_examples(9, seed=11)
        if item["category"] == "linear_equations"
    )
    record["answer"] = "999999"
    with pytest.raises(ValueError, match="answer verification failed"):
        verify_example(record)


def test_curriculum_rejects_malformed_structured_output() -> None:
    record = next(
        item for item in iter_examples(9, seed=13)
        if item["category"] == "structured_output"
    )
    record["answer"] = "{not valid json}"
    with pytest.raises(ValueError, match="not valid JSON"):
        verify_example(record)


def test_curriculum_rejects_unsafe_or_mismatched_code_examples() -> None:
    record = next(
        item for item in iter_examples(9, seed=15)
        if item["category"] == "code"
    )
    record["answer"] = "import os\nos.system('echo bad')"
    with pytest.raises(ValueError, match="does not define exactly one function"):
        verify_example(record)


def test_curriculum_metadata_is_trainable_by_the_sft_index(tmp_path: Path) -> None:
    from brain.sft import build_sft_index

    output = tmp_path / "curriculum.jsonl"
    summary = build_curriculum(output, count=900, seed=123)
    assert summary["records_written"] == 900
    assert summary["license"] == "CC0-1.0"
    assert len(summary["sha256"]) == 64

    index = build_sft_index(output, validation_percent=10)
    assert index.counts["rows_approved_unique"] == 900
    assert index.counts.get("rows_unapproved", 0) == 0
    assert index.counts["train_examples"] > 0
    assert index.counts["validation_examples"] > 0


def test_curriculum_write_is_atomic_and_refuses_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "curriculum.jsonl"
    first = build_curriculum(output, count=45, seed=5)
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        build_curriculum(output, count=45, seed=6)
    assert output.read_bytes() == original

    second_path = tmp_path / "second.jsonl"
    second = build_curriculum(second_path, count=45, seed=5)
    assert first["sha256"] == second["sha256"]
    assert json.loads(output.read_text(encoding="utf-8").splitlines()[0]) == (
        json.loads(second_path.read_text(encoding="utf-8").splitlines()[0])
    )


@pytest.mark.parametrize("count", [0, -1, 1_000_001, True])
def test_curriculum_rejects_invalid_record_counts(count: int) -> None:
    with pytest.raises(ValueError):
        list(iter_examples(count))


def test_curriculum_rejects_invalid_seed() -> None:
    with pytest.raises(ValueError, match="seed must be an integer"):
        list(iter_examples(10, seed=True))

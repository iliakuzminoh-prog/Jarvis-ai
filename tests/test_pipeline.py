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


def test_full_pipeline_builds_checkpoint_and_runs_approved_benchmark(tmp_path: Path) -> None:
    import json
    from brain.pipeline import main

    corpus = tmp_path / "reviewed.jsonl"
    rows = []
    for index in range(32):
        rows.append({
            "prompt": f"Вопрос {index}: объясни простое правило для учебного примера.",
            "answer": (
                f"Ответ {index}: это учебный текст для проверки обучения собственного "
                "трансформера. Числа и слова различаются в каждой записи."
            ),
            "source": "project-written-smoke-corpus",
            "license": "CC0-1.0",
            "approved": True,
        })
    corpus.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )

    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(
        json.dumps({
            "id": "test-001",
            "question": "Что проверяет этот тест?",
            "reference_answer": "Он проверяет подготовку, обучение и инференс Jarvis.",
            "source": "project-written-smoke-benchmark",
            "license": "CC0-1.0",
            "approved": True,
            "category": "pipeline",
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    output = tmp_path / "jarvis-smoke-run"
    result = main([
        "--data", str(corpus),
        "--benchmark", str(benchmark),
        "--output", str(output),
        "--steps", "2",
        "--sequence-length", "16",
        "--batch-size", "1",
        "--gradient-accumulation", "1",
        "--d-model", "32",
        "--layers", "1",
        "--heads", "4",
        "--kv-heads", "4",
        "--vocab-size", "512",
        "--evaluate-every", "1",
        "--validation-batches", "1",
        "--max-eval-tokens", "2",
        "--cpu-threads", "1",
    ])

    assert result == 0
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stage"] == "completed"
    assert manifest["training_from_random_initialization"] is True
    assert manifest["third_party_chat_inference"] is False
    assert Path(manifest["checkpoint"]).is_file()
    assert Path(manifest["tokenizer"]).is_file()
    predictions = output / "benchmark-predictions.jsonl"
    assert predictions.is_file() and predictions.stat().st_size > 0
    assert manifest["evaluation"]["predicted"] == 1

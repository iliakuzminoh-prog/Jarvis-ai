from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain import benchmark
from brain.knowledge import build_index


def _item(item_id: str = "case-1", *, category: str = "format", check: dict | None = None) -> dict:
    return {
        "id": item_id,
        "category": category,
        "question": "Верни только слово ГОТОВО.",
        "reference_answer": "ГОТОВО",
        "source": "Jarvis project-authored benchmark v1",
        "license": "CC0-1.0",
        "approved": True,
        "check": check or {"type": "exact", "expected": "ГОТОВО"},
    }


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n",
        encoding="utf-8",
    )


def test_normalization_and_exact_check() -> None:
    assert benchmark.normalize_answer("  ＧＯＴＯＶＯ \n") == "gotovo"
    result = benchmark.check_answer(
        {"type": "exact", "expected": "Ответ   готов."},
        " ответ\nготов. ",
    )
    assert result["passed"] is True


def test_contains_all_and_contains_any_checks() -> None:
    all_result = benchmark.check_answer(
        {"type": "contains_all", "needles": ["энергии", "Солнце"]},
        "Солнце является источником энергии.",
    )
    any_result = benchmark.check_answer(
        {"type": "contains_any", "needles": ["луна", "спутник"]},
        "Луна - естественный спутник Земли.",
    )
    assert all_result["passed"] is True
    assert any_result["passed"] is True


def test_json_exact_accepts_plain_and_fenced_json_but_not_extra_text() -> None:
    check = {"type": "json_exact", "expected": {"count": 3, "status": "ok"}}
    assert benchmark.check_answer(check, '{"status":"ok","count":3}')["passed"] is True
    fence = chr(96) * 3
    fenced = fence + "json\n" + '{"count":3,"status":"ok"}' + "\n" + fence
    assert benchmark.check_answer(check, fenced)["passed"] is True
    assert benchmark.check_answer(
        check, 'Here is JSON: {"count":3,"status":"ok"}'
    )["passed"] is False


@pytest.mark.parametrize(
    "check",
    [
        None,
        {},
        {"type": "regex", "pattern": ".*"},
        {"type": "exact", "expected": 4},
        {"type": "contains_all", "needles": []},
        {"type": "json_exact"},
    ],
)
def test_invalid_check_definitions_are_rejected(check: dict | None) -> None:
    with pytest.raises(ValueError):
        benchmark.validate_check(check, "bad-case")


def test_benchmark_rejects_duplicate_ids_and_unapproved_items(tmp_path: Path) -> None:
    duplicate_file = tmp_path / "duplicate.jsonl"
    _write_jsonl(duplicate_file, [_item("same"), _item("same")])
    with pytest.raises(ValueError, match="Duplicate benchmark id"):
        benchmark.load_benchmark(duplicate_file)

    unapproved_file = tmp_path / "unapproved.jsonl"
    invalid = _item()
    invalid["approved"] = False
    _write_jsonl(unapproved_file, [invalid])
    with pytest.raises(ValueError, match="not approved"):
        benchmark.load_benchmark(unapproved_file)


def test_load_benchmark_rejects_non_object_and_empty_files(tmp_path: Path) -> None:
    non_object = tmp_path / "non-object.jsonl"
    non_object.write_text('["not", "an", "object"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        benchmark.load_benchmark(non_object)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no test items"):
        benchmark.load_benchmark(empty)


def test_evaluate_checkpoint_writes_atomic_predictions_and_category_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    tokenizer = tmp_path / "tokenizer.model"
    benchmark_file = tmp_path / "benchmark.jsonl"
    output = tmp_path / "run" / "predictions.jsonl"
    checkpoint.write_bytes(b"fixture checkpoint bytes")
    tokenizer.write_bytes(b"fixture tokenizer bytes")

    first = _item("math-1", category="math", check={"type": "exact", "expected": "42"})
    first["question"] = "Сколько будет 40 + 2?"
    first["reference_answer"] = "42"
    second = _item(
        "language-1", category="language",
        check={"type": "contains_all", "needles": ["доброе", "утро"]},
    )
    second["question"] = "Переведи good morning."
    second["reference_answer"] = "Доброе утро."
    _write_jsonl(benchmark_file, [first, second])
    answers = {
        first["question"]: "42",
        second["question"]: "Доброе утро!",
    }

    class FakeRuntime:
        completion_engine = "fixture-transformer"

        def __init__(
            self,
            checkpoint_path: Path,
            tokenizer_path: Path,
            knowledge_index_path: Path | None = None,
        ) -> None:
            assert checkpoint_path == checkpoint.resolve()
            assert tokenizer_path == tokenizer.resolve()
            assert knowledge_index_path is None

        def route_question(self, question: str, **kwargs):
            return {
                "answer": answers[question],
                "engine": self.completion_engine,
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "knowledge_available": False,
                "knowledge_found": False,
                "knowledge_confidence": 0.0,
                "supporting_source_count": 0,
                "knowledge_reason": "knowledge_index_not_configured",
                "sources": [],
            }

    monkeypatch.setattr(benchmark, "JarvisRuntime", FakeRuntime)
    summary = benchmark.evaluate_checkpoint(
        checkpoint=checkpoint, tokenizer=tokenizer, benchmark=benchmark_file,
        output=output, max_tokens=32,
    )
    predictions = [
        json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
    ]
    saved_summary = json.loads(
        output.with_suffix(output.suffix + ".summary.json").read_text(encoding="utf-8")
    )
    assert summary == saved_summary
    assert summary["items_in_suite"] == 2
    assert summary["items_evaluated"] == 2
    assert summary["passed"] == 2
    assert summary["failed"] == 0
    assert summary["accuracy"] == 1.0
    assert summary["by_category"]["math"]["accuracy"] == 1.0
    assert summary["by_category"]["language"]["passed"] == 1
    assert summary["by_engine"]["fixture-transformer"]["passed"] == 2
    assert summary["by_engine"]["fixture-transformer"]["total"] == 2
    assert len(predictions) == 2
    assert all(row["passed"] is True for row in predictions)
    assert all(row["engine"] == "fixture-transformer" for row in predictions)
    assert all(len(row["checkpoint_sha256"]) == 64 for row in predictions)
    assert not list(output.parent.glob(".*.tmp"))


def test_evaluate_routes_through_local_knowledge_and_records_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    tokenizer = tmp_path / "tokenizer.model"
    benchmark_file = tmp_path / "benchmark.jsonl"
    knowledge_source = tmp_path / "knowledge.jsonl"
    knowledge_index = tmp_path / "knowledge.sqlite"
    output = tmp_path / "predictions.jsonl"
    checkpoint.write_bytes(b"checkpoint")
    tokenizer.write_bytes(b"tokenizer")

    _write_jsonl(
        knowledge_source,
        [
            {
                "text": "Берлин является столицей Германии.",
                "source": "project-fixture",
                "source_id": "de-capital",
                "title": "Столица Германии",
                "source_url": "https://example.org/de",
                "license": "CC0-1.0",
                "approved": True,
            }
        ],
    )
    build_index([knowledge_source], knowledge_index)
    item = _item(
        "de-capital",
        category="knowledge",
        check={"type": "contains_all", "needles": ["Берлин", "Германии"]},
    )
    item["question"] = "Какая столица Германии?"
    item["reference_answer"] = "Берлин"
    _write_jsonl(benchmark_file, [item])

    class RetrievalRuntime:
        def __init__(
            self,
            checkpoint_path: Path,
            tokenizer_path: Path,
            knowledge_index_path: Path,
        ) -> None:
            assert checkpoint_path == checkpoint.resolve()
            assert tokenizer_path == tokenizer.resolve()
            assert knowledge_index_path == knowledge_index.resolve()

        def route_question(self, question: str, **kwargs):
            assert question == "Какая столица Германии?"
            return {
                "answer": "Берлин является столицей Германии.",
                "engine": "local_retrieval",
                "prompt_tokens": 8,
                "completion_tokens": 6,
                "knowledge_available": True,
                "knowledge_found": True,
                "knowledge_confidence": 0.9,
                "supporting_source_count": 1,
                "knowledge_reason": "local_source_passage_found",
                "sources": [
                    {
                        "title": "Столица Германии",
                        "source": "project-fixture",
                        "source_id": "de-capital",
                        "source_url": "https://example.org/de",
                        "license": "CC0-1.0",
                    }
                ],
            }

    monkeypatch.setattr(benchmark, "JarvisRuntime", RetrievalRuntime)
    summary = benchmark.evaluate_checkpoint(
        checkpoint=checkpoint,
        tokenizer=tokenizer,
        benchmark=benchmark_file,
        output=output,
        knowledge_index=knowledge_index,
    )
    prediction = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert summary["passed"] == 1
    assert summary["by_engine"]["local_retrieval"]["accuracy"] == 1.0
    assert summary["knowledge_index"] == str(knowledge_index.resolve())
    assert len(summary["knowledge_index_sha256"]) == 64
    assert prediction["engine"] == "local_retrieval"
    assert prediction["knowledge_found"] is True
    assert prediction["sources"][0]["source_url"] == "https://example.org/de"


def test_evaluate_requires_explicit_overwrite_and_protects_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    tokenizer = tmp_path / "tokenizer.model"
    benchmark_file = tmp_path / "benchmark.jsonl"
    output = tmp_path / "predictions.jsonl"
    checkpoint.write_bytes(b"checkpoint")
    tokenizer.write_bytes(b"tokenizer")
    _write_jsonl(benchmark_file, [_item()])
    output.write_text("keep existing output", encoding="utf-8")

    class NeverRuntime:
        def __init__(self, *args, **kwargs):
            raise AssertionError("runtime must not start when overwrite is missing")

    monkeypatch.setattr(benchmark, "JarvisRuntime", NeverRuntime)
    with pytest.raises(FileExistsError):
        benchmark.evaluate_checkpoint(
            checkpoint=checkpoint, tokenizer=tokenizer, benchmark=benchmark_file,
            output=output,
        )
    assert output.read_text(encoding="utf-8") == "keep existing output"

    with pytest.raises(ValueError, match="overwrite input files"):
        benchmark.evaluate_checkpoint(
            checkpoint=checkpoint, tokenizer=tokenizer, benchmark=benchmark_file,
            output=benchmark_file,
        )


def test_sha256_is_content_sensitive(tmp_path: Path) -> None:
    path = tmp_path / "sample.bin"
    path.write_bytes(b"first")
    first = benchmark.sha256_file(path)
    path.write_bytes(b"second")
    second = benchmark.sha256_file(path)
    assert first != second


def test_shipped_core_benchmark_has_expected_coverage() -> None:
    benchmark_path = (
        Path(__file__).resolve().parents[1]
        / "brain"
        / "benchmarks"
        / "core_v1.jsonl"
    )
    items = benchmark.load_benchmark(benchmark_path)
    assert len(items) == 29
    categories = {item["category"] for item in items}
    assert {
        "math",
        "reasoning",
        "language",
        "instruction_following",
        "structured_output",
        "context",
        "science",
        "code",
    } <= categories
    assert all(item["license"] == "CC0-1.0" for item in items)

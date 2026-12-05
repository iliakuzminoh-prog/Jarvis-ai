from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.curriculum import make_task
from brain.curriculum_eval import run_local_curriculum


class FakeLocalRuntime:
    def __init__(self, *, seed=1, correct=True):
        self.seed = seed
        self.correct = correct
        self.calls = 0

    def complete(
        self,
        messages,
        *,
        max_tokens=128,
        temperature=0.8,
        top_p=0.92,
        top_k=50,
    ):
        self.calls += 1
        question = messages[-1]["content"]
        if self.correct:
            answer = next(
                (
                    make_task(index, seed=self.seed)["answer"]
                    for index in range(10_000)
                    if make_task(index, seed=self.seed)["question"] == question
                ),
                "not-found",
            )
        else:
            answer = "incorrect-answer"
        assert max_tokens > 0
        assert temperature == 0.1
        assert top_p == 1.0
        assert top_k == 1
        return answer, 17, len(answer.split())


def make_files(tmp_path):
    checkpoint = tmp_path / "jarvis.pt"
    tokenizer = tmp_path / "tokenizer.model"
    checkpoint.write_bytes(b"test-checkpoint-content")
    tokenizer.write_bytes(b"test-tokenizer-content")
    return checkpoint, tokenizer


def test_local_evaluator_runs_own_model_and_records_exact_accuracy(tmp_path):
    checkpoint, tokenizer = make_files(tmp_path)
    output = tmp_path / "predictions.jsonl"
    runtime = FakeLocalRuntime(seed=2026)

    summary = run_local_curriculum(
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer,
        output_path=output,
        count=16,
        seed=2026,
        batch_size=4,
        runtime=runtime,
    )

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    report = json.loads(Path(summary["summary"]).read_text(encoding="utf-8"))
    assert summary["complete"] is True
    assert summary["total_completed"] == 16
    assert summary["correct"] == 16
    assert summary["incorrect"] == 0
    assert summary["accuracy"] == 1.0
    assert runtime.calls == 16
    assert all(item["correct"] is True for item in records)
    assert report["accuracy"] == 1.0
    assert report["by_category"]
    assert report["checkpoint_sha256"]


def test_local_evaluator_records_wrong_answers_instead_of_claiming_success(tmp_path):
    checkpoint, tokenizer = make_files(tmp_path)
    output = tmp_path / "wrong.jsonl"
    runtime = FakeLocalRuntime(correct=False)

    summary = run_local_curriculum(
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer,
        output_path=output,
        count=12,
        seed=2026,
        batch_size=3,
        runtime=runtime,
    )

    assert summary["complete"] is True
    assert summary["correct"] == 0
    assert summary["incorrect"] == 12
    assert summary["accuracy"] == 0.0


def test_local_evaluator_resumes_without_duplicate_records(tmp_path):
    checkpoint, tokenizer = make_files(tmp_path)
    partial = tmp_path / "partial.jsonl"
    full = tmp_path / "full.jsonl"

    first_runtime = FakeLocalRuntime(seed=7)
    first = run_local_curriculum(
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer,
        output_path=partial,
        count=20,
        seed=7,
        batch_size=3,
        runtime=first_runtime,
        max_batches=2,
    )
    assert first["complete"] is False
    assert first["total_completed"] == 6
    assert first_runtime.calls == 6

    resumed_runtime = FakeLocalRuntime(seed=7)
    resumed = run_local_curriculum(
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer,
        output_path=partial,
        count=20,
        seed=7,
        batch_size=3,
        runtime=resumed_runtime,
        resume=True,
    )
    full_runtime = FakeLocalRuntime(seed=7)
    baseline = run_local_curriculum(
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer,
        output_path=full,
        count=20,
        seed=7,
        batch_size=4,
        runtime=full_runtime,
    )

    assert resumed["complete"] is True
    assert resumed["total_completed"] == 20
    assert baseline["total_completed"] == 20
    assert resumed_runtime.calls == 14
    partial_records = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines()]
    full_records = [json.loads(line) for line in full.read_text(encoding="utf-8").splitlines()]
    stable_fields = ("id", "question", "reference_answer", "model_answer", "correct", "category", "difficulty", "language")
    assert [[record[key] for key in stable_fields] for record in partial_records] == [
        [record[key] for key in stable_fields] for record in full_records
    ]


def test_local_evaluator_requires_checkpoint_tokenizer_and_unique_output(tmp_path):
    checkpoint, tokenizer = make_files(tmp_path)
    with pytest.raises(FileNotFoundError):
        run_local_curriculum(
            checkpoint_path=tmp_path / "missing.pt",
            tokenizer_path=tokenizer,
            output_path=tmp_path / "out.jsonl",
            count=1,
            runtime=FakeLocalRuntime(),
        )
    with pytest.raises(ValueError, match="must not overwrite model files"):
        run_local_curriculum(
            checkpoint_path=checkpoint,
            tokenizer_path=tokenizer,
            output_path=checkpoint,
            count=1,
            runtime=FakeLocalRuntime(),
        )


def test_local_evaluator_rejects_changed_checkpoint_on_resume(tmp_path):
    checkpoint, tokenizer = make_files(tmp_path)
    output = tmp_path / "predictions.jsonl"
    run_local_curriculum(
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer,
        output_path=output,
        count=6,
        seed=1,
        batch_size=2,
        runtime=FakeLocalRuntime(seed=1),
        max_batches=1,
    )
    checkpoint.write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="configuration differs for checkpoint_sha256"):
        run_local_curriculum(
            checkpoint_path=checkpoint,
            tokenizer_path=tokenizer,
            output_path=output,
            count=6,
            seed=1,
            batch_size=2,
            runtime=FakeLocalRuntime(seed=1),
            resume=True,
        )


def test_local_evaluator_does_not_claim_completion_when_output_budget_is_hit(tmp_path):
    checkpoint, tokenizer = make_files(tmp_path)
    output = tmp_path / "quota.jsonl"

    partial = run_local_curriculum(
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer,
        output_path=output,
        count=30_000,
        seed=77,
        batch_size=100,
        max_output_bytes=1_000_000,
        runtime=FakeLocalRuntime(seed=77, correct=False),
    )
    assert partial["complete"] is False
    assert partial["stop_reason"] == "output_budget"
    assert 0 < partial["total_completed"] < 30_000


def test_local_evaluator_records_model_and_answer_tokens(tmp_path):
    checkpoint, tokenizer = make_files(tmp_path)
    output = tmp_path / "tokens.jsonl"
    runtime = FakeLocalRuntime(seed=44)

    summary = run_local_curriculum(
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer,
        output_path=output,
        count=8,
        seed=44,
        runtime=runtime,
    )
    first = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert first["model"].startswith("jarvis-local-")
    assert first["prompt_tokens"] == 17
    assert summary["completion_tokens"] > 0

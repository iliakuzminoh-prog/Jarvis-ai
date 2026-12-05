from __future__ import annotations

import json

import pytest

from brain.agent import Agent, AgentConfig, ToolRegistry
from brain.agent_benchmark import build_parser, iter_benchmark_items, run_agent_benchmark


class RecordingProvider:
    def __init__(self, fail_on_call=None):
        self.calls = []
        self.fail_on_call = fail_on_call

    def complete(self, messages, tools):
        self.calls.append(messages[-1]["content"])
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("simulated provider outage")
        return {"role": "assistant", "content": "Answer: " + messages[-1]["content"]}


def make_agent(provider):
    return Agent(provider, ToolRegistry(), AgentConfig(max_steps=4, max_tool_calls=4))


def make_benchmark(path, *, approved=True):
    records = []
    for index in range(5):
        records.append(
            {
                "id": f"case-{index}",
                "question": f"Question {index}?",
                "reference_answer": f"Reference {index}.",
                "source": "project-owned-benchmark",
                "license": "CC0-1.0",
                "approved": approved,
                "review_status": "needs_semantic_equivalence_review" if not approved else "reviewed",
            }
        )
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n",
        encoding="utf-8",
    )


def test_agent_benchmark_runs_model_and_records_actual_answers(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    output = tmp_path / "answers.jsonl"
    make_benchmark(source)
    provider = RecordingProvider()

    summary = run_agent_benchmark(
        agent=make_agent(provider),
        model_name="test-model",
        input_path=source,
        output_path=output,
        limit=3,
        batch_size=2,
    )

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert summary["total_completed"] == 3
    assert summary["complete"] is True
    assert len(provider.calls) == 3
    assert [record["id"] for record in records] == ["case-0", "case-1", "case-2"]
    assert records[1]["answer"] == "Answer: Question 1?"
    assert records[1]["approved"] is True
    assert records[1]["stop_reason"] == "completed"


def test_agent_benchmark_requires_explicit_call_limit_and_safe_output(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    output = tmp_path / "answers.jsonl"
    make_benchmark(source)

    with pytest.raises(ValueError, match="positive number"):
        run_agent_benchmark(
            agent=make_agent(RecordingProvider()),
            model_name="test-model",
            input_path=source,
            output_path=output,
            limit=0,
        )
    with pytest.raises(ValueError, match="must not overwrite"):
        run_agent_benchmark(
            agent=make_agent(RecordingProvider()),
            model_name="test-model",
            input_path=source,
            output_path=source,
            limit=1,
        )


def test_agent_benchmark_requires_explicit_permission_for_unreviewed_cases(tmp_path):
    source = tmp_path / "stress.jsonl"
    output = tmp_path / "answers.jsonl"
    make_benchmark(source, approved=False)

    with pytest.raises(ValueError, match="not approved"):
        run_agent_benchmark(
            agent=make_agent(RecordingProvider()),
            model_name="test-model",
            input_path=source,
            output_path=output,
            limit=1,
        )

    summary = run_agent_benchmark(
        agent=make_agent(RecordingProvider()),
        model_name="test-model",
        input_path=source,
        output_path=output,
        limit=1,
        include_unreviewed=True,
    )
    record = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert summary["total_completed"] == 1
    assert record["approved"] is False
    assert record["review_status"] == "needs_semantic_equivalence_review"


def test_agent_benchmark_resumes_without_duplicate_model_calls(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    output = tmp_path / "partial.jsonl"
    make_benchmark(source)
    first_provider = RecordingProvider()

    partial = run_agent_benchmark(
        agent=make_agent(first_provider),
        model_name="test-model",
        input_path=source,
        output_path=output,
        limit=5,
        batch_size=2,
        max_batches=1,
    )
    assert partial["total_completed"] == 2
    assert partial["complete"] is False
    assert first_provider.calls == ["Question 0?", "Question 1?"]

    resumed_provider = RecordingProvider()
    resumed = run_agent_benchmark(
        agent=make_agent(resumed_provider),
        model_name="test-model",
        input_path=source,
        output_path=output,
        limit=5,
        batch_size=2,
        resume=True,
    )
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert resumed["cases_executed_this_run"] == 3
    assert resumed["total_completed"] == 5
    assert resumed["complete"] is True
    assert resumed_provider.calls == ["Question 2?", "Question 3?", "Question 4?"]
    assert [record["id"] for record in records] == [f"case-{i}" for i in range(5)]


def test_agent_benchmark_recovers_uncommitted_tail_after_provider_failure(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    output = tmp_path / "partial.jsonl"
    make_benchmark(source)

    failing_provider = RecordingProvider(fail_on_call=3)
    with pytest.raises(RuntimeError, match="simulated provider outage"):
        run_agent_benchmark(
            agent=make_agent(failing_provider),
            model_name="test-model",
            input_path=source,
            output_path=output,
            limit=5,
            batch_size=2,
        )

    recovered_provider = RecordingProvider()
    summary = run_agent_benchmark(
        agent=make_agent(recovered_provider),
        model_name="test-model",
        input_path=source,
        output_path=output,
        limit=5,
        batch_size=2,
        resume=True,
    )
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert summary["total_completed"] == 5
    assert [record["id"] for record in records] == [f"case-{i}" for i in range(5)]
    assert recovered_provider.calls == ["Question 2?", "Question 3?", "Question 4?"]


def test_agent_benchmark_resume_rejects_changed_input_or_model(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    output = tmp_path / "answers.jsonl"
    make_benchmark(source)
    run_agent_benchmark(
        agent=make_agent(RecordingProvider()),
        model_name="model-a",
        input_path=source,
        output_path=output,
        limit=5,
        batch_size=2,
        max_batches=1,
    )

    with pytest.raises(ValueError, match="run configuration differs for model_name"):
        run_agent_benchmark(
            agent=make_agent(RecordingProvider()),
            model_name="model-b",
            input_path=source,
            output_path=output,
            limit=5,
            batch_size=2,
            resume=True,
        )


def test_iter_benchmark_items_streams_and_validates_references(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    make_benchmark(source)
    items = list(iter_benchmark_items(source, include_unreviewed=False))
    assert len(items) == 5
    assert items[0]["question"] == "Question 0?"
    assert items[0]["reference_answer"] == "Reference 0."
    assert items[0]["_line_number"] == 1



def test_agent_benchmark_completed_resume_reports_zero_new_cases(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    output = tmp_path / "answers.jsonl"
    make_benchmark(source)
    first_provider = RecordingProvider()

    first = run_agent_benchmark(
        agent=make_agent(first_provider),
        model_name="test-model",
        input_path=source,
        output_path=output,
        limit=2,
        batch_size=2,
    )
    resumed_provider = RecordingProvider()
    second = run_agent_benchmark(
        agent=make_agent(resumed_provider),
        model_name="test-model",
        input_path=source,
        output_path=output,
        limit=2,
        batch_size=2,
        resume=True,
    )

    assert first["complete"] is True
    assert second["complete"] is True
    assert second["cases_executed_this_run"] == 0
    assert second["total_completed"] == 2
    assert resumed_provider.calls == []


def test_agent_benchmark_rejects_empty_input_before_creating_output(tmp_path):
    source = tmp_path / "empty.jsonl"
    output = tmp_path / "answers.jsonl"
    source.write_text("\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no usable records"):
        run_agent_benchmark(
            agent=make_agent(RecordingProvider()),
            model_name="test-model",
            input_path=source,
            output_path=output,
            limit=1,
        )
    assert not output.exists()
    assert not output.with_suffix(output.suffix + ".state.json").exists()


def test_agent_benchmark_does_not_leave_files_when_first_case_is_unapproved(tmp_path):
    source = tmp_path / "unreviewed.jsonl"
    output = tmp_path / "answers.jsonl"
    make_benchmark(source, approved=False)

    with pytest.raises(ValueError, match="not approved"):
        run_agent_benchmark(
            agent=make_agent(RecordingProvider()),
            model_name="test-model",
            input_path=source,
            output_path=output,
            limit=2,
        )
    assert not output.exists()
    assert not output.with_suffix(output.suffix + ".state.json").exists()



def test_agent_benchmark_parser_accepts_loopback_local_model_backend():
    args = build_parser().parse_args(
        [
            "--input", "cases.jsonl",
            "--output", "results.jsonl",
            "--limit", "25",
            "--backend", "local-api",
            "--model-api-base-url", "http://127.0.0.1:11434/v1",
            "--model-api-model", "qwen3.5:0.8b",
        ]
    )
    assert args.backend == "local-api"
    assert args.model_api_base_url == "http://127.0.0.1:11434/v1"
    assert args.model_api_model == "qwen3.5:0.8b"

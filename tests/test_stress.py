from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.stress import generate_stress_corpus, iter_stress_cases, mutate_prompt


def write_benchmark(path: Path):
    records = [
        {
            "id": "ru-001",
            "question": "Объясни, как работает компьютерная память.",
            "reference_answer": "Компьютерная память хранит данные и инструкции, необходимые для работы системы.",
            "source": "project-owned-benchmark",
            "license": "CC0-1.0",
            "approved": True,
            "category": "computing",
        },
        {
            "id": "en-002",
            "question": "Explain why reliable tests matter in software engineering.",
            "reference_answer": "Reliable tests detect regressions and verify expected behavior.",
            "source": "project-owned-benchmark",
            "license": "CC0-1.0",
            "approved": True,
            "category": "software",
        },
    ]
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n",
        encoding="utf-8",
    )


def test_mutations_are_deterministic_and_change_text():
    prompt = "Проверь этот необычный запрос для Jarvis!"
    first = [mutate_prompt(prompt, seed=index) for index in range(50)]
    second = [mutate_prompt(prompt, seed=index) for index in range(50)]
    assert first == second
    assert all(text != prompt for text, _label in first)
    assert len({text for text, _label in first}) > 10


def test_stress_cases_preserve_reference_and_source_provenance(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    write_benchmark(source)

    cases = list(iter_stress_cases(source, variants_per_prompt=3, seed=12345))
    assert len(cases) == 6
    assert len({case["id"] for case in cases}) == 6
    assert {case["base_id"] for case in cases} == {"ru-001", "en-002"}
    assert all(case["approved"] is False for case in cases)
    assert all(case["source_benchmark_approved"] is True for case in cases)
    assert all(
        case["review_status"] == "needs_semantic_equivalence_review"
        for case in cases
    )
    assert all(case["source"] == "project-owned-benchmark" for case in cases)
    assert all(case["license"] == "CC0-1.0" for case in cases)
    assert all(case["reference_answer"] for case in cases)
    assert all(case["question"] != case["base_question"] for case in cases)
    assert all(case["mutation"] for case in cases)


def test_stress_generator_resumes_from_checkpoint_without_duplicate_lines(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    partial_output = tmp_path / "partial.jsonl"
    complete_output = tmp_path / "complete.jsonl"
    write_benchmark(source)

    partial = generate_stress_corpus(
        input_path=source,
        output_path=partial_output,
        variants_per_prompt=4,
        seed=999,
        limit=8,
        batch_size=2,
        max_batches=1,
    )
    assert partial["generated_this_run"] == 2
    assert partial["total_generated"] == 2
    assert partial["complete"] is False

    resumed = generate_stress_corpus(
        input_path=source,
        output_path=partial_output,
        variants_per_prompt=4,
        seed=999,
        limit=8,
        batch_size=3,
        resume=True,
    )
    baseline = generate_stress_corpus(
        input_path=source,
        output_path=complete_output,
        variants_per_prompt=4,
        seed=999,
        limit=8,
        batch_size=2,
    )

    assert resumed["generated_this_run"] == 6
    assert resumed["total_generated"] == 8
    assert resumed["complete"] is True
    assert baseline["total_generated"] == 8
    assert partial_output.read_bytes() == complete_output.read_bytes()
    assert len(partial_output.read_text(encoding="utf-8").splitlines()) == 8


def test_stress_generator_honors_global_limit(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    output = tmp_path / "limited.jsonl"
    write_benchmark(source)

    summary = generate_stress_corpus(
        input_path=source,
        output_path=output,
        variants_per_prompt=100,
        seed=4,
        limit=11,
        batch_size=4,
    )
    assert summary["total_generated"] == 11
    assert summary["complete"] is True
    assert len(output.read_text(encoding="utf-8").splitlines()) == 11


def test_stress_generator_refuses_overwrite_without_resume(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    output = tmp_path / "stress.jsonl"
    write_benchmark(source)
    generate_stress_corpus(
        input_path=source,
        output_path=output,
        variants_per_prompt=1,
    )
    with pytest.raises(FileExistsError, match="resume=True"):
        generate_stress_corpus(
            input_path=source,
            output_path=output,
            variants_per_prompt=1,
        )


def test_stress_generator_rejects_configuration_or_source_changes_on_resume(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    output = tmp_path / "stress.jsonl"
    write_benchmark(source)

    generate_stress_corpus(
        input_path=source,
        output_path=output,
        variants_per_prompt=4,
        seed=7,
        limit=8,
        batch_size=2,
        max_batches=1,
    )
    with pytest.raises(ValueError, match="configuration differs for seed"):
        generate_stress_corpus(
            input_path=source,
            output_path=output,
            variants_per_prompt=4,
            seed=8,
            limit=8,
            resume=True,
        )


def test_stress_generator_requires_approved_benchmark_items(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text(
        json.dumps(
            {
                "id": "x",
                "question": "Question?",
                "reference_answer": "Answer.",
                "source": "unknown",
                "license": "CC0-1.0",
                "approved": False,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not approved"):
        list(iter_stress_cases(source, variants_per_prompt=1, seed=1))


def test_stress_generator_rejects_output_over_source(tmp_path):
    source = tmp_path / "benchmark.jsonl"
    write_benchmark(source)
    with pytest.raises(ValueError, match="must not overwrite"):
        generate_stress_corpus(
            input_path=source,
            output_path=source,
            variants_per_prompt=1,
        )

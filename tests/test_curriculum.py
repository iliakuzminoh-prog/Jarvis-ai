from __future__ import annotations

import json

import pytest

from brain.curriculum import (
    MAX_CASES,
    SOURCE_LICENSE,
    SOURCE_NAME,
    _FAMILIES,
    check_answer,
    generate_curriculum,
    iter_tasks,
    make_task,
)
from brain.data import prepare_corpus


def test_all_curriculum_families_produce_deterministic_verifiable_tasks():
    tasks = [
        make_task(index, seed=123456)
        for index in range(len(_FAMILIES) * 5)
    ]
    assert len(tasks) == len(_FAMILIES) * 5
    assert {task["category"] for task in tasks} == set(_FAMILIES)
    assert {task["difficulty"] for task in tasks} == {1, 2, 3, 4, 5}
    assert {task["language"] for task in tasks} == {"ru", "en"}
    assert all(check_answer(task, task["reference_answer"]) for task in tasks)
    assert all(not check_answer(task, "999999999999") for task in tasks if task["answer_type"] == "integer")
    assert all(task["source"] == SOURCE_NAME for task in tasks)
    assert all(task["license"] == SOURCE_LICENSE for task in tasks)
    assert all(task["approved"] is True for task in tasks)
    assert all(task["verification"] == "deterministic_generator_v2" for task in tasks)


def test_curriculum_indexing_is_reproducible_without_prior_generation():
    first = make_task(987654321, seed=2026)
    repeated = make_task(987654321, seed=2026)
    different_seed = make_task(987654321, seed=2027)

    assert first == repeated
    assert first["id"] == repeated["id"]
    assert first["id"] != different_seed["id"]
    assert first["question"] != different_seed["question"] or first["answer"] != different_seed["answer"]


def test_curriculum_supports_direct_random_access_to_one_billionth_index():
    task = make_task(MAX_CASES - 1, seed=20261205)
    assert task["index"] == 999_999_999
    assert task["id"].endswith("000999999999")
    assert check_answer(task, task["answer"])


def test_curriculum_stream_is_balanced_across_all_families():
    tasks = list(iter_tasks(count=len(_FAMILIES) * 100, seed=44))
    counts = {}
    for task in tasks:
        counts[task["category"]] = counts.get(task["category"], 0) + 1
    assert counts == {family: 100 for family in _FAMILIES}
    assert len({task["id"] for task in tasks}) == len(_FAMILIES) * 100


def test_answer_checker_accepts_only_clean_exact_numeric_answers():
    task = make_task(0, seed=1)
    assert check_answer(task, task["answer"])
    assert not check_answer(task, f"The answer is {task['answer']}")
    assert not check_answer(task, task["answer"] + "0")
    assert not check_answer(task, "")


def test_boolean_checker_accepts_russian_and_english_boolean_aliases():
    tasks = [
        make_task(index, seed=123)
        for index in range(8)
        if make_task(index, seed=123)["answer_type"] == "boolean"
    ]
    assert tasks
    for task in tasks:
        expected = task["reference_answer"]
        aliases = ("да", "истина", "true", "1") if expected == "true" else ("нет", "ложь", "false", "0")
        assert all(check_answer(task, alias) for alias in aliases)
        assert not check_answer(task, "maybe")


def test_generate_curriculum_writes_jsonl_with_provenance(tmp_path):
    output = tmp_path / "curriculum.jsonl"
    result = generate_curriculum(
        output_path=output,
        count=80,
        seed=99,
        batch_size=13,
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]

    assert result["complete"] is True
    assert result["total_generated"] == 80
    assert len(records) == 80
    assert len({item["id"] for item in records}) == 80
    assert all(item["approved"] is True for item in records)
    assert all(item["source"] == SOURCE_NAME for item in records)
    assert all(item["license"] == SOURCE_LICENSE for item in records)
    assert all(check_answer(item, item["answer"]) for item in records)


def test_curriculum_resume_matches_uninterrupted_output_byte_for_byte(tmp_path):
    partial = tmp_path / "partial.jsonl"
    complete = tmp_path / "complete.jsonl"

    first = generate_curriculum(
        output_path=partial,
        count=160,
        seed=456,
        batch_size=10,
        max_batches=3,
    )
    assert first["complete"] is False
    assert first["total_generated"] == 30

    resumed = generate_curriculum(
        output_path=partial,
        count=160,
        seed=456,
        batch_size=10,
        resume=True,
    )
    baseline = generate_curriculum(
        output_path=complete,
        count=160,
        seed=456,
        batch_size=17,
    )
    assert resumed["complete"] is True, resumed
    assert resumed["total_generated"] == 160
    assert baseline["total_generated"] == 160
    assert partial.read_bytes() == complete.read_bytes()


def test_curriculum_output_quota_can_pause_and_resume_with_a_larger_budget(tmp_path):
    output = tmp_path / "quota.jsonl"
    partial = generate_curriculum(
        output_path=output,
        count=4_000,
        seed=2026,
        batch_size=100,
        max_output_bytes=1_000_000,
    )
    assert partial["complete"] is False
    assert partial["stop_reason"] == "output_budget"
    assert 0 < partial["total_generated"] < 4_000

    resumed = generate_curriculum(
        output_path=output,
        count=4_000,
        seed=2026,
        batch_size=100,
        max_output_bytes=100_000_000,
        resume=True,
    )
    assert resumed["complete"] is True
    assert resumed["total_generated"] == 4_000
    assert len(output.read_text(encoding="utf-8").splitlines()) == 4_000


def test_curriculum_refuses_overwrite_without_resume(tmp_path):
    output = tmp_path / "curriculum.jsonl"
    generate_curriculum(output_path=output, count=10)
    with pytest.raises(FileExistsError, match="resume=True"):
        generate_curriculum(output_path=output, count=10)


def test_curriculum_rejects_changed_config_on_resume(tmp_path):
    output = tmp_path / "curriculum.jsonl"
    generate_curriculum(
        output_path=output, count=100, seed=1, batch_size=10, max_batches=1
    )
    with pytest.raises(ValueError, match="configuration differs for seed"):
        generate_curriculum(
            output_path=output, count=100, seed=2, batch_size=10, resume=True
        )


def test_curriculum_data_can_be_consumed_by_existing_training_preparer(tmp_path):
    generated = tmp_path / "curriculum.jsonl"
    output = tmp_path / "prepared"
    generate_curriculum(
        output_path=generated,
        count=100,
        seed=88,
        batch_size=20,
    )
    manifest = prepare_corpus([generated], output, validation_percent=10)
    assert manifest["counts"]["records_seen"] == 100
    assert (
        manifest["counts"]["records_accepted"]
        + manifest["counts"].get("records_duplicate", 0)
    ) == 100
    assert manifest["counts"]["records_accepted"] >= 90
    assert (output / "train.txt").stat().st_size > 0
    assert (output / "validation.txt").stat().st_size > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"count": 0},
        {"count": MAX_CASES + 1},
        {"count": 1, "start_index": -1},
        {"count": 2, "start_index": MAX_CASES - 1},
    ],
)
def test_curriculum_rejects_invalid_count_or_index_range(kwargs):
    data = {"count": 1, **kwargs}
    with pytest.raises(ValueError):
        list(iter_tasks(**data))


def test_curriculum_rejects_unsupported_families(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        generate_curriculum(
            output_path=tmp_path / "bad.jsonl",
            count=10,
            families=("internet_search",),
        )


def test_local_tool_use_tasks_generate_strict_json_actions():
    tasks = [
        make_task(index, seed=7788, families=("tool_use",))
        for index in range(500)
    ]
    assert {task["category"] for task in tasks} == {"tool_use"}
    assert {task["answer_type"] for task in tasks} == {"json"}
    assert all(task.get("system_prompt") for task in tasks)
    assert all(check_answer(task, task["reference_answer"]) for task in tasks)

    action_tools = set()
    for task in tasks:
        action = json.loads(task["reference_answer"])
        assert action["action"] == "tool_call"
        assert set(action) == {"action", "tool", "arguments"}
        action_tools.add(action["tool"])
    assert action_tools == {
        "workspace_list_files",
        "workspace_read_file",
        "workspace_search_text",
        "workspace_write_file",
        "create_xlsx_workbook",
        "create_docx_document",
        "create_pdf_document",
        "jarvis_memory_search",
        "jarvis_memory_save",
        "jarvis_memory_forget",
        "desktop_list_apps",
        "desktop_list_windows",
        "desktop_open_app",
        "desktop_focus_window",
        "desktop_type_text",
    }


def test_json_tool_answer_checker_ignores_object_key_order_but_not_arguments():
    task = make_task(0, seed=123, families=("tool_use",))
    expected = json.loads(task["reference_answer"])
    reordered = json.dumps(expected, ensure_ascii=False, indent=2)
    assert check_answer(task, reordered)

    wrong = dict(expected)
    wrong["tool"] = "run_shell_command"
    assert not check_answer(
        task,
        json.dumps(wrong, ensure_ascii=False, sort_keys=True),
    )
    assert not check_answer(task, "Here is the tool call: " + task["reference_answer"])
    fence = chr(96) * 3
    assert check_answer(task, fence + "json\n" + task["reference_answer"] + "\n" + fence)



def test_curriculum_v2_ids_and_provenance_are_versioned():
    task = make_task(123, seed=456)
    assert task["id"].startswith("jpc2-")
    assert task["source"] == SOURCE_NAME
    assert task["verification"] == "deterministic_generator_v2"


def test_tool_use_task_training_prompt_matches_agent_shared_protocol():
    from brain.tool_protocol import CURRICULUM_TOOL_SYSTEM_PROMPT

    task = make_task(7, seed=88, families=("tool_use",))
    assert task["system_prompt"] == CURRICULUM_TOOL_SYSTEM_PROMPT
    assert "workspace_write_file" in task["system_prompt"]
    assert '"action":"tool_call"' in task["system_prompt"]


def test_json_tool_answer_checker_is_case_sensitive_inside_argument_values():
    task = make_task(1, seed=1, families=("tool_use",))
    expected = json.loads(task["reference_answer"])
    if expected["tool"] == "workspace_read_file":
        expected["arguments"]["path"] = expected["arguments"]["path"].swapcase()
    elif expected["tool"] == "workspace_search_text":
        expected["arguments"]["query"] = expected["arguments"]["query"].swapcase()
    elif expected["tool"] == "workspace_write_file":
        expected["arguments"]["content"] = expected["arguments"]["content"].swapcase()
    else:
        expected["arguments"]["directory"] = "OTHER"
    assert not check_answer(
        task,
        json.dumps(expected, ensure_ascii=False, sort_keys=True),
    )



def test_local_tool_protocol_contains_all_default_workspace_artifact_tools():
    from brain.tool_protocol import CURRICULUM_TOOL_SYSTEM_PROMPT

    assert len(CURRICULUM_TOOL_SYSTEM_PROMPT) < 8_000
    for name in (
        "workspace_list_files",
        "workspace_read_file",
        "workspace_search_text",
        "workspace_write_file",
        "create_xlsx_workbook",
        "create_docx_document",
        "create_pdf_document",
        "jarvis_memory_search",
        "jarvis_memory_save",
        "jarvis_memory_forget",
        "desktop_list_apps",
        "desktop_list_windows",
        "desktop_open_app",
        "desktop_focus_window",
        "desktop_type_text",
    ):
        assert name in CURRICULUM_TOOL_SYSTEM_PROMPT

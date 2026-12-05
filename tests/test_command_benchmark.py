from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.command_recognition_benchmark import (
    is_allowed_api_base_url,
    load_dataset,
    score_results,
)


def test_load_dataset_validates_labelled_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        "\n".join([
            json.dumps({"id": "positive-1", "query": "проверь проект", "expected_command": "Проверка проекта"}, ensure_ascii=False),
            json.dumps({"id": "negative-1", "query": "объясни устройство атома", "expected_command": None}, ensure_ascii=False),
        ]),
        encoding="utf-8",
    )

    cases = load_dataset(path)

    assert len(cases) == 2
    assert cases[0]["expected_command"] == "Проверка проекта"
    assert cases[1]["expected_command"] is None


def test_load_dataset_rejects_missing_or_invalid_expected_labels(tmp_path: Path) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"query":"проверь проект"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected_command is required"):
        load_dataset(path)

    path.write_text(
        json.dumps({"query": "проверь проект", "expected_command": ""}, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="command name or null"):
        load_dataset(path)


def test_score_results_counts_wrong_commands_and_false_activations() -> None:
    cases = [
        {"id": "a", "query": "one", "expected_command": "A"},
        {"id": "b", "query": "two", "expected_command": "B"},
        {"id": "c", "query": "three", "expected_command": None},
        {"id": "d", "query": "four", "expected_command": None},
    ]
    responses = [
        {"selected_command": {"name": "A"}, "selection_mode": "exact"},
        {"selected_command": {"name": "A"}, "selection_mode": "semantic"},
        {"selected_command": {"name": "A"}, "selection_mode": "semantic"},
        {"selected_command": None, "selection_mode": "no_match"},
    ]

    report = score_results(cases, responses)

    assert report["total_cases"] == 4
    assert report["exact_accuracy"] == 0.5
    assert report["command_precision"] == 1 / 3
    assert report["command_recall"] == 0.5
    assert report["no_match_specificity"] == 0.5
    assert report["selection_modes"] == {
        "exact": 1,
        "no_match": 1,
        "semantic": 2,
    }


def test_score_results_requires_one_response_per_case() -> None:
    with pytest.raises(ValueError, match="must equal"):
        score_results(
            [{"id": "a", "query": "one", "expected_command": None}],
            [],
        )



def test_benchmark_url_allows_loopback_and_https_but_rejects_lookalikes() -> None:
    assert is_allowed_api_base_url("http://127.0.0.1:8000")
    assert is_allowed_api_base_url("http://localhost:8000")
    assert is_allowed_api_base_url("http://[::1]:8000")
    assert is_allowed_api_base_url("https://jarvis.example")
    assert not is_allowed_api_base_url("http://localhost.attacker.example")
    assert not is_allowed_api_base_url("http://127.0.0.1.attacker.example")
    assert not is_allowed_api_base_url("http://user:secret@localhost:8000")
    assert not is_allowed_api_base_url("file:///tmp/jarvis")

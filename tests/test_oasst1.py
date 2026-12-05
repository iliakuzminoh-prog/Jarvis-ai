from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.import_oasst1 import iter_conversation_pairs
from brain.sft import build_sft_index


def _messages(index: int) -> tuple[dict, dict]:
    prompt = {
        "message_id": f"prompt-{index}",
        "role": "prompter",
        "lang": "en",
        "text": f"What is the answer to test question number {index}?",
        "review_result": True,
        "synthetic": False,
        "deleted": False,
        "labels": [],
    }
    answer = {
        "message_id": f"answer-{index}",
        "parent_id": f"prompt-{index}",
        "role": "assistant",
        "lang": "en",
        "text": f"The reviewed test answer for question {index} is complete.",
        "review_result": True,
        "synthetic": False,
        "deleted": False,
        "labels": [],
    }
    return prompt, answer


def test_oasst_import_supports_one_shot_iterators_and_feeds_sft(tmp_path: Path) -> None:
    messages: list[dict] = []
    for index in range(8):
        prompt, answer = _messages(index)
        messages.extend([prompt, answer])

    # The generator is intentionally non-rewindable. The importer must consume it
    # once and retain the same rows for the parent lookup and answer traversal.
    one_shot_rows = (row for row in messages)
    exported = list(iter_conversation_pairs(one_shot_rows, languages={"en"}))

    assert len(exported) == 8
    assert {row["language"] for row in exported} == {"en"}
    assert all(row["approved"] is True for row in exported)
    assert all(row["license"] == "Apache-2.0" for row in exported)
    assert all(row["license_url"] == "https://www.apache.org/licenses/LICENSE-2.0" for row in exported)
    assert all(row["source_url"] == "https://huggingface.co/datasets/OpenAssistant/oasst1" for row in exported)
    assert len({row["source_id"] for row in exported}) == 8

    output = tmp_path / "oasst1-dialogues.jsonl"
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in exported) + "\n",
        encoding="utf-8",
    )
    index = build_sft_index(output, validation_percent=20)
    assert index.counts["rows_approved_unique"] == 8
    assert index.counts["train_examples"] > 0
    assert index.counts["validation_examples"] > 0


def test_oasst_import_rejects_empty_language_filter() -> None:
    prompt, answer = _messages(1)
    with pytest.raises(ValueError, match="At least one language"):
        list(iter_conversation_pairs([prompt, answer], languages=set()))


def test_oasst_import_respects_max_pairs_and_rejects_missing_answer_id() -> None:
    p1, a1 = _messages(1)
    p2, a2 = _messages(2)
    a2.pop("message_id")

    exported = list(
        iter_conversation_pairs(
            [p1, p2, a1, a2],
            languages={"en"},
            max_pairs=5,
        )
    )
    assert [row["source_id"] for row in exported] == ["answer-1"]

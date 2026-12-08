from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from brain.import_oasst1 import (
    DATASET_LICENSE,
    DATASET_REVISION,
    iter_conversation_pairs,
    import_oasst1,
)


def message(
    message_id: str,
    role: str,
    text: str,
    *,
    parent_id: str | None = None,
    lang: str = "ru",
    review_result: bool = True,
    deleted: bool = False,
    synthetic: bool = False,
    labels=None,
):
    return {
        "message_id": message_id,
        "parent_id": parent_id,
        "role": role,
        "text": text,
        "lang": lang,
        "review_result": review_result,
        "deleted": deleted,
        "synthetic": synthetic,
        "labels": labels or [],
    }


def test_importer_exports_only_reviewed_ru_en_fr_tr_human_answer_pairs() -> None:
    rows = [
        message("u1", "prompter", "Объясни, что такое гравитация.", lang="ru"),
        message(
            "a1",
            "assistant",
            "Гравитация — взаимодействие, из-за которого тела притягиваются.",
            parent_id="u1",
            lang="ru",
        ),
        message("u2", "prompter", "Explain gravity in simple terms.", lang="en"),
        message(
            "a2",
            "assistant",
            "Gravity is an interaction that attracts objects with mass.",
            parent_id="u2",
            lang="en",
        ),
        message("u3", "prompter", "Непроверенный запрос.", review_result=False),
        message(
            "a3",
            "assistant",
            "Непроверенный ответ.",
            parent_id="u3",
            review_result=False,
        ),
        message("u4", "prompter", "Запрос синтетического ответа."),
        message(
            "a4",
            "assistant",
            "Синтетический ответ.",
            parent_id="u4",
            synthetic=True,
        ),
        message("u5", "prompter", "Запрос с отметкой PII."),
        message(
            "a5",
            "assistant",
            "Ответ с небезопасной разметкой.",
            parent_id="u5",
            labels=[{"name": "pii", "value": 0.2}],
        ),
        message("u6", "prompter", "Question en français ?", lang="fr"),
        message(
            "a6",
            "assistant",
            "Bien sûr, je peux répondre en français naturel.",
            parent_id="u6",
            lang="fr",
        ),
        message("u7", "prompter", "Bu işlem nasıl çalışır?", lang="tr"),
        message(
            "a8",
            "assistant",
            "Bu işlem adım adım açıklanabilir.",
            parent_id="u7",
            lang="tr",
        ),
        message("u8", "prompter", "Запрос на неподдерживаемом языке.", lang="de"),
        message(
            "a9",
            "assistant",
            "Antwort auf Deutsch.",
            parent_id="u8",
            lang="de",
        ),
        message(
            "a7",
            "assistant",
            "Ответ без существующего родительского сообщения.",
            parent_id="missing",
        ),
    ]

    counts: Counter[str] = Counter()
    exported = list(
        iter_conversation_pairs(rows, languages={"ru", "en", "fr", "tr"}, stats=counts)
    )

    assert len(exported) == 4
    assert {item["language"] for item in exported} == {"ru", "en", "fr", "tr"}
    assert all(item["approved"] is True for item in exported)
    assert all(item["license"] == DATASET_LICENSE for item in exported)
    assert {item["source_id"] for item in exported} == {"a1", "a2", "a6", "a8"}
    assert counts["pairs_exported"] == 4
    assert counts["answer_rejected_not_review_approved"] == 1
    assert counts["answer_rejected_synthetic"] == 1
    assert counts["answer_rejected_safety_or_quality_label"] == 1
    assert counts["rejected_language"] == 1
    assert counts["rejected_missing_parent"] == 1


def test_importer_respects_pair_limit() -> None:
    rows = [
        message("u1", "prompter", "Первый достаточно длинный вопрос."),
        message(
            "a1",
            "assistant",
            "Первый достаточно длинный ответ.",
            parent_id="u1",
        ),
        message("u2", "prompter", "Второй достаточно длинный вопрос."),
        message(
            "a2",
            "assistant",
            "Второй достаточно длинный ответ.",
            parent_id="u2",
        ),
    ]
    exported = list(iter_conversation_pairs(rows, max_pairs=1))
    assert len(exported) == 1
    assert exported[0]["source_id"] == "a1"


def test_importer_does_not_replace_existing_export_without_permission(
    tmp_path: Path,
) -> None:
    output = tmp_path / "oasst1.jsonl"
    output.write_text("keep this file", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        import_oasst1(output)
    assert output.read_text(encoding="utf-8") == "keep this file"


def test_importer_rejects_unreviewed_dataset_revision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pinned"):
        import_oasst1(
            tmp_path / "not-created.jsonl",
            revision="main",
        )
    assert DATASET_REVISION != "main"
    assert not (tmp_path / "not-created.jsonl").exists()

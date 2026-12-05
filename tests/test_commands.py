from __future__ import annotations

from pathlib import Path

import pytest

from brain.commands import CustomCommandStore


def _save(store: CustomCommandStore, **overrides):
    values = {
        "name": "Проверка проекта",
        "description": "Проверить сборку и найти причины ошибок.",
        "instructions": "Сначала изучи ошибки, затем объясни причину и предложи безопасное исправление.",
        "examples": [
            "проверь проект",
            "разберись со сбоями сборки",
            "почему не компилируется",
        ],
        "confirmed": True,
    }
    values.update(overrides)
    return store.save(**values)


def test_custom_command_requires_confirmation_and_persists(tmp_path: Path) -> None:
    store_path = tmp_path / "commands.sqlite"
    store = CustomCommandStore(store_path)
    with pytest.raises(PermissionError, match="explicit user confirmation"):
        _save(store, confirmed=False)

    saved = _save(store)
    second_instance = CustomCommandStore(store_path)
    loaded = second_instance.get(saved["id"])

    assert loaded is not None
    assert loaded["name"] == "Проверка проекта"
    assert loaded["instructions"].startswith("Сначала изучи ошибки")
    assert second_instance.command_count == 1


def test_custom_command_recognizes_variants_and_returns_semantic_candidates(tmp_path: Path) -> None:
    store = CustomCommandStore(tmp_path / "commands.sqlite")
    saved = _save(store)

    matches = store.suggest("проверь проектом", limit=3)
    assert matches
    assert matches[0]["id"] == saved["id"]
    assert matches[0]["match_score"] > 0

    # A different wording still offers recipes to the model for semantic selection.
    semantic = store.suggest("разбери проблему в приложении", limit=3)
    assert semantic
    assert semantic[0]["candidate_mode"] == "semantic_review"
    assert semantic[0]["id"] == saved["id"]


def test_custom_command_update_and_delete(tmp_path: Path) -> None:
    store = CustomCommandStore(tmp_path / "commands.sqlite")
    first = _save(store)
    updated = _save(
        store,
        command_id=first["id"],
        name="Анализ проекта",
        description="Сделать аккуратный анализ.",
        instructions="Сначала составь план проверки, ничего не запускай автоматически.",
        examples=["изучи проект", "найди причины ошибок"],
    )
    assert updated["id"] == first["id"]
    assert updated["name"] == "Анализ проекта"
    assert store.command_count == 1

    with pytest.raises(PermissionError, match="explicit user confirmation"):
        store.delete(first["id"], confirmed=False)
    assert store.delete(first["id"], confirmed=True) is True
    assert store.command_count == 0


def test_custom_command_rejects_duplicate_names_and_invalid_examples(tmp_path: Path) -> None:
    store = CustomCommandStore(tmp_path / "commands.sqlite")
    _save(store)
    with pytest.raises(ValueError, match="already exists"):
        _save(store, name="проверка   проекта")
    with pytest.raises(ValueError, match="examples"):
        _save(store, examples=[])


def test_custom_command_count_limit_and_disabled_filter(tmp_path: Path) -> None:
    store = CustomCommandStore(tmp_path / "commands.sqlite")
    saved = _save(store, enabled=False)
    assert store.command_count == 0
    assert store.suggest("проверь проект") == []
    assert store.get(saved["id"])["enabled"] is False

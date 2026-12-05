from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.commands import CustomCommandResolver, CustomCommandStore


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



class FakeCommandSelector:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[tuple[str, int]] = []

    def __call__(self, prompt: str, max_tokens: int) -> str:
        self.calls.append((prompt, max_tokens))
        return self.response


def test_custom_command_resolver_uses_local_model_for_different_wording(tmp_path: Path) -> None:
    store = CustomCommandStore(tmp_path / "commands.sqlite")
    command = _save(store)
    selector = FakeCommandSelector(
        '{"command_id":"' + command["id"] + '"}'
    )
    resolver = CustomCommandResolver(store, selector)

    result = resolver.resolve("можешь глянуть почему приложение ломается")

    assert result["selection_mode"] == "local_model_semantic_review"
    assert result["selected_command"]["id"] == command["id"]
    assert selector.calls
    assert selector.calls[0][1] == 48
    assert command["instructions"] not in selector.calls[0][0]


def test_custom_command_resolver_can_return_no_match_or_reject_unknown_id(tmp_path: Path) -> None:
    store = CustomCommandStore(tmp_path / "commands.sqlite")
    _save(store)
    selector = FakeCommandSelector('{"command_id":null}')
    resolver = CustomCommandResolver(store, selector)

    no_match = resolver.resolve("пожалуйста, расскажи кратко о возможностях")
    assert no_match["selected_command"] is None
    assert no_match["selection_mode"] == "model_no_match"

    selector.response = '{"command_id":"not-a-candidate"}'
    invalid = resolver.resolve("пожалуйста, расскажи кратко о возможностях")
    assert invalid["selected_command"] is None
    assert invalid["selection_mode"] == "model_no_match"


def test_custom_command_resolver_skips_model_for_unambiguous_match(tmp_path: Path) -> None:
    store = CustomCommandStore(tmp_path / "commands.sqlite")
    command = _save(store)
    selector = FakeCommandSelector("not-json")
    resolver = CustomCommandResolver(store, selector)

    result = resolver.resolve("проверь проектом")

    assert result["selection_mode"] == "high_confidence_match"
    assert result["selected_command"]["id"] == command["id"]
    assert selector.calls == []


def test_custom_command_resolver_bounds_semantic_prompt_for_small_models(tmp_path: Path) -> None:
    store = CustomCommandStore(tmp_path / "commands.sqlite")
    for index in range(5):
        _save(
            store,
            name=f"Команда {index}",
            description="Описание команды " + ("длинный текст " * 40),
            instructions="Не выполнять действия автоматически.",
            examples=[
                "пример вызова " + ("дополнительные слова " * 12),
                "второй пример " + ("дополнительные слова " * 12),
                "третий пример " + ("дополнительные слова " * 12),
            ],
        )

    selector = FakeCommandSelector('{"command_id":null}')
    resolver = CustomCommandResolver(store, selector)
    long_query = "совершенно новый запрос " + ("неизвестная формулировка " * 30)

    result = resolver.resolve(long_query, limit=8)

    assert result["selected_command"] is None
    assert len(result["candidates"]) == 3
    assert selector.calls
    prompt_payload = json.loads(selector.calls[0][0].splitlines()[-1])
    assert len(prompt_payload["query"]) == 400
    assert len(prompt_payload["candidates"]) == 3
    assert all(len(item["description"]) <= 160 for item in prompt_payload["candidates"])
    assert all(len(item["examples"]) <= 2 for item in prompt_payload["candidates"])
    assert all(
        len(example) <= 120
        for item in prompt_payload["candidates"]
        for example in item["examples"]
    )


def test_custom_command_resolver_rejects_invalid_candidate_limits(tmp_path: Path) -> None:
    store = CustomCommandStore(tmp_path / "commands.sqlite")
    resolver = CustomCommandResolver(store, FakeCommandSelector('{"command_id":null}'))

    with pytest.raises(ValueError, match="between 1 and 8"):
        resolver.resolve("проверь проект", limit=0)


def test_custom_command_count_limit_and_disabled_filter(tmp_path: Path) -> None:
    store = CustomCommandStore(tmp_path / "commands.sqlite")
    saved = _save(store, enabled=False)
    assert store.command_count == 0
    assert store.suggest("проверь проект") == []
    assert store.get(saved["id"])["enabled"] is False

from __future__ import annotations

import pytest

from brain.desktop import (
    desktop_sections,
    engine_description,
    normalize_local_api_urls,
    safe_source_url,
    select_history_window,
)


def test_history_window_preserves_system_prompt_and_latest_user_turn() -> None:
    messages = [
        {"role": "system", "content": "System rules"},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
        {"role": "assistant", "content": "Second answer"},
        {"role": "user", "content": "Latest question"},
    ]

    selected = select_history_window(messages, max_messages=4)
    assert selected[0] == {"role": "system", "content": "System rules"}
    assert selected[-1] == {"role": "user", "content": "Latest question"}
    assert len(selected) == 4
    assert selected[1]["content"] == "Second question"
    assert selected[2]["content"] == "Second answer"


def test_history_window_enforces_total_character_budget() -> None:
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "old question " * 20},
        {"role": "assistant", "content": "old answer " * 20},
        {"role": "user", "content": "latest question " * 20},
    ]

    selected = select_history_window(
        messages,
        max_messages=10,
        max_chars=64,
        max_message_chars=200,
    )
    assert selected[0]["role"] == "system"
    assert selected[-1]["role"] == "user"
    assert sum(len(item["content"]) for item in selected) <= 64
    assert "latest" in selected[-1]["content"]


def test_history_window_trims_old_conversation_in_pairs() -> None:
    messages = [
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "new question"},
        {"role": "assistant", "content": "new answer"},
        {"role": "user", "content": "follow-up"},
    ]

    selected = select_history_window(messages, max_messages=3)
    assert [item["role"] for item in selected] == [
        "user", "assistant", "user"
    ]
    assert [item["content"] for item in selected] == [
        "new question", "new answer", "follow-up"
    ]


def test_history_window_rejects_empty_or_non_user_ending_histories() -> None:
    with pytest.raises(ValueError, match="non-empty list"):
        select_history_window([])
    with pytest.raises(ValueError, match="latest conversation message"):
        select_history_window([
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ])
    with pytest.raises(ValueError, match="unsupported role"):
        select_history_window([
            {"role": "tool", "content": "result"},
        ])


@pytest.mark.parametrize(
    "value",
    [
        "http://example.org/source",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://user:password@example.org/source",
        "https:///missing-host",
        "https://example.org/" + ("x" * 2049),
        None,
        123,
    ],
)
def test_source_opener_refuses_untrusted_urls(value: object) -> None:
    assert safe_source_url(value) is None


def test_source_opener_accepts_https_urls() -> None:
    assert safe_source_url("https://example.org/source/revision/123") == (
        "https://example.org/source/revision/123"
    )


def test_engine_description_distinguishes_evidence_and_generation() -> None:
    assert "совпадающие фрагменты" in engine_description("local_retrieval", True)
    assert "подтверждений недостаточно" in engine_description("local_retrieval", False)
    assert "без подтверждённых локальных источников" in engine_description(
        "transformer", False
    )
    assert "локальный инструмент" in engine_description("local_calculator", None).casefold()
    assert "библиотека документов" in engine_description("document_library+transformer", True)


def test_desktop_keeps_api_base_separate_from_chat_endpoint() -> None:
    base, chat = normalize_local_api_urls("http://127.0.0.1:8765")
    assert base == "http://127.0.0.1:8765"
    assert chat == "http://127.0.0.1:8765/api/v1/ask"

    base, chat = normalize_local_api_urls("http://localhost:9000/api/v1/chat")
    assert base == "http://localhost:9000"
    assert chat == "http://localhost:9000/api/v1/ask"

    base, chat = normalize_local_api_urls("http://[::1]:8765/")
    assert base == "http://[::1]:8765"
    assert chat == "http://[::1]:8765/api/v1/ask"


def test_desktop_shell_exposes_windows_workspace_sections() -> None:
    assert desktop_sections() == (
        "overview",
        "chat",
        "browser",
        "brain",
        "capabilities",
        "memory",
        "files",
        "pc",
        "settings",
    )

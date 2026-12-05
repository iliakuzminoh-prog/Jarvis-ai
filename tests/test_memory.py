from __future__ import annotations

import json

import pytest

from brain.agent import ToolRegistry
from brain.memory import MemoryError, MemoryStore


def make_store(tmp_path, **kwargs):
    return MemoryStore(tmp_path / "workspace", **kwargs)


def test_memory_save_search_and_reopen_persist_across_instances(tmp_path):
    store = make_store(tmp_path)
    saved = store.save(
        {
            "content": "Jarvis должен использовать русский язык и сначала проверять результаты.",
            "topic": "Предпочтения Jarvis",
            "source_note": "Пользователь явно попросил запомнить.",
            "user_confirmed": True,
        }
    )
    assert saved["saved"] is True
    assert saved["memory_id"] == 1

    reopened = make_store(tmp_path)
    result = reopened.search({"query": "русский язык"})
    assert result["total_matches"] == 1
    assert result["results"][0]["id"] == saved["memory_id"]
    assert "проверять результаты" in result["results"][0]["content"]


def test_memory_search_ranks_topic_matches_before_weak_body_matches(tmp_path):
    store = make_store(tmp_path)
    store.save(
        {
            "content": "A general note about projects.",
            "topic": "Other",
            "user_confirmed": True,
        }
    )
    store.save(
        {
            "content": "The project is running.",
            "topic": "Jarvis architecture",
            "user_confirmed": True,
        }
    )
    result = store.search({"query": "Jarvis architecture"})
    assert result["results"][0]["topic"] == "Jarvis architecture"


def test_memory_save_requires_explicit_confirmation(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(MemoryError, match="explicitly ask"):
        store.save({"content": "Remember the project settings.", "user_confirmed": False})
    with pytest.raises(MemoryError, match="explicitly ask"):
        store.save({"content": "Remember the project settings."})
    assert store.search({"query": "project settings"})["results"] == []


@pytest.mark.parametrize(
    "content",
    [
        "password=hunter2-secret-value",
        "мой api_key: sk-abcdefghijklmnopqrstuvwxyz012345",
        "-----BEGIN PRIVATE KEY-----",
        "github_pat_abcdefghijklmnopqrstuvwxyz123456789",
    ],
)
def test_memory_rejects_secret_like_content(tmp_path, content):
    store = make_store(tmp_path)
    with pytest.raises(MemoryError, match="cannot store"):
        store.save({"content": content, "user_confirmed": True})


def test_memory_duplicate_content_is_idempotent(tmp_path):
    store = make_store(tmp_path)
    first = store.save({"content": "Store this one memory.", "user_confirmed": True})
    second = store.save({"content": "  STORE   THIS ONE MEMORY. ", "user_confirmed": True})
    assert second["saved"] is False
    assert second["duplicate"] is True
    assert second["memory_id"] == first["memory_id"]
    assert store.search({"query": "memory"})["total_matches"] == 1


def test_memory_forget_requires_confirmation_and_removes_search_terms(tmp_path):
    store = make_store(tmp_path)
    saved = store.save(
        {"content": "Jarvis project will use a local database.", "user_confirmed": True}
    )
    with pytest.raises(MemoryError, match="explicitly ask"):
        store.forget({"memory_id": saved["memory_id"], "user_confirmed": False})

    deleted = store.forget({"memory_id": saved["memory_id"], "user_confirmed": True})
    assert deleted == {"deleted": True, "memory_id": saved["memory_id"]}
    assert store.search({"query": "local database"})["results"] == []


def test_memory_enforces_record_and_content_budgets(tmp_path):
    store = make_store(tmp_path, max_records=1, max_content_chars=100)
    store.save({"content": "x" * 100, "user_confirmed": True})
    with pytest.raises(MemoryError, match="cannot exceed"):
        store.save({"content": "x" * 101, "user_confirmed": True})
    with pytest.raises(MemoryError, match="configured limit"):
        store.save({"content": "a different memory", "user_confirmed": True})


def test_memory_rejects_empty_or_oversized_queries(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(MemoryError):
        store.search({"query": " "})
    with pytest.raises(MemoryError):
        store.search({"query": "x" * 401})


def test_memory_tool_registry_exposes_only_search_save_and_forget(tmp_path):
    store = make_store(tmp_path)
    registry = ToolRegistry()
    store.register(registry)
    assert set(registry.names()) == {
        "jarvis_memory_search",
        "jarvis_memory_save",
        "jarvis_memory_forget",
    }
    result = registry.execute(
        "jarvis_memory_save",
        {"content": "A note", "user_confirmed": False},
    )
    assert result.ok is False
    assert "explicitly ask" in (result.error or "")


def test_memory_directory_symlink_is_rejected(tmp_path):
    workspace = tmp_path / "workspace"
    external = tmp_path / "external"
    workspace.mkdir()
    external.mkdir()
    try:
        (workspace / "memory").symlink_to(external, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is not supported on this platform")
    with pytest.raises(MemoryError, match="symbolic link"):
        MemoryStore(workspace)


def test_agent_requires_explicit_latest_user_intent_before_memory_save(tmp_path):
    from brain.agent import Agent, AgentConfig
    from brain.memory import MemoryStore

    class ScriptedProvider:
        model_name = "memory-intent-test"

        def __init__(self):
            self.outputs = [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "save-1",
                            "type": "function",
                            "function": {
                                "name": "jarvis_memory_save",
                                "arguments": json.dumps(
                                    {"content": "The selected theme is dark.", "user_confirmed": True}
                                ),
                            },
                        }
                    ],
                },
                {"role": "assistant", "content": "Done."},
            ]

        def complete(self, messages, tools):
            return self.outputs.pop(0)

    store = MemoryStore(tmp_path / "workspace")
    registry = ToolRegistry()
    store.register(registry)
    result = Agent(ScriptedProvider(), registry, AgentConfig()).run(
        [{"role": "user", "content": "What theme did I choose?"}]
    )
    assert result.content == "Done."
    search = store.search({"query": "dark theme"})
    assert search["results"] == []
    assert result.tool_events[0]["ok"] is False
    assert result.tool_events[0]["output_chars"] > 0


def test_agent_allows_memory_save_after_explicit_remember_request(tmp_path):
    from brain.agent import Agent, AgentConfig
    from brain.memory import MemoryStore

    class ScriptedProvider:
        model_name = "memory-intent-test"

        def __init__(self):
            self.outputs = [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "save-1",
                            "type": "function",
                            "function": {
                                "name": "jarvis_memory_save",
                                "arguments": json.dumps(
                                    {
                                        "content": "Use dark theme for the dashboard.",
                                        "topic": "UI preference",
                                        "user_confirmed": True,
                                    }
                                ),
                            },
                        }
                    ],
                },
                {"role": "assistant", "content": "Saved."},
            ]

        def complete(self, messages, tools):
            return self.outputs.pop(0)

    store = MemoryStore(tmp_path / "workspace")
    registry = ToolRegistry()
    store.register(registry)
    result = Agent(ScriptedProvider(), registry, AgentConfig()).run(
        [{"role": "user", "content": "Запомни: используй тёмную тему для панели."}]
    )
    assert result.content == "Saved."
    found = store.search({"query": "dark theme"})
    assert found["total_matches"] == 1
    assert result.tool_events[0]["ok"] is True



def test_agent_does_not_save_memory_when_user_explicitly_forbids_it(tmp_path):
    from brain.agent import Agent, AgentConfig
    from brain.memory import MemoryStore

    class ScriptedProvider:
        model_name = "memory-negation-test"

        def __init__(self):
            self.outputs = [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "save-negative",
                            "type": "function",
                            "function": {
                                "name": "jarvis_memory_save",
                                "arguments": json.dumps(
                                    {"content": "Do not retain this.", "user_confirmed": True}
                                ),
                            },
                        }
                    ],
                },
                {"role": "assistant", "content": "Understood."},
            ]

        def complete(self, messages, tools):
            return self.outputs.pop(0)

    store = MemoryStore(tmp_path / "workspace")
    registry = ToolRegistry()
    store.register(registry)
    result = Agent(ScriptedProvider(), registry, AgentConfig()).run(
        [{"role": "user", "content": "Не запоминай эту информацию."}]
    )
    assert result.content == "Understood."
    assert result.tool_events[0]["ok"] is False
    assert store.search({"query": "retain"} )["results"] == []

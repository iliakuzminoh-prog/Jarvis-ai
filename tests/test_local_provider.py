from __future__ import annotations

import json

import pytest

from brain.agent import Agent, AgentConfig, ToolRegistry
from brain.local_provider import LocalJarvisToolProvider, LocalProviderError


class FakeRuntime:
    model_name = "jarvis-local-fixture"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def complete(
        self,
        messages,
        *,
        max_tokens=128,
        temperature=0.8,
        top_p=0.92,
        top_k=50,
    ):
        self.calls.append(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
            }
        )
        if not self.outputs:
            raise AssertionError("Unexpected local generation call")
        return self.outputs.pop(0), 10, 4


def tool_schema(name="workspace_read_file"):
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "Read one UTF-8 text file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def test_local_provider_parses_allowed_tool_call_and_emits_agent_protocol():
    runtime = FakeRuntime([
        '{"action":"tool_call","tool":"workspace_read_file","arguments":{"path":"README.md"}}'
    ])
    provider = LocalJarvisToolProvider(runtime)
    result = provider.complete(
        [
            {"role": "system", "content": "You are Jarvis."},
            {"role": "user", "content": "Read README.md."},
        ],
        tool_schema(),
    )
    assert result["role"] == "assistant"
    assert result["content"] is None
    call = result["tool_calls"][0]
    assert call["type"] == "function"
    assert call["function"]["name"] == "workspace_read_file"
    assert json.loads(call["function"]["arguments"]) == {"path": "README.md"}
    assert runtime.calls[0]["temperature"] == 0.1
    assert runtime.calls[0]["top_k"] == 1
    assert '"action":"tool_call"' in runtime.calls[0]["messages"][-1]["content"]
    assert "workspace_read_file" in runtime.calls[0]["messages"][-1]["content"]


def test_local_provider_never_emits_an_unregistered_tool_call():
    runtime = FakeRuntime([
        '{"action":"tool_call","tool":"run_shell_command","arguments":{"command":"whoami"}}'
    ])
    provider = LocalJarvisToolProvider(runtime)
    result = provider.complete(
        [{"role": "user", "content": "Run a command"}],
        tool_schema(),
    )
    assert result["role"] == "assistant"
    assert "не прошли проверку" in result["content"]
    assert "tool_calls" not in result


def test_local_provider_accepts_final_json_action_and_plain_text_fallback():
    final_runtime = FakeRuntime(['{"action":"final","content":"Готово."}'])
    provider = LocalJarvisToolProvider(final_runtime)
    final = provider.complete(
        [{"role": "user", "content": "Ответь."}],
        tool_schema(),
    )
    assert final == {"role": "assistant", "content": "Готово."}

    plain_runtime = FakeRuntime(["Обычный ответ без JSON."])
    plain_provider = LocalJarvisToolProvider(plain_runtime)
    plain = plain_provider.complete(
        [{"role": "user", "content": "Ответь."}],
        tool_schema(),
    )
    assert plain == {"role": "assistant", "content": "Обычный ответ без JSON."}


def test_local_provider_converts_previous_tool_messages_for_local_chat_format():
    runtime = FakeRuntime(['{"action":"final","content":"Файл прочитан."}'])
    provider = LocalJarvisToolProvider(runtime)
    provider.complete(
        [
            {"role": "system", "content": "You are Jarvis."},
            {"role": "user", "content": "Read the file."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "local-1",
                        "type": "function",
                        "function": {
                            "name": "workspace_read_file",
                            "arguments": '{"path":"README.md"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "local-1",
                "content": '{"ok":true,"data":{"content":"Hello"}}',
            },
        ],
        tool_schema(),
    )
    messages = runtime.calls[0]["messages"]
    assert any("[Previous tool request]" in item["content"] for item in messages)
    assert any("[Tool result local-1]" in item["content"] for item in messages)
    assert all(item["role"] in {"system", "user", "assistant"} for item in messages)


def test_local_provider_executes_a_real_registered_tool_through_agent_loop(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("Jarvis local model can use a checked tool.", encoding="utf-8")
    outputs = [
        '{"action":"tool_call","tool":"read_note","arguments":{"path":"note.txt"}}',
        '{"action":"final","content":"Я прочитал файл."}',
    ]
    provider = LocalJarvisToolProvider(FakeRuntime(outputs))
    registry = ToolRegistry()
    registry.register(
        name="read_note",
        description="Read the note from the test fixture.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        handler=lambda args: {
            "content": (tmp_path / args["path"]).read_text(encoding="utf-8")
        },
    )
    result = Agent(provider, registry, AgentConfig()).run(
        [{"role": "user", "content": "Read note.txt and tell me you read it."}]
    )
    assert result.content == "Я прочитал файл."
    assert result.tool_calls == 1
    assert result.tool_events[0]["ok"] is True


def test_local_provider_rejects_oversized_tool_schemas_before_inference():
    runtime = FakeRuntime(["unused"])
    provider = LocalJarvisToolProvider(runtime, max_tool_schema_chars=500)
    tools = []
    for index in range(12):
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": f"tool_{index}",
                    "description": "A" * 180,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "directory": {"type": "string"},
                        },
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                },
            }
        )
    with pytest.raises(LocalProviderError, match="prompt budget"):
        provider.complete(
            [{"role": "user", "content": "Use a tool"}],
            tools,
        )
    assert runtime.calls == []

@pytest.mark.parametrize(
    "raw",
    [
        '{"action":"tool_call","tool":"workspace_read_file","arguments":"not-an-object"}',
        '{"action":"tool_call","tool":5,"arguments":{}}',
        '{"action":"tool_call","tool":"workspace_read_file","arguments":{}',
        '{"action":"unknown","content":"x"}',
    ],
)
def test_local_provider_never_executes_malformed_action_json(raw):
    runtime = FakeRuntime([raw])
    provider = LocalJarvisToolProvider(runtime)
    result = provider.complete(
        [{"role": "user", "content": "Use the tool"}],
        tool_schema(),
    )
    assert result["role"] == "assistant"
    assert "tool_calls" not in result


def test_local_provider_has_no_remote_endpoint_or_api_key():
    runtime = FakeRuntime(["Local response"])
    provider = LocalJarvisToolProvider(runtime)
    assert not hasattr(provider, "endpoint")
    assert not hasattr(provider, "api_key")
    assert provider.model_name == "jarvis-local-fixture"



def test_default_registered_tool_schemas_fit_local_prompt_budget(tmp_path):
    from brain.agent_server import build_agent

    class DummyProvider:
        model_name = "fixture"

        def complete(self, messages, tools):
            return {"role": "assistant", "content": "not used"}

    agent = build_agent(
        workspace=tmp_path / "workspace",
        provider=DummyProvider(),
    )
    runtime = FakeRuntime(['{"action":"final","content":"ok"}'])
    provider = LocalJarvisToolProvider(runtime)
    definitions = provider._tool_definitions(agent.registry.schemas())
    assert len(definitions) >= 7
    serialized = json.dumps(definitions, ensure_ascii=False, separators=(",", ":"))
    assert len(serialized) <= provider.max_tool_schema_chars
    result = provider.complete(
        [{"role": "user", "content": "Hello."}],
        agent.registry.schemas(),
    )
    assert result["content"] == "ok"


class CharacterTokenizer:
    def encode(self, text, *, add_bos=False):
        values = list(text)
        return ([0] + values) if add_bos else values


class ContextAwareRuntime(FakeRuntime):
    def __init__(self, outputs, *, context_length):
        super().__init__(outputs)
        from types import SimpleNamespace
        self.config = SimpleNamespace(context_length=context_length)
        self.tokenizer = CharacterTokenizer()


def test_local_provider_trims_old_history_but_keeps_latest_request_tool_result_and_schema():
    tool_result = '{"ok":true,"data":{"files":["a.txt","b.txt"]}}'
    runtime = ContextAwareRuntime(
        ['{"action":"final","content":"Файлы найдены."}'],
        context_length=5_000,
    )
    provider = LocalJarvisToolProvider(runtime)
    messages = [
        {"role": "system", "content": "System rules. " * 20},
        {"role": "user", "content": "Old request. " * 1_000},
        {"role": "assistant", "content": "Old answer. " * 1_000},
        {"role": "user", "content": "Найди файлы в папке."},
        {"role": "assistant", "content": None, "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "workspace_list_files",
                    "arguments": '{"directory":"."}',
                },
            }
        ]},
        {"role": "tool", "tool_call_id": "call-1", "content": tool_result},
    ]
    result = provider.complete(messages, tool_schema("workspace_list_files"))

    prompt_messages = runtime.calls[0]["messages"]
    encoded_count = len(CharacterTokenizer().encode(
        __import__("brain.server", fromlist=["format_messages"]).format_messages(prompt_messages),
        add_bos=True,
    ))
    serialized = "\n".join(item["content"] for item in prompt_messages)
    assert result["content"] == "Файлы найдены."
    assert encoded_count <= 5_000
    assert "Найди файлы в папке." in serialized
    assert tool_result in serialized
    assert "Old request." not in serialized
    assert "workspace_list_files" in serialized
    assert "[Previous tool request]" in serialized


def test_local_provider_fails_before_inference_when_tool_schema_exceeds_model_context():
    runtime = ContextAwareRuntime(
        ['{"action":"final","content":"should not be called"}'],
        context_length=100,
    )
    provider = LocalJarvisToolProvider(runtime)
    with pytest.raises(LocalProviderError, match="context is too small"):
        provider.complete(
            [{"role": "user", "content": "List local files"}],
            tool_schema("workspace_list_files"),
        )
    assert runtime.calls == []


def test_training_and_inference_use_the_same_compacted_tool_definitions():
    from brain.tool_protocol import (
        CURRICULUM_TOOL_DEFINITIONS,
        CURRICULUM_TOOL_SYSTEM_PROMPT,
        compact_tool_definitions,
        build_tool_instruction,
    )

    compact = compact_tool_definitions(CURRICULUM_TOOL_DEFINITIONS)
    assert CURRICULUM_TOOL_SYSTEM_PROMPT == build_tool_instruction(compact)
    assert len(CURRICULUM_TOOL_SYSTEM_PROMPT) < 8_000
    assert all(
        item["name"] in CURRICULUM_TOOL_SYSTEM_PROMPT
        for item in CURRICULUM_TOOL_DEFINITIONS
    )

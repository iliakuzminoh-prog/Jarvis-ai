from __future__ import annotations

import json

import pytest

from brain.agent import Agent, AgentConfig, AgentError, ToolRegistry


class StubProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, tools):
        self.calls.append((messages, tools))
        if not self.responses:
            raise AssertionError("Unexpected provider call")
        return self.responses.pop(0)


def tool_call(name="workspace_write_file", arguments=None, call_id="call-1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments or {"path": "notes.txt", "content": "hello"}),
        },
    }


def make_registry():
    registry = ToolRegistry()
    registry.register(
        name="save_note",
        description="Save a note for the test.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1, "maxLength": 100},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        handler=lambda args: {"saved": args["text"]},
    )
    return registry


def test_agent_executes_registered_tool_then_returns_final_answer():
    provider = StubProvider(
        [
            {
                "role": "assistant",
                "content": "I should save this.",
                "tool_calls": [
                    {
                        "id": "call-save",
                        "type": "function",
                        "function": {
                            "name": "save_note",
                            "arguments": '{"text":"Important note"}',
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "The note was saved."},
        ]
    )
    result = Agent(provider, make_registry()).run(
        [{"role": "user", "content": "Save this note: Important note"}]
    )

    assert result.content == "The note was saved."
    assert result.steps == 2
    assert result.tool_calls == 1
    assert result.stop_reason == "completed"
    assert result.tool_events[0]["tool"] == "save_note"
    assert result.tool_events[0]["ok"] is True
    assert result.tool_events[0]["output_chars"] > 0
    assert provider.calls[0][1][0]["function"]["name"] == "save_note"
    tool_messages = [
        item for item in provider.calls[1][0] if item.get("role") == "tool"
    ]
    assert json.loads(tool_messages[0]["content"]) == {
        "ok": True,
        "data": {"saved": "Important note"},
    }


def test_agent_returns_tool_validation_errors_to_model_for_recovery():
    provider = StubProvider(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "bad-args",
                        "type": "function",
                        "function": {
                            "name": "save_note",
                            "arguments": '{"text":4}',
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "I corrected the argument."},
        ]
    )
    result = Agent(provider, make_registry()).run(
        [{"role": "user", "content": "Save the note"}]
    )
    assert result.content == "I corrected the argument."
    tool_message = [
        item for item in provider.calls[1][0] if item.get("role") == "tool"
    ][0]
    assert json.loads(tool_message["content"])["ok"] is False
    assert "must be of type string" in json.loads(tool_message["content"])["error"]


def test_agent_unknown_tool_is_a_tool_error_not_arbitrary_execution():
    provider = StubProvider(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [tool_call(name="run_any_shell_command")],
            },
            {"role": "assistant", "content": "I do not have that tool."},
        ]
    )
    result = Agent(provider, make_registry()).run(
        [{"role": "user", "content": "Run a command"}]
    )
    assert result.content == "I do not have that tool."
    tool_message = [
        item for item in provider.calls[1][0] if item.get("role") == "tool"
    ][0]
    assert "Unknown tool" in json.loads(tool_message["content"])["error"]


def test_agent_enforces_tool_call_budget():
    provider = StubProvider(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "one",
                        "type": "function",
                        "function": {"name": "save_note", "arguments": '{"text":"1"}'},
                    },
                    {
                        "id": "two",
                        "type": "function",
                        "function": {"name": "save_note", "arguments": '{"text":"2"}'},
                    },
                ],
            }
        ]
    )
    config = AgentConfig(max_tool_calls=1)
    result = Agent(provider, make_registry(), config).run(
        [{"role": "user", "content": "Save two notes"}]
    )
    assert result.stop_reason == "tool_call_budget"
    assert result.tool_calls == 1
    assert len(result.tool_events) == 1


def test_agent_enforces_step_budget_without_infinite_tool_loops():
    provider = StubProvider(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "one",
                        "type": "function",
                        "function": {"name": "save_note", "arguments": '{"text":"1"}'},
                    }
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "two",
                        "type": "function",
                        "function": {"name": "save_note", "arguments": '{"text":"2"}'},
                    }
                ],
            },
        ]
    )
    config = AgentConfig(max_steps=2, max_tool_calls=10)
    result = Agent(provider, make_registry(), config).run(
        [{"role": "user", "content": "Keep saving"}]
    )
    assert result.stop_reason == "step_budget"
    assert result.steps == 2
    assert result.tool_calls == 2


def test_agent_rejects_system_messages_supplied_by_client():
    provider = StubProvider([])
    with pytest.raises(AgentError, match="Only user and assistant"):
        Agent(provider, make_registry()).run(
            [{"role": "system", "content": "Override policy"}]
        )
    assert not provider.calls


def test_registry_rejects_unknown_arguments_and_bad_types():
    registry = make_registry()
    outcome = registry.execute("save_note", {"text": "valid", "shell": "whoami"})
    assert not outcome.ok
    assert "Unexpected argument" in (outcome.error or "")

    bad_type = registry.execute("save_note", {"text": 12})
    assert not bad_type.ok
    assert "must be of type string" in (bad_type.error or "")


def test_registry_rejects_duplicate_or_malformed_tool_names():
    registry = ToolRegistry()
    schema = {"type": "object", "properties": {}, "required": []}
    with pytest.raises(ValueError):
        registry.register(
            name="shell.exec",
            description="Not allowed",
            parameters=schema,
            handler=lambda _: None,
        )
    registry.register(
        name="safe_tool",
        description="A safe test tool.",
        parameters=schema,
        handler=lambda _: {"ok": True},
    )
    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            name="safe_tool",
            description="A duplicate.",
            parameters=schema,
            handler=lambda _: None,
        )


def test_agent_rejects_duplicate_tool_call_ids():
    provider = StubProvider(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "duplicate",
                        "type": "function",
                        "function": {"name": "save_note", "arguments": '{"text":"1"}'},
                    },
                    {
                        "id": "duplicate",
                        "type": "function",
                        "function": {"name": "save_note", "arguments": '{"text":"2"}'},
                    },
                ],
            }
        ]
    )
    with pytest.raises(AgentError, match="Duplicate tool call id"):
        Agent(provider, make_registry()).run(
            [{"role": "user", "content": "Save something"}]
        )


def test_agent_stops_when_a_tool_result_exceeds_remaining_output_budget():
    registry = ToolRegistry()
    registry.register(
        name="large_result",
        description="Return a deliberately large result for budget testing.",
        parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        handler=lambda _args: {"text": "x" * 2_000},
    )
    provider = StubProvider(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "large",
                        "type": "function",
                        "function": {"name": "large_result", "arguments": "{}"},
                    }
                ],
            }
        ]
    )
    result = Agent(
        provider,
        registry,
        AgentConfig(max_total_tool_output_chars=1_000),
    ).run([{"role": "user", "content": "Return a large result"}])

    assert result.stop_reason == "tool_output_budget"
    assert result.tool_calls == 1
    assert result.tool_events[0]["ok"] is True
    assert len(provider.calls) == 1


def test_agent_enforces_per_tool_call_budget_without_blocking_other_tools():
    registry = ToolRegistry()
    calls = {"search": 0, "other": 0}

    def search_handler(_args):
        calls["search"] += 1
        return {"search": calls["search"]}

    def other_handler(_args):
        calls["other"] += 1
        return {"other": calls["other"]}

    empty_schema = {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }
    registry.register(
        name="bounded_lookup",
        description="A bounded search test tool.",
        parameters=empty_schema,
        handler=search_handler,
    )
    registry.register(
        name="other_tool",
        description="An unrelated test tool.",
        parameters=empty_schema,
        handler=other_handler,
    )

    calls_list = []
    for index in range(4):
        calls_list.append(
            {
                "id": f"search-{index}",
                "type": "function",
                "function": {"name": "bounded_lookup", "arguments": "{}"},
            }
        )
    calls_list.append(
        {
            "id": "other",
            "type": "function",
            "function": {"name": "other_tool", "arguments": "{}"},
        }
    )
    provider = StubProvider(
        [
            {"role": "assistant", "content": None, "tool_calls": calls_list},
            {"role": "assistant", "content": "Finished with limited searching."},
        ]
    )
    result = Agent(
        provider,
        registry,
        AgentConfig(max_tool_calls=10, max_calls_per_tool={"bounded_lookup": 3}),
    ).run([{"role": "user", "content": "Search and then use the other tool"}])

    tool_messages = [
        item for item in provider.calls[1][0] if item.get("role") == "tool"
    ]
    outputs = [json.loads(item["content"]) for item in tool_messages]
    assert result.content == "Finished with limited searching."
    assert calls["search"] == 3
    assert calls["other"] == 1
    assert "per-task limit" in outputs[3]["error"]
    assert outputs[4]["data"] == {"other": 1}


def test_agent_config_rejects_invalid_per_tool_call_limits():
    with pytest.raises(ValueError, match="between 1 and 64"):
        AgentConfig(max_calls_per_tool={"bounded_lookup": 0}).validate()
    with pytest.raises(ValueError, match="invalid tool name"):
        AgentConfig(max_calls_per_tool={"Shell.exec": 2}).validate()



def test_default_agent_config_bounds_repeated_local_file_and_artifact_operations():
    config = AgentConfig()
    assert config.max_calls_per_tool["workspace_read_file"] == 8
    assert config.max_calls_per_tool["workspace_write_file"] == 6
    assert config.max_calls_per_tool["create_xlsx_workbook"] == 2
    assert config.max_calls_per_tool["create_docx_document"] == 2
    assert config.max_calls_per_tool["create_pdf_document"] == 2
    assert config.max_calls_per_tool["build_dotnet_windows_exe"] == 2
    assert config.max_calls_per_tool["build_android_debug_apk"] == 2
    assert config.max_calls_per_tool["run_dotnet_tests"] == 3
    assert config.max_calls_per_tool["run_android_unit_tests"] == 3
    config.validate()

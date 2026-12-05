from __future__ import annotations

import pytest

from brain.local_api_provider import LocalAPIProviderError
from brain.local_model_probe import build_parser, probe_local_model


class FakeProvider:
    model_name = "fake-local-model"

    def __init__(self, tool_response=None):
        self.tool_response = tool_response or {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "probe-1",
                    "type": "function",
                    "function": {
                        "name": "jarvis_local_probe",
                        "arguments": '{"ok":true}',
                    },
                }
            ],
        }
        self.calls = []

    def complete(self, messages, tools):
        self.calls.append({"messages": messages, "tools": tools})
        if len(self.calls) == 1:
            return {"role": "assistant", "content": "Jarvis local model ready."}
        return self.tool_response


def test_probe_checks_text_and_structured_tool_call_without_executing_tools():
    provider = FakeProvider()
    result = probe_local_model(
        model="requested-model",
        provider=provider,
    )
    assert result["model"] == "fake-local-model"
    assert result["text_generation"] is True
    assert result["structured_tool_call"] is True
    assert result["tool_name"] == "jarvis_local_probe"
    assert result["real_tools_executed"] is False
    assert len(provider.calls) == 2


def test_probe_reports_text_only_model_when_tool_call_is_missing():
    provider = FakeProvider(
        tool_response={"role": "assistant", "content": "I can answer, but I cannot call tools."}
    )
    result = probe_local_model(model="text-only-model", provider=provider)
    assert result["text_generation"] is True
    assert result["structured_tool_call"] is False
    assert result["tool_name"] is None
    assert "Do not rely on it" in result["interpretation"]


def test_probe_rejects_malformed_tool_arguments():
    provider = FakeProvider(
        tool_response={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "probe-1",
                    "type": "function",
                    "function": {
                        "name": "jarvis_local_probe",
                        "arguments": '{"ok":"yes"}',
                    },
                }
            ],
        }
    )
    result = probe_local_model(model="malformed-model", provider=provider)
    assert result["structured_tool_call"] is False


def test_probe_rejects_empty_text_response():
    class EmptyProvider(FakeProvider):
        def complete(self, messages, tools):
            return {"role": "assistant", "content": " "}

    with pytest.raises(LocalAPIProviderError, match="non-empty"):
        probe_local_model(model="empty-model", provider=EmptyProvider())


def test_probe_parser_defaults_to_local_ollama_endpoint():
    args = build_parser().parse_args(["--model", "qwen3.5:0.8b"])
    assert args.base_url == "http://127.0.0.1:11434/v1"
    assert args.model == "qwen3.5:0.8b"


def test_probe_constructor_rejects_remote_endpoint_before_network_access():
    from brain.local_api_provider import LocalAPIProvider

    with pytest.raises(ValueError, match="loopback"):
        LocalAPIProvider(
            model="remote",
            base_url="https://example.com/v1",
        )

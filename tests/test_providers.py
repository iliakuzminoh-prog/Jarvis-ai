from __future__ import annotations

import json
import urllib.error
from unittest.mock import patch

import pytest

from brain.providers import OpenAICompatibleProvider, ProviderError


class FakeResponse:
    def __init__(self, content: bytes):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size=-1):
        if size >= 0:
            return self.content[:size]
        return self.content


class FakeOpener:
    def __init__(self, result, callback=None):
        self.result = result
        self.callback = callback

    def open(self, request, timeout):
        if self.callback:
            self.callback(request, timeout)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def response_with_tool_call():
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "workspace_read_file",
                                "arguments": '{"path":"README.md"}',
                            },
                        }
                    ],
                }
            }
        ]
    }


def test_provider_builds_chat_completions_url_and_sends_tools():
    provider = OpenAICompatibleProvider(
        base_url="https://models.example.test/v1/",
        model="jarvis-tool-model",
        api_key="private-provider-key",
    )
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse(json.dumps(response_with_tool_call()).encode("utf-8"))

    with patch(
        "urllib.request.build_opener",
        return_value=FakeOpener(
            FakeResponse(json.dumps(response_with_tool_call()).encode("utf-8")),
            callback=fake_urlopen,
        ),
    ):
        message = provider.complete(
            [{"role": "user", "content": "Read the README"}],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "workspace_read_file",
                        "description": "Read a file",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                }
            ],
        )

    assert captured["url"] == "https://models.example.test/v1/chat/completions"
    assert captured["body"]["model"] == "jarvis-tool-model"
    assert captured["body"]["tool_choice"] == "auto"
    assert captured["body"]["stream"] is False
    assert captured["timeout"] == 75
    assert any(value == "Bearer private-provider-key" for value in captured["headers"].values())
    assert message["role"] == "assistant"
    assert message["tool_calls"][0]["function"]["name"] == "workspace_read_file"


def test_provider_accepts_full_endpoint_url_and_loopback_http():
    full = OpenAICompatibleProvider(
        base_url="https://example.test/custom/v1/chat/completions",
        model="m",
    )
    local = OpenAICompatibleProvider(
        base_url="http://127.0.0.1:8000/v1",
        model="m",
    )
    assert full.endpoint == "https://example.test/custom/v1/chat/completions"
    assert local.endpoint == "http://127.0.0.1:8000/v1/chat/completions"


@pytest.mark.parametrize(
    "url",
    [
        "http://example.test/v1",
        "https://user:password@example.test/v1",
        "https://example.test/v1?secret=yes",
        "file:///etc/passwd",
        "not-a-url",
    ],
)
def test_provider_rejects_unsafe_or_invalid_endpoint_urls(url):
    with pytest.raises(ValueError):
        OpenAICompatibleProvider(base_url=url, model="m")


def test_provider_rejects_invalid_json_and_oversized_response():
    provider = OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        model="m",
        max_response_bytes=1_024,
    )
    with patch(
        "urllib.request.build_opener",
        return_value=FakeOpener(FakeResponse(b"not-json")),
    ):
        with pytest.raises(ProviderError, match="invalid JSON"):
            provider.complete([], [])

    with patch(
        "urllib.request.build_opener",
        return_value=FakeOpener(FakeResponse(b"x" * 1_025)),
    ):
        with pytest.raises(ProviderError, match="size limit"):
            provider.complete([], [])


def test_provider_converts_http_errors_without_exposing_provider_body_or_key():
    provider = OpenAICompatibleProvider(
        base_url="https://example.test/v1",
        model="m",
        api_key="secret-key-value",
    )
    error = urllib.error.HTTPError(
        "https://example.test/v1/chat/completions",
        401,
        "Unauthorized",
        {},
        None,
    )
    with patch(
        "urllib.request.build_opener",
        return_value=FakeOpener(error),
    ):
        with pytest.raises(ProviderError, match="HTTP 401") as captured:
            provider.complete([], [])
    assert "secret-key-value" not in str(captured.value)
    assert "https://example.test" not in str(captured.value)


def test_provider_reports_unreachable_endpoint_without_leaking_url():
    provider = OpenAICompatibleProvider(
        base_url="https://private-host.invalid/v1",
        model="m",
    )
    with patch(
        "urllib.request.build_opener",
        return_value=FakeOpener(
            urllib.error.URLError("private resolver details")
        ),
    ):
        with pytest.raises(ProviderError, match="Could not reach") as captured:
            provider.complete([], [])
    assert "private-host" not in str(captured.value)



def test_provider_treats_redirects_as_provider_errors_without_following_them():
    provider = OpenAICompatibleProvider(
        base_url="https://trusted.example.test/v1",
        model="m",
        api_key="private-key",
    )
    redirect = urllib.error.HTTPError(
        "https://trusted.example.test/v1/chat/completions",
        307,
        "Temporary Redirect",
        {"Location": "https://other.example.test/steal"},
        None,
    )
    with patch(
        "urllib.request.build_opener",
        return_value=FakeOpener(redirect),
    ):
        with pytest.raises(ProviderError, match="HTTP 307") as captured:
            provider.complete([], [])
    assert "private-key" not in str(captured.value)
    assert "other.example.test" not in str(captured.value)

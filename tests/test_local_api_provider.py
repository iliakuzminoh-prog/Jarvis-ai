from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from brain.local_api_provider import LocalAPIProvider, LocalAPIProviderError


def make_server(response_payload, captured):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            captured.append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "payload": json.loads(self.rfile.read(length).decode("utf-8")),
                }
            )
            body = json.dumps(response_payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format_string, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def read_tool_schema():
    return [
        {
            "type": "function",
            "function": {
                "name": "workspace_read_file",
                "description": "Read a file from the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def test_local_api_provider_normalizes_native_tool_calls():
    captured = []
    server, thread = make_server(
        {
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
        },
        captured,
    )
    try:
        provider = LocalAPIProvider(
            model="Qwen/Qwen3.5-2B",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
        )
        result = provider.complete(
            [{"role": "user", "content": "Read README.md."}],
            read_tool_schema(),
        )
        assert result["role"] == "assistant"
        assert result["content"] is None
        call = result["tool_calls"][0]
        assert call["id"] == "call-1"
        assert call["function"]["name"] == "workspace_read_file"
        assert json.loads(call["function"]["arguments"]) == {"path": "README.md"}
        assert captured[0]["path"] == "/v1/chat/completions"
        assert captured[0]["authorization"] == "Bearer EMPTY"
        assert captured[0]["payload"]["tool_choice"] == "auto"
        assert captured[0]["payload"]["model"] == "Qwen/Qwen3.5-2B"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_api_provider_accepts_object_arguments_and_final_text():
    captured = []
    server, thread = make_server(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Файл прочитан.",
                        "tool_calls": [],
                    }
                }
            ]
        },
        captured,
    )
    try:
        provider = LocalAPIProvider(
            model="local-model",
            base_url=f"http://localhost:{server.server_port}",
        )
        result = provider.complete(
            [{"role": "user", "content": "Прочитай файл."}],
            read_tool_schema(),
        )
        assert result == {"role": "assistant", "content": "Файл прочитан."}
        assert captured[0]["path"] == "/v1/chat/completions"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://127.0.0.1:8000/v1",
        "http://example.com:8000/v1",
        "http://127.0.0.1.evil.example:8000/v1",
        "http://user:pass@127.0.0.1:8000/v1",
        "http://127.0.0.1:8000/v1?redirect=1",
        "http://127.0.0.1:8000/custom",
    ],
)
def test_local_api_provider_rejects_non_loopback_or_ambiguous_urls(base_url):
    with pytest.raises(ValueError):
        LocalAPIProvider(model="local-model", base_url=base_url)


def test_local_api_provider_rejects_unregistered_tool_names():
    captured = []
    server, thread = make_server(
        {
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
                                    "name": "run_arbitrary_shell",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    }
                }
            ]
        },
        captured,
    )
    try:
        provider = LocalAPIProvider(
            model="local-model",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
        )
        with pytest.raises(LocalAPIProviderError, match="did not register"):
            provider.complete(
                [{"role": "user", "content": "Do something."}],
                read_tool_schema(),
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_api_provider_rejects_non_object_tool_arguments():
    captured = []
    server, thread = make_server(
        {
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
                                    "arguments": '["README.md"]',
                                },
                            }
                        ],
                    }
                }
            ]
        },
        captured,
    )
    try:
        provider = LocalAPIProvider(
            model="local-model",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
        )
        with pytest.raises(LocalAPIProviderError, match="must be a JSON object"):
            provider.complete(
                [{"role": "user", "content": "Read something."}],
                read_tool_schema(),
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_api_provider_refuses_redirects():
    class RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(302)
            self.send_header("Location", "http://example.com/")
            self.end_headers()

        def log_message(self, format_string, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        provider = LocalAPIProvider(
            model="local-model",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
        )
        with pytest.raises(LocalAPIProviderError, match="HTTP 302"):
            provider.complete(
                [{"role": "user", "content": "Hello"}],
                [],
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_api_provider_enforces_request_and_response_limits():
    provider = LocalAPIProvider(
        model="local-model",
        max_request_bytes=1_024,
    )
    with pytest.raises(LocalAPIProviderError, match="request exceeds"):
        provider.complete(
            [{"role": "user", "content": "x" * 2_000}],
            [],
        )

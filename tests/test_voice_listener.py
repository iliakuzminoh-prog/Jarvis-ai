from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from brain.voice_listener import (
    LocalAgentClient,
    VoiceListenerError,
    WakeWordGate,
    build_parser,
)


def test_wake_word_gate_ignores_speech_until_wake_word():
    gate = WakeWordGate()
    assert gate.accept("Привет, как дела?", now=1.0) is None
    assert gate.accept("Джарвис", now=2.0) is None
    assert gate.accept("Открой блокнот", now=3.0) == "Открой блокнот"


def test_wake_word_gate_handles_wake_word_and_command_in_one_phrase():
    gate = WakeWordGate()
    assert gate.accept("Эй, Джарвис, открой блокнот", now=1.0) == "открой блокнот"
    assert gate.accept("Jarvis open Notepad", now=2.0) == "open notepad"


def test_wake_word_gate_expires_after_timeout():
    gate = WakeWordGate(command_timeout_seconds=4)
    assert gate.accept("Jarvis", now=10.0) is None
    assert gate.expire(now=15.0) is True
    assert gate.accept("Open Notepad", now=16.0) is None


def test_wake_word_gate_ignores_empty_and_unmatched_transcripts():
    gate = WakeWordGate()
    assert gate.accept("") is None
    assert gate.accept("   ") is None
    assert gate.accept("I said Jarvis yesterday", now=1.0) is None
    assert gate.accept("I said Jarvis", now=2.0) is None
    assert gate.accept("Мы обсуждали Джарвиса вчера.", now=3.0) is None
    assert gate.accept("Эй, Джарвис, открой блокнот", now=4.0) == "открой блокнот"


def test_wake_word_gate_accepts_custom_wake_words():
    gate = WakeWordGate(("computer",))
    assert gate.accept("Computer start the timer", now=1.0) == "start the timer"
    assert gate.accept("Jarvis open the app", now=2.0) is None


def test_local_agent_client_rejects_non_loopback_endpoints():
    with pytest.raises(ValueError, match="local /v1/chat/completions"):
        LocalAgentClient(endpoint="https://example.com/v1/chat/completions")
    with pytest.raises(ValueError, match="local /v1/chat/completions"):
        LocalAgentClient(endpoint="http://127.0.0.1:8766/v1/chat/completions?x=1")


def test_local_agent_client_posts_history_and_reads_answer():
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append((self.path, self.headers.get("Authorization"), payload))
            body = json.dumps(
                {
                    "choices": [
                        {"message": {"role": "assistant", "content": "Открываю блокнот."}}
                    ]
                },
                ensure_ascii=False,
            ).encode("utf-8")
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
    try:
        client = LocalAgentClient(
            endpoint=f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
            api_key="voice-test-key",
        )
        answer = client.complete(
            [
                {"role": "user", "content": "Открой блокнот."},
            ]
        )
        assert answer == "Открываю блокнот."
        assert captured[0][0] == "/v1/chat/completions"
        assert captured[0][1] == "Bearer voice-test-key"
        assert captured[0][2]["messages"][0]["content"] == "Открой блокнот."
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_agent_client_refuses_redirects():
    class RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(302)
            self.send_header("Location", "http://example.com/v1/chat/completions")
            self.end_headers()

        def log_message(self, format_string, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = LocalAgentClient(
            endpoint=f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        )
        with pytest.raises(VoiceListenerError, match="HTTP 302"):
            client.complete([{"role": "user", "content": "Test"}])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_voice_cli_defaults_to_local_jarvis_agent():
    args = build_parser().parse_args(["--model-path", "D:/Jarvis/voice/vosk-model-ru"])
    assert args.agent_url == "http://127.0.0.1:8766/v1/chat/completions"
    assert args.sample_rate == 16_000
    assert args.no_tts is False



def test_wake_word_gate_accepts_only_short_allowed_leading_phrases():
    gate = WakeWordGate()
    assert gate.accept("Эй Jarvis открой блокнот", now=1.0) == "открой блокнот"
    assert gate.accept("Окей, Джарвис", now=2.0) is None
    assert gate.accept("открой калькулятор", now=3.0) == "открой калькулятор"
    assert gate.accept("Yesterday, Jarvis, open an app", now=4.0) is None

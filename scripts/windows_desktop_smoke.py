"""Smoke-test the real Windows Tkinter desktop and its local API routing."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.desktop import JarvisDesktop


class SmokeApiHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/api/v1/health":
            self._send_json(404, {"error": {"message": "unexpected GET path"}})
            return
        self._send_json(
            200,
            {
                "status": "ok",
                "model": "windows-smoke-model",
                "web_research_enabled": False,
                "persistent_memory_enabled": True,
                "memory_entries": 0,
                "document_library_enabled": True,
                "library_documents": 0,
                "workspace_enabled": True,
                "coding_agent_enabled": True,
                "custom_commands_enabled": True,
                "custom_command_count": 1,
                "knowledge_available": False,
                "knowledge_documents": 0,
            },
        )

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        if self.path == "/api/v1/commands/list":
            self._send_json(
                200,
                {
                    "object": "jarvis.custom_command_list",
                    "count": 1,
                    "commands": [
                        {
                            "id": "windows-smoke-command",
                            "name": "Smoke command",
                            "description": "A test-only command",
                            "instructions": "Do not execute anything.",
                            "examples": ["smoke test"],
                            "enabled": True,
                            "created_at": "2026-01-01T00:00:00+00:00",
                            "updated_at": "2026-01-01T00:00:00+00:00",
                        }
                    ],
                },
            )
            return
        self._send_json(404, {"error": {"message": "unexpected POST path"}})

    def log_message(self, _format: str, *args: Any) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), SmokeApiHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    app: JarvisDesktop | None = None
    outcome: dict[str, str] = {}
    deadline = time.monotonic() + 8.0
    try:
        app = JarvisDesktop(
            api_url=f"http://127.0.0.1:{server.server_address[1]}"
        )
        app.root.withdraw()

        required_pages = {
            "overview", "chat", "brain", "memory", "files", "pc", "settings"
        }
        missing_pages = required_pages.difference(app.pages)
        if missing_pages:
            raise AssertionError(
                f"Desktop pages were not constructed: {sorted(missing_pages)}"
            )

        required_controls = (
            "command_name_entry",
            "command_toggle_button",
            "command_examples_text",
            "command_instructions_text",
            "coding_task",
            "memory_listbox",
            "library_listbox",
            "workspace_editor",
        )
        missing_controls = [
            name for name in required_controls if not hasattr(app, name)
        ]
        if missing_controls:
            raise AssertionError(
                f"Desktop controls were not constructed: {missing_controls}"
            )

        for page in ("memory", "files", "pc", "settings", "overview"):
            app.show_page(page)

        def verify_connection_and_commands() -> None:
            if app is None or app.closing:
                return
            if not app.api_connected:
                if time.monotonic() >= deadline:
                    outcome["error"] = "Desktop did not connect to /api/v1/health"
                    app.close()
                    return
                app.root.after(50, verify_connection_and_commands)
                return

            if app.current_page != "brain":
                app.show_page("brain")
            if app.custom_commands:
                if app.custom_commands[0].get("id") != "windows-smoke-command":
                    outcome["error"] = "Desktop loaded an unexpected command record"
                app.close()
                return
            if time.monotonic() >= deadline:
                outcome["error"] = (
                    "Desktop connected to health API but did not load commands "
                    "from /api/v1/commands/list"
                )
                app.close()
                return
            app.root.after(50, verify_connection_and_commands)

        app.root.after(50, verify_connection_and_commands)
        app.run()

        if outcome.get("error"):
            raise AssertionError(outcome["error"])
        if not app.api_connected:
            raise AssertionError("Desktop API status was not connected")
        if not app.custom_commands or app.custom_commands[0]["id"] != "windows-smoke-command":
            raise AssertionError("Custom command list was not loaded into the UI")
        print("Windows Tkinter desktop and local API smoke test passed.")
    finally:
        if app is not None:
            if not app.closing:
                app.close()
            app.executor.shutdown(wait=True, cancel_futures=True)
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


if __name__ == "__main__":
    main()

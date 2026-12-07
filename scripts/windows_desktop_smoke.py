"""Smoke-test the Windows Tkinter desktop, including command enable/disable round-trips."""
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
    command_enabled = True
    save_requests = 0
    state_lock = threading.Lock()

    @staticmethod
    def _command() -> dict[str, Any]:
        with SmokeApiHandler.state_lock:
            enabled = SmokeApiHandler.command_enabled
        return {
            "id": "windows-smoke-command",
            "name": "Smoke command",
            "description": "A test-only command",
            "instructions": "Do not execute anything.",
            "examples": ["smoke test"],
            "enabled": enabled,
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
        }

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
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": {"message": "invalid JSON"}})
            return

        if self.path == "/api/v1/browser/search":
            if payload.get("query") != "smoke browser search":
                self._send_json(400, {"error": {"message": "unexpected browser query"}})
                return
            self._send_json(
                200,
                {
                    "object": "jarvis.browser_search",
                    "query": "smoke browser search",
                    "status": "ok",
                    "providers": ["windows-smoke-search"],
                    "results": [{
                        "provider": "windows-smoke-search",
                        "title": "Browser smoke result",
                        "url": "https://example.com/jarvis-smoke",
                        "snippet": "A test-only public result.",
                        "published_at": "2026-12-01",
                        "revised_at": None,
                    }],
                    "provider_errors": {},
                    "count": 1,
                },
            )
            return

        if self.path == "/api/v1/browser/open":
            if payload.get("url") != "https://example.com/jarvis-smoke":
                self._send_json(400, {"error": {"message": "unexpected browser URL"}})
                return
            self._send_json(
                200,
                {
                    "object": "jarvis.browser_page",
                    "requested_url": payload["url"],
                    "url": payload["url"],
                    "title": "Browser smoke result",
                    "description": "A read-only browser integration test.",
                    "text": "Jarvis browser extracted this test page successfully.",
                    "content_type": "text/html",
                    "status_code": 200,
                    "fetched_at": "2026-12-01T10:00:00+00:00",
                    "published_at": "2026-11-30",
                    "word_count": 7,
                    "truncated": False,
                },
            )
            return

        if self.path == "/api/v1/commands/list":
            command = self._command()
            self._send_json(
                200,
                {
                    "object": "jarvis.custom_command_list",
                    "count": 1,
                    "commands": [command],
                },
            )
            return

        if self.path == "/api/v1/commands/save":
            if (
                payload.get("command_id") != "windows-smoke-command"
                or payload.get("confirmed") is not True
                or not isinstance(payload.get("enabled"), bool)
            ):
                self._send_json(400, {"error": {"message": "invalid command update"}})
                return
            with SmokeApiHandler.state_lock:
                SmokeApiHandler.command_enabled = payload["enabled"]
                SmokeApiHandler.save_requests += 1
            self._send_json(
                200,
                {
                    "object": "jarvis.custom_command",
                    "command": self._command(),
                },
            )
            return

        self._send_json(404, {"error": {"message": "unexpected POST path"}})

    def log_message(self, _format: str, *args: Any) -> None:
        return


def main() -> None:
    SmokeApiHandler.command_enabled = True
    SmokeApiHandler.save_requests = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), SmokeApiHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    app: JarvisDesktop | None = None
    outcome: dict[str, str] = {}
    deadline = time.monotonic() + 45.0
    phase = {"value": "browser_start"}
    from tkinter import messagebox

    original_askyesno = messagebox.askyesno
    messagebox.askyesno = lambda *args, **kwargs: True

    try:
        app = JarvisDesktop(
            api_url=f"http://127.0.0.1:{server.server_address[1]}"
        )
        app.root.withdraw()

        required_pages = {
            "overview", "chat", "browser", "brain", "capabilities", "memory", "files", "pc", "settings"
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
            "capability_output",
            "capability_filter_entry",
            "browser_query_entry",
            "browser_url_entry",
            "browser_results_list",
            "browser_page_text",
        )
        missing_controls = [
            name for name in required_controls if not hasattr(app, name)
        ]
        if missing_controls:
            raise AssertionError(
                f"Desktop controls were not constructed: {missing_controls}"
            )

        app.capabilities = [
            {
                "capability_id": "workspace.inspect",
                "category": "Разработка",
                "name": "Анализ проекта",
                "description": "Проверка структуры и средств разработки",
                "endpoint": "POST /api/v1/workspace/inspect",
                "available": True,
                "confirmation": "Не требуется",
                "availability_reason": None,
            },
            {
                "capability_id": "research.web",
                "category": "Знания",
                "name": "Веб-исследование",
                "description": "Поиск доступен только после настройки провайдера",
                "endpoint": "POST /api/v1/ask",
                "available": False,
                "confirmation": "Включается отдельно для запроса",
                "availability_reason": "Провайдеры не настроены",
            },
        ]
        app._render_capabilities()
        rendered = app.capability_output.get("1.0", "end")
        if "Анализ проекта" not in rendered or "Веб-исследование" not in rendered:
            raise AssertionError("Capability catalogue did not render its test entries")
        app.capability_filter_var.set("Анализ")
        app._render_capabilities()
        filtered = app.capability_output.get("1.0", "end")
        if "Анализ проекта" not in filtered or "Веб-исследование" in filtered:
            raise AssertionError("Capability catalogue text filter did not work")
        app.capability_filter_var.set("")
        app._render_capabilities()

        # Start with the browser as the first post-health API action. Visiting
        # memory/files/project pages before this would race their own lazy-load
        # requests against the browser round-trip in this single-worker client.
        app.show_page("overview")

        def select_and_toggle() -> None:
            if app is None:
                raise AssertionError("Desktop instance disappeared")
            # The page must already be visible. Calling show_page("brain") here
            # would start another list request and block the toggle save.
            app.command_listbox.selection_clear(0, "end")
            app.command_listbox.selection_set(0)
            app.command_listbox.activate(0)
            app.command_toggle_button.invoke()

        def verify_connection_and_toggle() -> None:
            if app is None or app.closing:
                return
            if not app.api_connected:
                if time.monotonic() >= deadline:
                    outcome["error"] = "Desktop did not connect to /api/v1/health"
                    app.close()
                    return
                app.root.after(50, verify_connection_and_toggle)
                return

            if phase["value"] == "browser_start":
                app.show_page("browser")
                app.browser_query_entry.delete(0, "end")
                app.browser_query_entry.insert(0, "smoke browser search")
                app._browser_search()
                phase["value"] = "browser_search"
                app.root.after(50, verify_connection_and_toggle)
                return

            if phase["value"] in {"browser_search", "browser_open"} and app.tool_action_in_progress:
                if time.monotonic() >= deadline:
                    outcome["error"] = "Timed out waiting for the browser API round-trip"
                    app.close()
                    return
                app.root.after(50, verify_connection_and_toggle)
                return

            if phase["value"] == "browser_search":
                if not app.browser_results or app.browser_results[0].get("title") != "Browser smoke result":
                    outcome["error"] = "Browser search results were not rendered in the Windows UI"
                    app.close()
                    return
                app.browser_results_list.selection_clear(0, "end")
                app.browser_results_list.selection_set(0)
                app.browser_results_list.activate(0)
                app._browser_open_selected()
                phase["value"] = "browser_open"
                app.root.after(50, verify_connection_and_toggle)
                return

            if phase["value"] == "browser_open":
                meta = app.browser_page_meta_var.get()
                page_text = app.browser_page_text.get("1.0", "end")
                if "Browser smoke result" not in meta or "Jarvis browser extracted this test page successfully." not in page_text:
                    outcome["error"] = "Browser page content was not rendered in the Windows UI"
                    app.close()
                    return
                phase["value"] = "loading"
                app.show_page("brain")
                app.root.after(50, verify_connection_and_toggle)
                return

            if app.current_page != "brain":
                app.show_page("brain")
                app.root.after(50, verify_connection_and_toggle)
                return

            if app.tool_action_in_progress:
                if time.monotonic() >= deadline:
                    outcome["error"] = (
                        "Timed out waiting for the current desktop API operation"
                    )
                    app.close()
                    return
                app.root.after(50, verify_connection_and_toggle)
                return

            if not app.custom_commands:
                if time.monotonic() >= deadline:
                    outcome["error"] = (
                        "Desktop connected to health API but did not load "
                        "/api/v1/commands/list"
                    )
                    app.close()
                    return
                app.root.after(50, verify_connection_and_toggle)
                return

            command = app.custom_commands[0]
            enabled = bool(command.get("enabled", False))
            if phase["value"] == "loading":
                if not enabled:
                    outcome["error"] = "Smoke command did not start enabled"
                    app.close()
                    return
                phase["value"] = "disabling"
                select_and_toggle()
            elif phase["value"] == "disabling":
                with SmokeApiHandler.state_lock:
                    persisted_disabled = (
                        SmokeApiHandler.command_enabled is False
                        and SmokeApiHandler.save_requests >= 1
                    )
                if persisted_disabled and enabled is False:
                    phase["value"] = "enabling"
                    select_and_toggle()
            elif phase["value"] == "enabling":
                with SmokeApiHandler.state_lock:
                    persisted_enabled = (
                        SmokeApiHandler.command_enabled is True
                        and SmokeApiHandler.save_requests >= 2
                    )
                if persisted_enabled and enabled is True:
                    outcome["verified"] = "disable and re-enable persisted through the API"
                    app.close()
                    return

            if time.monotonic() >= deadline:
                outcome["error"] = (
                    "Command state did not complete both API/UI round-trips; "
                    f"phase={phase['value']}, saves={SmokeApiHandler.save_requests}, "
                    f"UI enabled={enabled}"
                )
                app.close()
                return
            app.root.after(50, verify_connection_and_toggle)

        app.root.after(50, verify_connection_and_toggle)
        app.run()

        if outcome.get("error"):
            raise AssertionError(outcome["error"])
        if outcome.get("verified") != "disable and re-enable persisted through the API":
            raise AssertionError("Command enable/disable round-trip was not verified")
        if not app.api_connected:
            raise AssertionError("Desktop API status was not connected")
        if not app.custom_commands or app.custom_commands[0]["enabled"] is not True:
            raise AssertionError("Command was not re-enabled in the desktop UI")
        if SmokeApiHandler.save_requests != 2:
            raise AssertionError("Expected exactly two command state updates")
        print("Windows Tkinter desktop, local API, and command toggle round-trip passed.")
    finally:
        messagebox.askyesno = original_askyesno
        if app is not None:
            if not app.closing:
                app.close()
            app.executor.shutdown(wait=True, cancel_futures=True)
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


if __name__ == "__main__":
    main()

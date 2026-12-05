"""Smoke-test construction of the real Tkinter desktop on Windows CI."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.desktop import JarvisDesktop


def main() -> None:
    app = JarvisDesktop(api_url="http://127.0.0.1:1")
    try:
        # Keep the window hidden: this checks real Tk widget construction without
        # requiring a human desktop session or an active Jarvis API server.
        app.root.withdraw()
        required_pages = {
            "overview", "chat", "brain", "memory", "files", "pc", "settings"
        }
        missing_pages = required_pages.difference(app.pages)
        if missing_pages:
            raise AssertionError(f"Desktop pages were not constructed: {sorted(missing_pages)}")

        required_controls = (
            "command_name_entry",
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

        for page in ("brain", "memory", "files", "pc", "settings", "overview"):
            app.show_page(page)
        app.root.after(500, app.close)
        app.run()
        print("Windows Tkinter desktop smoke test passed.")
    finally:
        if not app.closing:
            app.close()


if __name__ == "__main__":
    main()

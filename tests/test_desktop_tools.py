from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.agent import ToolRegistry
from brain.desktop_tools import DesktopError, DesktopTools


def test_list_apps_only_discovers_start_menu_shortcuts_and_opens_by_id(tmp_path):
    root = tmp_path / "Start Menu"
    (root / "Utilities").mkdir(parents=True)
    (root / "Utilities" / "Notepad.lnk").write_text("shortcut fixture", encoding="utf-8")
    (root / "Utilities" / "Calculator.lnk").write_text("shortcut fixture", encoding="utf-8")
    (root / "Utilities" / "not-a-shortcut.exe").write_text("not allowed", encoding="utf-8")

    opened = []
    tools = DesktopTools(
        platform_name="nt",
        shortcut_roots=[root],
        shortcut_opener=opened.append,
    )
    result = tools.list_apps({})

    assert result["count"] == 2
    assert {item["name"] for item in result["apps"]} == {"Notepad", "Calculator"}
    selected = next(item for item in result["apps"] if item["name"] == "Notepad")
    opened_result = tools.open_app(
        {"app_id": selected["app_id"], "user_confirmed": True}
    )
    assert opened_result["opened"] is True
    assert opened == [root / "Utilities" / "Notepad.lnk"]


def test_open_app_requires_confirmation_and_known_app_id(tmp_path):
    root = tmp_path / "Start Menu"
    root.mkdir()
    (root / "Editor.lnk").write_text("fixture", encoding="utf-8")
    tools = DesktopTools(
        platform_name="nt",
        shortcut_roots=[root],
        shortcut_opener=lambda _path: None,
    )
    app_id = tools.list_apps({})["apps"][0]["app_id"]

    with pytest.raises(DesktopError, match="explicit user request"):
        tools.open_app({"app_id": app_id, "user_confirmed": False})
    with pytest.raises(DesktopError, match="no longer available"):
        tools.open_app({"app_id": "not-a-real-id", "user_confirmed": True})


def test_list_windows_filters_invalid_rows_and_bounds_output():
    tools = DesktopTools(
        platform_name="nt",
        window_lister=lambda: [
            {"window_id": 1, "title": "Editor", "process_id": 50},
            {"window_id": 2, "title": "", "process_id": 51},
            {"window_id": "3", "title": "Invalid", "process_id": 52},
        ],
    )
    result = tools.list_windows({})
    assert result["windows"] == [
        {"window_id": 1, "title": "Editor", "process_id": 50}
    ]


def test_focus_window_requires_confirmation_and_a_visible_target():
    windows = [{"window_id": 321, "title": "Text Editor", "process_id": 70}]
    focused = []
    tools = DesktopTools(
        platform_name="nt",
        window_lister=lambda: windows,
        window_focuser=lambda window_id: focused.append(window_id) is None,
    )
    with pytest.raises(DesktopError, match="explicit user request"):
        tools.focus_window({"window_id": 321, "user_confirmed": False})
    result = tools.focus_window({"window_id": 321, "user_confirmed": True})
    assert result["focused"] is True
    assert focused == [321]
    with pytest.raises(DesktopError, match="not currently visible"):
        tools.focus_window({"window_id": 999, "user_confirmed": True})


def test_type_text_requires_the_exact_active_target_and_user_confirmation():
    sent = []
    tools = DesktopTools(
        platform_name="nt",
        window_lister=lambda: [{"window_id": 123, "title": "Editor", "process_id": 9}],
        foreground_window_getter=lambda: 123,
        text_sender=lambda window_id, text: sent.append((window_id, text)) or len(text),
    )
    with pytest.raises(DesktopError, match="explicit user request"):
        tools.type_text(
            {"target_window_id": 123, "text": "hello", "user_confirmed": False}
        )
    result = tools.type_text(
        {"target_window_id": 123, "text": "Привет, Jarvis!", "user_confirmed": True}
    )
    assert result["typed"] is True
    assert sent == [(123, "Привет, Jarvis!")]

    inactive = DesktopTools(
        platform_name="nt",
        window_lister=lambda: [{"window_id": 123, "title": "Editor", "process_id": 9}],
        foreground_window_getter=lambda: 999,
        text_sender=lambda _window_id, text: len(text),
    )
    with pytest.raises(DesktopError, match="not active"):
        inactive.type_text(
            {"target_window_id": 123, "text": "unsafe target", "user_confirmed": True}
        )


def test_type_text_enforces_a_character_limit_and_rejects_nul(tmp_path):
    tools = DesktopTools(
        platform_name="nt",
        max_text_chars=10,
        window_lister=lambda: [{"window_id": 123, "title": "Editor", "process_id": 9}],
        foreground_window_getter=lambda: 123,
        text_sender=lambda _window_id, text: len(text),
    )
    with pytest.raises(DesktopError, match="character limit"):
        tools.type_text(
            {"target_window_id": 123, "text": "x" * 11, "user_confirmed": True}
        )
    with pytest.raises(DesktopError, match="NUL"):
        tools.type_text(
            {"target_window_id": 123, "text": "a\x00b", "user_confirmed": True}
        )


def test_desktop_tools_are_restricted_to_windows():
    tools = DesktopTools(platform_name="posix")
    with pytest.raises(DesktopError, match="only on Windows"):
        tools.list_apps({})


def test_registry_exposes_bounded_desktop_tools():
    registry = ToolRegistry()
    DesktopTools(platform_name="nt", shortcut_roots=[]).register(registry)
    assert set(registry.names()) == {
        "desktop_list_apps",
        "desktop_list_windows",
        "desktop_open_app",
        "desktop_focus_window",
        "desktop_type_text",
    }



def test_pointer_value_handles_int_ctypes_and_null_values():
    import ctypes

    from brain.desktop_tools import _pointer_value

    assert _pointer_value(123) == 123
    assert _pointer_value(ctypes.c_void_p(456)) == 456
    assert _pointer_value(None) == 0
    assert _pointer_value(ctypes.c_void_p(None)) == 0


def test_start_menu_symlink_root_is_not_scanned(tmp_path):
    actual = tmp_path / "real-menu"
    actual.mkdir()
    (actual / "Editor.lnk").write_text("fixture", encoding="utf-8")
    alias = tmp_path / "linked-menu"
    try:
        alias.symlink_to(actual, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is not supported on this platform")

    tools = DesktopTools(platform_name="nt", shortcut_roots=[alias])
    result = tools.list_apps({})
    assert result["apps"] == []



def test_agent_does_not_open_an_app_when_user_says_not_to(tmp_path):
    from brain.agent import Agent, AgentConfig

    opened = []

    class ScriptedProvider:
        model_name = "desktop-negation-test"

        def __init__(self):
            self.outputs = [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "open-negative",
                            "type": "function",
                            "function": {
                                "name": "desktop_open_app",
                                "arguments": json.dumps(
                                    {"app_id": "known-app", "user_confirmed": True}
                                ),
                            },
                        }
                    ],
                },
                {"role": "assistant", "content": "Я не открывал приложение."},
            ]

        def complete(self, messages, tools):
            return self.outputs.pop(0)

    root = tmp_path / "Start Menu"
    root.mkdir()
    (root / "Editor.lnk").write_text("fixture", encoding="utf-8")
    desktop = DesktopTools(
        platform_name="nt",
        shortcut_roots=[root],
        shortcut_opener=opened.append,
    )
    registry = ToolRegistry()
    desktop.register(registry)
    app_id = desktop.list_apps({})["apps"][0]["app_id"]

    provider = ScriptedProvider()
    provider.outputs[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"app_id": app_id, "user_confirmed": True}
    )
    result = Agent(provider, registry, AgentConfig()).run(
        [{"role": "user", "content": "Не открывай Editor."}]
    )

    assert result.content == "Я не открывал приложение."
    assert result.tool_events[0]["ok"] is False
    assert opened == []

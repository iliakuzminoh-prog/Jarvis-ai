from __future__ import annotations

import ctypes
import os
from types import SimpleNamespace

import pytest

from brain.desktop_tools import DesktopTools


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Native Win32 smoke tests run only on Windows")


def test_native_window_enumeration_uses_valid_pointer_sized_handles():
    tools = DesktopTools()
    windows = tools._native_list_windows()
    assert isinstance(windows, list)
    for window in windows:
        assert isinstance(window["window_id"], int)
        assert window["window_id"] > 0
        assert isinstance(window["title"], str)
        assert isinstance(window["process_id"], int)


def test_foreground_window_api_returns_a_pointer_sized_handle():
    handle = DesktopTools()._foreground_window()
    assert isinstance(handle, int)
    assert handle >= 0


def test_unicode_sendinput_structure_is_valid_without_sending_real_keystrokes(monkeypatch):
    captured = {}

    class FakeUser32:
        @staticmethod
        def GetForegroundWindow():
            return 0x12345678

        @staticmethod
        def SendInput(count, inputs, input_size):
            captured["count"] = count
            captured["input_size"] = input_size
            captured["actual_size"] = ctypes.sizeof(inputs._type_)
            captured["events"] = [
                (
                    inputs[index].type,
                    inputs[index].union.ki.wScan,
                    inputs[index].union.ki.dwFlags,
                )
                for index in range(count)
            ]
            return count

    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=FakeUser32), raising=False)
    result = DesktopTools._native_send_unicode(0x12345678, "A🙂")

    assert result == 2
    assert captured["count"] == 6  # A, high surrogate, low surrogate; key down/up
    assert captured["input_size"] == captured["actual_size"]
    assert all(event[0] == 1 for event in captured["events"])
    assert [event[2] for event in captured["events"]] == [4, 6, 4, 6, 4, 6]

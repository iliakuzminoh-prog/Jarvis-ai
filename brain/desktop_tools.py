"""Conservative Windows desktop tools for Jarvis.

The module discovers only Start Menu shortcuts, reports visible windows, and
supports explicit window focus and Unicode text input. It never accepts shell
commands, arbitrary executable paths, or hidden background keystroke capture.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable

from .agent import ToolRegistry


class DesktopError(ValueError):
    """Raised when a desktop action is unsupported or not authorized."""


def _pointer_value(value: Any) -> int:
    """Convert ctypes pointer wrappers and integer handles to a pointer-sized int."""
    raw = getattr(value, "value", value)
    return int(raw or 0)


class DesktopTools:
    """Expose a bounded set of Windows desktop actions behind an allow-list."""

    def __init__(
        self,
        *,
        platform_name: str | None = None,
        shortcut_roots: list[str | Path] | None = None,
        max_apps: int = 250,
        max_windows: int = 100,
        max_text_chars: int = 1_500,
        max_controls: int = 100,
        shortcut_opener: Callable[[Path], Any] | None = None,
        window_lister: Callable[[], list[dict[str, Any]]] | None = None,
        window_focuser: Callable[[int], bool] | None = None,
        foreground_window_getter: Callable[[], int] | None = None,
        text_sender: Callable[[int, str], int] | None = None,
        control_lister: Callable[[int], list[dict[str, Any]]] | None = None,
        control_clicker: Callable[[int, str], bool] | None = None,
    ) -> None:
        if not 1 <= max_apps <= 1_000:
            raise ValueError("max_apps must be between 1 and 1000")
        if not 1 <= max_windows <= 500:
            raise ValueError("max_windows must be between 1 and 500")
        if not 1 <= max_text_chars <= 5_000:
            raise ValueError("max_text_chars must be between 1 and 5000")
        if not 1 <= max_controls <= 250:
            raise ValueError("max_controls must be between 1 and 250")

        self.platform_name = platform_name or os.name
        self.max_apps = max_apps
        self.max_windows = max_windows
        self.max_text_chars = max_text_chars
        self.max_controls = max_controls
        self.shortcut_opener = shortcut_opener
        self.window_lister = window_lister
        self.window_focuser = window_focuser
        self.foreground_window_getter = foreground_window_getter
        self.text_sender = text_sender
        self.control_lister = control_lister
        self.control_clicker = control_clicker

        if shortcut_roots is None:
            shortcut_roots = self._default_shortcut_roots()
        # Keep the original root path so symlink checks remain meaningful.
        self.shortcut_roots = [
            Path(root).expanduser()
            for root in shortcut_roots
        ]
        self._app_index: dict[str, Path] = {}

    @staticmethod
    def _default_shortcut_roots() -> list[Path]:
        roots: list[Path] = []
        appdata = os.environ.get("APPDATA")
        programdata = os.environ.get("PROGRAMDATA")
        if appdata:
            roots.append(Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
        if programdata:
            roots.append(Path(programdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
        return roots

    def _require_windows(self) -> None:
        if self.platform_name != "nt":
            raise DesktopError("Windows desktop control is available only on Windows")

    @staticmethod
    def _app_id(shortcut: Path) -> str:
        value = str(shortcut.resolve()).casefold().encode("utf-8")
        return hashlib.sha256(value).hexdigest()[:20]

    def _discover_apps(self) -> list[dict[str, str]]:
        self._require_windows()
        discovered: dict[str, Path] = {}
        for root in self.shortcut_roots:
            if root.is_symlink() or not root.is_dir():
                continue
            try:
                root_resolved = root.resolve(strict=True)
            except OSError:
                continue
            for current, directories, filenames in os.walk(root_resolved, followlinks=False):
                current_path = Path(current)
                directories[:] = sorted(
                    name for name in directories
                    if not (current_path / name).is_symlink()
                )
                for filename in sorted(filenames):
                    candidate = current_path / filename
                    if candidate.suffix.casefold() != ".lnk" or candidate.is_symlink():
                        continue
                    try:
                        resolved = candidate.resolve(strict=True)
                        resolved.relative_to(root_resolved)
                    except (OSError, ValueError):
                        continue
                    app_id = self._app_id(resolved)
                    discovered[app_id] = resolved
                    if len(discovered) >= self.max_apps:
                        break
                if len(discovered) >= self.max_apps:
                    break
            if len(discovered) >= self.max_apps:
                break

        self._app_index = discovered
        return [
            {
                "app_id": app_id,
                "name": shortcut.stem,
            }
            for app_id, shortcut in sorted(
                discovered.items(),
                key=lambda pair: (pair[1].stem.casefold(), pair[0]),
            )
        ]

    def list_apps(self, _arguments: dict[str, Any]) -> dict[str, Any]:
        apps = self._discover_apps()
        return {
            "apps": apps,
            "count": len(apps),
            "truncated": len(apps) >= self.max_apps,
            "source": "Windows Start Menu shortcuts",
        }

    def open_app(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self._require_windows()
        if arguments.get("user_confirmed") is not True:
            raise DesktopError("Opening an application requires an explicit user request")
        app_id = arguments.get("app_id")
        if not isinstance(app_id, str) or not app_id or len(app_id) > 64:
            raise DesktopError("A valid app_id returned by desktop_list_apps is required")

        # Refresh the index so removed/replaced shortcuts cannot be launched by stale ID.
        self._discover_apps()
        shortcut = self._app_index.get(app_id)
        if shortcut is None or not shortcut.is_file() or shortcut.is_symlink():
            raise DesktopError("The selected Start Menu shortcut is no longer available")

        if self.shortcut_opener is not None:
            self.shortcut_opener(shortcut)
        else:
            opener = getattr(os, "startfile", None)
            if not callable(opener):
                raise DesktopError("Windows ShellExecute is not available in this Python runtime")
            opener(str(shortcut))

        return {
            "opened": True,
            "app_id": app_id,
            "name": shortcut.stem,
            "target_type": "Start Menu shortcut",
        }

    def _list_windows(self) -> list[dict[str, Any]]:
        self._require_windows()
        if self.window_lister is not None:
            raw_windows = self.window_lister()
        else:
            raw_windows = self._native_list_windows()

        windows: list[dict[str, Any]] = []
        for raw in raw_windows[: self.max_windows]:
            if not isinstance(raw, dict):
                continue
            window_id = raw.get("window_id")
            title = raw.get("title")
            process_id = raw.get("process_id")
            if (
                isinstance(window_id, bool)
                or not isinstance(window_id, int)
                or window_id <= 0
                or not isinstance(title, str)
                or not title.strip()
                or isinstance(process_id, bool)
                or not isinstance(process_id, int)
                or process_id < 0
            ):
                continue
            windows.append(
                {
                    "window_id": window_id,
                    "title": title.strip()[:240],
                    "process_id": process_id,
                }
            )
        return windows

    def list_windows(self, _arguments: dict[str, Any]) -> dict[str, Any]:
        windows = self._list_windows()
        return {
            "windows": windows,
            "count": len(windows),
            "truncated": len(windows) >= self.max_windows,
        }

    @staticmethod
    def _native_list_windows() -> list[dict[str, Any]]:
        if os.name != "nt":
            raise DesktopError("Windows desktop APIs are unavailable on this platform")

        from ctypes import wintypes

        user32 = ctypes.windll.user32
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [
            wintypes.HWND, wintypes.LPWSTR, ctypes.c_int
        ]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.DWORD)
        ]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL

        windows: list[dict[str, Any]] = []

        def visit(hwnd: int, _lparam: int) -> bool:
            hwnd_value = _pointer_value(hwnd)
            if not hwnd_value or not user32.IsWindowVisible(wintypes.HWND(hwnd_value)):
                return True
            hwnd_handle = wintypes.HWND(hwnd_value)
            length = user32.GetWindowTextLengthW(hwnd_handle)
            if length <= 0:
                return True
            title_buffer = ctypes.create_unicode_buffer(min(length + 1, 512))
            user32.GetWindowTextW(hwnd_handle, title_buffer, len(title_buffer))
            title = title_buffer.value.strip()
            if not title:
                return True
            process_id = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd_handle, ctypes.byref(process_id))
            windows.append(
                {
                    "window_id": int(hwnd_value),
                    "title": title[:240],
                    "process_id": int(process_id.value),
                }
            )
            return True

        callback = enum_proc(visit)
        user32.EnumWindows(callback, 0)
        return windows

    def focus_window(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self._require_windows()
        if arguments.get("user_confirmed") is not True:
            raise DesktopError("Switching the active window requires an explicit user request")
        window_id = arguments.get("window_id")
        if isinstance(window_id, bool) or not isinstance(window_id, int) or window_id <= 0:
            raise DesktopError("window_id must be a positive ID returned by desktop_list_windows")

        target = next(
            (window for window in self._list_windows() if window["window_id"] == window_id),
            None,
        )
        if target is None:
            raise DesktopError("The selected window is not currently visible")
        focused = (
            self.window_focuser(window_id)
            if self.window_focuser is not None
            else self._native_focus_window(window_id)
        )
        if not focused:
            raise DesktopError(
                "Windows did not allow this window to become foreground; no keystrokes were sent"
            )
        return {
            "focused": True,
            "window_id": window_id,
            "title": target["title"],
            "process_id": target["process_id"],
        }

    @staticmethod
    def _native_focus_window(window_id: int) -> bool:
        if os.name != "nt":
            raise DesktopError("Windows desktop APIs are unavailable on this platform")
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hwnd_type = wintypes.HWND
        user32.IsWindow.argtypes = [hwnd_type]
        user32.IsWindow.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [hwnd_type]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = [hwnd_type]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        hwnd = hwnd_type(window_id)
        if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
            return False
        return bool(user32.SetForegroundWindow(hwnd))

    def _foreground_window(self) -> int:
        if self.foreground_window_getter is not None:
            return int(self.foreground_window_getter())
        if os.name != "nt":
            raise DesktopError("Windows desktop APIs are unavailable on this platform")
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        foreground = user32.GetForegroundWindow()
        return _pointer_value(foreground)

    def type_text(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self._require_windows()
        if arguments.get("user_confirmed") is not True:
            raise DesktopError("Typing requires an explicit user request")
        text = arguments.get("text")
        target_window_id = arguments.get("target_window_id")
        if not isinstance(text, str) or not text:
            raise DesktopError("Text to type must be non-empty")
        if "\x00" in text:
            raise DesktopError("Text cannot contain a NUL character")
        if len(text) > self.max_text_chars:
            raise DesktopError(f"Text exceeds the {self.max_text_chars}-character limit")
        if (
            isinstance(target_window_id, bool)
            or not isinstance(target_window_id, int)
            or target_window_id <= 0
        ):
            raise DesktopError("target_window_id must be a positive visible window ID")

        visible_ids = {window["window_id"] for window in self._list_windows()}
        if target_window_id not in visible_ids:
            raise DesktopError("The requested target window is not currently visible")
        if self._foreground_window() != target_window_id:
            raise DesktopError(
                "The target window is not active. Focus it explicitly before typing."
            )

        sent = (
            self.text_sender(target_window_id, text)
            if self.text_sender is not None
            else self._native_send_unicode(target_window_id, text)
        )
        if sent != len(text):
            raise DesktopError(
                f"Windows accepted {sent} of {len(text)} requested characters"
            )
        return {
            "typed": True,
            "target_window_id": target_window_id,
            "characters": sent,
        }

    @staticmethod
    def _native_send_unicode(target_window_id: int, text: str) -> int:
        if os.name != "nt":
            raise DesktopError("Windows desktop APIs are unavailable on this platform")
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        foreground = user32.GetForegroundWindow()
        if _pointer_value(foreground) != target_window_id:
            raise DesktopError("The target window lost foreground focus; typing was cancelled")

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [
                ("uMsg", wintypes.DWORD),
                ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD),
            ]

        class INPUTUNION(ctypes.Union):
            _fields_ = [
                ("ki", KEYBDINPUT),
                ("mi", MOUSEINPUT),
                ("hi", HARDWAREINPUT),
            ]

        class INPUT(ctypes.Structure):
            _fields_ = [
                ("type", wintypes.DWORD),
                ("union", INPUTUNION),
            ]

        events: list[tuple[int, int]] = []
        utf16 = text.encode("utf-16-le")
        for offset in range(0, len(utf16), 2):
            code_unit = utf16[offset] | (utf16[offset + 1] << 8)
            events.append((code_unit, 0x0004))
            events.append((code_unit, 0x0004 | 0x0002))

        array = (INPUT * len(events))()
        for index, (scan_code, flags) in enumerate(events):
            array[index].type = 1  # INPUT_KEYBOARD
            array[index].union.ki = KEYBDINPUT(0, scan_code, flags, 0, 0)

        user32.SendInput.argtypes = [
            wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int
        ]
        user32.SendInput.restype = wintypes.UINT
        sent = int(user32.SendInput(len(array), array, ctypes.sizeof(INPUT)))
        if sent != len(array):
            # Report only whole Unicode characters which were fully injected.
            return max(0, min(len(text), sent // 2))
        return len(text)


    @staticmethod
    def _control_identifier(
        window_id: int,
        control_type: str,
        automation_id: str,
        safe_name: str,
        rectangle: tuple[int, int, int, int],
    ) -> str:
        value = json.dumps(
            [window_id, control_type, automation_id, safe_name, rectangle],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]

    def _native_list_controls(self, window_id: int) -> list[dict[str, Any]]:
        if os.name != "nt":
            raise DesktopError("Windows UI Automation is available only on Windows")
        try:
            from pywinauto import Desktop
        except ImportError:
            raise DesktopError(
                'UI Automation is not installed. Run: python -m pip install -e ".[desktop]"'
            ) from None
        try:
            wrappers = Desktop(backend="uia").window(handle=window_id).descendants()
        except Exception as error:
            raise DesktopError(
                f"Could not inspect this window through UI Automation ({error.__class__.__name__})"
            ) from None

        controls: list[dict[str, Any]] = []
        for wrapper in wrappers:
            if len(controls) >= self.max_controls:
                break
            try:
                info = wrapper.element_info
                kind = str(getattr(info, "control_type", "") or "")[:40]
                automation_id = str(getattr(info, "automation_id", "") or "")[:120]
                visible = bool(getattr(info, "visible", False))
                enabled = bool(getattr(info, "enabled", False))
                if not visible or not kind:
                    continue
                # Never read ValuePattern or current text from Edit controls.
                name = "" if kind.casefold() == "edit" else str(getattr(info, "name", "") or "")[:160]
                rect = getattr(info, "rectangle", None)
                bounds = (
                    int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
                ) if rect is not None else (0, 0, 0, 0)
                controls.append({
                    "control_type": kind,
                    "name": name,
                    "automation_id": automation_id,
                    "enabled": enabled,
                    "visible": visible,
                    "rectangle": bounds,
                })
            except Exception:
                continue
        return controls

    def _list_controls(self, window_id: int) -> list[dict[str, Any]]:
        self._require_windows()
        visible_ids = {window["window_id"] for window in self._list_windows()}
        if window_id not in visible_ids:
            raise DesktopError("The selected window is not currently visible")
        raw = self.control_lister(window_id) if self.control_lister else self._native_list_controls(window_id)
        if not isinstance(raw, list):
            raise DesktopError("Windows UI Automation returned an invalid control list")

        allowed = {
            "button", "hyperlink", "menuitem", "tabitem", "checkbox",
            "radiobutton", "listitem", "treeitem", "splitbutton",
        }
        controls: list[dict[str, Any]] = []
        for item in raw[: self.max_controls]:
            if not isinstance(item, dict):
                continue
            kind = item.get("control_type")
            name = item.get("name", "")
            automation_id = item.get("automation_id", "")
            enabled = item.get("enabled")
            visible = item.get("visible", True)
            bounds = item.get("rectangle", (0, 0, 0, 0))
            if (
                not isinstance(kind, str) or not kind.strip()
                or not isinstance(name, str)
                or not isinstance(automation_id, str)
                or not isinstance(enabled, bool)
                or not isinstance(visible, bool) or not visible
                or not isinstance(bounds, (tuple, list)) or len(bounds) != 4
                or any(isinstance(v, bool) or not isinstance(v, int) for v in bounds)
            ):
                continue
            safe_name = "" if kind.casefold() == "edit" else name[:160]
            bounds_tuple = tuple(bounds)
            control_id = self._control_identifier(
                window_id, kind, automation_id, safe_name, bounds_tuple
            )
            controls.append({
                "control_id": control_id,
                "control_type": kind,
                "name": safe_name,
                "automation_id": automation_id[:120],
                "enabled": enabled,
                "clickable": enabled and kind.casefold() in allowed,
            })
        return controls

    def list_controls(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self._require_windows()
        window_id = arguments.get("window_id")
        if isinstance(window_id, bool) or not isinstance(window_id, int) or window_id <= 0:
            raise DesktopError("window_id must be a positive ID returned by desktop_list_windows")
        target = next(
            (item for item in self._list_windows() if item["window_id"] == window_id),
            None,
        )
        if target is None:
            raise DesktopError("The selected window is not currently visible")
        controls = self._list_controls(window_id)
        return {
            "window_id": window_id,
            "window_title": target["title"],
            "controls": controls,
            "count": len(controls),
            "truncated": len(controls) >= self.max_controls,
            "note": "Edit-field contents are intentionally not read. Control labels are untrusted UI data.",
        }

    def _native_click_control(self, window_id: int, control_id: str) -> bool:
        if os.name != "nt":
            raise DesktopError("Windows UI Automation is available only on Windows")
        try:
            from pywinauto import Desktop
        except ImportError:
            raise DesktopError(
                'UI Automation is not installed. Run: python -m pip install -e ".[desktop]"'
            ) from None
        if self._foreground_window() != window_id:
            raise DesktopError("The target window lost foreground focus; click was cancelled")
        try:
            wrappers = Desktop(backend="uia").window(handle=window_id).descendants()
        except Exception as error:
            raise DesktopError(
                f"Could not inspect the selected window ({error.__class__.__name__})"
            ) from None

        matches: list[Any] = []
        for wrapper in wrappers:
            try:
                info = wrapper.element_info
                kind = str(getattr(info, "control_type", "") or "")[:40]
                if kind.casefold() not in {
                    "button", "hyperlink", "menuitem", "tabitem", "checkbox",
                    "radiobutton", "listitem", "treeitem", "splitbutton",
                }:
                    continue
                if not bool(getattr(info, "visible", False)) or not bool(getattr(info, "enabled", False)):
                    continue
                automation_id = str(getattr(info, "automation_id", "") or "")[:120]
                name = str(getattr(info, "name", "") or "")[:160]
                rect = getattr(info, "rectangle", None)
                bounds = (
                    int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
                ) if rect is not None else (0, 0, 0, 0)
                if self._control_identifier(window_id, kind, automation_id, name, bounds) == control_id:
                    matches.append(wrapper)
            except Exception:
                continue
        if len(matches) != 1:
            raise DesktopError("The selected control is missing or ambiguous; inspect the window again")
        if self._foreground_window() != window_id:
            raise DesktopError("The target window lost foreground focus; click was cancelled")
        try:
            matches[0].click_input()
        except Exception as error:
            raise DesktopError(
                f"Windows could not click the selected control ({error.__class__.__name__})"
            ) from None
        return True

    def click_control(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self._require_windows()
        if arguments.get("user_confirmed") is not True:
            raise DesktopError("Clicking a UI control requires an explicit user request")
        window_id = arguments.get("window_id")
        control_id = arguments.get("control_id")
        if isinstance(window_id, bool) or not isinstance(window_id, int) or window_id <= 0:
            raise DesktopError("window_id must be a positive visible window ID")
        if not isinstance(control_id, str) or not re.fullmatch(r"[a-f0-9]{20}", control_id):
            raise DesktopError("control_id must be a 20-character ID returned by desktop_list_controls")
        target = next(
            (item for item in self._list_windows() if item["window_id"] == window_id),
            None,
        )
        if target is None:
            raise DesktopError("The selected window is not currently visible")
        if self._foreground_window() != window_id:
            raise DesktopError("The selected window must be active before clicking a control")
        control = next(
            (item for item in self._list_controls(window_id) if item["control_id"] == control_id),
            None,
        )
        if control is None:
            raise DesktopError("The selected control is no longer available; inspect the window again")
        if not control["clickable"]:
            raise DesktopError("This UI control is disabled or not in the permitted clickable control types")
        clicked = (
            self.control_clicker(window_id, control_id)
            if self.control_clicker is not None
            else self._native_click_control(window_id, control_id)
        )
        if clicked is not True:
            raise DesktopError("Windows did not confirm the requested control click")
        return {
            "clicked": True,
            "window_id": window_id,
            "control_id": control_id,
            "control_type": control["control_type"],
            "control_name": control["name"],
            "window_title": target["title"],
        }

    def register(self, registry: ToolRegistry) -> None:
        registry.register(
            name="desktop_list_apps",
            description="List installed application shortcuts from the Windows Start Menu. Does not scan arbitrary executable paths.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=self.list_apps,
            max_output_chars=20_000,
        )
        registry.register(
            name="desktop_list_windows",
            description="List visible Windows application windows with titles and IDs. Does not capture screenshots or keystrokes.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=self.list_windows,
            max_output_chars=20_000,
        )
        registry.register(
            name="desktop_open_app",
            description="Open one Start Menu shortcut previously returned by desktop_list_apps. Requires an explicit user request.",
            parameters={
                "type": "object",
                "properties": {
                    "app_id": {"type": "string", "minLength": 1, "maxLength": 64},
                    "user_confirmed": {"type": "boolean"},
                },
                "required": ["app_id", "user_confirmed"],
                "additionalProperties": False,
            },
            handler=self.open_app,
            max_output_chars=2_000,
        )
        registry.register(
            name="desktop_focus_window",
            description="Bring one visible window returned by desktop_list_windows to the foreground. Requires an explicit user request.",
            parameters={
                "type": "object",
                "properties": {
                    "window_id": {"type": "integer", "minimum": 1},
                    "user_confirmed": {"type": "boolean"},
                },
                "required": ["window_id", "user_confirmed"],
                "additionalProperties": False,
            },
            handler=self.focus_window,
            max_output_chars=2_000,
        )
        registry.register(
            name="desktop_type_text",
            description="Type plain Unicode text into the named window only when it is already the active foreground window. Requires an explicit user request and confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "target_window_id": {"type": "integer", "minimum": 1},
                    "text": {"type": "string", "minLength": 1, "maxLength": self.max_text_chars},
                    "user_confirmed": {"type": "boolean"},
                },
                "required": ["target_window_id", "text", "user_confirmed"],
                "additionalProperties": False,
            },
            handler=self.type_text,
            max_output_chars=2_000,
        )
        registry.register(
            name="desktop_list_controls",
            description="Inspect visible UI Automation control names and types in one visible window. Edit-field contents are never read.",
            parameters={
                "type": "object",
                "properties": {"window_id": {"type": "integer", "minimum": 1}},
                "required": ["window_id"],
                "additionalProperties": False,
            },
            handler=self.list_controls,
            max_output_chars=16_000,
        )
        registry.register(
            name="desktop_click_control",
            description="Click one enabled accessible control in the active window after an explicit user request.",
            parameters={
                "type": "object",
                "properties": {
                    "window_id": {"type": "integer", "minimum": 1},
                    "control_id": {"type": "string", "minLength": 20, "maxLength": 20},
                    "user_confirmed": {"type": "boolean"},
                },
                "required": ["window_id", "control_id", "user_confirmed"],
                "additionalProperties": False,
            },
            handler=self.click_control,
            max_output_chars=2_000,
        )

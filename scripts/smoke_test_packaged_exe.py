"""Launch the packaged Windows EXE and close its real Tkinter window."""

from __future__ import annotations

import argparse
import ctypes
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from ctypes import wintypes


IMAGE_FILE_MACHINE_AMD64 = 0x8664
WM_CLOSE = 0x0010


def verify_pe_x64(path: Path) -> None:
    with path.open("rb") as source:
        if source.read(2) != b"MZ":
            raise AssertionError("The packaged output does not have a Windows PE header.")
        source.seek(0x3C)
        offset_raw = source.read(4)
        if len(offset_raw) != 4:
            raise AssertionError("The EXE has a truncated DOS header.")
        pe_offset = struct.unpack("<I", offset_raw)[0]
        source.seek(pe_offset)
        if source.read(4) != b"PE\0\0":
            raise AssertionError("The EXE has no valid PE signature.")
        machine_raw = source.read(2)
        if len(machine_raw) != 2:
            raise AssertionError("The EXE has a truncated PE header.")
        machine = struct.unpack("<H", machine_raw)[0]

    if machine != IMAGE_FILE_MACHINE_AMD64:
        raise AssertionError(
            f"Expected an x64 Windows executable, got PE machine 0x{machine:04X}."
        )


def find_windows_for_process(process_id: int) -> list[int]:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    windows: list[int] = []

    callback_type = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HWND,
        wintypes.LPARAM,
    )
    enum_windows = user32.EnumWindows
    enum_windows.argtypes = [callback_type, wintypes.LPARAM]
    enum_windows.restype = wintypes.BOOL
    get_window_pid = user32.GetWindowThreadProcessId
    get_window_pid.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    get_window_pid.restype = wintypes.DWORD
    is_window_visible = user32.IsWindowVisible
    is_window_visible.argtypes = [wintypes.HWND]
    is_window_visible.restype = wintypes.BOOL
    get_window_text_length = user32.GetWindowTextLengthW
    get_window_text_length.argtypes = [wintypes.HWND]
    get_window_text_length.restype = ctypes.c_int
    get_window_text = user32.GetWindowTextW
    get_window_text.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    get_window_text.restype = ctypes.c_int

    @callback_type
    def callback(hwnd: int, _lparam: int) -> bool:
        owner = wintypes.DWORD()
        get_window_pid(hwnd, ctypes.byref(owner))
        if owner.value != process_id or not is_window_visible(hwnd):
            return True

        title_length = get_window_text_length(hwnd)
        title_buffer = ctypes.create_unicode_buffer(title_length + 1)
        get_window_text(hwnd, title_buffer, len(title_buffer))
        title = title_buffer.value.strip()
        if title == "JARVIS | Рабочее пространство":
            windows.append(hwnd)
        return True

    if not enum_windows(callback, 0):
        error = ctypes.get_last_error()
        if error:
            raise ctypes.WinError(error)
    return windows


def close_window(hwnd: int) -> None:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    post_message = user32.PostMessageW
    post_message.argtypes = [
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    ]
    post_message.restype = wintypes.BOOL
    if not post_message(hwnd, WM_CLOSE, 0, 0):
        raise ctypes.WinError(ctypes.get_last_error())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--startup-timeout", type=float, default=30.0)
    args = parser.parse_args()

    exe = args.exe.resolve()
    if not exe.is_file():
        raise FileNotFoundError(f"Packaged EXE not found: {exe}")
    verify_pe_x64(exe)

    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")

    with tempfile.TemporaryFile(mode="w+b") as error_log:
        process = subprocess.Popen(
            [str(exe), "--url", "http://127.0.0.1:1"],
            cwd=str(exe.parent),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=error_log,
        )

        try:
            deadline = time.monotonic() + args.startup_timeout
            windows: list[int] = []
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    error_log.seek(0)
                    detail = error_log.read(12000).decode("utf-8", errors="replace")
                    raise AssertionError(
                        "Jarvis.exe exited before its desktop window appeared; "
                        f"exit code={process.returncode}.\n{detail}"
                    )
                windows = find_windows_for_process(process.pid)
                if windows:
                    break
                time.sleep(0.1)

            if not windows:
                error_log.seek(0)
                detail = error_log.read(12000).decode("utf-8", errors="replace")
                raise AssertionError(
                    "Jarvis.exe did not create a visible desktop window within "
                    f"{args.startup_timeout:.1f} seconds.\n{detail}"
                )

            close_window(windows[0])
            try:
                return_code = process.wait(timeout=20.0)
            except subprocess.TimeoutExpired as error:
                raise AssertionError(
                    "Jarvis.exe did not exit after WM_CLOSE was sent to its window."
                ) from error

            if return_code != 0:
                error_log.seek(0)
                detail = error_log.read(12000).decode("utf-8", errors="replace")
                raise AssertionError(
                    f"Jarvis.exe returned exit code {return_code} after closing.\n{detail}"
                )

            print(
                "Packaged x64 Jarvis.exe started, created its Tkinter window "
                "and closed cleanly."
            )
            return 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())

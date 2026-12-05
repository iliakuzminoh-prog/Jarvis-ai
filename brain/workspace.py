"""A guarded local coding workspace for Jarvis.

Paths are confined to one configured root. Writes require explicit approval and
an expected SHA-256 for replacements. Test profiles are fixed, shell execution
is disabled, and running tests requires an explicit confirmation. This is not a
full OS sandbox: test code can still access resources available to the user.
"""
from __future__ import annotations

import difflib
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any


_MAX_TEXT_BYTES = 2 * 1024 * 1024
_MAX_READ_BYTES = 1024 * 1024
_MAX_LIST_FILES = 500
_MAX_RUN_SECONDS = 120
_EXCLUDED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache"}
_SENSITIVE_NAMES = {".env", ".npmrc", ".pypirc", ".git-credentials", "credentials.json", "secrets.json", "id_rsa", "id_ed25519"}
_SENSITIVE_SUFFIXES = {".key", ".pem", ".p12", ".pfx", ".kdbx"}
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _is_sensitive_name(value: str) -> bool:
    name = value.casefold()
    return (
        name in _SENSITIVE_NAMES
        or name.startswith(".env.")
        or name.startswith("credentials.")
        or name.startswith("secrets.")
        or Path(name).suffix in _SENSITIVE_SUFFIXES
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class WorkspaceAgent:
    """Read, preview, write and verify code only inside a dedicated workspace."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)

    def _relative_path(self, value: str) -> PurePosixPath:
        if not isinstance(value, str) or not value.strip() or len(value) > 512:
            raise ValueError("path must be a short non-empty relative path")
        normalized = value.replace("\\", "/")
        pure = PurePosixPath(normalized)
        if pure.is_absolute() or _DRIVE_RE.match(normalized):
            raise ValueError("absolute paths are not allowed")
        if any(part in {"", ".", ".."} for part in pure.parts):
            raise ValueError("path traversal is not allowed")
        if any(part.casefold() in _EXCLUDED_DIRS for part in pure.parts):
            raise ValueError("this workspace path is excluded")
        if any(part.startswith(".jarvis") for part in pure.parts):
            raise ValueError("Jarvis internal files are reserved")
        if _is_sensitive_name(pure.name):
            raise ValueError("credential and private-key files are excluded from the coding workspace")
        return pure

    def _resolve(self, value: str, *, must_exist: bool) -> Path:
        pure = self._relative_path(value)
        current = self.root
        for part in pure.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError("symbolic links are not allowed in the coding workspace")
        resolved = current.resolve(strict=must_exist)
        if not resolved.is_relative_to(self.root):
            raise ValueError("workspace path escapes the configured root")
        if must_exist and not resolved.is_file():
            raise ValueError("workspace path must identify a regular file")
        return resolved

    @staticmethod
    def _read_bytes(path: Path) -> bytes:
        size = path.stat().st_size
        if size > _MAX_READ_BYTES:
            raise ValueError("file exceeds the 1 MiB read limit")
        data = path.read_bytes()
        if b"\x00" in data:
            raise ValueError("binary files are not supported by the text workspace API")
        return data

    def list_files(self, *, relative_dir: str = "", limit: int = _MAX_LIST_FILES) -> list[dict[str, Any]]:
        if not isinstance(relative_dir, str):
            raise ValueError("relative_dir must be text")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= _MAX_LIST_FILES:
            raise ValueError("limit must be between 1 and 500")
        if relative_dir.strip():
            pure = self._relative_path(relative_dir)
            directory = self.root.joinpath(*pure.parts)
            current = self.root
            for part in pure.parts:
                current = current / part
                if current.is_symlink():
                    raise ValueError("symbolic links are not allowed in the coding workspace")
            directory = directory.resolve(strict=True)
            if not directory.is_relative_to(self.root) or not directory.is_dir():
                raise ValueError("list path must identify a directory inside the workspace")
        else:
            directory = self.root
        results: list[dict[str, Any]] = []
        for current_root, dirs, filenames in os.walk(directory, followlinks=False):
            dirs[:] = [
                name for name in dirs
                if name.casefold() not in _EXCLUDED_DIRS
                and not (Path(current_root) / name).is_symlink()
            ]
            for name in sorted(filenames):
                path = Path(current_root) / name
                if path.is_symlink() or _is_sensitive_name(name):
                    continue
                try:
                    relative = path.relative_to(self.root).as_posix()
                    stat = path.stat()
                    if stat.st_size > _MAX_READ_BYTES:
                        file_kind = "large"
                    else:
                        file_kind = path.suffix.casefold().lstrip(".") or "text"
                except OSError:
                    continue
                results.append({
                    "path": relative,
                    "size_bytes": stat.st_size,
                    "kind": file_kind,
                    "modified_at": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime)
                    ),
                })
                if len(results) >= limit:
                    return results
        return results

    def read_file(self, relative_path: str) -> dict[str, Any]:
        path = self._resolve(relative_path, must_exist=True)
        raw = self._read_bytes(path)
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError("workspace text files must use UTF-8 encoding") from error
        return {
            "path": path.relative_to(self.root).as_posix(),
            "content": content,
            "size_bytes": len(raw),
            "sha256": _sha256_bytes(raw),
        }

    def preview_write(self, relative_path: str, content: str) -> dict[str, Any]:
        if not isinstance(content, str):
            raise ValueError("content must be text")
        if "\x00" in content:
            raise ValueError("binary-like text with NUL characters is not supported")
        encoded = content.encode("utf-8")
        if len(encoded) > _MAX_TEXT_BYTES:
            raise ValueError("new file content exceeds the 2 MiB limit")
        path = self._resolve(relative_path, must_exist=False)
        old_content = ""
        current_hash = None
        if path.exists():
            if not path.is_file():
                raise ValueError("write destination must be a regular file")
            raw = self._read_bytes(path)
            current_hash = _sha256_bytes(raw)
            try:
                old_content = raw.decode("utf-8-sig")
            except UnicodeDecodeError as error:
                raise ValueError("cannot replace a non-UTF-8 file") from error
        diff = "".join(difflib.unified_diff(
            old_content.splitlines(keepends=True),
            content.splitlines(keepends=True),
            fromfile="current/" + relative_path,
            tofile="proposed/" + relative_path,
        ))
        return {
            "path": path.relative_to(self.root).as_posix(),
            "exists": path.exists(),
            "current_sha256": current_hash,
            "proposed_sha256": _sha256_bytes(encoded),
            "diff": diff[:40_000],
            "changed": old_content != content,
        }

    def write_file(
        self,
        relative_path: str,
        content: str,
        *,
        expected_sha256: str | None = None,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        if confirmed is not True:
            raise PermissionError("Workspace writes require explicit user confirmation")
        preview = self.preview_write(relative_path, content)
        if not preview["changed"]:
            return {**preview, "written": False, "reason": "unchanged"}
        if preview["exists"]:
            if not isinstance(expected_sha256, str) or not expected_sha256:
                raise ValueError("replacing a file requires its current expected_sha256")
            if expected_sha256 != preview["current_sha256"]:
                raise RuntimeError("file changed since preview; refresh the diff before writing")
        elif expected_sha256 is not None:
            raise ValueError("expected_sha256 must be omitted when creating a new file")

        destination = self._resolve(relative_path, must_exist=False)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Re-check all parents after creation to reject a symlink introduced
        # between validation and directory creation.
        self._resolve(relative_path, must_exist=False)
        fd, temporary_name = tempfile.mkstemp(
            prefix=".jarvis-write-", suffix=".tmp", dir=destination.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "wb") as target:
                target.write(content.encode("utf-8"))
                target.flush()
                os.fsync(target.fileno())
            if destination.exists() and not preview["exists"]:
                raise RuntimeError("destination appeared after preview; retry safely")
            if preview["exists"]:
                latest = self._read_bytes(destination)
                if _sha256_bytes(latest) != expected_sha256:
                    raise RuntimeError("file changed while preparing the write; refresh the diff")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

        raw = destination.read_bytes()
        return {
            "path": destination.relative_to(self.root).as_posix(),
            "written": True,
            "size_bytes": len(raw),
            "sha256": _sha256_bytes(raw),
            "previous_sha256": preview["current_sha256"],
        }

    def delete_file(
        self,
        relative_path: str,
        *,
        expected_sha256: str,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        """Delete one regular workspace file after confirmation and hash verification."""
        if confirmed is not True:
            raise PermissionError("Workspace deletion requires explicit user confirmation")
        if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
            raise ValueError("expected_sha256 must be a SHA-256 hex digest")
        path = self._resolve(relative_path, must_exist=True)
        raw = self._read_bytes(path)
        current_hash = _sha256_bytes(raw)
        if current_hash != expected_sha256:
            raise RuntimeError("file changed since preview; refresh before deleting")
        path.unlink()
        return {
            "path": path.relative_to(self.root).as_posix(),
            "deleted": True,
            "previous_sha256": current_hash,
        }

    def run_check(
        self,
        profile: str,
        *,
        confirmed: bool = False,
        timeout_seconds: int = 60,
    ) -> dict[str, Any]:
        if confirmed is not True:
            raise PermissionError("Running project checks requires explicit user confirmation")
        if not isinstance(timeout_seconds, int) or isinstance(timeout_seconds, bool):
            raise ValueError("timeout_seconds must be an integer")
        if not 1 <= timeout_seconds <= _MAX_RUN_SECONDS:
            raise ValueError(f"timeout_seconds must be between 1 and {_MAX_RUN_SECONDS}")

        if profile == "python-compileall":
            command = [
                sys.executable, "-m", "compileall", "-q",
                "-x", r"(^|[\\/])(\.git|\.venv|venv|node_modules|__pycache__)([\\/]|$)",
                str(self.root),
            ]
        elif profile == "python-pytest":
            if not any((self.root / name).is_file() for name in ("pyproject.toml", "pytest.ini", "setup.cfg")):
                raise ValueError("python-pytest requires a pyproject.toml, pytest.ini or setup.cfg")
            command = [sys.executable, "-m", "pytest", "-q"]
        else:
            raise ValueError("unsupported check profile; choose python-compileall or python-pytest")

        allowed_env_names = (
            "PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME",
            "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMFILES",
            "PROGRAMFILES(X86)", "PATHEXT", "COMSPEC",
        )
        environment = {
            key: value for key, value in os.environ.items()
            if key.upper() in allowed_env_names
        }
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=self.root,
                env=environment,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
            return_code = completed.returncode
            stdout = completed.stdout
            stderr = completed.stderr
            timed_out = False
        except subprocess.TimeoutExpired as error:
            return_code = None
            stdout = error.stdout or ""
            stderr = error.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            timed_out = True

        return {
            "profile": profile,
            "command": command,
            "cwd": ".",
            "return_code": return_code,
            "passed": return_code == 0 and not timed_out,
            "timed_out": timed_out,
            "duration_seconds": round(time.monotonic() - started, 3),
            "stdout": str(stdout)[-20_000:],
            "stderr": str(stderr)[-20_000:],
            "shell_used": False,
            "warning": (
                "Tests execute project code with the current user's OS permissions. "
                "This workspace runner is not an OS sandbox."
            ),
        }

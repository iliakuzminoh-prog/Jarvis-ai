"""Filesystem tools restricted to one explicit Jarvis workspace directory."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .agent import ToolRegistry


class WorkspaceViolation(ValueError):
    """An attempted operation escaped or violated the workspace policy."""


class WorkspaceTools:
    """Registers bounded list/read/write/search operations inside a workspace.

    These tools do not execute files or shell commands. Build and test execution
    must use a separate isolated runner with its own resource and network limits.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        max_file_bytes: int = 1_000_000,
        max_list_items: int = 300,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if not 1_024 <= max_file_bytes <= 10_000_000:
            raise ValueError("max_file_bytes must be between 1024 and 10000000")
        if not 1 <= max_list_items <= 2_000:
            raise ValueError("max_list_items must be between 1 and 2000")
        self.max_file_bytes = max_file_bytes
        self.max_list_items = max_list_items
        self.max_directories = 2_000
        self.max_search_files = 2_000

    def _resolve(self, relative_path: str) -> Path:
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise WorkspaceViolation("A non-empty relative path is required")
        supplied = Path(relative_path)
        if supplied.is_absolute() or any(part == ".." for part in supplied.parts):
            raise WorkspaceViolation("Absolute paths and parent-directory traversal are forbidden")
        target = (self.root / supplied).resolve()
        try:
            target.relative_to(self.root)
        except ValueError:
            raise WorkspaceViolation("The requested path escapes the Jarvis workspace") from None
        return target

    def list_files(self, arguments: dict[str, Any]) -> dict[str, Any]:
        directory = self._resolve(arguments.get("directory", "."))
        if not directory.is_dir():
            raise WorkspaceViolation("The requested directory does not exist")
        items: list[dict[str, Any]] = []
        directories_seen = 0
        for current, dirs, files in os.walk(directory, followlinks=False):
            directories_seen += 1
            dirs[:] = [
                name for name in dirs
                if not (Path(current) / name).is_symlink()
            ]
            if directories_seen > self.max_directories:
                return {"files": items, "truncated": True}
            for name in sorted(files):
                path = Path(current) / name
                if path.is_symlink():
                    continue
                try:
                    relative = path.relative_to(self.root).as_posix()
                    stat = path.stat()
                except OSError:
                    continue
                items.append({"path": relative, "size_bytes": stat.st_size})
                if len(items) >= self.max_list_items:
                    return {"files": items, "truncated": True}
        return {"files": items, "truncated": False}

    def read_file(self, arguments: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve(arguments["path"])
        if not path.is_file() or path.is_symlink():
            raise WorkspaceViolation("The requested path is not a regular file")
        size = path.stat().st_size
        if size > self.max_file_bytes:
            raise WorkspaceViolation(
                f"File is {size} bytes; the read limit is {self.max_file_bytes} bytes"
            )
        data = path.read_bytes()
        if b"\x00" in data:
            raise WorkspaceViolation("Binary files cannot be read as text")
        try:
            content = data.decode("utf-8")
        except UnicodeDecodeError:
            raise WorkspaceViolation("File is not valid UTF-8 text") from None
        return {"path": path.relative_to(self.root).as_posix(), "content": content}

    def write_file(self, arguments: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve(arguments["path"])
        content = arguments["content"]
        overwrite = arguments.get("overwrite", False)
        if len(content.encode("utf-8")) > self.max_file_bytes:
            raise WorkspaceViolation(
                f"Content exceeds the {self.max_file_bytes} byte write limit"
            )
        if path.exists() and not overwrite:
            raise WorkspaceViolation("File already exists; set overwrite=true to replace it")
        if path.exists() and (path.is_dir() or path.is_symlink()):
            raise WorkspaceViolation("Only regular files may be replaced")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Re-resolve after parent creation to catch symlink insertion/races as far as
        # a portable pathlib implementation permits.
        path = self._resolve(arguments["path"])
        if path.exists() and not overwrite:
            raise WorkspaceViolation("File appeared during write; refusing to overwrite it")
        temporary = path.with_name(path.name + ".jarvis-tmp")
        try:
            with temporary.open("x", encoding="utf-8", newline="") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            if path.exists() and not overwrite:
                raise WorkspaceViolation("File appeared during write; refusing to overwrite it")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return {
            "path": path.relative_to(self.root).as_posix(),
            "bytes_written": path.stat().st_size,
            "overwritten": bool(overwrite),
        }

    def search_text(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = arguments["query"]
        if not query:
            raise WorkspaceViolation("Search query cannot be empty")
        directory = self._resolve(arguments.get("directory", "."))
        if not directory.is_dir():
            raise WorkspaceViolation("The requested directory does not exist")
        case_sensitive = arguments.get("case_sensitive", False)
        needle = query if case_sensitive else query.casefold()
        matches: list[dict[str, Any]] = []
        examined = 0
        directories_seen = 0
        for current, dirs, files in os.walk(directory, followlinks=False):
            directories_seen += 1
            dirs[:] = [
                name for name in dirs
                if not (Path(current) / name).is_symlink()
            ]
            if directories_seen > self.max_directories:
                return {"matches": matches, "files_examined": examined, "truncated": True}
            for name in sorted(files):
                path = Path(current) / name
                if path.is_symlink() or path.stat().st_size > self.max_file_bytes:
                    continue
                examined += 1
                if examined > self.max_search_files:
                    return {"matches": matches, "files_examined": examined - 1, "truncated": True}
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                haystack = text if case_sensitive else text.casefold()
                offset = 0
                while len(matches) < 100:
                    position = haystack.find(needle, offset)
                    if position < 0:
                        break
                    relative = path.relative_to(self.root).as_posix()
                    line = text.count("\n", 0, position) + 1
                    matches.append({"path": relative, "line": line})
                    offset = position + max(1, len(needle))
                if len(matches) >= 100:
                    return {"matches": matches, "files_examined": examined, "truncated": True}
        return {"matches": matches, "files_examined": examined, "truncated": False}



    def atomic_write_bytes(
        self,
        relative_path: str,
        data: bytes,
        *,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Atomically write a bounded binary artifact inside the workspace."""
        if not isinstance(data, bytes):
            raise TypeError("Binary artifact data must be bytes")
        if len(data) > self.max_file_bytes * 20:
            raise WorkspaceViolation(
                f"Artifact exceeds the {self.max_file_bytes * 20} byte binary write limit"
            )

        target = self._resolve(relative_path)
        if target.exists() and not overwrite:
            raise WorkspaceViolation(
                "File already exists; set overwrite=true to replace it"
            )
        if target.exists() and (target.is_dir() or target.is_symlink()):
            raise WorkspaceViolation("Only regular files may be replaced")

        target.parent.mkdir(parents=True, exist_ok=True)
        target = self._resolve(relative_path)
        if target.exists() and not overwrite:
            raise WorkspaceViolation(
                "File appeared during write; refusing to overwrite it"
            )
        if target.exists() and (target.is_dir() or target.is_symlink()):
            raise WorkspaceViolation("Only regular files may be replaced")

        import tempfile

        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".jarvis-tmp",
            dir=target.parent,
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if target.exists() and not overwrite:
                raise WorkspaceViolation(
                    "File appeared during write; refusing to overwrite it"
                )
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

        return {
            "path": target.relative_to(self.root).as_posix(),
            "bytes_written": len(data),
            "overwritten": bool(overwrite),
        }

    def register(self, registry: ToolRegistry) -> None:
        registry.register(
            name="workspace_list_files",
            description="List regular files inside the Jarvis workspace. Does not follow symlinks.",
            parameters={
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "maxLength": 1_000},
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=self.list_files,
        )
        registry.register(
            name="workspace_read_file",
            description="Read a UTF-8 text file inside the Jarvis workspace. Binary and oversized files are rejected.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "minLength": 1, "maxLength": 1_000}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=self.read_file,
        )
        registry.register(
            name="workspace_write_file",
            description="Create or explicitly replace a UTF-8 text file inside the Jarvis workspace. Parent folders are created as needed.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                    "content": {"type": "string", "maxLength": self.max_file_bytes},
                    "overwrite": {"type": "boolean"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=self.write_file,
        )
        registry.register(
            name="workspace_search_text",
            description="Search UTF-8 text files inside the Jarvis workspace and return matching file paths and line numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": 1_000},
                    "directory": {"type": "string", "maxLength": 1_000},
                    "case_sensitive": {"type": "boolean"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=self.search_text,
        )

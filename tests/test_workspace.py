from __future__ import annotations

import json

import pytest

from brain.agent import ToolRegistry
from brain.workspace import WorkspaceTools, WorkspaceViolation


def test_workspace_tools_write_read_list_and_search(tmp_path):
    workspace = WorkspaceTools(tmp_path / "workspace")
    registry = ToolRegistry()
    workspace.register(registry)

    written = registry.execute(
        "workspace_write_file",
        {"path": "src/example.txt", "content": "Jarvis can inspect this file.\n"},
    )
    assert written.ok
    assert written.data["bytes_written"] > 0

    read = registry.execute("workspace_read_file", {"path": "src/example.txt"})
    assert read.ok
    assert read.data["content"] == "Jarvis can inspect this file.\n"

    listed = registry.execute("workspace_list_files", {"directory": "."})
    assert listed.ok
    assert listed.data["files"][0]["path"] == "src/example.txt"

    searched = registry.execute(
        "workspace_search_text",
        {"query": "inspect", "directory": "src"},
    )
    assert searched.ok
    assert searched.data["matches"] == [{"path": "src/example.txt", "line": 1}]


def test_workspace_prevents_parent_traversal_and_absolute_paths(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("must remain untouched", encoding="utf-8")
    workspace = WorkspaceTools(tmp_path / "workspace")

    with pytest.raises(WorkspaceViolation, match="parent-directory traversal"):
        workspace._resolve("../outside.txt")
    with pytest.raises(WorkspaceViolation, match="Absolute paths"):
        workspace._resolve(str(outside))


def test_workspace_prevents_symlink_escape(tmp_path):
    workspace_root = tmp_path / "workspace"
    external = tmp_path / "external"
    external.mkdir()
    (external / "secret.txt").write_text("private", encoding="utf-8")
    workspace = WorkspaceTools(workspace_root)
    link = workspace_root / "external-link"
    try:
        link.symlink_to(external, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is not supported on this platform")

    with pytest.raises(WorkspaceViolation, match="escapes"):
        workspace._resolve("external-link/secret.txt")


def test_workspace_requires_explicit_overwrite(tmp_path):
    workspace = WorkspaceTools(tmp_path / "workspace")
    first = workspace.write_file({"path": "note.txt", "content": "first"})
    assert first["overwritten"] is False

    with pytest.raises(WorkspaceViolation, match="set overwrite=true"):
        workspace.write_file({"path": "note.txt", "content": "second"})

    updated = workspace.write_file(
        {"path": "note.txt", "content": "second", "overwrite": True}
    )
    assert updated["overwritten"] is True
    assert (workspace.root / "note.txt").read_text(encoding="utf-8") == "second"


def test_workspace_rejects_binary_and_oversized_files(tmp_path):
    workspace = WorkspaceTools(tmp_path / "workspace", max_file_bytes=1_024)
    (workspace.root / "binary.dat").write_bytes(b"abc\x00def")
    (workspace.root / "large.txt").write_bytes(b"x" * 1_025)

    with pytest.raises(WorkspaceViolation, match="Binary files"):
        workspace.read_file({"path": "binary.dat"})
    with pytest.raises(WorkspaceViolation, match="read limit"):
        workspace.read_file({"path": "large.txt"})


def test_workspace_rejects_non_utf8_text(tmp_path):
    workspace = WorkspaceTools(tmp_path / "workspace")
    (workspace.root / "not-utf8.txt").write_bytes(b"\xff\xfe")
    with pytest.raises(WorkspaceViolation, match="UTF-8"):
        workspace.read_file({"path": "not-utf8.txt"})


def test_workspace_registered_schemas_reject_unknown_fields(tmp_path):
    registry = ToolRegistry()
    WorkspaceTools(tmp_path / "workspace").register(registry)
    result = registry.execute(
        "workspace_write_file",
        {"path": "x.txt", "content": "hello", "run": True},
    )
    assert not result.ok
    assert "Unexpected argument" in (result.error or "")


def test_workspace_search_has_a_hard_file_scan_limit(tmp_path):
    workspace = WorkspaceTools(tmp_path / "workspace")
    workspace.max_search_files = 1
    (workspace.root / "a.txt").write_text("nothing here", encoding="utf-8")
    (workspace.root / "b.txt").write_text("nothing here either", encoding="utf-8")

    result = workspace.search_text({"query": "not-present"})
    assert result["truncated"] is True
    assert result["files_examined"] == 1
    assert result["matches"] == []

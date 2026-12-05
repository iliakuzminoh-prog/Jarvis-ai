from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from brain.workspace import WorkspaceAgent


def test_workspace_lists_reads_and_hashes_only_files_inside_root(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "main.py").write_text("print('hello')\n", encoding="utf-8")
    agent = WorkspaceAgent(root)

    files = agent.list_files()

    assert files[0]["path"] == "main.py"
    read = agent.read_file("main.py")
    assert read["content"] == "print('hello')\n"
    assert read["sha256"] == hashlib.sha256(b"print('hello')\n").hexdigest()


@pytest.mark.parametrize("value", ["../outside.txt", "/etc/passwd", "C:\\Windows\\win.ini"])
def test_workspace_rejects_paths_outside_root(tmp_path: Path, value: str) -> None:
    agent = WorkspaceAgent(tmp_path / "project")
    with pytest.raises(ValueError):
        agent.read_file(value)


def test_workspace_write_requires_confirmation_and_expected_hash(tmp_path: Path) -> None:
    agent = WorkspaceAgent(tmp_path / "project")
    preview = agent.preview_write("src/main.py", "print('safe')\n")

    assert preview["exists"] is False
    with pytest.raises(PermissionError, match="explicit"):
        agent.write_file("src/main.py", "print('safe')\n")
    written = agent.write_file(
        "src/main.py",
        "print('safe')\n",
        confirmed=True,
    )
    assert written["written"] is True

    next_preview = agent.preview_write("src/main.py", "print('updated')\n")
    with pytest.raises(ValueError, match="expected_sha256"):
        agent.write_file(
            "src/main.py",
            "print('updated')\n",
            confirmed=True,
        )
    with pytest.raises(RuntimeError, match="changed since preview"):
        agent.write_file(
            "src/main.py",
            "print('updated')\n",
            expected_sha256="wrong",
            confirmed=True,
        )
    updated = agent.write_file(
        "src/main.py",
        "print('updated')\n",
        expected_sha256=next_preview["current_sha256"],
        confirmed=True,
    )
    assert updated["written"] is True
    assert (agent.root / "src/main.py").read_text(encoding="utf-8") == "print('updated')\n"


def test_workspace_rejects_symlink_reads_and_excluded_directories(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("private", encoding="utf-8")
    try:
        (root / "linked.py").symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation is not supported on this runner")
    agent = WorkspaceAgent(root)

    with pytest.raises(ValueError, match="symbolic links"):
        agent.read_file("linked.py")
    with pytest.raises(ValueError, match="excluded"):
        agent.read_file(".git/config")


def test_workspace_listing_hides_environment_and_private_key_files(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "main.py").write_text("value = 1\n", encoding="utf-8")
    (root / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    (root / ".env.local").write_text("TOKEN=secret\n", encoding="utf-8")
    (root / "credentials.json").write_text("{}\n", encoding="utf-8")
    (root / "id_ed25519").write_text("private", encoding="utf-8")
    files = WorkspaceAgent(root).list_files()
    assert [item["path"] for item in files] == ["main.py"]


def test_workspace_blocks_environment_and_private_key_files(tmp_path: Path) -> None:
    agent = WorkspaceAgent(tmp_path / "project")
    with pytest.raises(ValueError, match="credential and private-key"):
        agent.read_file(".env")
    with pytest.raises(ValueError, match="credential and private-key"):
        agent.preview_write("secrets/id_rsa", "not a key")


def test_workspace_delete_requires_confirmation_and_matching_hash(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    target = root / "main.py"
    target.write_text("value = 42\n", encoding="utf-8")
    agent = WorkspaceAgent(root)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()

    with pytest.raises(PermissionError, match="explicit"):
        agent.delete_file("main.py", expected_sha256=digest, confirmed=False)
    with pytest.raises(RuntimeError, match="changed since preview"):
        agent.delete_file("main.py", expected_sha256="0" * 64, confirmed=True)
    result = agent.delete_file("main.py", expected_sha256=digest, confirmed=True)
    assert result["deleted"] is True
    assert target.exists() is False


def test_workspace_write_rejects_nul_bytes(tmp_path: Path) -> None:
    agent = WorkspaceAgent(tmp_path / "project")
    with pytest.raises(ValueError, match="NUL"):
        agent.preview_write("main.py", "print('x')\x00")


def test_workspace_requires_explicit_confirmation_to_run_code(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    agent = WorkspaceAgent(root)
    with pytest.raises(PermissionError, match="explicit"):
        agent.run_check("python-compileall", confirmed=False)
    with pytest.raises(ValueError, match="unsupported check profile"):
        agent.run_check("shell", confirmed=True)


def test_workspace_compileall_runs_with_no_shell_and_is_bounded(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "main.py").write_text("value = 42\n", encoding="utf-8")
    result = WorkspaceAgent(root).run_check(
        "python-compileall",
        confirmed=True,
        timeout_seconds=30,
    )
    assert result["passed"] is True
    assert result["shell_used"] is False
    assert result["timed_out"] is False
    assert "not an OS sandbox" in result["warning"]

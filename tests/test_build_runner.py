from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from brain.agent import ToolRegistry
from brain.build_runner import BuildRunnerError, ContainerBuildTools
from brain.workspace import WorkspaceTools, WorkspaceViolation


def make_project(tmp_path: Path, name="demo"):
    root = tmp_path / "workspace"
    workspace = WorkspaceTools(root)
    project = root / name
    project.mkdir(parents=True)
    (project / "Demo.csproj").write_text(
        '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><TargetFramework>net8.0</TargetFramework></PropertyGroup></Project>',
        encoding="utf-8",
    )
    (project / "Program.cs").write_text("Console.WriteLine(\"Hello\");", encoding="utf-8")
    (project / ".git").mkdir()
    (project / ".git" / "secret.txt").write_text("ignored", encoding="utf-8")
    (project / "bin").mkdir()
    (project / "bin" / "old.exe").write_bytes(b"old")
    return workspace, project


def make_tools(workspace, **kwargs):
    return ContainerBuildTools(
        workspace,
        enabled=True,
        dotnet_image="local/dotnet-sdk:8",
        android_image="local/android-sdk:latest",
        **kwargs,
    )


def success_run(**kwargs):
    output = kwargs["output"]
    staged = kwargs["staged_project"]
    command = kwargs["command"]
    if command[0] == "dotnet":
        assert command[1] == "publish"
        assert not (staged / ".git").exists()
        assert not (staged / "bin").exists()
        (output / "Demo.exe").write_bytes(b"fake self-contained executable")
    elif command[0] == "gradle":
        apk = staged / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
        apk.parent.mkdir(parents=True, exist_ok=True)
        apk.write_bytes(b"fake signed debug apk")
    return {
        "exit_code": 0,
        "timed_out": False,
        "log_limit_hit": False,
        "duration_seconds": 1.25,
        "log_bytes": 17,
        "log_text": "BUILD SUCCESSFUL\n",
    }


def test_build_tools_are_not_registered_without_explicit_server_enablement(tmp_path, monkeypatch):
    workspace = WorkspaceTools(tmp_path / "workspace")
    tools = ContainerBuildTools(
        workspace,
        enabled=False,
        dotnet_image="local/dotnet-sdk:8",
        android_image="local/android-sdk:latest",
    )
    registry = ToolRegistry()
    assert tools.register(registry) is False
    assert registry.names() == ()


def test_build_tools_register_only_when_runtime_and_images_are_configured(tmp_path, monkeypatch):
    workspace = WorkspaceTools(tmp_path / "workspace")
    tools = make_tools(workspace)
    registry = ToolRegistry()
    with patch("shutil.which", return_value="/usr/bin/docker"):
        assert tools.register(registry) is True
    assert set(registry.names()) == {
        "build_dotnet_windows_exe",
        "build_android_debug_apk",
        "run_dotnet_tests",
        "run_android_unit_tests",
    }


def test_builds_real_windows_exe_report_from_dotnet_project_snapshot(tmp_path, monkeypatch):
    workspace, project = make_project(tmp_path)
    tools = make_tools(workspace)
    observed = []

    def fake_run(**kwargs):
        observed.append(kwargs)
        return success_run(**kwargs)

    monkeypatch.setattr(tools, "_run_container", fake_run)
    result = tools.build_dotnet_windows_exe(
        {
            "project_path": "demo",
            "output_path": "build-results/dotnet-demo",
        }
    )

    exe = workspace.root / "build-results" / "dotnet-demo" / "Demo.exe"
    assert result["success"] is True
    assert result["target"] == "windows-x64-dotnet-single-file"
    assert len(result["artifacts"]) == 1
    assert result["artifacts"][0]["path"].endswith("Demo.exe")
    assert result["artifacts"][0]["sha256"] == hashlib.sha256(exe.read_bytes()).hexdigest()
    assert exe.read_bytes() == b"fake self-contained executable"
    assert len(observed) == 1
    assert observed[0]["allow_network"] is False
    assert observed[0]["command"][0:2] == ["dotnet", "publish"]
    assert "--self-contained" in observed[0]["command"]
    assert "win-x64" in observed[0]["command"]
    assert (workspace.root / result["build_log"]).read_text(encoding="utf-8") == "BUILD SUCCESSFUL\n"
    report = json.loads((workspace.root / result["build_report"]).read_text(encoding="utf-8"))
    assert report["success"] is True
    # Original source is not modified by the container build.
    assert (project / "Program.cs").is_file()
    assert (project / "bin" / "old.exe").is_file()


def test_builds_android_debug_apk_and_copies_it_to_workspace_results(tmp_path, monkeypatch):
    workspace = WorkspaceTools(tmp_path / "workspace")
    project = workspace.root / "android-app"
    (project / "app" / "src" / "main").mkdir(parents=True)
    (project / "settings.gradle").write_text("rootProject.name='Demo'", encoding="utf-8")
    (project / "build.gradle").write_text("plugins {}", encoding="utf-8")
    (project / "app" / "src" / "main" / "AndroidManifest.xml").write_text(
        '<manifest xmlns:android="http://schemas.android.com/apk/res/android"><application /></manifest>',
        encoding="utf-8",
    )
    tools = make_tools(workspace)
    observed = []
    monkeypatch.setattr(
        tools,
        "_run_container",
        lambda **kwargs: (observed.append(kwargs) or success_run(**kwargs)),
    )

    result = tools.build_android_debug_apk(
        {
            "project_path": "android-app",
            "output_path": "build-results/android-demo",
        }
    )
    apk = workspace.root / "build-results" / "android-demo" / "app-debug.apk"
    assert result["success"] is True
    assert result["target"] == "android-debug-apk"
    assert apk.read_bytes() == b"fake signed debug apk"
    assert result["artifacts"][0]["sha256"] == hashlib.sha256(apk.read_bytes()).hexdigest()
    assert observed[0]["command"] == ["gradle", "--no-daemon", "--offline", "assembleDebug"]
    assert result["network_enabled"] is False


def test_build_network_requires_explicit_server_side_permission(tmp_path, monkeypatch):
    workspace, _project = make_project(tmp_path)
    tools = make_tools(workspace)
    monkeypatch.delenv("JARVIS_ALLOW_BUILD_NETWORK", raising=False)
    with pytest.raises(BuildRunnerError, match="JARVIS_ALLOW_BUILD_NETWORK"):
        tools.build_dotnet_windows_exe(
            {
                "project_path": "demo",
                "output_path": "build-results/network",
                "allow_network": True,
            }
        )
    assert not (workspace.root / "build-results" / "network").exists()


def test_build_rejects_path_traversal_and_workspace_root(tmp_path):
    workspace, _project = make_project(tmp_path)
    tools = make_tools(workspace)
    with pytest.raises(WorkspaceViolation, match="parent-directory traversal"):
        tools.build_dotnet_windows_exe(
            {"project_path": "../outside", "output_path": "build-results/outside"}
        )
    with pytest.raises(BuildRunnerError, match="workspace root"):
        tools.build_dotnet_windows_exe(
            {"project_path": ".", "output_path": "build-results/root"}
        )


def test_build_rejects_symlinks_in_untrusted_source_projects(tmp_path):
    workspace, project = make_project(tmp_path)
    external = tmp_path / "external"
    external.mkdir()
    (external / "outside.cs").write_text("private", encoding="utf-8")
    try:
        (project / "external-link").symlink_to(external, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is not supported on this platform")

    tools = make_tools(workspace)
    with pytest.raises(BuildRunnerError, match="symbolic-link directory"):
        tools.build_dotnet_windows_exe(
            {"project_path": "demo", "output_path": "build-results/symlink"}
        )


def test_build_rejects_ambiguous_dotnet_projects_and_unsafe_project_file(tmp_path):
    workspace, project = make_project(tmp_path)
    (project / "Other.csproj").write_text("<Project />", encoding="utf-8")
    tools = make_tools(workspace)
    with pytest.raises(BuildRunnerError, match="More than one .csproj"):
        tools.build_dotnet_windows_exe(
            {"project_path": "demo", "output_path": "build-results/ambiguous"}
        )
    with pytest.raises(BuildRunnerError, match="inside the project"):
        tools.build_dotnet_windows_exe(
            {
                "project_path": "demo",
                "project_file": "../outside.csproj",
                "output_path": "build-results/unsafe-project",
            }
        )


def test_output_symlinks_created_by_build_scripts_are_removed_without_following(tmp_path, monkeypatch):
    workspace, _project = make_project(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("must remain untouched", encoding="utf-8")
    tools = make_tools(workspace)

    def fake_run(**kwargs):
        output = kwargs["output"]
        (output / "Demo.exe").write_bytes(b"binary")
        (output / "evil-link").symlink_to(outside)
        return success_run(**kwargs)

    monkeypatch.setattr(tools, "_run_container", fake_run)
    result = tools.build_dotnet_windows_exe(
        {
            "project_path": "demo",
            "output_path": "build-results/symlink-cleanup",
        }
    )
    assert result["success"] is True
    assert not (workspace.root / "build-results" / "symlink-cleanup" / "evil-link").exists()
    assert outside.read_text(encoding="utf-8") == "must remain untouched"


def test_container_invocation_has_no_shell_no_network_and_resource_limits(tmp_path, monkeypatch):
    workspace = WorkspaceTools(tmp_path / "workspace")
    tools = make_tools(workspace)
    staged = workspace.root / "stage"
    output = workspace.root / "output"
    staging_root = workspace.root / "temp"
    staged.mkdir()
    output.mkdir()
    staging_root.mkdir()
    captured = {}

    class FakeProcess:
        def __init__(self, command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs
            kwargs["stdout"].write(b"Container build completed\n")
            kwargs["stdout"].flush()
            self.returncode = 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr("subprocess.Popen", FakeProcess)
    result = tools._run_container(
        image="local/dotnet-sdk:8",
        staged_project=staged,
        output=output,
        staging_root=staging_root,
        command=["dotnet", "publish", "/workspace/project/Demo.csproj"],
        allow_network=False,
        timeout_seconds=60,
    )
    command = captured["command"]
    kwargs = captured["kwargs"]
    assert kwargs["shell"] is False
    assert command[command.index("--network") + 1] == "none"
    assert "--read-only" in command
    assert "--pull=never" in command
    assert "--cap-drop=ALL" in command
    assert "no-new-privileges" in command
    assert "--privileged" not in command
    assert result["exit_code"] == 0
    assert "Container build completed" in result["log_text"]


def test_container_timeout_and_log_limit_are_bounded(tmp_path, monkeypatch):
    workspace = WorkspaceTools(tmp_path / "workspace")
    tools = ContainerBuildTools(
        workspace,
        enabled=True,
        dotnet_image="local/dotnet-sdk:8",
        max_log_bytes=64_000,
    )
    staged = workspace.root / "stage"
    output = workspace.root / "output"
    staging_root = workspace.root / "temp"
    staged.mkdir(parents=True)
    output.mkdir()
    staging_root.mkdir()
    stopped = []

    class StuckProcess:
        def __init__(self, _command, **kwargs):
            kwargs["stdout"].write(b"x" * 65_000)
            kwargs["stdout"].flush()
            self.returncode = None

        def poll(self):
            return None

        def terminate(self):
            self.returncode = -15

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr("subprocess.Popen", StuckProcess)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    monkeypatch.setattr(
        "subprocess.run",
        lambda command, **kwargs: (stopped.append(command) or subprocess.CompletedProcess(command, 0)),
    )

    result = tools._run_container(
        image="local/dotnet-sdk:8",
        staged_project=staged,
        output=output,
        staging_root=staging_root,
        command=["dotnet", "publish"],
        allow_network=False,
        timeout_seconds=60,
    )
    assert result["log_limit_hit"] is True
    assert stopped
    assert stopped[0][1] == "stop"


def test_build_rejects_output_directory_inside_project(tmp_path):
    workspace, _project = make_project(tmp_path)
    tools = make_tools(workspace)
    with pytest.raises(BuildRunnerError, match="inside the source project"):
        tools.build_dotnet_windows_exe(
            {"project_path": "demo", "output_path": "demo/build-results"}
        )


def test_container_output_quota_detects_fast_completed_build(tmp_path, monkeypatch):
    workspace = WorkspaceTools(tmp_path / "workspace")
    tools = ContainerBuildTools(
        workspace,
        enabled=True,
        dotnet_image="local/dotnet-sdk:8",
        max_output_bytes=1_024,
    )
    staged = workspace.root / "stage"
    output = workspace.root / "output"
    staging_root = workspace.root / "temp"
    staged.mkdir()
    output.mkdir()
    staging_root.mkdir()

    class FastBuild:
        def __init__(self, _command, **kwargs):
            (output / "oversized-output.bin").write_bytes(b"x" * 1_500)
            kwargs["stdout"].write(b"Build ended quickly\n")
            kwargs["stdout"].flush()
            self.returncode = 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr("subprocess.Popen", FastBuild)
    monkeypatch.setattr(
        "subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0),
    )
    result = tools._run_container(
        image="local/dotnet-sdk:8",
        staged_project=staged,
        output=output,
        staging_root=staging_root,
        command=["dotnet", "publish"],
        allow_network=False,
        timeout_seconds=60,
    )
    assert result["exit_code"] == 0
    assert result["output_limit_hit"] is True


def test_dotnet_publish_enables_cross_targeting_for_windows_desktop(tmp_path, monkeypatch):
    workspace, _project = make_project(tmp_path)
    tools = make_tools(workspace)
    seen = []

    def fake_run(**kwargs):
        seen.append(kwargs["command"])
        return success_run(**kwargs)

    monkeypatch.setattr(tools, "_run_container", fake_run)
    result = tools.build_dotnet_windows_exe(
        {
            "project_path": "demo",
            "output_path": "build-results/cross-target",
        }
    )
    assert result["success"] is True
    assert "-p:EnableWindowsTargeting=true" in seen[0]


def test_invalid_dotnet_preflight_removes_empty_output_directory(tmp_path):
    workspace = WorkspaceTools(tmp_path / "workspace")
    project = workspace.root / "no-project"
    project.mkdir(parents=True)
    (project / "readme.txt").write_text("no csproj here", encoding="utf-8")
    tools = make_tools(workspace)

    with pytest.raises(BuildRunnerError, match="No .csproj"):
        tools.build_dotnet_windows_exe(
            {
                "project_path": "no-project",
                "output_path": "build-results/invalid-dotnet",
            }
        )
    assert not (workspace.root / "build-results" / "invalid-dotnet").exists()
    assert not any((workspace.root / ".jarvis-build-tmp").iterdir())


def test_invalid_android_preflight_removes_empty_output_directory(tmp_path):
    workspace = WorkspaceTools(tmp_path / "workspace")
    project = workspace.root / "not-android"
    project.mkdir(parents=True)
    (project / "readme.txt").write_text("not an Android project", encoding="utf-8")
    tools = make_tools(workspace)

    with pytest.raises(BuildRunnerError, match="Android project must contain"):
        tools.build_android_debug_apk(
            {
                "project_path": "not-android",
                "output_path": "build-results/invalid-android",
            }
        )
    assert not (workspace.root / "build-results" / "invalid-android").exists()
    assert not any((workspace.root / ".jarvis-build-tmp").iterdir())


def test_container_output_quota_stops_the_container_runtime(tmp_path, monkeypatch):
    workspace = WorkspaceTools(tmp_path / "workspace")
    tools = ContainerBuildTools(
        workspace,
        enabled=True,
        dotnet_image="local/dotnet-sdk:8",
        max_output_bytes=1_024,
    )
    staged = workspace.root / "stage"
    output = workspace.root / "output"
    staging_root = workspace.root / "temp"
    staged.mkdir()
    output.mkdir()
    staging_root.mkdir()
    stopped = []

    class FastBuild:
        def __init__(self, _command, **kwargs):
            (output / "oversized.bin").write_bytes(b"x" * 2_000)
            kwargs["stdout"].write(b"done\n")
            kwargs["stdout"].flush()
            self.returncode = 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr("subprocess.Popen", FastBuild)
    monkeypatch.setattr(
        "subprocess.run",
        lambda command, **kwargs: (
            stopped.append(command) or subprocess.CompletedProcess(command, 0)
        ),
    )
    result = tools._run_container(
        image="local/dotnet-sdk:8",
        staged_project=staged,
        output=output,
        staging_root=staging_root,
        command=["dotnet", "publish"],
        allow_network=False,
        timeout_seconds=60,
    )
    assert result["output_limit_hit"] is True
    assert stopped and stopped[0][1] == "stop"



def test_run_dotnet_tests_executes_only_fixed_test_command(tmp_path, monkeypatch):
    workspace, _project = make_project(tmp_path)
    tools = make_tools(workspace)
    seen = []

    def fake_run(**kwargs):
        seen.append(kwargs["command"])
        return {
            "exit_code": 0,
            "timed_out": False,
            "log_limit_hit": False,
            "output_limit_hit": False,
            "duration_seconds": 2.5,
            "log_bytes": 64,
            "log_text": "Passed: 12, Failed: 0\n",
        }

    monkeypatch.setattr(tools, "_run_container", fake_run)
    result = tools.run_dotnet_tests(
        {
            "project_path": "demo",
            "output_path": "test-results/dotnet",
        }
    )
    assert result["success"] is True
    assert result["target"] == "dotnet-release-tests"
    assert seen[0][0:2] == ["dotnet", "test"]
    assert "--configuration" in seen[0]
    assert "-p:EnableWindowsTargeting=true" in seen[0]
    assert "--no-restore" not in seen[0]
    assert "shell" not in seen[0]
    assert (workspace.root / result["build_log"]).read_text(encoding="utf-8").startswith("Passed")


def test_run_android_unit_tests_executes_fixed_gradle_test_task_offline(tmp_path, monkeypatch):
    workspace = WorkspaceTools(tmp_path / "workspace")
    project = workspace.root / "android-app"
    (project / "app" / "src" / "main").mkdir(parents=True)
    (project / "settings.gradle").write_text("rootProject.name='Demo'", encoding="utf-8")
    (project / "app" / "build.gradle").write_text("plugins {}", encoding="utf-8")
    (project / "app" / "src" / "main" / "AndroidManifest.xml").write_text(
        '<manifest xmlns:android="http://schemas.android.com/apk/res/android"><application /></manifest>',
        encoding="utf-8",
    )
    tools = make_tools(workspace)
    seen = []

    def fake_run(**kwargs):
        seen.append(kwargs["command"])
        return {
            "exit_code": 0,
            "timed_out": False,
            "log_limit_hit": False,
            "output_limit_hit": False,
            "duration_seconds": 2.0,
            "log_bytes": 32,
            "log_text": "BUILD SUCCESSFUL\n",
        }

    monkeypatch.setattr(tools, "_run_container", fake_run)
    result = tools.run_android_unit_tests(
        {
            "project_path": "android-app",
            "output_path": "test-results/android",
        }
    )
    assert result["success"] is True
    assert result["target"] == "android-debug-unit-tests"
    assert seen[0] == ["gradle", "--no-daemon", "--offline", "testDebugUnitTest"]


def test_test_runner_failure_returns_failed_report_and_log(tmp_path, monkeypatch):
    workspace, _project = make_project(tmp_path)
    tools = make_tools(workspace)
    monkeypatch.setattr(
        tools,
        "_run_container",
        lambda **_kwargs: {
            "exit_code": 1,
            "timed_out": False,
            "log_limit_hit": False,
            "output_limit_hit": False,
            "duration_seconds": 1.0,
            "log_bytes": 30,
            "log_text": "Tests failed: assertion mismatch\n",
        },
    )
    result = tools.run_dotnet_tests(
        {
            "project_path": "demo",
            "output_path": "test-results/failed",
        }
    )
    assert result["success"] is False
    assert result["exit_code"] == 1
    assert "assertion mismatch" in (
        workspace.root / result["build_log"]
    ).read_text(encoding="utf-8")


def test_test_runner_requires_server_network_permission(tmp_path, monkeypatch):
    workspace, _project = make_project(tmp_path)
    tools = make_tools(workspace)
    monkeypatch.delenv("JARVIS_ALLOW_BUILD_NETWORK", raising=False)
    with pytest.raises(BuildRunnerError, match="JARVIS_ALLOW_BUILD_NETWORK"):
        tools.run_dotnet_tests(
            {
                "project_path": "demo",
                "output_path": "test-results/network",
                "allow_network": True,
            }
        )
    assert not (workspace.root / "test-results" / "network").exists()

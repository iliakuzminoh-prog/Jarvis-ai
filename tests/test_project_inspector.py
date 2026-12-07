from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.project_inspector import ProjectInspector


def test_inspector_detects_python_node_dotnet_android_and_manifest_metadata(
    tmp_path: Path,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()

    (root / "pyproject.toml").write_text(
        '[project]\nname = "jarvis-sample"\ndependencies = ["pytest", "requests"]\n'
        '[build-system]\nbuild-backend = "setuptools.build_meta"\n',
        encoding="utf-8",
    )
    (root / "package.json").write_text(
        json.dumps({
            "name": "desktop-ui",
            "scripts": {"build": "vite build", "test": "vitest"},
        }),
        encoding="utf-8",
    )
    (root / "global.json").write_text(
        '{"sdk":{"version":"8.0.404"}}\n',
        encoding="utf-8",
    )
    (root / "App.csproj").write_text(
        "<Project><PropertyGroup><TargetFramework>net8.0</TargetFramework>"
        "<AssemblyName>SampleApp</AssemblyName></PropertyGroup></Project>",
        encoding="utf-8",
    )
    (root / "settings.gradle.kts").write_text(
        'rootProject.name = "sample-android"\n',
        encoding="utf-8",
    )
    (root / "app").mkdir()
    (root / "app" / "build.gradle.kts").write_text(
        'plugins { id("com.android.application") }\n',
        encoding="utf-8",
    )
    (root / "app" / "src" / "main").mkdir(parents=True)
    (root / "app" / "src" / "main" / "AndroidManifest.xml").write_text(
        "<manifest package='org.example.app' />\n",
        encoding="utf-8",
    )

    result = ProjectInspector(root).inspect(probe_toolchains=False)

    languages = {item["language"] for item in result["projects"]}
    assert {"python", "Node.js", ".NET", "Android / Gradle"} <= languages
    android_projects = [
        item for item in result["projects"] if item["language"] == "Android / Gradle"
    ]
    assert len(android_projects) == 1
    assert android_projects[0]["root"] == "."
    assert set(android_projects[0]["markers"]) >= {
        "settings.gradle.kts", "app/build.gradle.kts"
    }
    python_project = next(item for item in result["projects"] if item["language"] == "python")
    assert python_project["details"]["package_name"] == "jarvis-sample"
    assert python_project["details"]["declared_dependencies"] == 2
    dotnet_project = next(item for item in result["projects"] if item["language"] == ".NET")
    assert dotnet_project["details"]["targetFramework"] == "net8.0"
    assert dotnet_project["details"]["dotnet_sdk_pin"] == "8.0.404"
    assert result["executed_project_code"] is False
    assert [item["tool"] for item in result["toolchains"]] == ["python"]


def test_inspector_rejects_path_traversal_and_symlink_directories(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "pyproject.toml").write_text("[project]\nname='outside'\n", encoding="utf-8")
    (root / "linked").symlink_to(outside, target_is_directory=True)

    inspector = ProjectInspector(root)
    with pytest.raises(ValueError, match="traversal"):
        inspector.inspect(relative_dir="../outside", probe_toolchains=False)
    with pytest.raises(ValueError, match="symbolic links"):
        inspector.inspect(relative_dir="linked", probe_toolchains=False)


def test_inspector_never_reads_sensitive_files_or_excluded_directories(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / ".env").write_text("API_KEY=never-read-this", encoding="utf-8")
    (root / "credentials.json").write_text('{"token":"never-read-this"}', encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname='visible'\n", encoding="utf-8")
    hidden = root / ".git"
    hidden.mkdir()
    (hidden / "config").write_text("private", encoding="utf-8")

    result = ProjectInspector(root).inspect(probe_toolchains=False)

    assert result["omitted_sensitive_files"] == 2
    assert result["scanned_files"] == 1
    assert result["projects"][0]["details"]["package_name"] == "visible"


def test_inspector_reports_malformed_manifest_instead_of_crashing(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project\nname = 'broken'\n", encoding="utf-8")

    result = ProjectInspector(root).inspect(probe_toolchains=False)

    warnings = result["projects"][0]["details"]["manifest_parse_warnings"]
    assert warnings
    assert "pyproject.toml" in warnings[0]


def test_inspector_scan_limit_is_explicit_and_never_claims_full_coverage(
    tmp_path: Path,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    for index in range(5):
        (root / f"file-{index}.txt").write_text("sample", encoding="utf-8")

    result = ProjectInspector(root, max_scan_files=3).inspect(probe_toolchains=False)

    assert result["scanned_files"] == 3
    assert result["truncated"] is True
    assert any("stopped at the configured limit" in item for item in result["limitations"])


def test_toolchain_probe_uses_fixed_arguments_and_never_runs_in_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='sample'\n", encoding="utf-8")
    calls: list[dict[str, object]] = []

    monkeypatch.setattr("brain.project_inspector.shutil.which", lambda name: "/usr/bin/" + name)

    def fake_run(command, **kwargs):
        calls.append({"command": command, **kwargs})
        return SimpleNamespace(stdout="Tool version 1.2\n", stderr="", returncode=0)

    monkeypatch.setattr("brain.project_inspector.subprocess.run", fake_run)
    result = ProjectInspector(root).inspect(probe_toolchains=True)

    assert result["toolchains"]
    assert all(call["shell"] is False for call in calls)
    assert all(Path(str(call["cwd"])) == Path.home() for call in calls)
    fixed_arguments = {("--version",), ("-version",), ("version",)}
    assert all(tuple(call["command"][1:]) in fixed_arguments for call in calls)
    assert all(Path(str(call["cwd"])) != root for call in calls)


def test_inspector_does_not_probe_project_tools_when_disabled(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='sample'\n", encoding="utf-8")
    result = ProjectInspector(root).inspect(probe_toolchains=False)
    assert [item["tool"] for item in result["toolchains"]] == ["python"]
    assert result["checks"][0]["profile"] == "python-compileall"

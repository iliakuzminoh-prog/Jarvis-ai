"""Read-only project and toolchain discovery for Jarvis.

Inspection never imports or executes code from the inspected project. It walks a
single configured workspace root, skips links and sensitive files, parses only
bounded declarative manifests, and probes installed toolchains with fixed
version arguments outside the project directory.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from typing import Any


MAX_SCAN_FILES = 12_000
MAX_MANIFEST_BYTES = 128 * 1024
MAX_SCAN_FILE_BYTES = 2 * 1024 * 1024
_EXCLUDED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".gradle", "build", "dist", "target", "bin", "obj", ".idea",
}
_SENSITIVE_NAMES = {
    ".env", ".npmrc", ".pypirc", ".git-credentials", "credentials.json",
    "secrets.json", "id_rsa", "id_ed25519", "keystore.properties",
}
_SENSITIVE_SUFFIXES = {".key", ".pem", ".p12", ".pfx", ".jks", ".keystore"}
_DRIVE_RE = re.compile(r"^[A-Za-z]:")

_TOOL_SPECS: dict[str, tuple[str, ...]] = {
    "python": ("--version",),
    "dotnet": ("--version",),
    "msbuild": ("-version",),
    "java": ("-version",),
    "javac": ("-version",),
    "gradle": ("--version",),
    "mvn": ("-version",),
    "node": ("--version",),
    "npm": ("--version",),
    "pnpm": ("--version",),
    "yarn": ("--version",),
    "cargo": ("--version",),
    "rustc": ("--version",),
    "go": ("version",),
    "cmake": ("--version",),
    "ninja": ("--version",),
    "adb": ("version",),
    "sdkmanager": ("--version",),
}


def _is_sensitive_name(name: str) -> bool:
    folded = name.casefold()
    return (
        folded in _SENSITIVE_NAMES
        or folded.startswith(".env.")
        or folded.startswith("credentials.")
        or folded.startswith("secrets.")
        or Path(folded).suffix in _SENSITIVE_SUFFIXES
    )


def _relative_display(path: str) -> str:
    return path if path else "."


class ProjectInspector:
    """Inspect project manifests and installed toolchains without running builds."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        max_scan_files: int = MAX_SCAN_FILES,
        probe_timeout_seconds: float = 1.0,
    ) -> None:
        self.root = Path(workspace_root).expanduser().resolve()
        if not self.root.exists() or not self.root.is_dir():
            raise NotADirectoryError(self.root)
        if isinstance(max_scan_files, bool) or not isinstance(max_scan_files, int):
            raise ValueError("max_scan_files must be an integer")
        if not 1 <= max_scan_files <= MAX_SCAN_FILES:
            raise ValueError(f"max_scan_files must be between 1 and {MAX_SCAN_FILES}")
        if isinstance(probe_timeout_seconds, bool) or not isinstance(
            probe_timeout_seconds, (int, float)
        ):
            raise ValueError("probe_timeout_seconds must be a number")
        if not 0.5 <= float(probe_timeout_seconds) <= 10.0:
            raise ValueError("probe_timeout_seconds must be between 0.5 and 10 seconds")
        self.max_scan_files = max_scan_files
        self.probe_timeout_seconds = float(probe_timeout_seconds)

    def _resolve_directory(self, relative_dir: str) -> Path:
        if not isinstance(relative_dir, str) or len(relative_dir) > 512:
            raise ValueError("relative_dir must be text no longer than 512 characters")
        value = relative_dir.strip().replace("\\", "/")
        if not value or value == ".":
            return self.root
        pure = PurePosixPath(value)
        if pure.is_absolute() or _DRIVE_RE.match(value):
            raise ValueError("absolute project paths are not allowed")
        if any(part in {"", ".", ".."} for part in value.split("/")):
            raise ValueError("project path traversal is not allowed")
        current = self.root
        for part in pure.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError("symbolic links are not allowed in project inspection")
        resolved = current.resolve(strict=True)
        if not resolved.is_relative_to(self.root) or not resolved.is_dir():
            raise ValueError("project directory must stay inside the configured workspace")
        return resolved

    @staticmethod
    def _read_manifest(path: Path) -> str | None:
        try:
            if path.is_symlink() or not path.is_file():
                return None
            if path.stat().st_size > MAX_MANIFEST_BYTES:
                return None
            return path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            return None

    def _scan(self, base: Path) -> dict[str, Any]:
        files: list[dict[str, Any]] = []
        markers: dict[str, list[str]] = {}
        omitted_sensitive = 0
        skipped_links = 0
        scanned = 0
        total_bytes = 0
        truncated = False

        for current_root, dirs, names in os.walk(base, topdown=True, followlinks=False):
            current_path = Path(current_root)
            dirs[:] = sorted(
                name for name in dirs
                if name.casefold() not in _EXCLUDED_DIRS
                and not (current_path / name).is_symlink()
            )
            for name in sorted(names):
                path = current_path / name
                if path.is_symlink():
                    skipped_links += 1
                    continue
                if _is_sensitive_name(name):
                    omitted_sensitive += 1
                    continue
                try:
                    stat = path.stat()
                    if not path.is_file():
                        continue
                    relative = path.relative_to(base).as_posix()
                except OSError:
                    continue

                scanned += 1
                total_bytes += stat.st_size
                if scanned > self.max_scan_files:
                    truncated = True
                    break

                suffix = path.suffix.casefold()
                folded = name.casefold()
                categories: list[str] = []
                if folded in {
                    "pyproject.toml", "setup.py", "setup.cfg",
                    "requirements.txt", "pytest.ini", "tox.ini",
                }:
                    categories.append("python")
                if folded == "global.json" or suffix in {".sln", ".slnx", ".csproj", ".fsproj", ".vbproj"}:
                    categories.append("dotnet")
                if folded in {
                    "settings.gradle", "settings.gradle.kts", "build.gradle",
                    "build.gradle.kts", "gradlew", "gradlew.bat",
                }:
                    categories.append("gradle")
                if folded == "androidmanifest.xml":
                    categories.append("android")
                if folded == "package.json":
                    categories.append("node")
                if folded == "cargo.toml":
                    categories.append("rust")
                if folded == "go.mod":
                    categories.append("go")
                if folded == "pom.xml":
                    categories.append("maven")
                if folded == "cmakelists.txt":
                    categories.append("cmake")
                for category in categories:
                    markers.setdefault(category, []).append(relative)

                if stat.st_size <= MAX_SCAN_FILE_BYTES:
                    files.append({
                        "path": relative,
                        "size_bytes": stat.st_size,
                        "kind": suffix.lstrip(".") or "text",
                    })
            if truncated:
                break

        return {
            "files": files,
            "markers": markers,
            "scanned_files": min(scanned, self.max_scan_files),
            "total_bytes": total_bytes,
            "truncated": truncated,
            "omitted_sensitive_files": omitted_sensitive,
            "skipped_symbolic_links": skipped_links,
        }

    @staticmethod
    def _project_roots(markers: dict[str, list[str]]) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, str], set[str]] = {}

        def add(language: str, marker: str, root: str | None = None) -> None:
            marker_path = PurePosixPath(marker)
            relative_root = root if root is not None else marker_path.parent.as_posix()
            if relative_root == ".":
                relative_root = ""
            grouped.setdefault((language, relative_root), set()).add(marker)

        for marker in markers.get("python", []):
            add("python", marker)
        for marker in markers.get("dotnet", []):
            add(".NET", marker)
        for marker in markers.get("node", []):
            add("Node.js", marker)
        for marker in markers.get("rust", []):
            add("Rust", marker)
        for marker in markers.get("go", []):
            add("Go", marker)
        for marker in markers.get("maven", []):
            add("Java / Maven", marker)
        for marker in markers.get("cmake", []):
            add("C / C++ / CMake", marker)

        gradle_markers = markers.get("gradle", [])
        android_markers = markers.get("android", [])
        gradle_roots = {
            PurePosixPath(path).parent.as_posix()
            for path in gradle_markers
            if PurePosixPath(path).name.casefold().startswith("settings.gradle")
        }
        if not gradle_roots:
            gradle_roots = {
                PurePosixPath(path).parent.as_posix()
                for path in gradle_markers
                if PurePosixPath(path).name.casefold().startswith("build.gradle")
            }
        for marker in gradle_markers:
            marker_path = PurePosixPath(marker)
            root = marker_path.parent.as_posix()
            matching = [
                candidate for candidate in gradle_roots
                if candidate in {"", "."}
                or root == candidate
                or root.startswith(candidate.rstrip("/") + "/")
            ]
            if matching:
                root = max(matching, key=len)
            is_android = any(
                path.startswith(root.rstrip("/") + "/")
                or (root == "." and "/" in path)
                for path in android_markers
            )
            add("Android / Gradle" if is_android else "Gradle / JVM", marker, root)

        for marker in android_markers:
            if not gradle_markers:
                manifest_dir = PurePosixPath(marker).parent
                root = manifest_dir
                for _ in range(3):
                    root = root.parent
                add("Android (manifest detected)", marker, root.as_posix())

        projects: list[dict[str, Any]] = []
        for (language, root), project_markers in sorted(grouped.items()):
            ordered = sorted(project_markers)
            projects.append({
                "language": language,
                "root": _relative_display(root),
                "markers": ordered[:30],
                "marker_count": len(ordered),
            })
        return projects

    def _manifest_details(self, base: Path, project: dict[str, Any]) -> dict[str, Any]:
        root_value = project["root"]
        project_root = base if root_value == "." else base.joinpath(*PurePosixPath(root_value).parts)
        details: dict[str, Any] = {}
        for marker in project["markers"]:
            candidate = base.joinpath(*PurePosixPath(marker).parts)
            content = self._read_manifest(candidate)
            if content is None:
                continue
            name = candidate.name.casefold()
            try:
                if name == "pyproject.toml":
                    parsed = tomllib.loads(content)
                    metadata = parsed.get("project", {})
                    if isinstance(metadata, dict):
                        if isinstance(metadata.get("name"), str):
                            details["package_name"] = metadata["name"][:200]
                        dependencies = metadata.get("dependencies", [])
                        if isinstance(dependencies, list):
                            details["declared_dependencies"] = len(dependencies)
                    if isinstance(parsed.get("build-system"), dict):
                        details["python_build_backend"] = str(
                            parsed["build-system"].get("build-backend", "")
                        )[:160] or None
                elif name == "package.json":
                    parsed = json.loads(content)
                    if isinstance(parsed, dict):
                        if isinstance(parsed.get("name"), str):
                            details["package_name"] = parsed["name"][:200]
                        scripts = parsed.get("scripts")
                        if isinstance(scripts, dict):
                            details["available_script_names"] = sorted(
                                str(key)[:80] for key in scripts
                            )[:40]
                elif name.endswith((".csproj", ".fsproj", ".vbproj")):
                    xml_root = ET.fromstring(content)
                    for element in xml_root.iter():
                        key = element.tag.rsplit("}", 1)[-1]
                        value = (element.text or "").strip()
                        if key in {"TargetFramework", "TargetFrameworks", "AssemblyName"} and value:
                            details[key[0].lower() + key[1:]] = value[:240]
                elif name == "global.json":
                    parsed = json.loads(content)
                    sdk = parsed.get("sdk", {}) if isinstance(parsed, dict) else {}
                    if isinstance(sdk, dict) and isinstance(sdk.get("version"), str):
                        details["dotnet_sdk_pin"] = sdk["version"][:80]
                elif name == "pom.xml":
                    xml_root = ET.fromstring(content)
                    for element in xml_root.iter():
                        key = element.tag.rsplit("}", 1)[-1]
                        value = (element.text or "").strip()
                        if key in {"groupId", "artifactId", "version"} and value:
                            details[key] = value[:180]
                elif name.endswith((".gradle", ".gradle.kts")):
                    lowered = content.casefold()
                    plugin_flags = []
                    for plugin, label in (
                        ("com.android.application", "Android application plugin"),
                        ("com.android.library", "Android library plugin"),
                        ("org.jetbrains.kotlin.android", "Kotlin Android plugin"),
                        ("org.jetbrains.kotlin.jvm", "Kotlin JVM plugin"),
                    ):
                        if plugin in lowered:
                            plugin_flags.append(label)
                    if plugin_flags:
                        details["gradle_plugins"] = sorted(set(
                            details.get("gradle_plugins", []) + plugin_flags
                        ))
            except (ValueError, TypeError, ET.ParseError, tomllib.TOMLDecodeError):
                details.setdefault("manifest_parse_warnings", []).append(
                    marker + ": invalid or unsupported manifest syntax"
                )
        if project_root.exists():
            details["project_directory_exists"] = project_root.is_dir()
        return details

    def _probe_toolchains(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for tool, arguments in _TOOL_SPECS.items():
            if tool == "python":
                results.append({
                    "tool": tool,
                    "available": True,
                    "version": sys.version.split()[0],
                    "probe": "current interpreter",
                })
                continue
            executable = shutil.which(tool)
            if not executable:
                results.append({
                    "tool": tool,
                    "available": False,
                    "version": None,
                    "probe": "not found on PATH",
                })
                continue
            safe_environment_names = {
                "PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME",
                "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMFILES",
                "PROGRAMFILES(X86)", "PATHEXT",
            }
            environment = {
                key: value for key, value in os.environ.items()
                if key.upper() in safe_environment_names
            }
            try:
                completed = subprocess.run(
                    [executable, *arguments],
                    cwd=Path.home(),
                    env=environment,
                    shell=False,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.probe_timeout_seconds,
                )
                output = (completed.stdout or "") + "\n" + (completed.stderr or "")
                version = next(
                    (line.strip() for line in output.splitlines() if line.strip()),
                    "",
                )
                results.append({
                    "tool": tool,
                    "available": True,
                    "version": version[:220] if version else None,
                    "probe": "version query",
                    "probe_exit_code": int(completed.returncode),
                })
            except subprocess.TimeoutExpired:
                results.append({
                    "tool": tool,
                    "available": True,
                    "version": None,
                    "probe": "version query timed out",
                })
            except OSError as error:
                results.append({
                    "tool": tool,
                    "available": False,
                    "version": None,
                    "probe": "version query failed: " + type(error).__name__,
                })
        return results

    @staticmethod
    def _checks(projects: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        available = {item["tool"] for item in tools if item.get("available")}
        checks: list[dict[str, Any]] = []
        languages = {item["language"] for item in projects}
        if "python" in languages and "python" in available:
            checks.append({
                "profile": "python-compileall",
                "available": True,
                "runner_supported": True,
                "purpose": "Python syntax compilation only; it does not execute project tests.",
                "confirmation_required": True,
                "risk": "reads project sources and writes __pycache__ files",
            })
            if any(
                (PurePosixPath(marker).name.casefold() in {"pytest.ini", "tox.ini"})
                or PurePosixPath(marker).name.casefold() == "pyproject.toml"
                for project in projects if project["language"] == "python"
                for marker in project["markers"]
            ):
                checks.append({
                    "profile": "python-pytest",
                    "available": True,
                    "runner_supported": True,
                    "purpose": "Run the project's pytest suite.",
                    "confirmation_required": True,
                    "risk": "executes project and test code with the current user's permissions",
                })
        for language, tool, profile in (
            (".NET", "dotnet", "dotnet-build"),
            ("Android / Gradle", "gradle", "gradle-assemble-debug"),
            ("Gradle / JVM", "gradle", "gradle-build"),
            ("Node.js", "npm", "npm-build"),
            ("Rust", "cargo", "cargo-check"),
            ("Go", "go", "go-test"),
            ("Java / Maven", "mvn", "maven-package"),
            ("C / C++ / CMake", "cmake", "cmake-build"),
        ):
            if language in languages:
                tool_available = tool in available
                checks.append({
                    "profile": profile,
                    "available": tool_available,
                    "runner_supported": False,
                    "purpose": "Detected project type and toolchain; build execution is not wired into this runner yet.",
                    "confirmation_required": None,
                    "risk": "not executed",
                    "missing_tool": None if tool_available else tool,
                })
        return checks

    def inspect(
        self,
        *,
        relative_dir: str = "",
        probe_toolchains: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(probe_toolchains, bool):
            raise ValueError("probe_toolchains must be a boolean")
        base = self._resolve_directory(relative_dir)
        scan = self._scan(base)
        projects = self._project_roots(scan["markers"])
        for project in projects:
            project["details"] = self._manifest_details(base, project)
        if probe_toolchains:
            tools = self._probe_toolchains()
        else:
            # The current interpreter is known without probing any external tool.
            tools = [{
                "tool": "python",
                "available": True,
                "version": sys.version.split()[0],
                "probe": "current interpreter; external probes disabled",
            }]
        checks = self._checks(projects, tools)
        limitations = [
            "Inspection is read-only apart from fixed version queries to installed developer tools.",
            "Project build files, tests, plugins, and scripts are not executed during inspection.",
            "Only Python compileall and pytest are currently wired into the workspace check runner.",
            "A toolchain being installed does not prove that dependencies, SDKs, licences, or build targets are ready.",
        ]
        if scan["truncated"]:
            limitations.append(
                f"File scan stopped at the configured limit of {self.max_scan_files} files."
            )
        return {
            "object": "jarvis.project_inspection",
            "workspace_root": _relative_display(
                base.relative_to(self.root).as_posix()
            ),
            "scanned_files": scan["scanned_files"],
            "total_scanned_bytes": scan["total_bytes"],
            "truncated": scan["truncated"],
            "omitted_sensitive_files": scan["omitted_sensitive_files"],
            "skipped_symbolic_links": scan["skipped_symbolic_links"],
            "projects": projects,
            "toolchains": tools,
            "checks": checks,
            "limitations": limitations,
            "executed_project_code": False,
        }

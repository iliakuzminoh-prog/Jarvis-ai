"""Isolated Windows EXE and Android APK builds through a locked-down container runtime.

No user source is executed on the Jarvis host. The project is copied to a
temporary staging directory and mounted into a disposable container. Network
access is disabled by default; build images must already be present locally.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from .agent import ToolRegistry
from .workspace import WorkspaceTools, WorkspaceViolation

_IMAGE_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._/:@-]{0,254}$"
)
_PROJECT_IGNORES = {
    ".git", ".gradle", ".idea", ".venv", "venv", "node_modules",
    "__pycache__", "bin", "obj", "build", "dist", ".next", ".cache", ".jarvis-build-tmp",
}
_BUILD_ID = re.compile(r"^[0-9a-f]{32}$")


class BuildRunnerError(RuntimeError):
    """Raised when an isolated container build cannot be started safely."""


class ContainerBuildTools:
    """Expose only fixed .NET Win-x64 and Android debug build recipes."""

    def __init__(
        self,
        workspace: WorkspaceTools,
        *,
        runtime: str | None = None,
        dotnet_image: str | None = None,
        android_image: str | None = None,
        enabled: bool | None = None,
        max_project_bytes: int = 500_000_000,
        max_project_files: int = 20_000,
        max_log_bytes: int = 5_000_000,
        max_output_bytes: int = 500_000_000,
        max_output_files: int = 20_000,
        default_timeout_seconds: int = 1_200,
    ) -> None:
        self.workspace = workspace
        self.runtime = (runtime or os.environ.get("JARVIS_CONTAINER_RUNTIME", "docker")).strip()
        self.dotnet_image = dotnet_image or os.environ.get("JARVIS_DOTNET_BUILD_IMAGE", "").strip()
        self.android_image = android_image or os.environ.get("JARVIS_ANDROID_BUILD_IMAGE", "").strip()
        self.enabled = (
            os.environ.get("JARVIS_ENABLE_CONTAINER_BUILDS", "") == "1"
            if enabled is None else enabled
        )
        if self.runtime not in {"docker", "podman"}:
            raise ValueError("Container runtime must be docker or podman")
        if not 1_000_000 <= max_project_bytes <= 2_000_000_000:
            raise ValueError("max_project_bytes is outside the supported range")
        if not 1 <= max_project_files <= 100_000:
            raise ValueError("max_project_files is outside the supported range")
        if not 64_000 <= max_log_bytes <= 50_000_000:
            raise ValueError("max_log_bytes is outside the supported range")
        if not 1_024 <= max_output_bytes <= 2_000_000_000:
            raise ValueError("max_output_bytes is outside the supported range")
        if not 100 <= max_output_files <= 100_000:
            raise ValueError("max_output_files is outside the supported range")
        if not 60 <= default_timeout_seconds <= 3_600:
            raise ValueError("default_timeout_seconds must be between 60 and 3600")
        self.max_project_bytes = max_project_bytes
        self.max_project_files = max_project_files
        self.max_log_bytes = max_log_bytes
        self.max_output_bytes = max_output_bytes
        self.max_output_files = max_output_files
        self.default_timeout_seconds = default_timeout_seconds

    @staticmethod
    def _validate_image(image: str, label: str) -> str:
        if not image or not _IMAGE_PATTERN.fullmatch(image) or image.startswith("-"):
            raise BuildRunnerError(f"{label} must be a valid pre-pulled container image reference")
        return image

    def status(self) -> dict[str, Any]:
        runtime_path = shutil.which(self.runtime) if self.enabled else None
        return {
            "enabled": self.enabled,
            "runtime": self.runtime,
            "runtime_available": bool(runtime_path),
            "dotnet_image_configured": bool(self.dotnet_image),
            "android_image_configured": bool(self.android_image),
            "network_default": "disabled",
            "host_code_execution": False,
        }

    def register(self, registry: ToolRegistry) -> bool:
        """Register build tools only after explicit server-side enablement."""
        if not self.enabled:
            return False
        if not shutil.which(self.runtime):
            return False

        if self.dotnet_image:
            self._validate_image(self.dotnet_image, "JARVIS_DOTNET_BUILD_IMAGE")
            registry.register(
                name="build_dotnet_windows_exe",
                description=(
                    "Build a self-contained single-file Windows x64 .NET 8 executable from "
                    "one .csproj inside the Jarvis workspace. Runs in a disposable, resource-"
                    "limited container. Returns the actual EXE path, SHA-256 and build log."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "project_path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                        "output_path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                        "project_file": {"type": "string", "maxLength": 500},
                        "allow_network": {"type": "boolean"},
                        "timeout_seconds": {"type": "integer", "minimum": 60, "maximum": 3_600},
                    },
                    "required": ["project_path", "output_path"],
                    "additionalProperties": False,
                },
                handler=self.build_dotnet_windows_exe,
                max_output_chars=8_000,
            )

        if self.android_image:
            self._validate_image(self.android_image, "JARVIS_ANDROID_BUILD_IMAGE")
            registry.register(
                name="build_android_debug_apk",
                description=(
                    "Build a real Android debug APK from a Gradle Android project inside a "
                    "disposable, resource-limited container. The configured image must include "
                    "a compatible JDK, Gradle and Android SDK. Returns the actual APK path, "
                    "SHA-256 and build log. This is a debug APK, not a Play Store release."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "project_path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                        "output_path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                        "allow_network": {"type": "boolean"},
                        "timeout_seconds": {"type": "integer", "minimum": 60, "maximum": 3_600},
                    },
                    "required": ["project_path", "output_path"],
                    "additionalProperties": False,
                },
                handler=self.build_android_debug_apk,
                max_output_chars=8_000,
            )
            registry.register(
                name="run_android_unit_tests",
                description=(
                    "Run the fixed Gradle testDebugUnitTest task in the isolated Android "
                    "container. Returns the test log and build report; never accepts a shell command."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "project_path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                        "output_path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                        "allow_network": {"type": "boolean"},
                        "timeout_seconds": {"type": "integer", "minimum": 60, "maximum": 3_600},
                    },
                    "required": ["project_path", "output_path"],
                    "additionalProperties": False,
                },
                handler=self.run_android_unit_tests,
                max_output_chars=8_000,
            )
        if self.dotnet_image:
            registry.register(
                name="run_dotnet_tests",
                description=(
                    "Run the fixed dotnet test task for a .NET project in the isolated "
                    "container. Returns test output and a build report; never accepts a shell command."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "project_path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                        "output_path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                        "project_file": {"type": "string", "maxLength": 500},
                        "allow_network": {"type": "boolean"},
                        "timeout_seconds": {"type": "integer", "minimum": 60, "maximum": 3_600},
                    },
                    "required": ["project_path", "output_path"],
                    "additionalProperties": False,
                },
                handler=self.run_dotnet_tests,
                max_output_chars=8_000,
            )
        return True

    def _resolve_without_symlinks(self, relative_path: str) -> Path:
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise WorkspaceViolation("A non-empty workspace-relative path is required")
        supplied = Path(relative_path)
        if supplied.is_absolute() or any(part == ".." for part in supplied.parts):
            raise WorkspaceViolation("Absolute paths and parent-directory traversal are forbidden")
        cursor = self.workspace.root
        for part in supplied.parts:
            if part in {"", "."}:
                continue
            cursor = cursor / part
            if cursor.is_symlink():
                raise WorkspaceViolation("Symbolic links are not allowed in build paths")
        resolved = self.workspace._resolve(relative_path)
        return resolved

    def _scan_project(self, source: Path) -> dict[str, int]:
        file_count = 0
        total_bytes = 0
        directory_count = 0
        for current, dirs, files in os.walk(source, followlinks=False):
            directory_count += 1
            dirs[:] = [name for name in dirs if name not in _PROJECT_IGNORES]
            for name in dirs:
                candidate = Path(current) / name
                if candidate.is_symlink():
                    raise BuildRunnerError(
                        f"Project contains a symbolic-link directory: {candidate.name}"
                    )
            for name in files:
                candidate = Path(current) / name
                if candidate.is_symlink():
                    raise BuildRunnerError(
                        f"Project contains a symbolic-link file: {candidate.name}"
                    )
                try:
                    stat = candidate.stat()
                except OSError:
                    raise BuildRunnerError("Could not inspect every project file") from None
                if not candidate.is_file():
                    continue
                file_count += 1
                total_bytes += stat.st_size
                if file_count > self.max_project_files:
                    raise BuildRunnerError(
                        f"Project exceeds the {self.max_project_files} file limit"
                    )
                if total_bytes > self.max_project_bytes:
                    raise BuildRunnerError(
                        f"Project exceeds the {self.max_project_bytes} byte size limit"
                    )
            if directory_count > 5_000:
                raise BuildRunnerError("Project contains too many directories")
        if file_count == 0:
            raise BuildRunnerError("Project folder contains no regular files")
        return {"files": file_count, "bytes": total_bytes}

    def _prepare(
        self,
        project_path: str,
        output_path: str,
    ) -> tuple[Path, Path, Path, dict[str, int]]:
        source = self._resolve_without_symlinks(project_path)
        if not source.is_dir():
            raise BuildRunnerError("project_path must point to a project directory")
        if source == self.workspace.root:
            raise BuildRunnerError("The workspace root cannot be used as a build project")
        stats = self._scan_project(source)

        output = self._resolve_without_symlinks(output_path)
        if output.exists():
            raise BuildRunnerError(
                "Build output directory already exists; choose a new output_path"
            )
        try:
            output.relative_to(source)
            raise BuildRunnerError("Build output cannot be inside the source project")
        except ValueError:
            pass
        try:
            source.relative_to(output)
            raise BuildRunnerError("Build output cannot be a parent of the source project")
        except ValueError:
            pass

        staging_parent = self.workspace.root / ".jarvis-build-tmp"
        staging_parent.mkdir(exist_ok=True)
        if staging_parent.is_symlink():
            raise BuildRunnerError("Build staging directory must not be a symbolic link")
        staging_root = Path(tempfile.mkdtemp(prefix="build-", dir=staging_parent))
        staged_project = staging_root / "project"
        ignored = shutil.ignore_patterns(*_PROJECT_IGNORES)
        try:
            shutil.copytree(source, staged_project, ignore=ignored, symlinks=False)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.mkdir()
        except Exception:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise
        return source, output, staging_root, stats

    @staticmethod
    def _safe_project_file(project_file: str) -> Path:
        if not isinstance(project_file, str) or not project_file.strip():
            raise BuildRunnerError("project_file must be a relative .csproj path")
        supplied = Path(project_file)
        if supplied.is_absolute() or any(part == ".." for part in supplied.parts):
            raise BuildRunnerError("project_file must stay inside the project directory")
        if supplied.suffix.lower() != ".csproj":
            raise BuildRunnerError("project_file must end with .csproj")
        return supplied

    def _find_csproj(self, staged_project: Path, project_file: str | None) -> Path:
        if project_file:
            relative = self._safe_project_file(project_file)
            candidate = staged_project / relative
            try:
                candidate.resolve().relative_to(staged_project.resolve())
            except ValueError:
                raise BuildRunnerError("project_file escapes the staged project") from None
            if candidate.is_symlink() or not candidate.is_file():
                raise BuildRunnerError("Specified .csproj file was not found")
            return candidate

        candidates: list[Path] = []
        for current, dirs, files in os.walk(staged_project, followlinks=False):
            dirs[:] = [name for name in dirs if name not in _PROJECT_IGNORES]
            for name in files:
                if name.lower().endswith(".csproj"):
                    candidates.append(Path(current) / name)
                    if len(candidates) > 1:
                        break
            if len(candidates) > 1:
                break
        if not candidates:
            raise BuildRunnerError("No .csproj file found in the project directory")
        if len(candidates) != 1:
            raise BuildRunnerError(
                "More than one .csproj exists; provide project_file to select one"
            )
        return candidates[0]

    @staticmethod
    def _container_project_path(project: Path, staged_project: Path) -> str:
        relative = project.relative_to(staged_project).as_posix()
        return "/workspace/project/" + relative

    def _run_container(
        self,
        *,
        image: str,
        staged_project: Path,
        output: Path,
        staging_root: Path,
        command: list[str],
        allow_network: bool,
        timeout_seconds: int,
    ) -> dict[str, Any]:
        container_id = uuid.uuid4().hex
        container_name = "jarvis-build-" + container_id
        log_path = staging_root / "container.log"
        network = "bridge" if allow_network else "none"
        if any("," in str(path) or "\n" in str(path) or "\r" in str(path)
               for path in (staged_project, output)):
            raise BuildRunnerError(
                "Build paths cannot contain commas or line breaks because they are container mount arguments"
            )
        baseline_bytes, baseline_files = self._measure_build_tree(
            [staged_project, output]
        )
        uid = 1000
        gid = 1000
        if hasattr(os, "getuid") and hasattr(os, "getgid"):
            uid = os.getuid()
            gid = os.getgid()

        docker_command = [
            self.runtime, "run", "--rm", "--pull=never",
            "--name", container_name,
            "--network", network,
            "--memory", "3g",
            "--cpus", "2",
            "--pids-limit", "256",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt", "no-new-privileges",
            "--tmpfs", "/tmp:rw,exec,nosuid,size=1g",
            "--user", f"{uid}:{gid}",
            "--workdir", "/workspace/project",
            "--mount", f"type=bind,source={staged_project},target=/workspace/project",
            "--mount", f"type=bind,source={output},target=/workspace/output",
            "--env", "HOME=/tmp/jarvis-home",
            "--env", "DOTNET_CLI_HOME=/tmp/dotnet-home",
            "--env", "NUGET_PACKAGES=/tmp/nuget",
            "--env", "GRADLE_USER_HOME=/tmp/gradle",
            image,
            *command,
        ]

        started = time.monotonic()
        timed_out = False
        log_limit_hit = False
        output_limit_hit = False
        last_output_scan = started
        process: subprocess.Popen | None = None
        try:
            with log_path.open("wb") as log_stream:
                process = subprocess.Popen(
                    docker_command,
                    stdin=subprocess.DEVNULL,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    shell=False,
                    close_fds=(os.name != "nt"),
                )
                while process.poll() is None:
                    elapsed = time.monotonic() - started
                    if elapsed > timeout_seconds:
                        timed_out = True
                        break
                    try:
                        if log_path.stat().st_size > self.max_log_bytes:
                            log_limit_hit = True
                            break
                    except OSError:
                        pass
                    if time.monotonic() - last_output_scan >= 1.0:
                        current_bytes, current_files = self._measure_build_tree(
                            [staged_project, output]
                        )
                        if (
                            current_bytes - baseline_bytes > self.max_output_bytes
                            or current_files - baseline_files > self.max_output_files
                        ):
                            output_limit_hit = True
                            break
                        last_output_scan = time.monotonic()
                    time.sleep(0.2)

                if not (timed_out or log_limit_hit or output_limit_hit):
                    current_bytes, current_files = self._measure_build_tree(
                        [staged_project, output]
                    )
                    if (
                        current_bytes - baseline_bytes > self.max_output_bytes
                        or current_files - baseline_files > self.max_output_files
                    ):
                        output_limit_hit = True

                if timed_out or log_limit_hit or output_limit_hit:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5)
        except FileNotFoundError:
            raise BuildRunnerError(
                f"Container runtime {self.runtime!r} is not available"
            ) from None
        except OSError as error:
            raise BuildRunnerError(
                f"Could not start the isolated build container: {error.__class__.__name__}"
            ) from None

        if timed_out or log_limit_hit or output_limit_hit:
            try:
                subprocess.run(
                    [self.runtime, "stop", "--time", "2", container_name],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=6,
                    check=False,
                    shell=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

        try:
            log_bytes = log_path.read_bytes()
        except OSError:
            log_bytes = b""
        exit_code = process.returncode if process is not None and process.returncode is not None else -1
        return {
            "exit_code": exit_code,
            "timed_out": timed_out,
            "log_limit_hit": log_limit_hit,
            "output_limit_hit": output_limit_hit,
            "duration_seconds": round(time.monotonic() - started, 3),
            "log_bytes": min(len(log_bytes), self.max_log_bytes),
            "log_text": log_bytes[: self.max_log_bytes].decode("utf-8", errors="replace"),
        }

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _measure_build_tree(roots: list[Path]) -> tuple[int, int]:
        total_bytes = 0
        total_files = 0
        for root in roots:
            if not root.exists():
                continue
            for current, dirs, files in os.walk(root, followlinks=False):
                dirs[:] = [
                    name for name in dirs
                    if not (Path(current) / name).is_symlink()
                ]
                for name in files:
                    candidate = Path(current) / name
                    if candidate.is_symlink():
                        continue
                    try:
                        stat = candidate.stat()
                    except OSError:
                        continue
                    if candidate.is_file():
                        total_files += 1
                        total_bytes += stat.st_size
        return total_bytes, total_files

    def _remove_output_symlinks(self, output: Path) -> int:
        """Remove links created by untrusted build scripts before host file access."""
        removed = 0
        for current, dirs, files in os.walk(output, followlinks=False):
            for name in list(dirs):
                candidate = Path(current) / name
                if candidate.is_symlink():
                    candidate.unlink(missing_ok=True)
                    dirs.remove(name)
                    removed += 1
            for name in files:
                candidate = Path(current) / name
                if candidate.is_symlink():
                    candidate.unlink(missing_ok=True)
                    removed += 1
        return removed

    @staticmethod
    def _remove_empty_output(output: Path) -> None:
        try:
            if output.is_dir() and not output.is_symlink() and not any(output.iterdir()):
                output.rmdir()
        except OSError:
            pass

    def _save_build_report(
        self,
        output: Path,
        *,
        target: str,
        success: bool,
        run: dict[str, Any],
        artifacts: list[dict[str, Any]],
        project_stats: dict[str, int],
        allow_network: bool,
    ) -> dict[str, Any]:
        self._remove_output_symlinks(output)
        log_text = run.pop("log_text", "")
        log_path = output / "build.log"
        report_path = output / "build-report.json"
        if log_path.exists() and log_path.is_dir():
            raise BuildRunnerError("Build script created a directory named build.log")
        if report_path.exists() and report_path.is_dir():
            raise BuildRunnerError("Build script created a directory named build-report.json")
        log_path.write_text(log_text, encoding="utf-8", errors="replace")
        report = {
            "target": target,
            "success": success,
            "exit_code": run["exit_code"],
            "timed_out": run["timed_out"],
            "log_limit_hit": run["log_limit_hit"],
            "output_limit_hit": run.get("output_limit_hit", False),
            "duration_seconds": run["duration_seconds"],
            "network_enabled": allow_network,
            "project_file_count": project_stats["files"],
            "project_bytes": project_stats["bytes"],
            "artifacts": artifacts,
            "build_log": log_path.relative_to(self.workspace.root).as_posix(),
        }
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report["build_report"] = report_path.relative_to(self.workspace.root).as_posix()
        return report

    def build_dotnet_windows_exe(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            raise BuildRunnerError("Container builds are disabled by server configuration")
        image = self._validate_image(self.dotnet_image, "JARVIS_DOTNET_BUILD_IMAGE")
        allow_network = arguments.get("allow_network", False)
        if not isinstance(allow_network, bool):
            raise BuildRunnerError("allow_network must be a boolean")
        if allow_network and os.environ.get("JARVIS_ALLOW_BUILD_NETWORK") != "1":
            raise BuildRunnerError(
                "Network-enabled builds require server setting JARVIS_ALLOW_BUILD_NETWORK=1"
            )
        timeout_seconds = arguments.get("timeout_seconds", self.default_timeout_seconds)
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not 60 <= timeout_seconds <= 3_600:
            raise BuildRunnerError("timeout_seconds must be an integer between 60 and 3600")

        source, output, staging_root, stats = self._prepare(
            arguments["project_path"], arguments["output_path"]
        )
        staged_project = staging_root / "project"
        try:
            project = self._find_csproj(staged_project, arguments.get("project_file"))
            project_arg = self._container_project_path(project, staged_project)
            run = self._run_container(
                image=image,
                staged_project=staged_project,
                output=output,
                staging_root=staging_root,
                command=[
                    "dotnet", "publish", project_arg,
                    "--configuration", "Release",
                    "--runtime", "win-x64",
                    "--self-contained", "true",
                    "-p:PublishSingleFile=true",
                    "-p:IncludeNativeLibrariesForSelfExtract=true",
                    "-p:EnableWindowsTargeting=true",
                    "-p:RestoreIgnoreFailedSources=true",
                    "--output", "/workspace/output",
                ],
                allow_network=allow_network,
                timeout_seconds=timeout_seconds,
            )
            self._remove_output_symlinks(output)
            exe_files = sorted(
                path for path in output.rglob("*.exe")
                if path.is_file() and not path.is_symlink()
            )
            artifacts = [
                {
                    "path": item.relative_to(self.workspace.root).as_posix(),
                    "size_bytes": item.stat().st_size,
                    "sha256": self._sha256(item),
                }
                for item in exe_files[:50]
            ]
            success = (
                run["exit_code"] == 0
                and not run["timed_out"]
                and not run["log_limit_hit"]
                and not run.get("output_limit_hit", False)
                and bool(artifacts)
            )
            report = self._save_build_report(
                output,
                target="windows-x64-dotnet-single-file",
                success=success,
                run=run,
                artifacts=artifacts,
                project_stats=stats,
                allow_network=allow_network,
            )
            report["source_project"] = source.relative_to(self.workspace.root).as_posix()
            return report
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
            self._remove_empty_output(output)

    def build_android_debug_apk(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            raise BuildRunnerError("Container builds are disabled by server configuration")
        image = self._validate_image(self.android_image, "JARVIS_ANDROID_BUILD_IMAGE")
        allow_network = arguments.get("allow_network", False)
        if not isinstance(allow_network, bool):
            raise BuildRunnerError("allow_network must be a boolean")
        if allow_network and os.environ.get("JARVIS_ALLOW_BUILD_NETWORK") != "1":
            raise BuildRunnerError(
                "Network-enabled builds require server setting JARVIS_ALLOW_BUILD_NETWORK=1"
            )
        timeout_seconds = arguments.get("timeout_seconds", self.default_timeout_seconds)
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not 60 <= timeout_seconds <= 3_600:
            raise BuildRunnerError("timeout_seconds must be an integer between 60 and 3600")

        source, output, staging_root, stats = self._prepare(
            arguments["project_path"], arguments["output_path"]
        )
        staged_project = staging_root / "project"
        try:
            has_settings = any(
                (staged_project / name).is_file()
                for name in ("settings.gradle", "settings.gradle.kts")
            )
            has_build = any(
                (staged_project / name).is_file()
                for name in ("build.gradle", "build.gradle.kts")
            )
            manifests = list(staged_project.glob("*/src/main/AndroidManifest.xml"))
            if not has_settings or not has_build or not manifests:
                raise BuildRunnerError(
                    "Android project must contain settings.gradle(.kts), "
                    "build.gradle(.kts) and a module AndroidManifest.xml"
                )

            command = ["gradle", "--no-daemon"]
            if not allow_network:
                command.append("--offline")
            command.append("assembleDebug")
            run = self._run_container(
                image=image,
                staged_project=staged_project,
                output=output,
                staging_root=staging_root,
                command=command,
                allow_network=allow_network,
                timeout_seconds=timeout_seconds,
            )

            self._remove_output_symlinks(output)
            apk_files = sorted(
                path for path in staged_project.rglob("*.apk")
                if path.is_file()
                and not path.is_symlink()
                and "outputs" in path.parts
                and "apk" in path.parts
                and "debug" in path.parts
            )
            artifacts: list[dict[str, Any]] = []
            for source_apk in apk_files[:20]:
                destination = output / source_apk.name
                if destination.exists() or destination.is_symlink():
                    destination = output / (source_apk.parent.parent.parent.name + "-" + source_apk.name)
                if destination.exists() or destination.is_symlink():
                    raise BuildRunnerError("APK artifact destination already exists")
                shutil.copyfile(source_apk, destination)
                artifacts.append(
                    {
                        "path": destination.relative_to(self.workspace.root).as_posix(),
                        "size_bytes": destination.stat().st_size,
                        "sha256": self._sha256(destination),
                    }
                )
            success = (
                run["exit_code"] == 0
                and not run["timed_out"]
                and not run["log_limit_hit"]
                and not run.get("output_limit_hit", False)
                and bool(artifacts)
            )
            report = self._save_build_report(
                output,
                target="android-debug-apk",
                success=success,
                run=run,
                artifacts=artifacts,
                project_stats=stats,
                allow_network=allow_network,
            )
            report["source_project"] = source.relative_to(self.workspace.root).as_posix()
            return report
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
            self._remove_empty_output(output)


    def _test_run_options(self, arguments: dict[str, Any]) -> tuple[bool, int]:
        allow_network = arguments.get("allow_network", False)
        if not isinstance(allow_network, bool):
            raise BuildRunnerError("allow_network must be a boolean")
        if allow_network and os.environ.get("JARVIS_ALLOW_BUILD_NETWORK") != "1":
            raise BuildRunnerError(
                "Network-enabled tests require server setting JARVIS_ALLOW_BUILD_NETWORK=1"
            )
        timeout_seconds = arguments.get("timeout_seconds", self.default_timeout_seconds)
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int)
            or not 60 <= timeout_seconds <= 3_600
        ):
            raise BuildRunnerError("timeout_seconds must be an integer between 60 and 3600")
        return allow_network, timeout_seconds

    def _execute_test_container(
        self,
        *,
        source: Path,
        output: Path,
        staging_root: Path,
        project_stats: dict[str, int],
        image: str,
        command: list[str],
        target: str,
        allow_network: bool,
        timeout_seconds: int,
    ) -> dict[str, Any]:
        run = self._run_container(
            image=image,
            staged_project=staging_root / "project",
            output=output,
            staging_root=staging_root,
            command=command,
            allow_network=allow_network,
            timeout_seconds=timeout_seconds,
        )
        success = (
            run["exit_code"] == 0
            and not run["timed_out"]
            and not run["log_limit_hit"]
            and not run.get("output_limit_hit", False)
        )
        report = self._save_build_report(
            output,
            target=target,
            success=success,
            run=run,
            artifacts=[],
            project_stats=project_stats,
            allow_network=allow_network,
        )
        report["source_project"] = source.relative_to(self.workspace.root).as_posix()
        return report

    def run_dotnet_tests(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            raise BuildRunnerError("Container test tools are disabled by server configuration")
        image = self._validate_image(self.dotnet_image, "JARVIS_DOTNET_BUILD_IMAGE")
        allow_network, timeout_seconds = self._test_run_options(arguments)
        source, output, staging_root, stats = self._prepare(
            arguments["project_path"], arguments["output_path"]
        )
        try:
            staged_project = staging_root / "project"
            project = self._find_csproj(staged_project, arguments.get("project_file"))
            project_arg = self._container_project_path(project, staged_project)
            command = [
                "dotnet", "test", project_arg,
                "--configuration", "Release",
                "--verbosity", "minimal",
                "-p:EnableWindowsTargeting=true",
                "-p:RestoreIgnoreFailedSources=true",
            ]
            return self._execute_test_container(
                source=source,
                output=output,
                staging_root=staging_root,
                project_stats=stats,
                image=image,
                command=command,
                target="dotnet-release-tests",
                allow_network=allow_network,
                timeout_seconds=timeout_seconds,
            )
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
            self._remove_empty_output(output)

    def run_android_unit_tests(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            raise BuildRunnerError("Container test tools are disabled by server configuration")
        image = self._validate_image(self.android_image, "JARVIS_ANDROID_BUILD_IMAGE")
        allow_network, timeout_seconds = self._test_run_options(arguments)
        source, output, staging_root, stats = self._prepare(
            arguments["project_path"], arguments["output_path"]
        )
        try:
            staged_project = staging_root / "project"
            has_settings = any(
                (staged_project / name).is_file()
                for name in ("settings.gradle", "settings.gradle.kts")
            )
            has_build = any(
                (staged_project / name).is_file()
                for name in ("build.gradle", "build.gradle.kts")
            ) or any(staged_project.rglob("build.gradle")) or any(
                staged_project.rglob("build.gradle.kts")
            )
            manifests = list(staged_project.rglob("AndroidManifest.xml"))
            if not has_settings or not has_build or not manifests:
                raise BuildRunnerError(
                    "Android project must contain settings.gradle(.kts), a Gradle build file "
                    "and an AndroidManifest.xml"
                )

            command = ["gradle", "--no-daemon"]
            if not allow_network:
                command.append("--offline")
            command.append("testDebugUnitTest")
            return self._execute_test_container(
                source=source,
                output=output,
                staging_root=staging_root,
                project_stats=stats,
                image=image,
                command=command,
                target="android-debug-unit-tests",
                allow_network=allow_network,
                timeout_seconds=timeout_seconds,
            )
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
            self._remove_empty_output(output)

    def register_tools(self, registry: ToolRegistry) -> dict[str, Any]:
        registered = self.register(registry)
        return {
            **self.status(),
            "registered": registered,
            "tools": [
                name for name in registry.names()
                if name in {
                    "build_dotnet_windows_exe",
                    "build_android_debug_apk",
                    "run_dotnet_tests",
                    "run_android_unit_tests",
                }
            ],
        }

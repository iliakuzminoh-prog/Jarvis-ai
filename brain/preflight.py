"""Offline hardware preflight for local Jarvis training and inference."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
from pathlib import Path
from typing import Any


_GB = 1_000_000_000


def memory_info() -> dict[str, int | None]:
    """Return total and currently available system memory without extra packages."""
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {
                "total_bytes": int(status.ullTotalPhys),
                "available_bytes": int(status.ullAvailPhys),
            }
        return {"total_bytes": None, "available_bytes": None}

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="ascii", errors="ignore").splitlines():
            if ":" not in line:
                continue
            key, raw = line.split(":", 1)
            parts = raw.split()
            if parts and parts[0].isdigit():
                values[key] = int(parts[0]) * 1024
        return {
            "total_bytes": values.get("MemTotal"),
            "available_bytes": values.get("MemAvailable", values.get("MemFree")),
        }

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total_pages = int(os.sysconf("SC_PHYS_PAGES"))
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        return {
            "total_bytes": page_size * total_pages,
            "available_bytes": page_size * available_pages,
        }
    except (AttributeError, OSError, ValueError):
        return {"total_bytes": None, "available_bytes": None}


def gpu_info() -> dict[str, Any]:
    """Inspect an installed local PyTorch accelerator. No downloads are attempted."""
    try:
        import torch
    except Exception as error:
        return {
            "available": False,
            "name": None,
            "memory_bytes": None,
            "backend": None,
            "reason": f"PyTorch unavailable ({error.__class__.__name__})",
        }

    try:
        if not torch.cuda.is_available():
            return {
                "available": False,
                "name": None,
                "memory_bytes": None,
                "backend": "cpu",
                "reason": "No PyTorch CUDA/ROCm accelerator detected",
            }
        properties = torch.cuda.get_device_properties(0)
        name = str(properties.name)
        total_memory = int(getattr(properties, "total_memory", 0)) or None
        free_memory = None
        try:
            free_memory, runtime_total = torch.cuda.mem_get_info(0)
            total_memory = int(runtime_total)
            free_memory = int(free_memory)
        except Exception:
            pass
        backend = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
        return {
            "available": True,
            "name": name,
            "memory_bytes": total_memory,
            "free_memory_bytes": free_memory,
            "backend": backend,
            "reason": None,
        }
    except Exception as error:
        return {
            "available": False,
            "name": None,
            "memory_bytes": None,
            "backend": None,
            "reason": f"Accelerator inspection failed ({error.__class__.__name__})",
        }


def recommend_training_config(
    *,
    total_ram_bytes: int | None,
    available_ram_bytes: int | None,
    gpu_memory_bytes: int | None,
    free_disk_bytes: int | None,
) -> dict[str, Any]:
    """Choose a conservative starting configuration, not a performance promise."""
    total_ram = total_ram_bytes or 0
    available_ram = available_ram_bytes or 0
    gpu_memory = gpu_memory_bytes or 0
    disk_free = free_disk_bytes or 0

    if disk_free and disk_free < 2 * _GB:
        return {
            "profile": "insufficient-storage",
            "can_train": False,
            "reason": "Less than 2 GB of free disk space is available.",
            "config": None,
        }

    if gpu_memory >= 8 * _GB and available_ram >= 8 * _GB:
        return {
            "profile": "gpu-standard",
            "can_train": True,
            "reason": "Detected an accelerator with at least 8 GB memory and sufficient system RAM.",
            "config": {
                "d_model": 512,
                "layers": 8,
                "heads": 8,
                "kv_heads": 4,
                "sequence_length": 1024,
                "batch_size": 2,
                "gradient_accumulation": 8,
                "cpu_threads": max(1, min(os.cpu_count() or 4, 8)),
            },
        }

    if gpu_memory >= 4 * _GB and available_ram >= 6 * _GB:
        return {
            "profile": "gpu-small",
            "can_train": True,
            "reason": "Detected a smaller accelerator; start with reduced model and sequence sizes.",
            "config": {
                "d_model": 256,
                "layers": 4,
                "heads": 4,
                "kv_heads": 2,
                "sequence_length": 1024,
                "batch_size": 1,
                "gradient_accumulation": 16,
                "cpu_threads": max(1, min(os.cpu_count() or 4, 8)),
            },
        }

    if total_ram >= 16 * _GB and available_ram >= 8 * _GB:
        return {
            "profile": "cpu-small",
            "can_train": True,
            "reason": "No supported accelerator was detected; a small CPU experiment may fit.",
            "config": {
                "d_model": 256,
                "layers": 4,
                "heads": 4,
                "kv_heads": 2,
                "sequence_length": 1024,
                "batch_size": 1,
                "gradient_accumulation": 16,
                "cpu_threads": max(1, min(os.cpu_count() or 4, 8)),
            },
        }

    if total_ram >= 8 * _GB and available_ram >= 4 * _GB:
        return {
            "profile": "cpu-smoke-test",
            "can_train": True,
            "reason": (
                "Only a very small CPU smoke-test configuration is recommended. "
                "General-purpose pretraining is not practical on this hardware profile."
            ),
            "config": {
                "d_model": 128,
                "layers": 4,
                "heads": 4,
                "kv_heads": 2,
                "sequence_length": 1024,
                "batch_size": 1,
                "gradient_accumulation": 32,
                "cpu_threads": max(1, min(os.cpu_count() or 2, 4)),
            },
        }

    return {
        "profile": "inference-or-data-preparation-only",
        "can_train": False,
        "reason": (
            "Available RAM is too low for reliable local pretraining. "
            "Use this computer for preparing small datasets or testing existing checkpoints."
        ),
        "config": None,
    }


def inspect_host(workspace: str | Path = ".") -> dict[str, Any]:
    memory = memory_info()
    gpu = gpu_info()
    disk_path = Path(workspace).expanduser().resolve()
    disk_path.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(disk_path)
    recommendation = recommend_training_config(
        total_ram_bytes=memory["total_bytes"],
        available_ram_bytes=memory["available_bytes"],
        gpu_memory_bytes=gpu.get("free_memory_bytes") or gpu.get("memory_bytes"),
        free_disk_bytes=disk.free,
    )
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory": memory,
        "gpu": gpu,
        "disk": {
            "path": str(disk_path),
            "free_bytes": disk.free,
            "total_bytes": disk.total,
        },
        "recommendation": recommendation,
        "notice": (
            "This is a conservative estimate. Actual memory use depends on the dataset, "
            "PyTorch build, model settings and other running applications. No benchmark or "
            "training run is started by this command."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect local Jarvis training hardware without network access"
    )
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = inspect_host(args.workspace)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    memory = result["memory"]
    gpu = result["gpu"]
    recommendation = result["recommendation"]
    print(f"Platform: {result['platform']}")
    print(f"CPU threads: {result['cpu_count']}")
    print(
        "RAM: total={:.2f} GB, available={:.2f} GB".format(
            (memory["total_bytes"] or 0) / _GB,
            (memory["available_bytes"] or 0) / _GB,
        )
    )
    print(
        f"GPU: {gpu.get('name') or 'not detected'} "
        f"({gpu.get('backend') or 'no accelerator'})"
    )
    print(f"Free disk: {result['disk']['free_bytes'] / _GB:.2f} GB")
    print(f"Profile: {recommendation['profile']}")
    print(f"Training allowed by estimate: {recommendation['can_train']}")
    print(recommendation["reason"])
    if recommendation["config"]:
        print("Suggested configuration:")
        print(json.dumps(recommendation["config"], ensure_ascii=False, indent=2))
    print(result["notice"])


if __name__ == "__main__":
    main()

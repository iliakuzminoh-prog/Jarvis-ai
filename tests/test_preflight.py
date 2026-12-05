from __future__ import annotations

import builtins
import sys

from brain.preflight import (
    gpu_info,
    inspect_host,
    memory_info,
    recommend_training_config,
)


def test_recommends_conservative_profiles_for_available_resources():
    cases = [
        (
            (16_000_000_000, 10_000_000_000, 10_000_000_000, 20_000_000_000),
            "gpu-standard",
            True,
        ),
        (
            (12_000_000_000, 7_000_000_000, 5_000_000_000, 20_000_000_000),
            "gpu-small",
            True,
        ),
        (
            (24_000_000_000, 12_000_000_000, None, 20_000_000_000),
            "cpu-small",
            True,
        ),
        (
            (10_000_000_000, 5_000_000_000, None, 20_000_000_000),
            "cpu-smoke-test",
            True,
        ),
        (
            (4_000_000_000, 2_000_000_000, None, 20_000_000_000),
            "inference-or-data-preparation-only",
            False,
        ),
        (
            (32_000_000_000, 20_000_000_000, 16_000_000_000, 1_000_000_000),
            "insufficient-storage",
            False,
        ),
    ]
    for (total, available, gpu, disk), profile, can_train in cases:
        result = recommend_training_config(
            total_ram_bytes=total,
            available_ram_bytes=available,
            gpu_memory_bytes=gpu,
            free_disk_bytes=disk,
        )
        assert result["profile"] == profile
        assert result["can_train"] is can_train
        if can_train:
            config = result["config"]
            assert config["d_model"] >= 128
            assert config["layers"] >= 4
            assert config["batch_size"] >= 1
            assert config["sequence_length"] >= 1024
        else:
            assert result["config"] is None


def test_recommendation_uses_conservative_cpu_profile_when_gpu_is_unknown():
    result = recommend_training_config(
        total_ram_bytes=12_000_000_000,
        available_ram_bytes=8_000_000_000,
        gpu_memory_bytes=None,
        free_disk_bytes=10_000_000_000,
    )
    assert result["profile"] == "cpu-smoke-test"
    assert result["config"]["batch_size"] == 1
    assert result["config"]["sequence_length"] == 1024


def test_gpu_info_reports_no_accelerator_when_cuda_is_unavailable(monkeypatch):
    class FakeTorch:
        class version:
            hip = None

        class cuda:
            @staticmethod
            def is_available():
                return False

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    result = gpu_info()
    assert result["available"] is False
    assert result["backend"] == "cpu"
    assert result["memory_bytes"] is None


def test_gpu_info_reports_accelerator_name_and_memory(monkeypatch):
    class FakeProperties:
        name = "Test GPU"
        total_memory = 8_000_000_000

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def get_device_properties(_index):
            return FakeProperties()

        @staticmethod
        def mem_get_info(_index):
            return 6_000_000_000, 8_000_000_000

    class FakeTorch:
        cuda = FakeCuda()

        class version:
            hip = None

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    result = gpu_info()
    assert result["available"] is True
    assert result["name"] == "Test GPU"
    assert result["memory_bytes"] == 8_000_000_000
    assert result["free_memory_bytes"] == 6_000_000_000
    assert result["backend"] == "CUDA"


def test_gpu_info_handles_torch_import_failure(monkeypatch):
    original_import = builtins.__import__

    def fail_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("torch unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_torch)
    result = gpu_info()
    assert result["available"] is False
    assert result["name"] is None
    assert "PyTorch unavailable" in result["reason"]


def test_memory_info_returns_non_negative_or_unknown_values():
    result = memory_info()
    assert set(result) == {"total_bytes", "available_bytes"}
    for key in ("total_bytes", "available_bytes"):
        assert result[key] is None or (
            isinstance(result[key], int) and result[key] >= 0
        )


def test_inspect_host_combines_local_memory_gpu_and_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "brain.preflight.memory_info",
        lambda: {"total_bytes": 16_000_000_000, "available_bytes": 12_000_000_000},
    )
    monkeypatch.setattr(
        "brain.preflight.gpu_info",
        lambda: {
            "available": True,
            "name": "Fixture GPU",
            "memory_bytes": 8_000_000_000,
            "free_memory_bytes": 7_000_000_000,
            "backend": "CUDA",
            "reason": None,
        },
    )
    result = inspect_host(tmp_path)
    assert result["gpu"]["name"] == "Fixture GPU"
    assert result["recommendation"]["profile"] == "gpu-small"
    assert result["disk"]["path"] == str(tmp_path.resolve())
    assert result["disk"]["free_bytes"] > 0
    assert "No benchmark or training run is started" in result["notice"]


def test_missing_hardware_information_never_claims_training_is_safe():
    result = recommend_training_config(
        total_ram_bytes=None,
        available_ram_bytes=None,
        gpu_memory_bytes=None,
        free_disk_bytes=None,
    )
    assert result["can_train"] is False
    assert result["config"] is None

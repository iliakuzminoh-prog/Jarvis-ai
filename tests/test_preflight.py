from __future__ import annotations

from types import SimpleNamespace

import pytest

from brain.preflight import (
    gpu_info,
    inspect_host,
    memory_info,
    recommend_training_config,
)


@pytest.mark.parametrize(
    "kwargs,profile,can_train",
    [
        (
            {
                "total_ram_bytes": 16_000_000_000,
                "available_ram_bytes": 10_000_000_000,
                "gpu_memory_bytes": 10_000_000_000,
                "free_disk_bytes": 20_000_000_000,
            },
            "gpu-standard",
            True,
        ),
        (
            {
                "total_ram_bytes": 12_000_000_000,
                "available_ram_bytes": 7_000_000_000,
                "gpu_memory_bytes": 5_000_000_000,
                "free_disk_bytes": 20_000_000_000,
            },
            "gpu-small",
            True,
        ),
        (
            {
                "total_ram_bytes": 24_000_000_000,
                "available_ram_bytes": 12_000_000_000,
                "gpu_memory_bytes": None,
                "free_disk_bytes": 20_000_000_000,
            },
            "cpu-small",
            True,
        ),
        (
            {
                "total_ram_bytes": 10_000_000_000,
                "available_ram_bytes": 5_000_000_000,
                "gpu_memory_bytes": None,
                "free_disk_bytes": 20_000_000_000,
            },
            "cpu-smoke-test",
            True,
        ),
        (
            {
                "total_ram_bytes": 4_000_000_000,
                "available_ram_bytes": 2_000_000_000,
                "gpu_memory_bytes": None,
                "free_disk_bytes": 20_000_000_000,
            },
            "inference-or-data-preparation-only",
            False,
        ),
        (
            {
                "total_ram_bytes": 32_000_000_000,
                "available_ram_bytes": 20_000_000_000,
                "gpu_memory_bytes": 16_000_000_000,
                "free_disk_bytes": 1_000_000_000,
            },
            "insufficient-storage",
            False,
        ),
    ],
)
def test_recommends_conservative_profiles(kwargs, profile, can_train):
    recommendation = recommend_training_config(**kwargs)
    assert recommendation["profile"] == profile
    assert recommendation["can_train"] is can_train
    if can_train:
        config = recommendation["config"]
        assert config["d_model"] >= 128
        assert config["layers"] >= 4
        assert config["batch_size"] >= 1
        assert config["sequence_length"] >= 256
    else:
        assert recommendation["config"] is None


def test_gpu_info_reports_no_accelerator_when_cuda_is_unavailable(monkeypatch):
    class FakeTorch:
        class version:
            hip = None

        class cuda:
            @staticmethod
            def is_available():
                return False

    import sys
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
            return (6_000_000_000, 8_000_000_000)

    class FakeTorch:
        cuda = FakeCuda()

        class version:
            hip = None

    import sys
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    result = gpu_info()
    assert result["available"] is True
    assert result["name"] == "Test GPU"
    assert result["memory_bytes"] == 8_000_000_000
    assert result["free_memory_bytes"] == 6_000_000_000
    assert result["backend"] == "CUDA"


def test_memory_info_handles_unknown_os_reporting(monkeypatch):
    import sys
    monkeypatch.setattr("os.name", "unusual", raising=False)
    monkeypatch.setitem(sys.modules, "ctypes", SimpleNamespace())
    # The test only asserts a safe, well-shaped result if the platform probe
    # cannot expose a supported memory API.
    result = memory_info()
    assert set(result) == {"total_bytes", "available_bytes"}
    assert (
        result["total_bytes"] is None
        or isinstance(result["total_bytes"], int)
    )


def test_inspect_host_combines_local_memory_gpu_and_disk_without_network(tmp_path, monkeypatch):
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
    assert "No benchmark or training run is started" in result["notice"]


def test_rejects_bad_profile_inputs_without_crashing():
    result = recommend_training_config(
        total_ram_bytes=None,
        available_ram_bytes=None,
        gpu_memory_bytes=None,
        free_disk_bytes=None,
    )
    assert result["can_train"] is False
    assert result["config"] is None

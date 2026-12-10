from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from brain.pipeline import ensure_fresh_output, fingerprint_files, quality_warnings, sha256_file


def test_sha256_and_input_fingerprint_are_reproducible(tmp_path: Path) -> None:
    source = tmp_path / "approved.jsonl"
    source.write_text('{"source":"manual","license":"CC0-1.0","approved":true}\n', encoding="utf-8")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    assert sha256_file(source) == expected
    assert fingerprint_files([source]) == [{
        "name": "approved.jsonl",
        "size_bytes": source.stat().st_size,
        "sha256": expected,
    }]


def test_fingerprint_rejects_missing_or_non_jsonl_inputs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fingerprint_files([tmp_path / "missing.jsonl"])
    invalid = tmp_path / "corpus.txt"
    invalid.write_text("not provenance-aware JSONL", encoding="utf-8")
    with pytest.raises(ValueError, match="JSONL"):
        fingerprint_files([invalid])


def test_experiment_output_never_overwrites_existing_files(tmp_path: Path) -> None:
    output = tmp_path / "run"
    ensure_fresh_output(output)
    assert output.is_dir()
    (output / "important.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        ensure_fresh_output(output)
    assert (output / "important.txt").read_text(encoding="utf-8") == "keep"


def test_pipeline_labels_tiny_corpora_as_experiments_not_a_capable_assistant() -> None:
    warnings = quality_warnings(record_count=24, token_count=4_000)
    assert len(warnings) == 2
    assert any("10,000" in warning for warning in warnings)
    assert any("100,000" in warning for warning in warnings)
    assert quality_warnings(record_count=20_000, token_count=2_000_000) == []


def test_full_pipeline_builds_checkpoint_and_runs_approved_benchmark(tmp_path: Path) -> None:
    import json
    from brain.pipeline import main

    corpus = tmp_path / "reviewed.jsonl"
    rows = []
    for index in range(32):
        rows.append({
            "prompt": f"Вопрос {index}: объясни простое правило для учебного примера.",
            "answer": (
                f"Ответ {index}: это учебный текст для проверки обучения собственного "
                "трансформера. Числа и слова различаются в каждой записи."
            ),
            "source": "project-written-smoke-corpus",
            "license": "CC0-1.0",
            "approved": True,
        })
    corpus.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )

    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(
        json.dumps({
            "id": "test-001",
            "question": "Что проверяет этот тест?",
            "reference_answer": "Он проверяет подготовку, обучение и инференс Jarvis.",
            "source": "project-written-smoke-benchmark",
            "license": "CC0-1.0",
            "approved": True,
            "category": "pipeline",
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    output = tmp_path / "jarvis-smoke-run"
    result = main([
        "--data", str(corpus),
        "--benchmark", str(benchmark),
        "--output", str(output),
        "--steps", "2",
        "--sequence-length", "16",
        "--batch-size", "1",
        "--gradient-accumulation", "1",
        "--d-model", "32",
        "--layers", "1",
        "--heads", "4",
        "--kv-heads", "4",
        "--experts", "4",
        "--experts-per-token", "2",
        "--moe-every-n-layers", "1",
        "--router-aux-loss-coef", "0.01",
        "--assistant-only-loss",
        "--vocab-size", "512",
        "--evaluate-every", "1",
        "--validation-batches", "1",
        "--max-eval-tokens", "2",
        "--cpu-threads", "1",
    ])

    assert result == 0
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stage"] == "completed"
    assert manifest["training_from_random_initialization"] is True
    assert manifest["third_party_chat_inference"] is False
    assert manifest["configuration"]["experts"] == 4
    assert manifest["configuration"]["assistant_only_loss"] is True
    assert manifest["training"]["assistant_only_loss"] is True
    assert manifest["training"]["architecture"]["experts_per_token"] == 2
    assert manifest["resource_estimate"]["parameters_total"] == manifest["training"]["parameters"]
    assert manifest["resource_estimate"]["inference_dtype_bytes"] == 2
    assert manifest["resource_estimate"]["training_parameter_and_adamw_state_gib_lower_bound"] > 0
    assert Path(manifest["checkpoint"]).is_file()
    assert Path(manifest["tokenizer"]).is_file()
    predictions = output / "benchmark-predictions.jsonl"
    assert predictions.is_file() and predictions.stat().st_size > 0
    assert manifest["evaluation"]["predicted"] == 1


def test_node_gateway_launches_local_jarvis_checkpoint_and_serves_chat(tmp_path: Path) -> None:
    """Smoke-test the real Node -> Python own-model process boundary."""
    import json
    import os
    import shutil
    import socket
    import subprocess
    import time
    from urllib.error import URLError
    from urllib.request import Request, urlopen

    import torch

    from brain.model import JarvisLanguageModel, ModelConfig
    from brain.tokenizer import JarvisTokenizer

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the gateway integration test")

    root = Path(__file__).resolve().parents[1]
    corpus = tmp_path / "tokenizer-corpus.txt"
    corpus.write_text(
        "\n".join(
            f"<|user|> Вопрос {index}? <|assistant|> Ответ Jarvis {index}. <|end|>"
            for index in range(40)
        ),
        encoding="utf-8",
    )
    tokenizer = JarvisTokenizer.train(corpus, tmp_path / "jarvis-tokenizer", vocab_size=512)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=4,
    )
    model = JarvisLanguageModel(config)
    checkpoint = tmp_path / "jarvis-smoke.pt"
    torch.save({
        "format_version": 2,
        "config": config.to_dict(),
        "model_state": model.state_dict(),
    }, checkpoint)

    def free_port() -> int:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    gateway_port = free_port()
    brain_port = free_port()
    access_key = "jarvis-test-access-" + ("k" * 40)
    env = os.environ.copy()
    env.update({
        "PORT": str(gateway_port),
        "JARVIS_WEB_ACCESS_KEY": access_key,
        "JARVIS_CHECKPOINT_PATH": str(checkpoint),
        "JARVIS_TOKENIZER_PATH": str(tokenizer.model_path),
        "JARVIS_BRAIN_PORT": str(brain_port),
        "PYTHONPATH": str(root) + os.pathsep + env.get("PYTHONPATH", ""),
        "PYTHONUNBUFFERED": "1",
    })
    log_path = tmp_path / "gateway.log"
    process: subprocess.Popen | None = None

    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [node, "server.js"],
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            base = f"http://127.0.0.1:{gateway_port}"
            health = None
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    break
                try:
                    with urlopen(base + "/api/health", timeout=2) as response:
                        health = json.loads(response.read().decode("utf-8"))
                    if health.get("configured") is True:
                        break
                except (URLError, TimeoutError, OSError):
                    time.sleep(0.25)

            log.flush()
            assert process.poll() is None, log_path.read_text(encoding="utf-8")
            assert health and health.get("configured") is True, log_path.read_text(encoding="utf-8")
            assert health.get("engine") == "jarvis-transformer"
            assert health.get("model") == "jarvis-own-checkpoint"
            assert health.get("features", {}).get("ownBrainCheckpoint") is True

            request = Request(
                base + "/api/chat",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "Привет, Jarvis."}],
                    "max_tokens": 4,
                }, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + access_key,
                },
                method="POST",
            )
            with urlopen(request, timeout=30) as response:
                result = json.loads(response.read().decode("utf-8"))
            assert result.get("engine") == "jarvis-transformer"
            assert result.get("model") == "jarvis-own-checkpoint"
            assert isinstance(result.get("choices"), list) and result["choices"]
            assert isinstance(result["choices"][0]["message"]["content"], str)
    finally:
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

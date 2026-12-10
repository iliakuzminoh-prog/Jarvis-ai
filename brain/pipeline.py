"""One-command reproducible training pipeline for Jarvis's own Transformer."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .model import ModelConfig
from .scale import estimate_model


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_files(paths: Sequence[Path]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input file does not exist: {path}")
        if path.suffix.casefold() != ".jsonl":
            raise ValueError(f"Only provenance-aware JSONL files are accepted: {path}")
        result.append({
            "name": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return result


def ensure_fresh_output(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(
            f"Experiment output is not empty: {path}. "
            "Choose a new directory; existing checkpoints will not be overwritten."
        )
    path.mkdir(parents=True, exist_ok=True)


def quality_warnings(record_count: int, token_count: int) -> list[str]:
    warnings: list[str] = []
    if record_count < 10_000:
        warnings.append(
            "Fewer than 10,000 approved training records: expect an experiment, "
            "not a broadly capable assistant."
        )
    if token_count < 100_000:
        warnings.append(
            "Fewer than 100,000 training tokens: this validates the pipeline, "
            "not useful general language ability."
        )
    return warnings


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = utc_now()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def run_stage(
    name: str,
    command: list[str],
    *,
    root: Path,
    log_path: Path,
    manifest: dict[str, Any],
    manifest_path: Path,
) -> None:
    manifest["stage"] = name
    manifest["stage_started_at"] = utc_now()
    manifest["commands"].append({"stage": name, "argv": command})
    write_manifest(manifest_path, manifest)

    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n===== {name} | {utc_now()} =====\n")
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(
            command,
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
        log.write(f"\n===== exit code: {result.returncode} =====\n")
        log.flush()

    manifest["stage_finished_at"] = utc_now()
    manifest["last_exit_code"] = result.returncode
    write_manifest(manifest_path, manifest)
    if result.returncode != 0:
        raise RuntimeError(
            f"Jarvis training stage '{name}' failed with exit code "
            f"{result.returncode}. Inspect {log_path}."
        )


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare data, train Jarvis's own Transformer, and evaluate it."
    )
    parser.add_argument("--data", nargs="+", required=True, help="Reviewed JSONL corpus files")
    parser.add_argument("--benchmark", required=True, help="Separate approved benchmark JSONL")
    parser.add_argument("--output", required=True, help="New experiment directory")
    parser.add_argument("--steps", type=positive_int, default=1_000)
    parser.add_argument("--sequence-length", type=positive_int, default=512)
    parser.add_argument("--batch-size", type=positive_int, default=2)
    parser.add_argument("--gradient-accumulation", type=positive_int, default=8)
    parser.add_argument("--d-model", type=positive_int, default=512)
    parser.add_argument("--layers", type=positive_int, default=8)
    parser.add_argument("--heads", type=positive_int, default=8)
    parser.add_argument("--kv-heads", type=positive_int, default=4)
    parser.add_argument("--experts", type=positive_int, default=1)
    parser.add_argument("--experts-per-token", type=positive_int, default=1)
    parser.add_argument("--moe-every-n-layers", type=positive_int, default=1)
    parser.add_argument("--router-aux-loss-coef", type=float, default=0.01)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument(
        "--assistant-only-loss",
        action="store_true",
        help="For chat records, train only on assistant answers rather than prompt tokens.",
    )
    parser.add_argument("--vocab-size", type=positive_int, default=8_000)
    parser.add_argument("--validation-percent", type=int, default=5)
    parser.add_argument("--evaluate-every", type=positive_int, default=100)
    parser.add_argument("--max-eval-tokens", type=positive_int, default=128)
    parser.add_argument("--validation-batches", type=positive_int, default=16)
    parser.add_argument("--cpu-threads", type=positive_int, default=4)
    parser.add_argument("--seed", type=int, default=20261208)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 1 <= args.validation_percent <= 20:
        raise SystemExit("--validation-percent must be between 1 and 20")
    if args.d_model % args.heads:
        raise SystemExit("--d-model must be divisible by --heads")
    if args.heads % args.kv_heads:
        raise SystemExit("--heads must be divisible by --kv-heads")
    if args.experts_per_token > args.experts:
        raise SystemExit("--experts-per-token cannot exceed --experts")
    if not math.isfinite(args.router_aux_loss_coef) or args.router_aux_loss_coef < 0:
        raise SystemExit("--router-aux-loss-coef must be finite and non-negative")
    if args.sequence_length < 8:
        raise SystemExit("--sequence-length must be at least 8")

    root = Path(__file__).resolve().parents[1]
    dataset_paths = [Path(item).expanduser().resolve() for item in args.data]
    benchmark_path = Path(args.benchmark).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not benchmark_path.is_file():
        raise FileNotFoundError(f"Benchmark file does not exist: {benchmark_path}")

    inputs = fingerprint_files(dataset_paths)
    scale_config = ModelConfig(
        vocab_size=args.vocab_size,
        context_length=args.sequence_length,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.kv_heads,
        n_experts=args.experts,
        experts_per_token=args.experts_per_token,
        moe_every_n_layers=args.moe_every_n_layers,
        router_aux_loss_coef=args.router_aux_loss_coef,
    )
    scale_config.validate()
    resource_estimate = estimate_model(
        scale_config,
        batch_size=args.batch_size,
        inference_dtype_bytes=2,
    )
    benchmark_fingerprint = {
        "name": benchmark_path.name,
        "size_bytes": benchmark_path.stat().st_size,
        "sha256": sha256_file(benchmark_path),
    }
    ensure_fresh_output(output)

    data_dir = output / "data"
    run_dir = output / "run"
    predictions_path = output / "benchmark-predictions.jsonl"
    log_path = output / "pipeline.log"
    manifest_path = output / "run_manifest.json"
    manifest: dict[str, Any] = {
        "format_version": 1,
        "project": "Jarvis own Transformer",
        "model_architecture": "decoder-only Transformer (RMSNorm, RoPE, GQA, SwiGLU)",
        "started_at": utc_now(),
        "updated_at": utc_now(),
        "stage": "initializing",
        "training_from_random_initialization": True,
        "third_party_chat_inference": False,
        "dataset_files": inputs,
        "benchmark_file": benchmark_fingerprint,
        "resource_estimate": resource_estimate,
        "configuration": {
            "steps": args.steps,
            "sequence_length": args.sequence_length,
            "batch_size": args.batch_size,
            "gradient_accumulation": args.gradient_accumulation,
            "d_model": args.d_model,
            "layers": args.layers,
            "heads": args.heads,
            "kv_heads": args.kv_heads,
            "experts": args.experts,
            "experts_per_token": args.experts_per_token,
            "moe_every_n_layers": args.moe_every_n_layers,
            "router_aux_loss_coef": args.router_aux_loss_coef,
            "activation_checkpointing": args.activation_checkpointing,
            "assistant_only_loss": args.assistant_only_loss,
            "vocab_size": args.vocab_size,
            "validation_percent": args.validation_percent,
            "seed": args.seed,
        },
        "commands": [],
        "quality_warnings": [],
    }
    write_manifest(manifest_path, manifest)

    try:
        prepare_command = [
            sys.executable, "-m", "brain.prepare",
            "--data", *[str(item) for item in dataset_paths],
            "--output", str(data_dir),
            "--vocab-size", str(args.vocab_size),
            "--validation-percent", str(args.validation_percent),
        ]
        run_stage(
            "prepare-data-and-tokenizer",
            prepare_command,
            root=root,
            log_path=log_path,
            manifest=manifest,
            manifest_path=manifest_path,
        )

        corpus_manifest = json.loads((data_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
        token_manifest = json.loads((data_dir / "tokenization_manifest.json").read_text(encoding="utf-8"))
        accepted = int(corpus_manifest.get("counts", {}).get("records_accepted", 0))
        token_count = (
            int(token_manifest.get("train", {}).get("tokens", 0))
            + int(token_manifest.get("validation", {}).get("tokens", 0))
        )
        manifest["corpus"] = corpus_manifest
        manifest["tokenization"] = token_manifest
        manifest["quality_warnings"] = quality_warnings(accepted, token_count)
        write_manifest(manifest_path, manifest)

        warmup_steps = min(100, max(0, args.steps // 10), args.steps - 1)
        evaluate_every = min(args.evaluate_every, args.steps)
        train_command = [
            sys.executable, "-m", "brain.train",
            "--train-tokens", str(data_dir / "train.bin"),
            "--validation-tokens", str(data_dir / "validation.bin"),
            "--tokenizer", str(data_dir / "tokenizer.model"),
            "--output", str(run_dir),
            "--steps", str(args.steps),
            "--sequence-length", str(args.sequence_length),
            "--batch-size", str(args.batch_size),
            "--gradient-accumulation", str(args.gradient_accumulation),
            "--d-model", str(args.d_model),
            "--layers", str(args.layers),
            "--heads", str(args.heads),
            "--kv-heads", str(args.kv_heads),
            "--experts", str(args.experts),
            "--experts-per-token", str(args.experts_per_token),
            "--moe-every-n-layers", str(args.moe_every_n_layers),
            "--router-aux-loss-coef", str(args.router_aux_loss_coef),
            "--warmup-steps", str(warmup_steps),
            "--evaluate-every", str(evaluate_every),
            "--validation-batches", str(args.validation_batches),
            "--cpu-threads", str(args.cpu_threads),
            "--seed", str(args.seed),
        ]
        if args.activation_checkpointing:
            train_command.append("--activation-checkpointing")
        if args.assistant_only_loss:
            train_command.append("--assistant-only-loss")
        run_stage(
            "train-from-random-initialization",
            train_command,
            root=root,
            log_path=log_path,
            manifest=manifest,
            manifest_path=manifest_path,
        )

        training_summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
        manifest["training"] = training_summary
        write_manifest(manifest_path, manifest)

        evaluate_command = [
            sys.executable, "-m", "brain.evaluate",
            "--checkpoint", str(run_dir / "jarvis-best.pt"),
            "--tokenizer", str(data_dir / "tokenizer.model"),
            "--benchmark", str(benchmark_path),
            "--output", str(predictions_path),
            "--max-tokens", str(args.max_eval_tokens),
        ]
        run_stage(
            "evaluate-held-out-benchmark",
            evaluate_command,
            root=root,
            log_path=log_path,
            manifest=manifest,
            manifest_path=manifest_path,
        )
        manifest["evaluation"] = json.loads(
            predictions_path.with_suffix(predictions_path.suffix + ".summary.json").read_text(encoding="utf-8")
        )
        manifest["stage"] = "completed"
        manifest["finished_at"] = utc_now()
        manifest["checkpoint"] = str(run_dir / "jarvis-best.pt")
        manifest["tokenizer"] = str(data_dir / "tokenizer.model")
        manifest["note"] = (
            "A completed run proves weights were produced and the benchmark was run. "
            "It does not prove general assistant quality; review benchmark predictions."
        )
        write_manifest(manifest_path, manifest)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    except BaseException as error:
        manifest["stage"] = "failed"
        manifest["failed_at"] = utc_now()
        manifest["error"] = f"{type(error).__name__}: {error}"
        write_manifest(manifest_path, manifest)
        raise


if __name__ == "__main__":
    raise SystemExit(main())

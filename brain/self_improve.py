"""Finite offline Jarvis improvement pipeline: curriculum -> prepare -> train -> evaluate.

This command uses only local files and Jarvis's own model. It creates a new run
directory, stores a phase manifest, uses distinct training/holdout seeds and
supports resuming completed/interrupted stages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .curriculum import MAX_CASES, _FAMILIES, generate_curriculum
from .curriculum_eval import run_local_curriculum
from .data import prepare_corpus, tokenize_text_file
from .preflight import inspect_host
from .tokenizer import JarvisTokenizer
from .server import format_messages
from .agent import AgentConfig
from .tool_protocol import CURRICULUM_TOOL_SYSTEM_PROMPT
from .train import train as train_model


class SelfImproveError(RuntimeError):
    """Raised when a bounded local improvement run cannot continue safely."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as destination:
            json.dump(value, destination, ensure_ascii=False, indent=2)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _input_manifest(paths: list[str | Path]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve(strict=True)
        if not path.is_file() or path.suffix.casefold() != ".jsonl":
            raise ValueError(f"Additional training data must be an existing JSONL file: {path}")
        result.append({
            "path": str(path),
            "sha256": _sha256_file(path),
            "size_bytes": path.stat().st_size,
        })
    return result


def _save_stage(
    state_path: Path,
    state: dict[str, Any],
    stage: str,
    *,
    status: str,
    details: dict[str, Any] | None = None,
) -> None:
    state["current_stage"] = stage
    state["stages"][stage] = {
        "status": status,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "details": details or {},
    }
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(state_path, state)


def _training_arguments(
    *,
    train_tokens: Path,
    validation_tokens: Path,
    tokenizer_path: Path,
    output_dir: Path,
    settings: dict[str, Any],
    steps: int,
    seed: int,
    resume_path: Path | None,
) -> SimpleNamespace:
    return SimpleNamespace(
        train_tokens=str(train_tokens),
        validation_tokens=str(validation_tokens),
        tokenizer=str(tokenizer_path),
        output=str(output_dir),
        steps=steps,
        sequence_length=settings["sequence_length"],
        batch_size=settings["batch_size"],
        gradient_accumulation=settings["gradient_accumulation"],
        d_model=settings["d_model"],
        layers=settings["layers"],
        heads=settings["heads"],
        kv_heads=settings["kv_heads"],
        dropout=0.0,
        learning_rate=3e-4,
        min_learning_rate=3e-5,
        warmup_steps=min(100, max(0, steps // 10)),
        weight_decay=0.1,
        gradient_clip=1.0,
        evaluate_every=max(1, min(100, steps)),
        validation_batches=4,
        early_stop_patience=5,
        minimum_improvement=0.001,
        seed=seed,
        cpu_threads=settings["cpu_threads"],
        resume=str(resume_path) if resume_path else None,
    )


def run_self_improve(
    *,
    run_dir: str | Path,
    curriculum_count: int = 100_000,
    evaluation_count: int = 1_000,
    steps: int = 1_000,
    seed: int = 20261205,
    extra_jsonl: list[str | Path] | None = None,
    families: tuple[str, ...] = _FAMILIES,
    vocab_size: int = 8_000,
    validation_percent: int = 5,
    max_output_gb: float = 10.0,
    evaluation_output_gb: float = 5.0,
    resume: bool = False,
    preflight_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one finite local training/evaluation cycle and save every stage."""
    if isinstance(curriculum_count, bool) or not isinstance(curriculum_count, int) or not 1 <= curriculum_count <= MAX_CASES:
        raise ValueError(f"curriculum_count must be between 1 and {MAX_CASES}")
    if isinstance(evaluation_count, bool) or not isinstance(evaluation_count, int) or not 1 <= evaluation_count <= MAX_CASES:
        raise ValueError(f"evaluation_count must be between 1 and {MAX_CASES}")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 10_000_000:
        raise ValueError("steps must be between 1 and 10000000")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63 - 1:
        raise ValueError("seed must be between 0 and 2^63-2")
    if not 512 <= vocab_size <= 100_000:
        raise ValueError("vocab_size must be between 512 and 100000")
    if not 1 <= validation_percent <= 20:
        raise ValueError("validation_percent must be between 1 and 20")
    if not 0.001 <= max_output_gb <= 500:
        raise ValueError("max_output_gb must be between 0.001 and 500")
    if not 0.001 <= evaluation_output_gb <= 500:
        raise ValueError("evaluation_output_gb must be between 0.001 and 500")
    if not families or any(family not in _FAMILIES for family in families):
        raise ValueError("families contains an unsupported curriculum task")

    run_path = Path(run_dir).expanduser().resolve()
    state_path = run_path / "run_state.json"
    additional_inputs = _input_manifest(extra_jsonl or [])
    eval_seed = seed + 1
    hardware = preflight_result or inspect_host(run_path.parent if run_path.parent.exists() else ".")
    recommendation = hardware.get("recommendation", {})
    if not recommendation.get("can_train") or not recommendation.get("config"):
        raise SelfImproveError(
            "Hardware preflight does not recommend training: "
            + str(recommendation.get("reason", "unknown hardware limitation"))
        )
    settings = dict(recommendation["config"])
    if settings.get("sequence_length", 0) < 1_024:
        raise SelfImproveError(
            "The selected hardware profile provides less than 1024 context tokens; "
            "local structured tool use requires at least 1024."
        )

    config = {
        "format_version": 1,
        "curriculum_count": curriculum_count,
        "evaluation_count": evaluation_count,
        "training_steps": steps,
        "training_seed": seed,
        "evaluation_seed": eval_seed,
        "families": list(families),
        "additional_inputs": additional_inputs,
        "vocab_size": vocab_size,
        "validation_percent": validation_percent,
        "max_output_gb": max_output_gb,
        "evaluation_output_gb": evaluation_output_gb,
        "hardware_profile": recommendation.get("profile"),
        "training_settings": settings,
    }

    if resume:
        if not run_path.is_dir() or not state_path.is_file():
            raise FileNotFoundError("Resume requires an existing run directory and run_state.json")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        stored_config = state.get("config", {})
        for key, expected in config.items():
            if key in {"max_output_gb", "evaluation_output_gb"}:
                previous_limit = stored_config.get(key)
                if (
                    not isinstance(previous_limit, (int, float))
                    or isinstance(previous_limit, bool)
                    or expected < previous_limit
                ):
                    option = "--max-output-gb" if key == "max_output_gb" else "--evaluation-output-gb"
                    raise ValueError(
                        f"Cannot resume: {option} may only be increased"
                    )
                continue
            if stored_config.get(key) != expected:
                raise ValueError(
                    f"Cannot resume: self-improve configuration or input hashes differ for {key}"
                )
        if config["max_output_gb"] > stored_config["max_output_gb"]:
            state["config"] = config
            state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            _atomic_json(state_path, state)
        if state.get("status") == "completed":
            return {
                "run_dir": str(run_path),
                "status": "completed",
                "resumed": True,
                "report": str(run_path / "self_improve_report.json"),
            }
    else:
        if run_path.exists():
            raise FileExistsError(
                f"Run directory already exists: {run_path}. Use --resume or choose a new directory."
            )
        run_path.mkdir(parents=True, exist_ok=False)
        state = {
            "config": config,
            "status": "running",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "current_stage": "initializing",
            "stages": {},
            "hardware_preflight": hardware,
        }
        _atomic_json(state_path, state)

    data_dir = run_path / "data"
    prepared_dir = run_path / "prepared"
    training_dir = run_path / "training"
    evaluation_dir = run_path / "evaluation"
    curriculum_path = data_dir / "training-curriculum.jsonl"
    prediction_path = evaluation_dir / "holdout-predictions.jsonl"
    checkpoint_path = training_dir / "jarvis-best.pt"
    tokenizer_path = prepared_dir / "tokenizer.model"
    started = time.monotonic()

    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        prepared_dir.mkdir(parents=True, exist_ok=True)
        training_dir.mkdir(parents=True, exist_ok=True)
        evaluation_dir.mkdir(parents=True, exist_ok=True)

        # Stage 1: a deterministic training curriculum.
        if state["stages"].get("curriculum", {}).get("status") != "completed":
            _save_stage(state_path, state, "curriculum", status="running")
            generated = generate_curriculum(
                output_path=curriculum_path,
                count=curriculum_count,
                seed=seed,
                families=families,
                batch_size=1_000,
                max_output_bytes=int(max_output_gb * 1_000_000_000),
                resume=curriculum_path.exists(),
            )
            if not generated["complete"]:
                raise SelfImproveError(
                    "Training curriculum stopped before completion: "
                    + str(generated.get("stop_reason"))
                )
            _save_stage(
                state_path, state, "curriculum", status="completed",
                details=generated,
            )

        # Stage 2: prepare a deduplicated corpus and local tokenizer.
        train_bin = prepared_dir / "train.bin"
        validation_bin = prepared_dir / "validation.bin"
        if state["stages"].get("corpus", {}).get("status") != "completed":
            _save_stage(state_path, state, "corpus", status="running")
            all_inputs = [curriculum_path] + [item["path"] for item in additional_inputs]
            corpus_manifest = prepare_corpus(
                all_inputs,
                prepared_dir,
                validation_percent=validation_percent,
            )
            tokenizer = JarvisTokenizer.train(
                prepared_dir / "train.txt",
                prepared_dir / "tokenizer",
                vocab_size=vocab_size,
            )
            tool_prompt = format_messages(
                [
                    {"role": "system", "content": AgentConfig().system_prompt},
                    {"role": "user", "content": "Create a local report."},
                    {"role": "system", "content": CURRICULUM_TOOL_SYSTEM_PROMPT},
                ]
            )
            tool_prompt_tokens = len(tokenizer.encode(tool_prompt, add_bos=True))
            if tool_prompt_tokens + 64 > settings["sequence_length"]:
                raise SelfImproveError(
                    "The local tool protocol requires "
                    f"{tool_prompt_tokens + 64} context tokens including response space, "
                    f"but the selected model context is {settings['sequence_length']}. "
                    "Use a larger-context training profile or a smaller tool registry."
                )
            train_stats = tokenize_text_file(tokenizer, prepared_dir / "train.txt", train_bin)
            validation_stats = tokenize_text_file(
                tokenizer, prepared_dir / "validation.txt", validation_bin
            )
            preparation = {
                "corpus_manifest": corpus_manifest,
                "vocab_size": tokenizer.vocab_size,
                "tool_prompt_tokens": tool_prompt_tokens,
                "training_context_length": settings["sequence_length"],
                "train": train_stats,
                "validation": validation_stats,
                "tokenizer_sha256": _sha256_file(tokenizer_path),
            }
            _save_stage(
                state_path, state, "corpus", status="completed",
                details=preparation,
            )
        else:
            if not all(path.is_file() for path in (train_bin, validation_bin, tokenizer_path)):
                raise SelfImproveError("Prepared corpus stage is marked complete but artifacts are missing")

        # Stage 3: train the local model; resume from jarvis-last.pt if interrupted.
        training_summary_path = training_dir / "training_summary.json"
        if state["stages"].get("training", {}).get("status") != "completed":
            _save_stage(state_path, state, "training", status="running")
            last_checkpoint = training_dir / "jarvis-last.pt"
            if training_summary_path.is_file() and checkpoint_path.is_file():
                training_summary = json.loads(training_summary_path.read_text(encoding="utf-8"))
            else:
                resume_checkpoint = last_checkpoint if last_checkpoint.is_file() else None
                args = _training_arguments(
                    train_tokens=train_bin,
                    validation_tokens=validation_bin,
                    tokenizer_path=tokenizer_path,
                    output_dir=training_dir,
                    settings=settings,
                    steps=steps,
                    seed=seed,
                    resume_path=resume_checkpoint,
                )
                trained_best = train_model(args)
                if Path(trained_best).resolve() != checkpoint_path.resolve() or not checkpoint_path.is_file():
                    raise SelfImproveError("Training returned without creating jarvis-best.pt")
                training_summary = (
                    json.loads(training_summary_path.read_text(encoding="utf-8"))
                    if training_summary_path.is_file()
                    else {"checkpoint": str(checkpoint_path)}
                )
            _save_stage(
                state_path, state, "training", status="completed",
                details=training_summary,
            )

        # Stage 4: evaluate on a deterministic held-out seed never used by training.
        if state["stages"].get("evaluation", {}).get("status") != "completed":
            _save_stage(state_path, state, "evaluation", status="running")
            evaluation = run_local_curriculum(
                checkpoint_path=checkpoint_path,
                tokenizer_path=tokenizer_path,
                output_path=prediction_path,
                count=evaluation_count,
                seed=eval_seed,
                families=families,
                batch_size=100,
                max_output_bytes=int(evaluation_output_gb * 1_000_000_000),
                resume=prediction_path.exists(),
            )
            if not evaluation.get("complete"):
                raise SelfImproveError("Held-out evaluation did not complete")
            _save_stage(
                state_path, state, "evaluation", status="completed",
                details=evaluation,
            )

        report = {
            "run_dir": str(run_path),
            "status": "completed",
            "training_seed": seed,
            "heldout_seed": eval_seed,
            "curriculum_count": curriculum_count,
            "evaluation_count": evaluation_count,
            "training_steps_requested": steps,
            "hardware_profile": recommendation.get("profile"),
            "training_settings": settings,
            "checkpoint": str(checkpoint_path),
            "tokenizer": str(tokenizer_path),
            "evaluation": state["stages"]["evaluation"]["details"],
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "interpretation": (
                "This is one finite local improvement cycle. It does not prove general intelligence. "
                "Check held-out accuracy and category/difficulty breakdown before changing the next run."
            ),
        }
        report_path = run_path / "self_improve_report.json"
        _atomic_json(report_path, report)
        state["status"] = "completed"
        state["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        state["report"] = str(report_path)
        _atomic_json(state_path, state)
        return report
    except Exception as error:
        state["status"] = "failed"
        state["error"] = {
            "stage": state.get("current_stage"),
            "type": error.__class__.__name__,
            "message": str(error)[:2_000],
        }
        state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(state_path, state)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one bounded local Jarvis curriculum-training-evaluation cycle"
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--curriculum-count", type=int, default=100_000)
    parser.add_argument("--evaluation-count", type=int, default=1_000)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--data", action="append", default=[], help="Additional local approved JSONL; repeat as needed")
    parser.add_argument("--families", nargs="+", choices=_FAMILIES, default=list(_FAMILIES))
    parser.add_argument("--vocab-size", type=int, default=8_000)
    parser.add_argument("--validation-percent", type=int, default=5)
    parser.add_argument("--max-output-gb", type=float, default=10.0)
    parser.add_argument("--evaluation-output-gb", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    hardware = inspect_host(Path(args.run_dir).expanduser().parent)
    if args.dry_run:
        print(json.dumps(hardware, ensure_ascii=False, indent=2))
        return
    report = run_self_improve(
        run_dir=args.run_dir,
        curriculum_count=args.curriculum_count,
        evaluation_count=args.evaluation_count,
        steps=args.steps,
        seed=args.seed,
        extra_jsonl=args.data,
        families=tuple(args.families),
        vocab_size=args.vocab_size,
        validation_percent=args.validation_percent,
        max_output_gb=args.max_output_gb,
        evaluation_output_gb=args.evaluation_output_gb,
        resume=args.resume,
        preflight_result=hardware,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

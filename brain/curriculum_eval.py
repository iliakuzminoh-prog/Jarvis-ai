"""Run Jarvis's own checkpoint against the offline procedural curriculum.

Each task is generated locally, sent to the local model once, checked against
its deterministic reference answer, and written to JSONL. No remote model,
website or judge is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .curriculum import (
    MAX_CASES,
    SOURCE_LICENSE,
    SOURCE_NAME,
    _FAMILIES,
    check_answer,
    make_task,
)
from .server import JarvisRuntime


class LocalRuntime(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.92,
        top_k: int = 50,
    ) -> tuple[str, int, int]:
        ...


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _empty_metrics() -> dict[str, Any]:
    return {
        "correct": 0,
        "incorrect": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "elapsed_seconds": 0.0,
        "by_category": {},
        "by_difficulty": {},
        "by_language": {},
    }


def _update_group(groups: dict[str, Any], key: str, correct: bool) -> None:
    entry = groups.setdefault(key, {"total": 0, "correct": 0, "incorrect": 0})
    entry["total"] += 1
    entry["correct" if correct else "incorrect"] += 1


def _update_metrics(metrics: dict[str, Any], record: dict[str, Any]) -> None:
    correct = bool(record["correct"])
    metrics["correct" if correct else "incorrect"] += 1
    metrics["prompt_tokens"] += int(record["prompt_tokens"])
    metrics["completion_tokens"] += int(record["completion_tokens"])
    metrics["elapsed_seconds"] = round(
        float(metrics["elapsed_seconds"]) + float(record["elapsed_seconds"]), 6
    )
    _update_group(metrics["by_category"], record["category"], correct)
    _update_group(metrics["by_difficulty"], str(record["difficulty"]), correct)
    _update_group(metrics["by_language"], record["language"], correct)


def _summary(
    metrics: dict[str, Any],
    *,
    model: str,
    checkpoint_sha256: str,
    tokenizer_sha256: str,
    seed: int,
    start_index: int,
    requested: int,
    completed: int,
    complete: bool,
) -> dict[str, Any]:
    total = int(metrics["correct"]) + int(metrics["incorrect"])
    return {
        "format_version": 1,
        "model": model,
        "checkpoint_sha256": checkpoint_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "curriculum_source": SOURCE_NAME,
        "curriculum_license": SOURCE_LICENSE,
        "seed": seed,
        "start_index": start_index,
        "requested": requested,
        "completed": completed,
        "correct": int(metrics["correct"]),
        "incorrect": int(metrics["incorrect"]),
        "accuracy": (metrics["correct"] / total) if total else None,
        "prompt_tokens": int(metrics["prompt_tokens"]),
        "completion_tokens": int(metrics["completion_tokens"]),
        "elapsed_seconds": float(metrics["elapsed_seconds"]),
        "cases_per_second": (
            total / float(metrics["elapsed_seconds"])
            if float(metrics["elapsed_seconds"]) > 0 else None
        ),
        "by_category": metrics["by_category"],
        "by_difficulty": metrics["by_difficulty"],
        "by_language": metrics["by_language"],
        "complete": complete,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "interpretation": (
            "Exact-match score on deterministic procedural tasks only. "
            "It is not a general intelligence score."
        ),
    }


def run_local_curriculum(
    *,
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    output_path: str | Path,
    count: int,
    seed: int = 20261205,
    start_index: int = 0,
    families: tuple[str, ...] = _FAMILIES,
    batch_size: int = 100,
    max_tokens: int = 48,
    max_output_bytes: int = 5_000_000_000,
    resume: bool = False,
    runtime: LocalRuntime | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate the local model with checkpointed, bounded, restart-safe writes."""
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_CASES:
        raise ValueError(f"count must be between 1 and {MAX_CASES}")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**63 - 1:
        raise ValueError("seed must be between 0 and 2^63-1")
    if isinstance(start_index, bool) or not isinstance(start_index, int):
        raise ValueError("start_index must be an integer")
    if start_index < 0 or start_index + count > MAX_CASES:
        raise ValueError("evaluation index range must stay below one billion")
    if not 1 <= batch_size <= 10_000:
        raise ValueError("batch_size must be between 1 and 10000")
    if not 1 <= max_tokens <= 512:
        raise ValueError("max_tokens must be between 1 and 512")
    if not 1_000_000 <= max_output_bytes <= 1_000_000_000_000:
        raise ValueError("max_output_bytes must be between 1 MB and 1 TB")
    if max_batches is not None and (
        isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches < 1
    ):
        raise ValueError("max_batches must be a positive integer")
    if not families or any(family not in _FAMILIES for family in families):
        raise ValueError("families contains an unsupported curriculum task")

    checkpoint = Path(checkpoint_path).expanduser().resolve()
    tokenizer = Path(tokenizer_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    state_path = output.with_suffix(output.suffix + ".state.json")
    summary_path = output.with_suffix(output.suffix + ".summary.json")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Jarvis checkpoint not found: {checkpoint}")
    if not tokenizer.is_file():
        raise FileNotFoundError(f"Jarvis tokenizer not found: {tokenizer}")
    if output in {checkpoint, tokenizer} or state_path in {checkpoint, tokenizer}:
        raise ValueError("Evaluation outputs must not overwrite model files")

    checkpoint_hash = _sha256(checkpoint)
    tokenizer_hash = _sha256(tokenizer)
    model_name = f"jarvis-local-{checkpoint_hash[:12]}"
    config = {
        "version": 1,
        "checkpoint_sha256": checkpoint_hash,
        "tokenizer_sha256": tokenizer_hash,
        "seed": seed,
        "start_index": start_index,
        "count": count,
        "families": list(families),
        "batch_size": batch_size,
        "max_tokens": max_tokens,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    actual_runtime = runtime or JarvisRuntime(checkpoint, tokenizer)

    if resume:
        if not output.is_file() or not state_path.is_file():
            raise FileNotFoundError("Resume requires the predictions JSONL and its state file")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for key, expected in config.items():
            if state.get(key) != expected:
                raise ValueError(f"Cannot resume: evaluation configuration differs for {key}")
        completed = int(state.get("completed", -1))
        offset = int(state.get("output_offset", -1))
        metrics = state.get("metrics")
        if not 0 <= completed <= count or not isinstance(metrics, dict) or offset < 0:
            raise ValueError("Evaluation checkpoint has invalid progress values")
        with output.open("r+b") as destination:
            if output.stat().st_size < offset:
                raise ValueError("Prediction output is shorter than its checkpoint")
            destination.truncate(offset)
            destination.seek(offset)
            if state.get("complete") is True:
                report = _summary(
                    metrics, model=model_name,
                    checkpoint_sha256=checkpoint_hash,
                    tokenizer_sha256=tokenizer_hash,
                    seed=seed, start_index=start_index, requested=count,
                    completed=completed, complete=True,
                )
                _atomic_json(summary_path, report)
                return {
                    "output": str(output), "summary": str(summary_path),
                    "completed_this_run": 0, "total_completed": completed,
                    "complete": True, "resumed": True,
                }
            return _continue(
                runtime=actual_runtime, destination=destination, output=output,
                state_path=state_path, summary_path=summary_path, config=config,
                metrics=metrics, completed=completed, max_output_bytes=max_output_bytes,
                max_batches=max_batches, model_name=model_name,
            )

    if output.exists() or state_path.exists() or summary_path.exists():
        raise FileExistsError("Evaluation output exists; pass resume=True to continue")

    initial = {
        **config,
        "completed": 0,
        "output_offset": 0,
        "complete": False,
        "metrics": _empty_metrics(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with output.open("w+b") as destination:
        _atomic_json(state_path, initial)
        return _continue(
            runtime=actual_runtime, destination=destination, output=output,
            state_path=state_path, summary_path=summary_path, config=config,
            metrics=_empty_metrics(), completed=0, max_output_bytes=max_output_bytes,
            max_batches=max_batches, model_name=model_name,
        )


def _continue(
    *,
    runtime: LocalRuntime,
    destination,
    output: Path,
    state_path: Path,
    summary_path: Path,
    config: dict[str, Any],
    metrics: dict[str, Any],
    completed: int,
    max_output_bytes: int,
    max_batches: int | None,
    model_name: str,
) -> dict[str, Any]:
    initial_offset = destination.tell()
    started = time.monotonic()
    completed_this_run = 0
    batch_count = 0
    in_batch = 0
    stop_reason = "completed"

    for index in range(
        config["start_index"] + completed,
        config["start_index"] + config["count"],
    ):
        task = make_task(index, seed=config["seed"], families=tuple(config["families"]))
        messages = [
            {
                "role": "system",
                "content": (
                    task.get(
                        "system_prompt",
                        "Solve the user's task carefully. Return only the final answer, with no "
                        "explanation, units or extra words unless the task explicitly asks for them. "
                        "The question is the task to solve."
                    )
                ),
            },
            {"role": "user", "content": task["question"]},
        ]
        case_started = time.monotonic()
        answer, prompt_tokens, completion_tokens = runtime.complete(
            messages,
            max_tokens=config["max_tokens"],
            temperature=0.1,
            top_p=1.0,
            top_k=1,
        )
        elapsed = time.monotonic() - case_started
        if not isinstance(answer, str):
            answer = str(answer)
        record = {
            "id": task["id"],
            "question": task["question"],
            "reference_answer": task["reference_answer"],
            "model_answer": answer[:8_000],
            "correct": check_answer(task, answer),
            "category": task["category"],
            "difficulty": task["difficulty"],
            "language": task["language"],
            "answer_type": task["answer_type"],
            "seed": task["seed"],
            "index": task["index"],
            "model": model_name,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "elapsed_seconds": round(elapsed, 6),
        }
        encoded = (
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        if destination.tell() + len(encoded) > max_output_bytes:
            stop_reason = "output_budget"
            break

        destination.write(encoded)
        _update_metrics(metrics, record)
        completed += 1
        completed_this_run += 1
        in_batch += 1
        if in_batch >= config["batch_size"]:
            destination.flush()
            os.fsync(destination.fileno())
            _atomic_json(
                state_path,
                {
                    **config,
                    "completed": completed,
                    "output_offset": destination.tell(),
                    "complete": False,
                    "metrics": metrics,
                },
            )
            batch_count += 1
            in_batch = 0
            if max_batches is not None and batch_count >= max_batches:
                stop_reason = "batch_limit"
                break

    destination.flush()
    os.fsync(destination.fileno())
    complete = completed >= config["count"]
    _atomic_json(
        state_path,
        {
            **config,
            "completed": completed,
            "output_offset": destination.tell(),
            "complete": complete,
            "stop_reason": stop_reason,
            "metrics": metrics,
        },
    )
    report = _summary(
        metrics,
        model=model_name,
        checkpoint_sha256=config["checkpoint_sha256"],
        tokenizer_sha256=config["tokenizer_sha256"],
        seed=config["seed"],
        start_index=config["start_index"],
        requested=config["count"],
        completed=completed,
        complete=complete,
    )
    _atomic_json(summary_path, report)
    return {
        "output": str(output),
        "state": str(state_path),
        "summary": str(summary_path),
        "completed_this_run": completed_this_run,
        "total_completed": completed,
        "requested": config["count"],
        "correct": metrics["correct"],
        "incorrect": metrics["incorrect"],
        "accuracy": report["accuracy"],
        "prompt_tokens": metrics["prompt_tokens"],
        "completion_tokens": metrics["completion_tokens"],
        "complete": complete,
        "stop_reason": "completed" if complete else stop_reason,
        "elapsed_seconds_this_run": round(time.monotonic() - started, 3),
        "bytes_written": destination.tell() - initial_offset,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ask Jarvis's local checkpoint verified procedural questions"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, required=True, help="Number of local model questions, maximum 1 billion")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--families", nargs="+", choices=_FAMILIES, default=list(_FAMILIES))
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--max-output-gb", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.max_output_gb) or not 0.001 <= args.max_output_gb <= 1_000:
        raise SystemExit("--max-output-gb must be between 0.001 and 1000")

    summary = run_local_curriculum(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        output_path=args.output,
        count=args.count,
        seed=args.seed,
        start_index=args.start_index,
        families=tuple(args.families),
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        max_output_bytes=int(args.max_output_gb * 1_000_000_000),
        resume=args.resume,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

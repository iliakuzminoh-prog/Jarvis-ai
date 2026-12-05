"""Offline benchmark prediction runner for Jarvis-owned checkpoints.

This module never calls a remote judge or model service. For procedural tasks
with known exact answers, use brain.curriculum_eval for deterministic grading.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

from .server import JarvisRuntime


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {error}") from error
            if isinstance(value, dict):
                yield value


def validate_benchmark_item(item: dict[str, Any], line_number: int) -> None:
    required = ("id", "question", "reference_answer", "source", "license")
    missing = [
        key for key in required
        if not isinstance(item.get(key), str) or not item[key].strip()
    ]
    if missing:
        raise ValueError(f"Benchmark line {line_number} is missing: {', '.join(missing)}")
    if item.get("approved") is not True:
        raise ValueError(f"Benchmark line {line_number} is not approved")
    if item["license"].strip().casefold() in {
        "unknown", "none", "unlicensed", "all rights reserved"
    }:
        raise ValueError(f"Benchmark line {line_number} has no permitted license metadata")


def evaluate_checkpoint(
    *,
    checkpoint: Path,
    tokenizer: Path,
    benchmark: Path,
    output: Path,
    max_tokens: int = 128,
    limit: int | None = None,
) -> dict[str, Any]:
    """Generate local checkpoint predictions and preserve their provenance."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if output.resolve() in {benchmark.resolve(), checkpoint.resolve(), tokenizer.resolve()}:
        raise ValueError("Output must not overwrite the benchmark, checkpoint, or tokenizer")
    if not benchmark.is_file():
        raise FileNotFoundError(benchmark)
    if not checkpoint.is_file() or not tokenizer.is_file():
        raise FileNotFoundError("Jarvis checkpoint or tokenizer file is missing")

    output.parent.mkdir(parents=True, exist_ok=True)
    completed_ids: set[str] = set()
    if output.exists():
        for record in iter_jsonl(output):
            record_id = record.get("id")
            if isinstance(record_id, str):
                completed_ids.add(record_id)

    runtime = JarvisRuntime(checkpoint, tokenizer)
    counts = {"seen": 0, "predicted": 0, "skipped_existing": 0}
    model_name = getattr(runtime, "model_name", "jarvis-local-checkpoint")

    with output.open("a", encoding="utf-8") as destination:
        for line_number, item in enumerate(iter_jsonl(benchmark), start=1):
            validate_benchmark_item(item, line_number)
            counts["seen"] += 1
            if item["id"] in completed_ids:
                counts["skipped_existing"] += 1
                continue
            if limit is not None and counts["predicted"] >= limit:
                break

            prediction, prompt_tokens, completion_tokens = runtime.complete(
                [
                    {
                        "role": "system",
                        "content": (
                            "Answer the question carefully. Do not claim to use tools that "
                            "were not called. State uncertainty rather than inventing facts."
                        ),
                    },
                    {"role": "user", "content": item["question"]},
                ],
                max_tokens=max_tokens,
                temperature=0.1,
                top_p=1.0,
                top_k=1,
            )
            record: dict[str, Any] = {
                "id": item["id"],
                "category": str(item.get("category", "uncategorized")),
                "question": item["question"],
                "reference_answer": item["reference_answer"],
                "jarvis_answer": prediction,
                "source": item["source"],
                "license": item["license"],
                "approved": True,
                "model": model_name,
                "checkpoint": str(checkpoint),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")
            destination.flush()
            completed_ids.add(item["id"])
            counts["predicted"] += 1

    summary: dict[str, Any] = {
        **counts,
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer),
        "benchmark": str(benchmark),
        "output": str(output),
        "model": model_name,
        "grading": "not_performed",
        "note": (
            "Predictions are not graded here. Use brain.curriculum_eval for exact "
            "grading of procedural tasks with deterministic reference answers."
        ),
    }
    output.with_suffix(output.suffix + ".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate predictions from a local Jarvis checkpoint"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    summary = evaluate_checkpoint(
        checkpoint=Path(args.checkpoint),
        tokenizer=Path(args.tokenizer),
        benchmark=Path(args.benchmark),
        output=Path(args.output),
        max_tokens=args.max_tokens,
        limit=args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

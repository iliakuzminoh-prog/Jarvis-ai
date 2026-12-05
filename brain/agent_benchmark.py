"""Resumable execution of approved or explicitly selected stress benchmarks.

Unlike brain.stress, this module actually calls the configured Jarvis agent.
It records model answers and tool events, but does not automatically grade them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from itertools import chain
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .agent import Agent
from .agent_server import build_agent

_REJECTED_LICENSES = {"unknown", "none", "unlicensed", "all rights reserved"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_state(path: Path, state: dict[str, Any]) -> None:
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(state, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def iter_benchmark_items(
    path: Path,
    *,
    include_unreviewed: bool,
) -> Iterator[dict[str, Any]]:
    """Read and validate one JSONL item at a time."""
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid benchmark JSONL at {path}:{line_number}: {error}"
                ) from error
            if not isinstance(item, dict):
                raise ValueError(f"Benchmark line {line_number} must be a JSON object")

            required = ("id", "source", "license", "reference_answer")
            missing = [
                key for key in required
                if not isinstance(item.get(key), str) or not item[key].strip()
            ]
            if missing:
                raise ValueError(
                    f"Benchmark line {line_number} is missing: {', '.join(missing)}"
                )
            prompt = item.get("question", item.get("prompt"))
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Benchmark line {line_number} has no question/prompt")
            if item.get("license", "").strip().casefold() in _REJECTED_LICENSES:
                raise ValueError(f"Benchmark line {line_number} has rejected license metadata")
            approved = item.get("approved")
            if not isinstance(approved, bool):
                raise ValueError(
                    f"Benchmark line {line_number} must declare approved as a boolean"
                )
            if not approved and not include_unreviewed:
                raise ValueError(
                    f"Benchmark line {line_number} is not approved; "
                    "pass include_unreviewed=True only for exploratory stress runs"
                )

            yield {
                **item,
                "question": prompt.strip(),
                "approved": approved,
                "_line_number": line_number,
            }


def run_agent_benchmark(
    *,
    agent: Agent,
    model_name: str,
    input_path: str | Path,
    output_path: str | Path,
    limit: int,
    batch_size: int = 25,
    include_unreviewed: bool = False,
    resume: bool = False,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Run at most limit model calls with atomic, resumable JSONL checkpoints.

    max_batches is test-only and simulates a process interruption after a
    committed batch. The output is append-only between checkpoints.
    """
    if not model_name.strip():
        raise ValueError("model_name cannot be empty")
    if limit < 1:
        raise ValueError("limit must be explicitly set to a positive number of benchmark cases")
    if not 1 <= batch_size <= 1_000:
        raise ValueError("batch_size must be between 1 and 1000")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive")

    source = Path(input_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    state_path = output.with_suffix(output.suffix + ".state.json")
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == output or source == state_path:
        raise ValueError("Output and state files must not overwrite the source benchmark")

    source_hash = _sha256_file(source)
    config = {
        "version": 1,
        "input_sha256": source_hash,
        "model_name": model_name,
        "limit": limit,
        "batch_size": batch_size,
        "include_unreviewed": include_unreviewed,
        "agent_max_steps": agent.config.max_steps,
        "agent_max_tool_calls": agent.config.max_tool_calls,
        "agent_max_tool_output_chars": agent.config.max_total_tool_output_chars,
        "agent_max_calls_per_tool": dict(agent.config.max_calls_per_tool),
        "tool_names": list(agent.registry.names()),
    }
    output.parent.mkdir(parents=True, exist_ok=True)

    if resume:
        if not output.is_file():
            raise FileNotFoundError("Resume requires an existing output JSONL file")
        if not state_path.is_file():
            if output.stat().st_size != 0:
                raise FileNotFoundError("Resume requires the output state sidecar")
            state = {
                **config,
                "completed_cases": 0,
                "output_offset": 0,
                "complete": False,
            }
            _write_state(state_path, state)
        else:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        for key, expected in config.items():
            if state.get(key) != expected:
                raise ValueError(f"Cannot resume: run configuration differs for {key}")
        completed = int(state.get("completed_cases", -1))
        output_offset = int(state.get("output_offset", -1))
        if completed < 0 or output_offset < 0:
            raise ValueError("Run state contains invalid progress values")
        with output.open("r+b") as destination:
            if output.stat().st_size < output_offset:
                raise ValueError("Output file is shorter than its saved checkpoint")
            destination.truncate(output_offset)
            destination.seek(output_offset)
            if state.get("complete") is True:
                return {
                    "model": model_name,
                    "input": str(source),
                    "output": str(output),
                    "cases_executed_this_run": 0,
                    "total_completed": completed,
                    "complete": True,
                    "resumed": True,
                    "state": str(state_path),
                }
            return _continue_run(
                agent=agent,
                source=source,
                output=output,
                state_path=state_path,
                destination=destination,
                config=config,
                completed=completed,
                batch_size=batch_size,
                max_batches=max_batches,
            )

    if output.exists() or state_path.exists():
        raise FileExistsError(
            "Output or state already exists. Choose another path or pass resume=True."
        )

    # Validate the first record before creating output/state files. A bad first
    # row must not leave an empty, unusable run that then blocks a corrected retry.
    source_items = iter_benchmark_items(
        source,
        include_unreviewed=include_unreviewed,
    )
    first_item = next(source_items, None)
    if first_item is None:
        raise ValueError("Benchmark input contains no usable records")
    initial_items = chain((first_item,), source_items)

    initial_state = {
        **config,
        "completed_cases": 0,
        "output_offset": 0,
        "complete": False,
    }
    with output.open("w+b") as destination:
        _write_state(state_path, initial_state)
        return _continue_run(
            agent=agent,
            source=source,
            output=output,
            state_path=state_path,
            destination=destination,
            config=config,
            completed=0,
            batch_size=batch_size,
            max_batches=max_batches,
            items=initial_items,
        )


def _continue_run(
    *,
    agent: Agent,
    source: Path,
    output: Path,
    state_path: Path,
    destination,
    config: dict[str, Any],
    completed: int,
    batch_size: int,
    max_batches: int | None,
    items: Iterator[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    generated_this_run = 0
    in_batch = 0
    batches = 0
    source_position = 0
    stopped_by_batch_limit = False

    if items is None:
        items = iter_benchmark_items(
            source,
            include_unreviewed=config["include_unreviewed"],
        )
    for item in items:
        if source_position < completed:
            source_position += 1
            continue
        if completed >= config["limit"]:
            break

        case_started = time.monotonic()
        result = agent.run([{"role": "user", "content": item["question"]}])
        elapsed = time.monotonic() - case_started
        record: dict[str, Any] = {
            "id": item["id"],
            "base_id": item.get("base_id"),
            "variant_index": item.get("variant_index"),
            "question": item["question"],
            "reference_answer": item["reference_answer"],
            "source": item["source"],
            "license": item["license"],
            "approved": item["approved"],
            "review_status": item.get("review_status", "approved_source_item"),
            "model": config["model_name"],
            "answer": result.content,
            "agent_steps": result.steps,
            "tool_calls": result.tool_calls,
            "stop_reason": result.stop_reason,
            "tool_events": list(result.tool_events),
            "elapsed_seconds": round(elapsed, 6),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if isinstance(item.get("mutation"), str):
            record["mutation"] = item["mutation"]
        destination.write(
            (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        )
        source_position += 1
        completed += 1
        generated_this_run += 1
        in_batch += 1

        if in_batch >= batch_size:
            destination.flush()
            os.fsync(destination.fileno())
            _write_state(
                state_path,
                {
                    **config,
                    "completed_cases": completed,
                    "output_offset": destination.tell(),
                    "complete": False,
                },
            )
            batches += 1
            in_batch = 0
            if max_batches is not None and batches >= max_batches:
                stopped_by_batch_limit = True
                break

    if source_position < completed:
        raise ValueError("Run state claims more completed cases than the input can provide")

    destination.flush()
    os.fsync(destination.fileno())
    complete = completed >= config["limit"] or not stopped_by_batch_limit
    _write_state(
        state_path,
        {
            **config,
            "completed_cases": completed,
            "output_offset": destination.tell(),
            "complete": complete,
        },
    )
    return {
        "model": config["model_name"],
        "input": str(source),
        "output": str(output),
        "cases_executed_this_run": generated_this_run,
        "total_completed": completed,
        "complete": complete,
        "resumed": completed > generated_this_run,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "state": str(state_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Jarvis on a bounded benchmark and save resumable predictions"
    )
    parser.add_argument("--input", required=True, help="Approved benchmark or stress JSONL")
    parser.add_argument("--output", required=True, help="Prediction JSONL output")
    parser.add_argument("--workspace", default="./jarvis-workspace")
    parser.add_argument("--checkpoint", default=None, help="Local Jarvis checkpoint; defaults to JARVIS_CHECKPOINT")
    parser.add_argument("--tokenizer", default=None, help="Local Jarvis tokenizer; defaults to JARVIS_TOKENIZER")
    parser.add_argument(
        "--backend",
        choices=("native", "local-api"),
        default=os.environ.get("JARVIS_MODEL_BACKEND", "native"),
    )
    parser.add_argument(
        "--model-api-base-url",
        default=os.environ.get("JARVIS_MODEL_API_BASE_URL", "http://127.0.0.1:11434/v1"),
    )
    parser.add_argument(
        "--model-api-model",
        default=os.environ.get("JARVIS_MODEL_API_MODEL", "qwen3.5:0.8b"),
    )
    parser.add_argument(
        "--model-api-key",
        default=os.environ.get("JARVIS_MODEL_API_KEY", "EMPTY"),
    )
    parser.add_argument("--limit", type=int, required=True, help="Maximum number of benchmark cases (each may require multiple model calls)")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--include-unreviewed", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tool-calls", type=int, default=12)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    checkpoint = args.checkpoint or os.environ.get("JARVIS_CHECKPOINT", "")
    tokenizer = args.tokenizer or os.environ.get("JARVIS_TOKENIZER", "")
    if args.backend == "native" and (not checkpoint or not tokenizer):
        raise SystemExit(
            "Native backend requires --checkpoint/--tokenizer or "
            "JARVIS_CHECKPOINT/JARVIS_TOKENIZER. Use --backend local-api for a local model server."
        )

    agent = build_agent(
        checkpoint_path=checkpoint or None,
        tokenizer_path=tokenizer or None,
        workspace=args.workspace,
        max_steps=args.max_steps,
        max_tool_calls=args.max_tool_calls,
        backend=args.backend,
        local_api_base_url=args.model_api_base_url,
        local_api_model=args.model_api_model,
        local_api_key=args.model_api_key,
    )
    model_name = getattr(agent.provider, "model_name", "jarvis-local-checkpoint")
    summary = run_agent_benchmark(
        agent=agent,
        model_name=model_name,
        input_path=args.input,
        output_path=args.output,
        limit=args.limit,
        batch_size=args.batch_size,
        include_unreviewed=args.include_unreviewed,
        resume=args.resume,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

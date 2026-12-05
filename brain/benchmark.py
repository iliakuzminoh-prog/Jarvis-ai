"""Fully offline, deterministic capability checks for Jarvis checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from .server import JarvisRuntime

_ALLOWED_CHECKS = {"exact", "contains_all", "contains_any", "json_exact"}
_REJECTED_LICENSES = {"unknown", "none", "unlicensed", "all rights reserved"}


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"Benchmark line {line_number} must contain a JSON object")
            yield value


def normalize_answer(value: str) -> str:
    """Normalize Unicode and whitespace without discarding meaningful punctuation."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(normalized.split())


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("json_exact expected value must be valid JSON data") from error


def validate_check(check: Any, item_id: str) -> None:
    if not isinstance(check, dict):
        raise ValueError(f"Benchmark item {item_id!r} must contain a check object")
    check_type = check.get("type")
    if not isinstance(check_type, str) or check_type not in _ALLOWED_CHECKS:
        raise ValueError(
            f"Benchmark item {item_id!r} has unsupported check type {check_type!r}"
        )
    if check_type == "exact":
        if not isinstance(check.get("expected"), str):
            raise ValueError(f"Benchmark item {item_id!r}: exact.expected must be text")
    elif check_type in {"contains_all", "contains_any"}:
        needles = check.get("needles")
        if (
            not isinstance(needles, list)
            or not needles
            or not all(isinstance(value, str) and value.strip() for value in needles)
        ):
            raise ValueError(
                f"Benchmark item {item_id!r}: {check_type}.needles must be "
                "a non-empty array of non-empty strings"
            )
    else:
        if "expected" not in check:
            raise ValueError(f"Benchmark item {item_id!r}: json_exact.expected is required")
        _canonical_json(check["expected"])


def validate_item(item: dict[str, Any], line_number: int) -> None:
    required = ("id", "question", "reference_answer", "source", "license")
    missing = [
        key for key in required
        if not isinstance(item.get(key), str) or not item[key].strip()
    ]
    if missing:
        raise ValueError(f"Benchmark line {line_number} is missing: {', '.join(missing)}")
    if item.get("approved") is not True:
        raise ValueError(f"Benchmark line {line_number} is not approved")
    if item["license"].strip().casefold() in _REJECTED_LICENSES:
        raise ValueError(f"Benchmark line {line_number} has no permitted license metadata")
    category = item.get("category", "uncategorized")
    if not isinstance(category, str) or not category.strip():
        raise ValueError(f"Benchmark line {line_number} has an invalid category")
    validate_check(item.get("check"), item["id"])


def load_benchmark(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_number, item in enumerate(iter_jsonl(path), start=1):
        validate_item(item, line_number)
        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate benchmark id {item['id']!r} at line {line_number}")
        seen_ids.add(item["id"])
        items.append(item)
    if not items:
        raise ValueError("Benchmark contains no test items")
    return items


def _extract_json_answer(prediction: str) -> Any:
    candidate = prediction.strip()
    fence = chr(96) * 3
    if candidate.startswith(fence):
        lines = candidate.splitlines()
        if lines and lines[0].lstrip().startswith(fence):
            lines = lines[1:]
        if lines and lines[-1].strip() == fence:
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as error:
        raise ValueError("model answer is not one complete JSON value") from error


def check_answer(check: dict[str, Any], prediction: str) -> dict[str, Any]:
    """Apply a transparent local check and return pass/fail diagnostics."""
    check_type = check["type"]
    if check_type == "exact":
        expected = check["expected"]
        passed = normalize_answer(prediction) == normalize_answer(expected)
        return {"type": check_type, "passed": passed, "expected": expected}

    if check_type in {"contains_all", "contains_any"}:
        normalized = normalize_answer(prediction)
        needles = check["needles"]
        matched = [
            needle for needle in needles
            if normalize_answer(needle) in normalized
        ]
        missing = [needle for needle in needles if needle not in matched]
        passed = (
            len(matched) == len(needles)
            if check_type == "contains_all"
            else bool(matched)
        )
        return {
            "type": check_type,
            "passed": passed,
            "matched": matched,
            "missing": missing,
            "needles": needles,
        }

    if check_type == "json_exact":
        try:
            actual = _extract_json_answer(prediction)
            passed = _canonical_json(actual) == _canonical_json(check["expected"])
            error = None
        except ValueError as exception:
            actual = None
            passed = False
            error = str(exception)
        result = {
            "type": check_type,
            "passed": passed,
            "expected": check["expected"],
            "actual": actual,
        }
        if error is not None:
            result["error"] = error
        return result

    raise ValueError(f"Unsupported check type: {check_type}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json_write(destination: Path, value: dict[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(value, temporary, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def evaluate_checkpoint(
    *,
    checkpoint: Path,
    tokenizer: Path,
    benchmark: Path,
    output: Path,
    max_tokens: int = 128,
    limit: int | None = None,
    knowledge_index: Path | None = None,
    allow_transformer_fallback: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not tokenizer.is_file():
        raise FileNotFoundError(tokenizer)
    if knowledge_index is not None and not knowledge_index.is_file():
        raise FileNotFoundError(knowledge_index)
    if not isinstance(allow_transformer_fallback, bool):
        raise ValueError("allow_transformer_fallback must be a boolean")

    checkpoint = checkpoint.resolve()
    tokenizer = tokenizer.resolve()
    benchmark = benchmark.resolve()
    knowledge_index = knowledge_index.resolve() if knowledge_index is not None else None
    output = output.resolve()
    summary_path = output.with_suffix(output.suffix + ".summary.json")
    protected_paths = {checkpoint, tokenizer, benchmark}
    if knowledge_index is not None:
        protected_paths.add(knowledge_index)
    if output in protected_paths or summary_path in protected_paths:
        raise ValueError("Evaluation outputs must not overwrite input files")
    if (output.exists() or summary_path.exists()) and not overwrite:
        raise FileExistsError(
            f"Evaluation output already exists: {output}. "
            "Choose a new path or pass --overwrite."
        )

    items = load_benchmark(benchmark)
    selected_items = items[:limit] if limit is not None else items
    checkpoint_hash = sha256_file(checkpoint)
    benchmark_hash = sha256_file(benchmark)
    knowledge_index_hash = (
        sha256_file(knowledge_index) if knowledge_index is not None else None
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    total_passed = 0
    by_category: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "passed": 0}
    )
    by_engine: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "passed": 0}
    )
    runtime = (
        JarvisRuntime(checkpoint, tokenizer)
        if knowledge_index is None
        else JarvisRuntime(
            checkpoint,
            tokenizer,
            knowledge_index_path=knowledge_index,
        )
    )

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent,
            prefix=f".{output.name}.", suffix=".tmp", delete=False,
        ) as destination:
            temporary_path = Path(destination.name)
            for item in selected_items:
                routed = runtime.route_question(
                    item["question"],
                    system_prompt=(
                        "You are Jarvis. Follow output constraints exactly. "
                        "Do not claim to have used tools that were not called."
                    ),
                    allow_transformer_fallback=allow_transformer_fallback,
                    max_tokens=max_tokens,
                    temperature=0.1,
                    top_p=1.0,
                    top_k=1,
                )
                prediction = routed["answer"]
                prompt_tokens = routed["prompt_tokens"]
                completion_tokens = routed["completion_tokens"]
                engine = routed["engine"]
                result = check_answer(item["check"], prediction)
                category = item.get("category", "uncategorized")
                result_record = {
                    "id": item["id"],
                    "category": category,
                    "question": item["question"],
                    "reference_answer": item["reference_answer"],
                    "jarvis_answer": prediction,
                    "check": result,
                    "passed": result["passed"],
                    "engine": engine,
                    "knowledge_available": routed["knowledge_available"],
                    "knowledge_found": routed["knowledge_found"],
                    "knowledge_confidence": routed["knowledge_confidence"],
                    "supporting_source_count": routed["supporting_source_count"],
                    "knowledge_reason": routed["knowledge_reason"],
                    "sources": routed["sources"],
                    "source": item["source"],
                    "license": item["license"],
                    "checkpoint_sha256": checkpoint_hash,
                    "benchmark_sha256": benchmark_hash,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }
                destination.write(
                    json.dumps(result_record, ensure_ascii=False, allow_nan=False) + "\n"
                )
                total_passed += int(result["passed"])
                by_category[category]["total"] += 1
                by_category[category]["passed"] += int(result["passed"])
                by_engine[engine]["total"] += 1
                by_engine[engine]["passed"] += int(result["passed"])
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary_path, output)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    categories = {
        category: {
            **counts,
            "accuracy": counts["passed"] / counts["total"],
        }
        for category, counts in sorted(by_category.items())
    }
    engines = {
        engine: {
            **counts,
            "accuracy": counts["passed"] / counts["total"],
        }
        for engine, counts in sorted(by_engine.items())
    }
    summary = {
        "benchmark_version": "jarvis-core-v1",
        "items_in_suite": len(items),
        "items_evaluated": len(selected_items),
        "passed": total_passed,
        "failed": len(selected_items) - total_passed,
        "accuracy": total_passed / len(selected_items),
        "by_category": categories,
        "by_engine": engines,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "tokenizer": str(tokenizer),
        "benchmark": str(benchmark),
        "benchmark_sha256": benchmark_hash,
        "knowledge_index": str(knowledge_index) if knowledge_index is not None else None,
        "knowledge_index_sha256": knowledge_index_hash,
        "allow_transformer_fallback": allow_transformer_fallback,
        "output": str(output),
        "max_tokens": max_tokens,
        "scoring": "local deterministic checks; no hosted model or external judge",
        "limitations": (
            "This suite measures a small set of exact/keyword/JSON tasks. Each prediction "
            "records its engine, so deterministic local-tool answers are not mistaken for "
            "Transformer language ability. It is not a comprehensive language, reasoning, "
            "safety, or AGI evaluation."
        ),
    }
    _atomic_json_write(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Jarvis's fixed, fully offline capability benchmark"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--knowledge-index", type=Path, default=None)
    parser.add_argument(
        "--allow-transformer-fallback",
        action="store_true",
        help="Allow generation when a configured knowledge index has insufficient evidence",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace both output files only after a successful evaluation",
    )
    args = parser.parse_args()
    summary = evaluate_checkpoint(
        checkpoint=Path(args.checkpoint),
        tokenizer=Path(args.tokenizer),
        benchmark=Path(args.benchmark),
        output=Path(args.output),
        max_tokens=args.max_tokens,
        limit=args.limit,
        knowledge_index=args.knowledge_index,
        allow_transformer_fallback=args.allow_transformer_fallback,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

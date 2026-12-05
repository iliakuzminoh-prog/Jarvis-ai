"""Deterministic, privacy-conscious audit of local Jarvis training JSONL.

This tool reports dataset quality and provenance signals. It never approves
records, rewrites source files, or prints training text into its report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator


_REJECTED_LICENSES = {"unknown", "none", "unlicensed", "all rights reserved"}
_EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    return _WHITESPACE_RE.sub(
        " ",
        unicodedata.normalize("NFKC", value).casefold().replace("ё", "е"),
    ).strip()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row {path}:{line_number} must be an object")
            yield line_number, value


def _extract_sample(record: dict[str, Any]) -> tuple[str, str, str]:
    """Return display-independent prompt, answer, and combined sample text."""
    text = record.get("text")
    if isinstance(text, str) and text.strip():
        normalized = text.strip()
        return "", "", normalized

    prompt = record.get("prompt")
    answer = record.get("answer")
    if isinstance(prompt, str) and isinstance(answer, str):
        prompt = prompt.strip()
        answer = answer.strip()
        if prompt and answer:
            return prompt, answer, f"{prompt}\n{answer}"

    messages = record.get("messages")
    if isinstance(messages, list) and messages and isinstance(answer, str) and answer.strip():
        pieces: list[str] = []
        for message in messages:
            if (
                isinstance(message, dict)
                and message.get("role") in {"user", "assistant"}
                and isinstance(message.get("content"), str)
            ):
                pieces.append(f"{message['role']}: {message['content'].strip()}")
        if pieces:
            prompt_text = "\n".join(pieces)
            return prompt_text, answer.strip(), f"{prompt_text}\nassistant: {answer.strip()}"

    return "", "", ""


def _guess_language(text: str) -> str:
    cyrillic = 0
    latin = 0
    for character in text:
        if not character.isalpha():
            continue
        name = unicodedata.name(character, "")
        if "CYRILLIC" in name:
            cyrillic += 1
        elif "LATIN" in name:
            latin += 1
    total = cyrillic + latin
    if total < 8:
        return "undetermined"
    if cyrillic / total >= 0.75:
        return "ru-script"
    if latin / total >= 0.75:
        return "latin-script"
    return "mixed-script"


def _atomic_json_write(destination: Path, payload: dict[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as target:
            temporary = Path(target.name)
            json.dump(payload, target, ensure_ascii=False, indent=2, allow_nan=False)
            target.write("\n")
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def audit_corpus(
    input_paths: list[str | Path],
    *,
    min_chars: int = 80,
    max_chars: int = 100_000,
) -> dict[str, Any]:
    """Audit reviewed local JSONL rows without changing or exposing their text."""
    if not input_paths:
        raise ValueError("At least one JSONL input path is required")
    if min_chars < 1:
        raise ValueError("min_chars must be positive")
    if max_chars <= min_chars:
        raise ValueError("max_chars must be greater than min_chars")

    counters: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    seen_samples: set[str] = set()
    prompt_answers: dict[str, set[str]] = defaultdict(set)
    possible_email_rows = 0
    possible_phone_rows = 0
    possible_url_rows = 0
    approved_chars = 0
    approved_answer_chars = 0
    files: list[dict[str, Any]] = []

    for raw_path in input_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix.casefold() != ".jsonl":
            raise ValueError(f"Only JSONL input files are supported: {path}")

        file_rows = 0
        for line_number, record in _iter_jsonl(path):
            file_rows += 1
            counters["rows_seen"] += 1

            approval = record.get("approved")
            if approval is True:
                counters["rows_approved"] += 1
            elif approval is False:
                counters["rows_explicitly_unapproved"] += 1
                continue
            else:
                counters["rows_missing_approval"] += 1
                continue

            source = record.get("source")
            license_name = record.get("license")
            if not isinstance(source, str) or not source.strip():
                counters["approved_rows_missing_source"] += 1
                continue
            if not isinstance(license_name, str) or not license_name.strip():
                counters["approved_rows_missing_license"] += 1
                continue
            if license_name.strip().casefold() in _REJECTED_LICENSES:
                counters["approved_rows_rejected_license"] += 1
                continue

            prompt, answer, sample = _extract_sample(record)
            if not sample:
                counters["approved_rows_missing_text"] += 1
                continue

            normalized = normalize_text(sample)
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            if digest in seen_samples:
                counters["duplicate_samples"] += 1
            else:
                seen_samples.add(digest)

            if len(sample) < min_chars:
                counters["short_samples"] += 1
            if len(sample) > max_chars:
                counters["oversized_samples"] += 1

            if prompt and answer:
                prompt_hash = hashlib.sha256(
                    normalize_text(prompt).encode("utf-8")
                ).hexdigest()
                answer_hash = hashlib.sha256(
                    normalize_text(answer).encode("utf-8")
                ).hexdigest()
                prompt_answers[prompt_hash].add(answer_hash)
                approved_answer_chars += len(answer)

            approved_chars += len(sample)
            sources[source.strip()] += 1
            licenses[license_name.strip()] += 1
            languages[str(record.get("language") or _guess_language(sample))] += 1

            if _EMAIL_RE.search(sample):
                possible_email_rows += 1
            if _PHONE_RE.search(sample):
                possible_phone_rows += 1
            if _URL_RE.search(sample):
                possible_url_rows += 1

        files.append(
            {
                "path": str(path),
                "sha256": _sha256_file(path),
                "rows": file_rows,
                "size_bytes": path.stat().st_size,
            }
        )

    counters["conflicting_prompt_groups"] = sum(
        1 for answers in prompt_answers.values() if len(answers) > 1
    )
    counters["unique_prompt_groups"] = len(prompt_answers)
    for key in (
        "rows_seen",
        "rows_approved",
        "rows_explicitly_unapproved",
        "rows_missing_approval",
        "approved_rows_missing_source",
        "approved_rows_missing_license",
        "approved_rows_rejected_license",
        "approved_rows_missing_text",
        "duplicate_samples",
        "short_samples",
        "oversized_samples",
    ):
        counters.setdefault(key, 0)
    counters["unique_sources"] = len(sources)
    counters["unique_licenses"] = len(licenses)
    counters["unique_samples"] = len(seen_samples)

    total_approved = counters["rows_approved"]
    valid_approved = sum(sources.values())
    top_source = max(sources.values(), default=0)
    top_license = max(licenses.values(), default=0)

    warnings: list[str] = []
    if total_approved == 0:
        warnings.append("no_approved_records")
    if counters["rows_missing_approval"]:
        warnings.append("records_missing_explicit_approval")
    if counters["approved_rows_missing_source"]:
        warnings.append("approved_records_missing_source")
    if counters["approved_rows_missing_license"] or counters["approved_rows_rejected_license"]:
        warnings.append("approved_records_with_invalid_license_metadata")
    if counters["duplicate_samples"]:
        warnings.append("duplicate_training_samples")
    if counters["conflicting_prompt_groups"]:
        warnings.append("same_prompt_has_multiple_answers")
    if counters["short_samples"]:
        warnings.append("short_samples_need_review")
    if counters["oversized_samples"]:
        warnings.append("oversized_samples_need_review")
    if counters["unique_sources"] < 2 and valid_approved:
        warnings.append("low_source_diversity")
    if valid_approved and top_source / valid_approved >= 0.8:
        warnings.append("single_source_dominates")
    if possible_email_rows or possible_phone_rows:
        warnings.append("possible_personal_data_requires_manual_review")
    if total_approved and counters["rows_explicitly_unapproved"] / max(1, counters["rows_seen"]) > 0.5:
        warnings.append("more_than_half_of_rows_are_unapproved")

    return {
        "audit_version": 1,
        "files": files,
        "counts": dict(sorted(counters.items())),
        "approved_characters": approved_chars,
        "approved_answer_characters": approved_answer_chars,
        "source_counts": dict(sorted(sources.items())),
        "license_counts": dict(sorted(licenses.items())),
        "language_counts": dict(sorted(languages.items())),
        "possible_personal_data_rows": {
            "email_pattern": possible_email_rows,
            "phone_pattern": possible_phone_rows,
        },
        "rows_containing_urls": possible_url_rows,
        "source_concentration": {
            "top_source_share": (top_source / valid_approved) if valid_approved else 0.0,
            "top_license_share": (top_license / valid_approved) if valid_approved else 0.0,
        },
        "warnings": warnings,
        "notice": (
            "This is a technical quality report, not legal approval, factual verification, "
            "or a complete privacy/PII detector. It never changes approved flags or source data."
        ),
    }


def write_audit_report(
    report: dict[str, Any],
    output_path: str | Path,
    input_paths: list[str | Path],
) -> None:
    """Atomically write a report without ever replacing a source dataset."""
    destination = Path(output_path).expanduser().resolve()
    protected = {Path(path).expanduser().resolve() for path in input_paths}
    if destination in protected:
        raise ValueError("Audit report output must not overwrite a source dataset")
    _atomic_json_write(destination, report)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit local Jarvis JSONL data before training"
    )
    parser.add_argument("--data", nargs="+", required=True, help="Local JSONL files")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--max-chars", type=int, default=100_000)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 2 when the audit emits any warning",
    )
    args = parser.parse_args()
    report = audit_corpus(
        args.data,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        write_audit_report(report, args.output, args.data)
    print(rendered)
    if args.strict and report["warnings"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

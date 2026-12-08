"""License-aware corpus curation and streaming tokenization helpers."""
from __future__ import annotations

import array
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterator

from .tokenizer import JarvisTokenizer

_WHITESPACE = re.compile(r"\s+")
_REJECTED_LICENSES = {"unknown", "none", "unlicensed", "all rights reserved"}


def normalize_for_deduplication(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip().casefold()


def format_training_text(record: dict) -> str:
    """Format a reviewed sample with an optional explicit language marker."""
    language = str(record.get("language", "")).strip().lower()
    language_marker = {
        "ru": "<|lang_ru|>",
        "en": "<|lang_en|>",
        "fr": "<|lang_fr|>",
        "tr": "<|lang_tr|>",
    }.get(language)
    prefix = language_marker + "\\n" if language_marker else ""

    raw_text = record.get("text")
    if isinstance(raw_text, str) and raw_text.strip():
        return prefix + _WHITESPACE.sub(" ", raw_text).strip()

    prompt = record.get("prompt")
    answer = record.get("answer")
    if (
        isinstance(prompt, str)
        and isinstance(answer, str)
        and prompt.strip()
        and answer.strip()
    ):
        return (
            prefix
            + "<|user|>\\n"
            + _WHITESPACE.sub(" ", prompt).strip()
            + "\\n<|assistant|>\\n"
            + _WHITESPACE.sub(" ", answer).strip()
            + "\\n<|end|>"
        )
    return ""




def _iter_jsonl(path: Path) -> Iterator[dict]:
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


def prepare_corpus(
    input_paths: list[str | Path],
    output_dir: str | Path,
    *,
    validation_percent: int = 5,
) -> dict:
    """Build deterministic train/validation text partitions from approved JSONL.

    Every admitted record requires an explicit source, license and approved=true.
    A temporary SQLite index deduplicates normalized samples without retaining the
    full corpus in memory. New outputs are prepared in a temporary directory.
    """
    if not 1 <= validation_percent <= 20:
        raise ValueError("validation_percent must be between 1 and 20")
    if not input_paths:
        raise ValueError("At least one JSONL input file is required")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / "train.txt"
    valid_path = output / "validation.txt"
    work_dir = Path(tempfile.mkdtemp(prefix=".jarvis-corpus-", dir=output))
    temporary_train = work_dir / "train.txt"
    temporary_valid = work_dir / "validation.txt"
    dedupe_path = work_dir / "dedupe.sqlite"

    counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    try:
        with (
            sqlite3.connect(dedupe_path) as db,
            temporary_train.open("w", encoding="utf-8") as train_file,
            temporary_valid.open("w", encoding="utf-8") as valid_file,
        ):
            db.execute("CREATE TABLE seen (digest TEXT PRIMARY KEY)")
            for raw_path in input_paths:
                path = Path(raw_path)
                if not path.is_file():
                    raise FileNotFoundError(f"Dataset file not found: {path}")
                if path.suffix.casefold() != ".jsonl":
                    raise ValueError(f"Only JSONL with source/license metadata is accepted: {path}")

                for record in _iter_jsonl(path):
                    counts["records_seen"] += 1
                    source = str(record.get("source", "")).strip()
                    license_name = str(record.get("license", "")).strip()
                    approved = record.get("approved") is True
                    sample = format_training_text(record)

                    if not approved or not source or not license_name or not sample:
                        counts["records_rejected_metadata_or_content"] += 1
                        continue
                    if license_name.casefold() in _REJECTED_LICENSES:
                        counts["records_rejected_license"] += 1
                        continue

                    digest = hashlib.sha256(
                        normalize_for_deduplication(sample).encode("utf-8")
                    ).hexdigest()
                    try:
                        db.execute("INSERT INTO seen(digest) VALUES (?)", (digest,))
                    except sqlite3.IntegrityError:
                        counts["records_duplicate"] += 1
                        continue

                    accepted_before = counts["records_accepted"]
                    if accepted_before == 0:
                        destination = valid_file
                    elif accepted_before == 1:
                        destination = train_file
                    else:
                        bucket = int(digest[:8], 16) % 100
                        destination = (
                            valid_file if bucket < validation_percent else train_file
                        )
                    destination.write(sample.replace("\n", " ") + "\n")
                    counts["records_accepted"] += 1
                    license_counts[license_name] += 1
            db.commit()

        if counts["records_accepted"] < 2:
            raise ValueError(
                "At least two approved, licensed, non-duplicate records are required "
                "to create train and validation sets."
            )
        if temporary_train.stat().st_size == 0 or temporary_valid.stat().st_size == 0:
            raise ValueError("Prepared train and validation partitions must both be non-empty")

        manifest = {
            "format_version": 1,
            "validation_percent": validation_percent,
            "counts": dict(counts),
            "license_counts": dict(license_counts),
            "input_files": [str(Path(path)) for path in input_paths],
            "training_file": train_path.name,
            "validation_file": valid_path.name,
        }
        temporary_manifest = work_dir / "corpus_manifest.json"
        temporary_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        os.replace(temporary_train, train_path)
        os.replace(temporary_valid, valid_path)
        os.replace(temporary_manifest, output / "corpus_manifest.json")
        return manifest
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def tokenize_text_file(
    tokenizer: JarvisTokenizer,
    text_path: str | Path,
    token_path: str | Path,
) -> dict:
    """Tokenize a text corpus incrementally into a compact uint32 token stream."""
    source_path = Path(text_path)
    target_path = Path(token_path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if array.array("I").itemsize != 4:
        raise RuntimeError("This platform does not provide a 32-bit unsigned int")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    token_count = 0
    documents = 0
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.", suffix=".tmp", dir=target_path.parent
    )
    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(fd, "wb") as target, source_path.open(
            "r", encoding="utf-8"
        ) as source:
            for line in source:
                text = line.strip()
                if not text:
                    continue
                ids = tokenizer.encode(text, add_bos=True, add_eos=True)
                array.array("I", ids).tofile(target)
                token_count += len(ids)
                documents += 1

        if token_count < 2:
            raise ValueError(f"Not enough tokens were produced from {source_path}")

        os.replace(temporary_path, target_path)
        return {
            "documents": documents,
            "tokens": token_count,
            "path": str(target_path),
        }
    finally:
        temporary_path.unlink(missing_ok=True)

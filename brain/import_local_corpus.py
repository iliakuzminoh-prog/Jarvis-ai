"""Import user-owned local TXT/Markdown files into a provenance-aware JSONL corpus.

No network calls, downloads or hosted language models are used. The importer
requires the operator to provide the rights basis and explicitly confirm it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_ALLOWED_EXTENSIONS = {".txt", ".md", ".markdown"}
_REJECTED_LICENSES = {"unknown", "none", "unlicensed", "all rights reserved"}
_SOURCE = "user-supplied-local-documents"
_DEFAULT_MAX_FILES = 20_000
_DEFAULT_MAX_FILE_BYTES = 100_000_000


class LocalCorpusError(ValueError):
    """Raised when a local import cannot be safely or correctly completed."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_files(inputs: list[str | Path], *, max_files: int) -> list[tuple[Path, Path]]:
    found: dict[str, tuple[Path, Path]] = {}
    for raw_input in inputs:
        supplied = Path(raw_input).expanduser()
        if supplied.is_symlink():
            raise LocalCorpusError(f"Symbolic links are not allowed as input: {supplied.name}")
        if not supplied.exists():
            raise FileNotFoundError(supplied)
        resolved = supplied.resolve(strict=True)
        if resolved.is_file():
            if resolved.suffix.lower() in _ALLOWED_EXTENSIONS:
                found[str(resolved)] = (resolved, resolved.parent)
            continue
        if not resolved.is_dir():
            raise LocalCorpusError(f"Input is not a regular file or directory: {supplied.name}")

        for current, dirs, files in os.walk(resolved, followlinks=False):
            current_path = Path(current)
            safe_dirs: list[str] = []
            for name in sorted(dirs):
                candidate = current_path / name
                if candidate.is_symlink():
                    continue
                safe_dirs.append(name)
            dirs[:] = safe_dirs
            for name in sorted(files):
                candidate = current_path / name
                if candidate.is_symlink() or candidate.suffix.lower() not in _ALLOWED_EXTENSIONS:
                    continue
                try:
                    final = candidate.resolve(strict=True)
                    final.relative_to(resolved)
                except (OSError, ValueError):
                    continue
                if final.is_file():
                    found[str(final)] = (final, resolved)
                    if len(found) > max_files:
                        raise LocalCorpusError(
                            f"Input exceeds the {max_files} file limit"
                        )
    if not found:
        raise LocalCorpusError("No supported local .txt, .md or .markdown files were found")
    if len(found) > max_files:
        raise LocalCorpusError(f"Input exceeds the {max_files} file limit")
    return sorted(found.values(), key=lambda item: str(item[0]).casefold())


def _normalize_text(raw: str) -> str:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    raw = unicodedata.normalize("NFC", raw)
    # Reject binary-like files rather than silently training on corrupted decoding.
    if "\x00" in raw:
        raise LocalCorpusError("A document contains NUL bytes and is not accepted as text")
    return raw


def _split_long_paragraph(paragraph: str, max_chars: int) -> Iterator[str]:
    remaining = paragraph.strip()
    while len(remaining) > max_chars:
        cut = max_chars
        candidates = [
            remaining.rfind("\n", 0, max_chars + 1),
            remaining.rfind(". ", 0, max_chars + 1),
            remaining.rfind("! ", 0, max_chars + 1),
            remaining.rfind("? ", 0, max_chars + 1),
            remaining.rfind(" ", 0, max_chars + 1),
        ]
        best = max(candidates)
        if best >= max_chars // 2:
            cut = best + (1 if remaining[best:best + 1] == " " else 0)
        piece = remaining[:cut].strip()
        if piece:
            yield piece
        remaining = remaining[cut:].strip()
    if remaining:
        yield remaining


def iter_document_chunks(text: str, *, max_chars: int, min_chars: int = 80) -> Iterator[str]:
    if not 200 <= max_chars <= 20_000:
        raise ValueError("max_chars must be between 200 and 20000")
    if not 1 <= min_chars <= max_chars:
        raise ValueError("min_chars must be between 1 and max_chars")
    normalized = _normalize_text(text)
    paragraphs = re.split(r"\n\s*\n+", normalized)
    pending = ""
    for paragraph in paragraphs:
        paragraph = re.sub(r"[ \t]+", " ", paragraph).strip()
        if not paragraph:
            continue
        parts = list(_split_long_paragraph(paragraph, max_chars))
        for part in parts:
            if pending and len(pending) + 2 + len(part) <= max_chars:
                pending += "\n\n" + part
            else:
                if len(pending) >= min_chars:
                    yield pending
                pending = part
    if len(pending) >= min_chars:
        yield pending


def import_local_corpus(
    *,
    inputs: list[str | Path],
    output_path: str | Path,
    license_name: str,
    rights_note: str,
    confirm_rights: bool,
    language: str = "mixed",
    max_chars: int = 4_000,
    min_chars: int = 80,
    max_files: int = _DEFAULT_MAX_FILES,
    max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
    max_total_source_bytes: int = 5_000_000_000,
    max_output_bytes: int = 5_000_000_000,
    source_label: str = "user-supplied-local-documents",
) -> dict[str, Any]:
    """Stream local documents into approved JSONL with hashes and SQLite dedupe."""
    if confirm_rights is not True:
        raise LocalCorpusError(
            "Explicit rights confirmation is required; pass --confirm-rights only "
            "for material you own or are permitted to use for training"
        )
    if not isinstance(license_name, str) or not license_name.strip():
        raise LocalCorpusError("A concrete rights/license basis is required")
    if license_name.strip().casefold() in _REJECTED_LICENSES:
        raise LocalCorpusError("Unknown or unlicensed source material cannot be imported")
    if not isinstance(rights_note, str) or not rights_note.strip() or len(rights_note) > 1_000:
        raise LocalCorpusError("rights_note must be non-empty text up to 1000 characters")
    if language not in {"ru", "en", "mixed", "unknown"}:
        raise LocalCorpusError("language must be ru, en, mixed or unknown")
    if not 1 <= max_files <= 100_000:
        raise ValueError("max_files must be between 1 and 100000")
    if not 1_024 <= max_file_bytes <= 2_000_000_000:
        raise ValueError("max_file_bytes must be between 1024 and 2000000000")
    if not 1_000_000 <= max_total_source_bytes <= 50_000_000_000:
        raise ValueError("max_total_source_bytes must be between 1 MB and 50 GB")
    if not 1_000_000 <= max_output_bytes <= 500_000_000_000:
        raise ValueError("max_output_bytes must be between 1 MB and 500 GB")
    if not 200 <= max_chars <= 20_000:
        raise ValueError("max_chars must be between 200 and 20000")

    files = _collect_files(inputs, max_files=max_files)
    output = Path(output_path).expanduser().resolve()
    if output.suffix.lower() not in {".jsonl", ".ndjson"}:
        raise LocalCorpusError("Output must use .jsonl or .ndjson extension")
    if any(output == path for path, _root in files):
        raise LocalCorpusError("Output must not overwrite an input document")
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output.name}; choose a new path rather than overwriting"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".tmp",
        dir=output.parent,
    )
    temporary = Path(temporary_name)
    db_fd, db_name = tempfile.mkstemp(
        prefix=".jarvis-corpus-dedupe-",
        suffix=".sqlite3",
        dir=output.parent,
    )
    os.close(db_fd)
    database = Path(db_name)

    files_seen = 0
    files_imported = 0
    files_skipped_empty = 0
    chunks_seen = 0
    chunks_accepted = 0
    chunks_duplicate = 0
    total_source_bytes = 0
    total_output_bytes = 0
    try:
        connection = sqlite3.connect(database)
        try:
            connection.execute(
                "CREATE TABLE seen (digest TEXT PRIMARY KEY NOT NULL)"
            )
            with os.fdopen(fd, "wb") as destination:
                for source_path, root in files:
                    files_seen += 1
                    size = source_path.stat().st_size
                    if size > max_file_bytes:
                        raise LocalCorpusError(
                            f"Input file {source_path.name!r} exceeds the "
                            f"{max_file_bytes} byte per-file limit"
                        )
                    total_source_bytes += size
                    if total_source_bytes > max_total_source_bytes:
                        raise LocalCorpusError(
                            "Imported source files exceed the configured total input-size limit"
                        )
                    try:
                        raw = source_path.read_text(encoding="utf-8", errors="strict")
                    except UnicodeDecodeError as error:
                        raise LocalCorpusError(
                            f"File {source_path.name!r} is not valid UTF-8 text"
                        ) from error

                    text = _normalize_text(raw)
                    file_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    relative_name = source_path.relative_to(root).as_posix()
                    if not text.strip():
                        files_skipped_empty += 1
                        continue

                    file_chunks = 0
                    for chunk_index, chunk in enumerate(
                        iter_document_chunks(text, max_chars=max_chars, min_chars=min_chars)
                    ):
                        chunks_seen += 1
                        normalized = " ".join(chunk.casefold().split())
                        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                        cursor = connection.execute(
                            "INSERT OR IGNORE INTO seen(digest) VALUES (?)",
                            (digest,),
                        )
                        if cursor.rowcount == 0:
                            chunks_duplicate += 1
                            continue

                        record = {
                            "text": chunk,
                            "source": source_label,
                            "source_id": f"{file_hash}:{chunk_index:08d}",
                            "source_name": Path(relative_name).name[:255],
                            "source_file_sha256": file_hash,
                            "license": license_name.strip(),
                            "rights_note": rights_note.strip(),
                            "approved": True,
                            "language": language,
                            "chunk_index": chunk_index,
                            "verification": "local_file_provenance_v1",
                        }
                        encoded = (
                            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                        ).encode("utf-8")
                        if total_output_bytes + len(encoded) > max_output_bytes:
                            raise LocalCorpusError(
                                "Imported corpus would exceed the configured output-size limit"
                            )
                        destination.write(encoded)
                        total_output_bytes += len(encoded)
                        chunks_accepted += 1
                        file_chunks += 1
                        if chunks_accepted % 500 == 0:
                            connection.commit()
                    if file_chunks:
                        files_imported += 1
                connection.commit()
                destination.flush()
                os.fsync(destination.fileno())
        finally:
            connection.close()

        if chunks_accepted == 0:
            raise LocalCorpusError(
                "No new text chunks were imported; files may be empty, too short or duplicates"
            )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
        database.unlink(missing_ok=True)

    return {
        "output": str(output),
        "files_seen": files_seen,
        "files_imported": files_imported,
        "files_skipped_empty": files_skipped_empty,
        "chunks_seen": chunks_seen,
        "chunks_accepted": chunks_accepted,
        "chunks_duplicate": chunks_duplicate,
        "source_bytes": total_source_bytes,
        "output_bytes": total_output_bytes,
        "source": source_label,
        "license": license_name.strip(),
        "language": language,
        "rights_note": rights_note.strip(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import locally owned/licensed TXT and Markdown files into Jarvis JSONL"
    )
    parser.add_argument("--input", action="append", required=True, help="Local file or directory; repeat for more inputs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--license", required=True, dest="license_name")
    parser.add_argument("--rights-note", required=True)
    parser.add_argument("--confirm-rights", action="store_true")
    parser.add_argument("--language", choices=["ru", "en", "mixed", "unknown"], default="mixed")
    parser.add_argument("--max-chars", type=int, default=4_000)
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--max-files", type=int, default=_DEFAULT_MAX_FILES)
    parser.add_argument("--max-file-mb", type=int, default=100)
    parser.add_argument("--max-source-gb", type=float, default=5.0)
    parser.add_argument("--max-output-gb", type=float, default=5.0)
    parser.add_argument("--source-label", default=_SOURCE)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0.001 <= args.max_output_gb <= 500:
        raise SystemExit("--max-output-gb must be between 0.001 and 500")
    if not 0.001 <= args.max_source_gb <= 50:
        raise SystemExit("--max-source-gb must be between 0.001 and 50")
    result = import_local_corpus(
        inputs=args.input,
        output_path=args.output,
        license_name=args.license_name,
        rights_note=args.rights_note,
        confirm_rights=args.confirm_rights,
        language=args.language,
        max_chars=args.max_chars,
        min_chars=args.min_chars,
        max_files=args.max_files,
        max_file_bytes=args.max_file_mb * 1_000_000,
        max_total_source_bytes=int(args.max_source_gb * 1_000_000_000),
        max_output_bytes=int(args.max_output_gb * 1_000_000_000),
        source_label=args.source_label,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

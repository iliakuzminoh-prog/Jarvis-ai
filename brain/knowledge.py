"""Offline, license-aware SQLite FTS5 knowledge index for Jarvis.

The index stores approved local documents and their provenance. Search is lexical
and extractive: it returns source passages, never invents facts or calls a network
service. A caller must treat the score as a retrieval signal, not a truth score.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit


_SCHEMA_VERSION = 2
_MAX_QUERY_TERMS = 64
_REJECTED_LICENSES = {"unknown", "none", "unlicensed", "all rights reserved"}
_TOKEN_RE = re.compile(r"(?u)\b[\w]{2,}\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_STOP_WORDS = {
    # Russian
    "а", "без", "бы", "был", "была", "были", "быть", "в", "вам", "вас", "какая", "какой", "какое", "какие", "каких", "какому", "какую", "какими",
    "ведь", "во", "вот", "все", "всего", "вы", "где", "да", "для", "до",
    "его", "ее", "если", "есть", "еще", "же", "за", "и", "из", "или",
    "им", "их", "к", "как", "ко", "когда", "кто", "ли", "мне", "мы",
    "на", "над", "нам", "нас", "не", "него", "нее", "нет", "ни", "но",
    "о", "об", "от", "по", "под", "при", "про", "с", "со", "так", "также",
    "там", "те", "тем", "то", "того", "тоже", "той", "только", "том",
    "ты", "у", "уже", "чего", "чем", "что", "чтобы", "эта", "эти", "это",
    # English
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "do", "does", "for", "from", "had", "has", "have", "he", "her",
    "here", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "me", "my", "of", "on", "or", "our", "she", "that", "the",
    "their", "them", "there", "these", "they", "this", "those", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "with",
    "you", "your",
}


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN_RE.findall(text.casefold().replace("ё", "е"))
        if token not in _STOP_WORDS
    ]


def _safe_source_url(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or len(value) > 2_048:
        raise ValueError("source_url must be a URL shorter than 2048 characters")
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("source_url must use http or https")
    return value


def _iter_records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSONL at {path}:{line_number}: {error}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object at {path}:{line_number}"
                )
            yield record


def _document_text(record: dict[str, Any]) -> str:
    text = record.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    prompt = record.get("prompt")
    answer = record.get("answer")
    if (
        isinstance(prompt, str) and prompt.strip()
        and isinstance(answer, str) and answer.strip()
    ):
        return f"Question: {prompt.strip()}\nAnswer: {answer.strip()}"
    return ""


def _split_long_text(text: str, max_chars: int) -> list[str]:
    """Pack sentence-like spans and split unusually long spans at word boundaries."""
    chunks: list[str] = []
    current = ""

    for sentence in _SENTENCE_SPLIT_RE.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue

        pieces = (
            textwrap.wrap(
                sentence,
                width=max_chars,
                break_long_words=True,
                break_on_hyphens=False,
            )
            if len(sentence) > max_chars
            else [sentence]
        )
        for piece in pieces:
            if current and len(current) + 1 + len(piece) > max_chars:
                chunks.append(current)
                current = piece
            else:
                current = f"{current}\n{piece}".strip() if current else piece

    if current:
        chunks.append(current)
    return chunks


def _document_digest(text: str) -> str:
    normalized = " ".join(text.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def build_index(
    input_paths: list[str | Path],
    output_path: str | Path,
    *,
    chunk_chars: int = 1_200,
    max_documents: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build an atomic SQLite FTS5 index from explicitly approved JSONL files."""
    if not input_paths:
        raise ValueError("At least one JSONL input file is required")
    if not 200 <= chunk_chars <= 8_000:
        raise ValueError("chunk_chars must be between 200 and 8000")
    if max_documents is not None and max_documents < 1:
        raise ValueError("max_documents must be positive")

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"Knowledge index already exists: {output}. Pass overwrite=True to replace it."
        )

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".sqlite.tmp", dir=output.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)

    documents_seen = 0
    documents_indexed = 0
    chunks_indexed = 0
    rejected = 0
    skipped_duplicates = 0

    try:
        with sqlite3.connect(temporary) as db:
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute(
                """
                CREATE TABLE documents (
                    id INTEGER PRIMARY KEY,
                    source TEXT NOT NULL,
                    source_id TEXT,
                    title TEXT NOT NULL,
                    source_url TEXT,
                    history_url TEXT,
                    attribution TEXT,
                    source_dump TEXT,
                    dataset_revision TEXT,
                    page_id TEXT,
                    revision_id TEXT,
                    revision_timestamp TEXT,
                    license TEXT NOT NULL,
                    license_url TEXT,
                    language TEXT,
                    content_sha256 TEXT NOT NULL,
                    UNIQUE(source, source_id, content_sha256)
                )
                """
            )
            db.execute(
                """
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    document_id INTEGER NOT NULL REFERENCES documents(id),
                    title TEXT NOT NULL,
                    text TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE VIRTUAL TABLE chunk_search USING fts5(
                    title,
                    text,
                    content='chunks',
                    content_rowid='id',
                    tokenize='unicode61 remove_diacritics 2'
                )
                """
            )
            db.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")

            for input_path in input_paths:
                path = Path(input_path)
                if not path.is_file():
                    raise FileNotFoundError(f"Knowledge source not found: {path}")
                if path.suffix.casefold() != ".jsonl":
                    raise ValueError(f"Knowledge sources must be JSONL: {path}")

                for record in _iter_records(path):
                    documents_seen += 1
                    if max_documents is not None and documents_indexed >= max_documents:
                        break

                    source = record.get("source")
                    license_name = record.get("license")
                    text = _document_text(record)
                    if (
                        record.get("approved") is not True
                        or not isinstance(source, str) or not source.strip()
                        or not isinstance(license_name, str) or not license_name.strip()
                        or license_name.strip().casefold() in _REJECTED_LICENSES
                        or not text
                    ):
                        rejected += 1
                        continue
                    if len(text) > 2_000_000:
                        rejected += 1
                        continue

                    source_id = record.get("source_id")
                    if source_id is not None and (
                        not isinstance(source_id, (str, int)) or len(str(source_id)) > 512
                    ):
                        raise ValueError("source_id must be a short string or integer")
                    title = record.get("title") or str(source_id or source).strip()
                    if not isinstance(title, str) or not title.strip() or len(title) > 1_000:
                        raise ValueError("title must be non-empty text shorter than 1000 characters")

                    source_url = _safe_source_url(record.get("source_url"))
                    history_url = _safe_source_url(record.get("history_url"))
                    license_url = _safe_source_url(record.get("license_url"))
                    attribution = record.get("attribution")
                    language = record.get("language")
                    provenance_text = {
                        field_name: record.get(field_name)
                        for field_name in (
                            "source_dump", "dataset_revision", "revision_timestamp"
                        )
                    }
                    provenance_ids = {
                        field_name: record.get(field_name)
                        for field_name in ("page_id", "revision_id")
                    }
                    for field_name, field_value in (
                        ("attribution", attribution),
                        ("language", language),
                        *provenance_text.items(),
                    ):
                        if field_value is not None and (
                            not isinstance(field_value, str) or len(field_value) > 256
                        ):
                            raise ValueError(f"{field_name} must be a short string")
                    for field_name, field_value in provenance_ids.items():
                        if field_value is not None and (
                            not isinstance(field_value, (str, int))
                            or len(str(field_value)) > 512
                        ):
                            raise ValueError(f"{field_name} must be a short string or integer")

                    digest = _document_digest(text)
                    try:
                        cursor = db.execute(
                            """
                            INSERT INTO documents(
                                source, source_id, title, source_url, history_url,
                                attribution, source_dump, dataset_revision, page_id,
                                revision_id, revision_timestamp, license, license_url,
                                language, content_sha256
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                source.strip(),
                                str(source_id) if source_id is not None else "",
                                title.strip(),
                                source_url,
                                history_url,
                                attribution,
                                provenance_text["source_dump"],
                                provenance_text["dataset_revision"],
                                str(provenance_ids["page_id"]) if provenance_ids["page_id"] is not None else None,
                                str(provenance_ids["revision_id"]) if provenance_ids["revision_id"] is not None else None,
                                provenance_text["revision_timestamp"],
                                license_name.strip(),
                                license_url,
                                language,
                                digest,
                            ),
                        )
                    except sqlite3.IntegrityError:
                        skipped_duplicates += 1
                        continue

                    document_id = int(cursor.lastrowid)
                    documents_indexed += 1
                    for chunk in _split_long_text(text, chunk_chars):
                        chunk_cursor = db.execute(
                            "INSERT INTO chunks(document_id, title, text) VALUES (?, ?, ?)",
                            (document_id, title.strip(), chunk),
                        )
                        chunk_id = int(chunk_cursor.lastrowid)
                        db.execute(
                            "INSERT INTO chunk_search(rowid, title, text) VALUES (?, ?, ?)",
                            (chunk_id, title.strip(), chunk),
                        )
                        chunks_indexed += 1

                if max_documents is not None and documents_indexed >= max_documents:
                    break

            if documents_indexed == 0 or chunks_indexed == 0:
                raise ValueError(
                    "No approved, licensed, non-empty knowledge documents were indexed."
                )
            db.commit()
            db.execute("PRAGMA optimize")

        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "format_version": _SCHEMA_VERSION,
        "documents_seen": documents_seen,
        "documents_indexed": documents_indexed,
        "chunks_indexed": chunks_indexed,
        "rejected_records": rejected,
        "duplicate_documents": skipped_duplicates,
        "index_path": str(output),
        "index_sha256": _sha256_file(output),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LocalKnowledgeIndex:
    """Read-only query facade over a previously built local FTS5 index."""

    def __init__(self, index_path: str | Path) -> None:
        self.path = Path(index_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        with sqlite3.connect(self.path) as db:
            version = int(db.execute("PRAGMA user_version").fetchone()[0])
            if version != _SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported knowledge index version {version}; expected {_SCHEMA_VERSION}"
                )
            self.document_count = int(
                db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            )
            self.chunk_count = int(
                db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            )
        if self.document_count < 1 or self.chunk_count < 1:
            raise ValueError("Knowledge index contains no searchable content")

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip() or len(query) > 1_000:
            raise ValueError("query must contain between 1 and 1000 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            raise ValueError("limit must be an integer between 1 and 20")

        terms = list(dict.fromkeys(_tokens(query)))
        if len(terms) > _MAX_QUERY_TERMS:
            raise ValueError(
                f"query contains too many meaningful terms (maximum {_MAX_QUERY_TERMS})"
            )
        if not terms:
            return []
        match_expression = " OR ".join(f'"{term.replace(chr(34), "")}"' for term in terms)
        with sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True) as db:
            db.execute("PRAGMA query_only=ON")
            rows = db.execute(
                """
                WITH ranked_chunks AS (
                    SELECT
                        documents.id AS document_id,
                        documents.source AS source,
                        documents.source_id AS source_id,
                        documents.title AS title,
                        documents.source_url AS source_url,
                        documents.history_url AS history_url,
                        documents.attribution AS attribution,
                        documents.source_dump AS source_dump,
                        documents.dataset_revision AS dataset_revision,
                        documents.page_id AS page_id,
                        documents.revision_id AS revision_id,
                        documents.revision_timestamp AS revision_timestamp,
                        documents.license AS license,
                        documents.license_url AS license_url,
                        documents.language AS language,
                        chunks.text AS content,
                        bm25(chunk_search, 5.0, 1.0) AS relevance,
                        ROW_NUMBER() OVER (
                            PARTITION BY documents.id
                            ORDER BY bm25(chunk_search, 5.0, 1.0) ASC
                        ) AS document_rank
                    FROM chunk_search
                    JOIN chunks ON chunks.id = chunk_search.rowid
                    JOIN documents ON documents.id = chunks.document_id
                    WHERE chunk_search MATCH ?
                )
                SELECT
                    document_id, source, source_id, title, source_url, history_url,
                    attribution, source_dump, dataset_revision, page_id, revision_id,
                    revision_timestamp, license, license_url, language, content, relevance
                FROM ranked_chunks
                WHERE document_rank = 1
                ORDER BY relevance ASC
                LIMIT ?
                """,
                (match_expression, limit),
            ).fetchall()

        results: list[dict[str, Any]] = []
        seen_document_ids: set[int] = set()
        query_terms = set(terms)
        for row in rows:
            (
                document_id, source, source_id, title, source_url, history_url, attribution,
                source_dump, dataset_revision, page_id, revision_id, revision_timestamp,
                license_name, license_url, language, content, relevance,
            ) = row
            if int(document_id) in seen_document_ids:
                continue
            seen_document_ids.add(int(document_id))
            content_terms = set(_tokens(f"{title} {content}"))
            matched = sorted(query_terms & content_terms)
            coverage = len(matched) / len(query_terms)
            title_terms = set(_tokens(title))
            title_coverage = len(query_terms & title_terms) / len(query_terms)
            confidence = min(1.0, coverage + 0.15 * title_coverage)
            results.append(
                {
                    "document_id": int(document_id),
                    "title": title,
                    "text": content,
                    "source": source,
                    "source_id": source_id,
                    "source_url": source_url,
                    "history_url": history_url,
                    "attribution": attribution,
                    "source_dump": source_dump,
                    "dataset_revision": dataset_revision,
                    "page_id": page_id,
                    "revision_id": revision_id,
                    "revision_timestamp": revision_timestamp,
                    "license": license_name,
                    "license_url": license_url,
                    "language": language,
                    "matched_terms": matched,
                    "term_coverage": coverage,
                    "confidence": confidence,
                    "relevance": float(relevance),
                }
            )

        results.sort(
            key=lambda item: (
                -item["confidence"],
                -item["term_coverage"],
                item["relevance"],
            )
        )
        return results[:limit]

    def answer(
        self,
        query: str,
        *,
        min_confidence: float = 0.62,
    ) -> dict[str, Any]:
        if not isinstance(min_confidence, (int, float)) or isinstance(min_confidence, bool):
            raise ValueError("min_confidence must be a number")
        if not 0.1 <= float(min_confidence) <= 1.0:
            raise ValueError("min_confidence must be between 0.1 and 1.0")

        query_terms = set(_tokens(query)) if isinstance(query, str) else set()
        if len(query_terms) > _MAX_QUERY_TERMS:
            raise ValueError(
                f"query contains too many meaningful terms (maximum {_MAX_QUERY_TERMS})"
            )
        results = self.search(query, limit=3)
        best = results[0] if results else None
        if len(query_terms) < 2:
            return {
                "found": False,
                "answer": None,
                "confidence": best["confidence"] if best else 0.0,
                "sources": results,
                "supporting_source_count": 0,
                "policy": "insufficient_local_evidence",
                "reason": "query_too_short",
            }
        found = (
            best is not None
            and best["confidence"] >= float(min_confidence)
            and best["term_coverage"] >= 0.75
        )
        if not found:
            return {
                "found": False,
                "answer": None,
                "confidence": best["confidence"] if best else 0.0,
                "sources": results,
                "supporting_source_count": 0,
                "policy": "insufficient_local_evidence",
                "reason": "no_matching_passages" if best is None else "low_lexical_overlap",
            }

        sources = [
            {
                key: item[key]
                for key in (
                    "title", "source", "source_id", "source_url", "history_url",
                    "attribution", "source_dump", "dataset_revision", "page_id",
                    "revision_id", "revision_timestamp", "license", "license_url", "language",
                    "confidence", "matched_terms",
                )
            }
            for item in results
            if item["confidence"] >= float(min_confidence)
        ]
        return {
            "found": True,
            "answer": best["text"],
            "confidence": best["confidence"],
            "sources": sources,
            "supporting_source_count": len(sources),
            "policy": "extractive_local_evidence",
            "reason": "local_source_passage_found",
        }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Build or query Jarvis's offline local knowledge index"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--data", nargs="+", required=True)
    build_parser.add_argument("--output", required=True)
    build_parser.add_argument("--chunk-chars", type=int, default=1_200)
    build_parser.add_argument("--max-documents", type=int, default=None)
    build_parser.add_argument("--overwrite", action="store_true")

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("--index", required=True)
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--limit", type=int, default=5)

    answer_parser = subparsers.add_parser("answer")
    answer_parser.add_argument("--index", required=True)
    answer_parser.add_argument("--query", required=True)
    answer_parser.add_argument("--min-confidence", type=float, default=0.45)

    args = parser.parse_args()
    if args.command == "build":
        result = build_index(
            args.data,
            args.output,
            chunk_chars=args.chunk_chars,
            max_documents=args.max_documents,
            overwrite=args.overwrite,
        )
    else:
        knowledge = LocalKnowledgeIndex(args.index)
        if args.command == "search":
            result = {"results": knowledge.search(args.query, limit=args.limit)}
        else:
            result = knowledge.answer(
                args.query,
                min_confidence=args.min_confidence,
            )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Private, provenance-aware local document library for Jarvis.

Documents are indexed for retrieval only. Adding a document never places it in
the model's training corpus. The file importer is restricted to a configured
root and a small set of text formats; PDF and office extraction are separate
optional capabilities, not silently guessed from file bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit


_SCHEMA_VERSION = 1
_MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
_MAX_DOCUMENT_CHARS = 2_000_000
_MAX_TITLE_CHARS = 300
_ALLOWED_EXTENSIONS = {".txt", ".md", ".rst", ".jsonl", ".csv", ".log", ".yaml", ".yml", ".toml", ".ini"}
_TOKEN_RE = re.compile(r"(?u)\b[\w]{2,}\b")


def _terms(value: str) -> list[str]:
    return list(dict.fromkeys(
        token for token in _TOKEN_RE.findall(value.casefold().replace("ё", "е"))
        if len(token) >= 2
    ))[:64]


def _fts_query(value: str) -> str:
    terms = _terms(value)
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_url(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or len(value) > 2_048:
        raise ValueError("source_url must be a URL shorter than 2048 characters")
    parsed = urlsplit(value)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise ValueError("source_url must use http or https")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("source_url must not contain credentials")
    return value


def _tags(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple, set)):
        raise ValueError("tags must be an array")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item.strip()) > 48:
            raise ValueError("each tag must be between 1 and 48 characters")
        tag = item.strip().casefold()
        if tag not in result:
            result.append(tag)
    if len(result) > 24:
        raise ValueError("a document may have at most 24 tags")
    return result


class DocumentLibrary:
    """SQLite full-text library with explicit import approval and source metadata."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        import_root: str | Path,
    ) -> None:
        self.path = Path(database_path).expanduser().resolve()
        self.import_root = Path(import_root).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.import_root.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=10000")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA secure_delete=ON")
        return db

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_ref TEXT NOT NULL,
                    source_url TEXT,
                    rights_basis TEXT NOT NULL,
                    license TEXT,
                    attribution TEXT,
                    tags_json TEXT NOT NULL,
                    approved_for_retrieval INTEGER NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(source_ref, content_sha256)
                )
                """
            )
            db.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS document_search USING fts5(
                    document_id UNINDEXED, title, content, tags
                )
                """
            )
            version = int(db.execute("PRAGMA user_version").fetchone()[0])
            if version not in (0, _SCHEMA_VERSION):
                raise ValueError(
                    f"Unsupported document library version {version}; expected {_SCHEMA_VERSION}"
                )
            db.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")

    @property
    def document_count(self) -> int:
        with self._connect() as db:
            return int(db.execute(
                "SELECT COUNT(*) FROM documents WHERE approved_for_retrieval=1"
            ).fetchone()[0])

    def _safe_import_path(self, relative_path: str) -> Path:
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError("path must be a non-empty relative path")
        normalized = relative_path.replace("\\", "/")
        pure = PurePosixPath(normalized)
        if pure.is_absolute() or any(part in {"..", ""} for part in pure.parts):
            raise ValueError("document path must stay inside the configured import folder")
        if re.match(r"^[A-Za-z]:", normalized):
            raise ValueError("absolute drive paths are not allowed")
        candidate = self.import_root.joinpath(*pure.parts)
        current = self.import_root
        for part in pure.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError("symbolic links are not allowed in document imports")
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(self.import_root):
            raise ValueError("document path escapes the configured import folder")
        if not resolved.is_file():
            raise ValueError("document path must identify a regular file")
        if resolved.suffix.casefold() not in _ALLOWED_EXTENSIONS:
            raise ValueError(
                "unsupported document format; supported formats: "
                + ", ".join(sorted(_ALLOWED_EXTENSIONS))
            )
        if resolved.stat().st_size > _MAX_DOCUMENT_BYTES:
            raise ValueError("document file exceeds the 8 MiB import limit")
        return resolved

    def add_text(
        self,
        title: str,
        content: str,
        *,
        source_ref: str,
        rights_basis: str,
        source_url: str | None = None,
        license: str | None = None,
        attribution: str | None = None,
        tags: Any = None,
        approved_for_retrieval: bool = False,
    ) -> dict[str, Any]:
        if approved_for_retrieval is not True:
            raise PermissionError("Document indexing requires explicit approval")
        if not isinstance(title, str) or not 1 <= len(title.strip()) <= _MAX_TITLE_CHARS:
            raise ValueError("title must contain between 1 and 300 characters")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be non-empty text")
        clean_content = content.strip()
        if len(clean_content) > _MAX_DOCUMENT_CHARS:
            raise ValueError("document content exceeds the 2,000,000 character limit")
        if not isinstance(source_ref, str) or not source_ref.strip() or len(source_ref) > 512:
            raise ValueError("source_ref must contain between 1 and 512 characters")
        if not isinstance(rights_basis, str) or not rights_basis.strip() or len(rights_basis) > 256:
            raise ValueError("rights_basis must contain between 1 and 256 characters")
        if license is not None and (
            not isinstance(license, str) or not license.strip() or len(license) > 128
        ):
            raise ValueError("license must be a short non-empty string when supplied")
        if attribution is not None and (
            not isinstance(attribution, str) or len(attribution) > 512
        ):
            raise ValueError("attribution must be a short string")
        clean_tags = _tags(tags)
        safe_url = _safe_url(source_url)
        digest = _sha256(clean_content)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        document_id = uuid.uuid4().hex
        with self._connect() as db:
            existing = db.execute(
                "SELECT id FROM documents WHERE source_ref=? AND content_sha256=?",
                (source_ref.strip(), digest),
            ).fetchone()
            if existing:
                document_id = str(existing["id"])
                db.execute(
                    """
                    UPDATE documents SET title=?, content=?, source_url=?, rights_basis=?,
                        license=?, attribution=?, tags_json=?, approved_for_retrieval=1,
                        updated_at=? WHERE id=?
                    """,
                    (
                        title.strip(), clean_content, safe_url, rights_basis.strip(),
                        license.strip() if license else None, attribution,
                        json.dumps(clean_tags, ensure_ascii=False), now, document_id,
                    ),
                )
                db.execute("DELETE FROM document_search WHERE document_id=?", (document_id,))
            else:
                db.execute(
                    """
                    INSERT INTO documents(
                        id, title, content, source_ref, source_url, rights_basis,
                        license, attribution, tags_json, approved_for_retrieval,
                        content_sha256, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (
                        document_id, title.strip(), clean_content, source_ref.strip(),
                        safe_url, rights_basis.strip(), license.strip() if license else None,
                        attribution, json.dumps(clean_tags, ensure_ascii=False),
                        digest, now, now,
                    ),
                )
            db.execute(
                "INSERT INTO document_search(document_id, title, content, tags) VALUES (?, ?, ?, ?)",
                (document_id, title.strip(), clean_content, " ".join(clean_tags)),
            )
        return self.get_document(document_id)

    def import_file(
        self,
        relative_path: str,
        *,
        rights_basis: str,
        license: str | None = None,
        attribution: str | None = None,
        tags: Any = None,
        approved_for_retrieval: bool = False,
    ) -> dict[str, Any]:
        if approved_for_retrieval is not True:
            raise PermissionError("Document import requires explicit approval")
        path = self._safe_import_path(relative_path)
        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError("document must be UTF-8 encoded text") from error
        if not content.strip():
            raise ValueError("document is empty")
        relative = path.relative_to(self.import_root).as_posix()
        return self.add_text(
            path.stem,
            content,
            source_ref="file:" + relative,
            rights_basis=rights_basis,
            license=license,
            attribution=attribution,
            tags=tags,
            approved_for_retrieval=True,
        )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be non-empty text")
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM documents WHERE id=? AND approved_for_retrieval=1",
                (document_id.strip(),),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "title": str(row["title"]),
            "content": str(row["content"]),
            "source_ref": str(row["source_ref"]),
            "source_url": row["source_url"],
            "rights_basis": str(row["rights_basis"]),
            "license": row["license"],
            "attribution": row["attribution"],
            "tags": json.loads(row["tags_json"]),
            "content_sha256": str(row["content_sha256"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    def list_documents(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT id, title, source_ref, source_url, rights_basis, license,
                       attribution, tags_json, content_sha256, created_at, updated_at
                FROM documents
                WHERE approved_for_retrieval=1
                ORDER BY updated_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": str(row["id"]),
                "title": str(row["title"]),
                "source_ref": str(row["source_ref"]),
                "source_url": row["source_url"],
                "rights_basis": str(row["rights_basis"]),
                "license": row["license"],
                "attribution": row["attribution"],
                "tags": json.loads(row["tags_json"]),
                "content_sha256": str(row["content_sha256"]),
                "created_at": str(row["created_at"]),
                "updated_at": str(row["updated_at"]),
            }
            for row in rows
        ]

    def search(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip() or len(query) > 1_000:
            raise ValueError("query must contain between 1 and 1000 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            raise ValueError("limit must be between 1 and 20")
        expression = _fts_query(query)
        if not expression:
            return []
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT documents.id, documents.title, documents.source_ref,
                       documents.source_url, documents.rights_basis, documents.license,
                       documents.attribution, documents.tags_json,
                       documents.content_sha256,
                       snippet(document_search, 2, '[', ']', ' … ', 36) AS excerpt,
                       bm25(document_search, 5.0, 1.0, 0.5, 0.5) AS relevance,
                       documents.content
                FROM document_search
                JOIN documents ON documents.id=document_search.document_id
                WHERE document_search MATCH ?
                  AND documents.approved_for_retrieval=1
                ORDER BY relevance ASC
                LIMIT ?
                """,
                (expression, limit),
            ).fetchall()
        query_terms = set(_terms(query))
        results: list[dict[str, Any]] = []
        for row in rows:
            excerpt = str(row["excerpt"] or row["content"][:900])
            matched = sorted(query_terms & set(_terms(str(row["title"]) + " " + excerpt)))
            coverage = len(matched) / max(1, len(query_terms))
            relevance = float(row["relevance"])
            confidence = max(0.0, min(1.0, coverage))
            results.append(
                {
                    "id": str(row["id"]),
                    "title": str(row["title"]),
                    "source_ref": str(row["source_ref"]),
                    "source_url": row["source_url"],
                    "rights_basis": str(row["rights_basis"]),
                    "license": row["license"],
                    "attribution": row["attribution"],
                    "tags": json.loads(row["tags_json"]),
                    "excerpt": excerpt[:1_200],
                    "matched_terms": matched,
                    "term_coverage": coverage,
                    "confidence": confidence,
                    "relevance": relevance,
                    "content_sha256": str(row["content_sha256"]),
                }
            )
        return results

    def delete_document(self, document_id: str) -> bool:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be non-empty text")
        key = document_id.strip()
        with self._connect() as db:
            cursor = db.execute("DELETE FROM documents WHERE id=?", (key,))
            db.execute("DELETE FROM document_search WHERE document_id=?", (key,))
            return cursor.rowcount > 0

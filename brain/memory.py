"""Explicit, private, durable user memory for Jarvis.

Memory is separate from the reference-document library and from model training.
Nothing is remembered unless the caller explicitly confirms the write. SQLite
content is stored locally in plaintext; this module does not claim encryption.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_SCHEMA_VERSION = 1
_MAX_CONTENT_CHARS = 5_000
_MAX_TAGS = 24
_MAX_TAG_CHARS = 48
_TOKEN_RE = re.compile(r"(?u)\b[\w]{2,}\b")
_SECRET_RE = re.compile(
    r"(?i)(?:"
    r"-----BEGIN (?:OPENSSH|RSA|EC|DSA)? ?PRIVATE KEY-----"
    r"|(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret)"
    r"\s*[:=]\s*['\"]?[A-Za-z0-9_\-/.+=]{12,}"
    r"|bearer\s+[A-Za-z0-9_\-/.+=]{20,}"
    r")"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _terms(value: str) -> list[str]:
    return list(dict.fromkeys(
        token for token in _TOKEN_RE.findall(value.casefold().replace("ё", "е"))
        if len(token) >= 2
    ))[:48]


def _fts_query(value: str) -> str:
    terms = _terms(value)
    if not terms:
        return ""
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def _normalize_tags(tags: Any) -> list[str]:
    if tags is None:
        return []
    if not isinstance(tags, (list, tuple, set)):
        raise ValueError("tags must be an array of short strings")
    result: list[str] = []
    for item in tags:
        if not isinstance(item, str):
            raise ValueError("each tag must be text")
        clean = item.strip().casefold()
        if not clean or len(clean) > _MAX_TAG_CHARS:
            raise ValueError("each tag must contain between 1 and 48 characters")
        if clean not in result:
            result.append(clean)
    if len(result) > _MAX_TAGS:
        raise ValueError("too many tags")
    return result


class PersistentMemoryStore:
    """A small local SQLite store for user-approved facts and preferences."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=10000")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA secure_delete=ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed_at TEXT,
                    expires_at TEXT,
                    content_sha256 TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_search USING fts5(
                    memory_id UNINDEXED, category, content, tags
                )
                """
            )
            version = int(db.execute("PRAGMA user_version").fetchone()[0])
            if version not in (0, _SCHEMA_VERSION):
                raise ValueError(
                    f"Unsupported memory database version {version}; expected {_SCHEMA_VERSION}"
                )
            db.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")

        try:
            if os.name != "nt":
                self.path.chmod(0o600)
        except OSError:
            # The caller still gets an operational store; OS permissions should
            # be reviewed when the data directory is provisioned.
            pass

    @property
    def entry_count(self) -> int:
        with self._connect() as db:
            return int(db.execute(
                "SELECT COUNT(*) FROM memories WHERE expires_at IS NULL OR expires_at > ?",
                (utc_now(),),
            ).fetchone()[0])

    def remember(
        self,
        content: str,
        *,
        category: str = "general",
        tags: Any = None,
        confidence: float = 1.0,
        pinned: bool = False,
        expires_at: str | None = None,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        if confirmed is not True:
            raise PermissionError("Memory writes require explicit user confirmation")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be non-empty text")
        clean_content = content.strip()
        if len(clean_content) > _MAX_CONTENT_CHARS:
            raise ValueError(f"content must be at most {_MAX_CONTENT_CHARS} characters")
        if _SECRET_RE.search(clean_content):
            raise ValueError(
                "This looks like a credential or private key. Store it in a password manager, not Jarvis memory."
            )
        if not isinstance(category, str) or not 1 <= len(category.strip()) <= 64:
            raise ValueError("category must contain between 1 and 64 characters")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("confidence must be a number")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not isinstance(pinned, bool):
            raise ValueError("pinned must be a boolean")
        if expires_at is not None:
            if not isinstance(expires_at, str):
                raise ValueError("expires_at must be an ISO-8601 timestamp")
            try:
                parsed = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            except ValueError as error:
                raise ValueError("expires_at must be an ISO-8601 timestamp") from error
            if parsed.tzinfo is None:
                raise ValueError("expires_at must include a timezone")
            expires_at = parsed.astimezone(timezone.utc).isoformat(timespec="seconds")

        clean_category = category.strip().casefold()
        clean_tags = _normalize_tags(tags)
        now = utc_now()
        content_hash = _digest(clean_content)
        memory_id = uuid.uuid4().hex

        with self._connect() as db:
            existing = db.execute(
                """
                SELECT id FROM memories
                WHERE content_sha256=? AND category=?
                  AND (expires_at IS NULL OR expires_at > ?)
                ORDER BY updated_at DESC LIMIT 1
                """,
                (content_hash, clean_category, now),
            ).fetchone()
            if existing is not None:
                memory_id = str(existing["id"])
                db.execute(
                    """
                    UPDATE memories
                    SET content=?, tags_json=?, confidence=?, pinned=?,
                        updated_at=?, expires_at=?
                    WHERE id=?
                    """,
                    (
                        clean_content, json.dumps(clean_tags, ensure_ascii=False),
                        float(confidence), int(pinned), now, expires_at, memory_id,
                    ),
                )
                db.execute("DELETE FROM memory_search WHERE memory_id=?", (memory_id,))
            else:
                db.execute(
                    """
                    INSERT INTO memories(
                        id, category, content, tags_json, confidence, pinned,
                        created_at, updated_at, expires_at, content_sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id, clean_category, clean_content,
                        json.dumps(clean_tags, ensure_ascii=False),
                        float(confidence), int(pinned), now, now, expires_at,
                        content_hash,
                    ),
                )
            db.execute(
                "INSERT INTO memory_search(memory_id, category, content, tags) VALUES (?, ?, ?, ?)",
                (memory_id, clean_category, clean_content, " ".join(clean_tags)),
            )
        return self.get(memory_id)

    def get(self, memory_id: str) -> dict[str, Any] | None:
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("memory_id must be non-empty text")
        with self._connect() as db:
            row = db.execute(
                """
                SELECT * FROM memories
                WHERE id=? AND (expires_at IS NULL OR expires_at > ?)
                """,
                (memory_id.strip(), utc_now()),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "category": str(row["category"]),
            "content": str(row["content"]),
            "tags": json.loads(row["tags_json"]),
            "confidence": float(row["confidence"]),
            "pinned": bool(row["pinned"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
            "last_accessed_at": row["last_accessed_at"],
            "expires_at": row["expires_at"],
        }

    def list_entries(
        self,
        *,
        category: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        sql = (
            "SELECT * FROM memories "
            "WHERE (expires_at IS NULL OR expires_at > ?)"
        )
        parameters: list[Any] = [utc_now()]
        if category is not None:
            if not isinstance(category, str) or not category.strip():
                raise ValueError("category must be non-empty text")
            sql += " AND category=?"
            parameters.append(category.strip().casefold())
        sql += " ORDER BY pinned DESC, updated_at DESC LIMIT ?"
        parameters.append(limit)
        with self._connect() as db:
            rows = db.execute(sql, parameters).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def recall(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip() or len(query) > 1_000:
            raise ValueError("query must contain between 1 and 1000 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        match = _fts_query(query)
        if not match:
            return []
        now = utc_now()
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT memories.*, bm25(memory_search) AS relevance
                FROM memory_search
                JOIN memories ON memories.id=memory_search.memory_id
                WHERE memory_search MATCH ?
                  AND (memories.expires_at IS NULL OR memories.expires_at > ?)
                ORDER BY memories.pinned DESC, relevance ASC, memories.updated_at DESC
                LIMIT ?
                """,
                (match, now, limit),
            ).fetchall()
            ids = [str(row["id"]) for row in rows]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                db.execute(
                    f"UPDATE memories SET last_accessed_at=? WHERE id IN ({placeholders})",
                    [now, *ids],
                )
        return [self._row_to_dict(row) for row in rows]

    def forget(self, memory_id: str) -> bool:
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("memory_id must be non-empty text")
        key = memory_id.strip()
        with self._connect() as db:
            cursor = db.execute("DELETE FROM memories WHERE id=?", (key,))
            db.execute("DELETE FROM memory_search WHERE memory_id=?", (key,))
            return cursor.rowcount > 0

    def export(self) -> dict[str, Any]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM memories WHERE expires_at IS NULL OR expires_at > ? "
                "ORDER BY pinned DESC, updated_at DESC",
                (utc_now(),),
            ).fetchall()
        return {
            "format": "jarvis-memory",
            "version": _SCHEMA_VERSION,
            "exported_at": utc_now(),
            "entries": [self._row_to_dict(row) for row in rows],
        }

    def purge_expired(self) -> int:
        now = utc_now()
        with self._connect() as db:
            rows = db.execute(
                "SELECT id FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (now,),
            ).fetchall()
            ids = [str(row["id"]) for row in rows]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                db.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", ids)
                db.execute(
                    f"DELETE FROM memory_search WHERE memory_id IN ({placeholders})",
                    ids,
                )
            return len(ids)

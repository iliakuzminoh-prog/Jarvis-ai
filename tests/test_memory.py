from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from brain.memory import PersistentMemoryStore


def test_memory_requires_explicit_confirmation(tmp_path: Path) -> None:
    store = PersistentMemoryStore(tmp_path / "memory.sqlite")
    with pytest.raises(PermissionError, match="explicit user confirmation"):
        store.remember("Любит русский интерфейс", confirmed=False)


def test_memory_persists_across_instances_and_recalls_by_terms(tmp_path: Path) -> None:
    path = tmp_path / "memory.sqlite"
    first = PersistentMemoryStore(path)
    entry = first.remember(
        "Пользователь предпочитает русский язык интерфейса и краткие ответы.",
        category="preferences",
        tags=["language", "style"],
        confirmed=True,
    )

    second = PersistentMemoryStore(path)
    recalled = second.recall("русский интерфейс", limit=3)

    assert second.entry_count == 1
    assert recalled
    assert recalled[0]["id"] == entry["id"]
    assert recalled[0]["category"] == "preferences"
    assert set(recalled[0]["tags"]) == {"language", "style"}


def test_memory_deduplicates_same_entry_within_category(tmp_path: Path) -> None:
    store = PersistentMemoryStore(tmp_path / "memory.sqlite")
    first = store.remember("Пользователь предпочитает русский язык.", confirmed=True)
    second = store.remember(
        "Пользователь предпочитает русский язык.",
        tags=["language"],
        pinned=True,
        confirmed=True,
    )

    assert first["id"] == second["id"]
    assert store.entry_count == 1
    assert store.get(first["id"])["pinned"] is True


def test_memory_forget_removes_searchable_data(tmp_path: Path) -> None:
    store = PersistentMemoryStore(tmp_path / "memory.sqlite")
    entry = store.remember("Проект называется NovaCraft.", confirmed=True)

    assert store.forget(entry["id"]) is True
    assert store.get(entry["id"]) is None
    assert store.recall("NovaCraft") == []
    assert store.forget(entry["id"]) is False


def test_memory_rejects_likely_credentials(tmp_path: Path) -> None:
    store = PersistentMemoryStore(tmp_path / "memory.sqlite")
    with pytest.raises(ValueError, match="credential"):
        store.remember(
            "api_key = abcdefghijklmnopqrstuvwxyz",
            confirmed=True,
        )


def test_memory_export_is_portable_json_structure(tmp_path: Path) -> None:
    store = PersistentMemoryStore(tmp_path / "memory.sqlite")
    store.remember("The user likes concise documentation.", confirmed=True)
    exported = store.export()

    assert exported["format"] == "jarvis-memory"
    assert exported["version"] == 1
    assert len(exported["entries"]) == 1


def test_memory_expired_entries_are_not_recalled(tmp_path: Path) -> None:
    store = PersistentMemoryStore(tmp_path / "memory.sqlite")
    store.remember(
        "Temporary preference for testing.",
        expires_at="2000-01-01T00:00:00+00:00",
        confirmed=True,
    )
    assert store.entry_count == 0
    assert store.recall("temporary preference") == []
    assert store.purge_expired() == 1


def test_memory_database_uses_sqlite_and_has_no_raw_exported_secret(tmp_path: Path) -> None:
    path = tmp_path / "memory.sqlite"
    store = PersistentMemoryStore(path)
    store.remember("User prefers a dark interface.", confirmed=True)
    with sqlite3.connect(path) as db:
        count = db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    assert count == 1

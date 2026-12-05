from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.knowledge import LocalKnowledgeIndex, build_index


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n",
        encoding="utf-8",
    )


def _records() -> list[dict]:
    return [
        {
            "text": (
                "Берлин является столицей Германии. Город расположен на северо-востоке "
                "страны и является крупнейшим городом Германии."
            ),
            "source": "project-fixture",
            "source_id": "de-capital-1",
            "title": "Столица Германии: Берлин",
            "source_url": "https://example.org/germany-capital",
            "history_url": "https://example.org/germany-capital/history",
            "attribution": "Project fixture authors",
            "source_dump": "ruwiki-test-snapshot",
            "dataset_revision": "2026-12-01",
            "page_id": 42,
            "revision_id": 1001,
            "revision_timestamp": "2026-12-01T10:00:00Z",
            "license": "CC0-1.0",
            "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
            "language": "ru",
            "approved": True,
        },
        {
            "text": (
                "При фотосинтезе растения поглощают углекислый газ и воду, "
                "используя энергию света для образования органических веществ."
            ),
            "source": "project-fixture",
            "source_id": "photosynthesis-1",
            "title": "Фотосинтез",
            "source_url": "https://example.org/photosynthesis",
            "license": "CC0-1.0",
            "language": "ru",
            "approved": True,
        },
        {
            "text": "The capital city of France is Paris.",
            "source": "project-fixture",
            "source_id": "fr-capital-1",
            "title": "Capital of France",
            "source_url": "https://example.org/france",
            "license": "CC0-1.0",
            "language": "en",
            "approved": True,
        },
        {
            "text": "This private draft must never be indexed.",
            "source": "private-fixture",
            "source_id": "private-1",
            "title": "Private draft",
            "license": "CC0-1.0",
            "approved": False,
        },
    ]


def test_build_index_keeps_approved_content_and_source_provenance(tmp_path: Path) -> None:
    source = tmp_path / "curated.jsonl"
    index_path = tmp_path / "knowledge.sqlite"
    _write_jsonl(source, _records())

    summary = build_index([source], index_path)
    index = LocalKnowledgeIndex(index_path)

    assert summary["documents_seen"] == 4
    assert summary["documents_indexed"] == 3
    assert summary["rejected_records"] == 1
    assert summary["chunks_indexed"] >= 3
    assert summary["format_version"] == 2
    assert len(summary["index_sha256"]) == 64
    assert index.document_count == 3
    assert index.chunk_count >= 3


def test_search_returns_relevant_results_with_revision_and_license_metadata(
    tmp_path: Path,
) -> None:
    source = tmp_path / "curated.jsonl"
    index_path = tmp_path / "knowledge.sqlite"
    _write_jsonl(source, _records())
    build_index([source], index_path)

    results = LocalKnowledgeIndex(index_path).search("Какая столица Германии?", limit=3)

    assert results
    best = results[0]
    assert best["title"] == "Столица Германии: Берлин"
    assert "Берлин" in best["text"]
    assert best["source_id"] == "de-capital-1"
    assert best["source_url"] == "https://example.org/germany-capital"
    assert best["history_url"] == "https://example.org/germany-capital/history"
    assert best["license"] == "CC0-1.0"
    assert best["attribution"] == "Project fixture authors"
    assert best["source_dump"] == "ruwiki-test-snapshot"
    assert best["dataset_revision"] == "2026-12-01"
    assert best["page_id"] == "42"
    assert best["revision_id"] == "1001"
    assert best["revision_timestamp"] == "2026-12-01T10:00:00Z"
    assert "германии" in best["matched_terms"]


def test_search_is_case_insensitive_and_supports_english(tmp_path: Path) -> None:
    source = tmp_path / "curated.jsonl"
    index_path = tmp_path / "knowledge.sqlite"
    _write_jsonl(source, _records())
    build_index([source], index_path)

    results = LocalKnowledgeIndex(index_path).search("CAPITAL FRANCE")
    assert results
    assert results[0]["title"] == "Capital of France"
    assert "Paris" in results[0]["text"]


def test_answer_is_extractive_and_refuses_insufficient_evidence(tmp_path: Path) -> None:
    source = tmp_path / "curated.jsonl"
    index_path = tmp_path / "knowledge.sqlite"
    _write_jsonl(source, _records())
    build_index([source], index_path)
    index = LocalKnowledgeIndex(index_path)

    known = index.answer("Какая столица Германии?")
    assert known["found"] is True
    assert known["policy"] == "extractive_local_evidence"
    assert "Берлин" in known["answer"]
    assert known["sources"][0]["source_url"] == "https://example.org/germany-capital"
    assert known["sources"][0]["revision_id"] == "1001"
    assert known["supporting_source_count"] == 1

    unknown = index.answer("Кто выиграет футбольный матч завтра?")
    assert unknown["found"] is False
    assert unknown["answer"] is None
    assert unknown["policy"] == "insufficient_local_evidence"

    partial_match = index.answer("Столица Германии Японии")
    assert partial_match["found"] is False
    assert partial_match["reason"] == "low_lexical_overlap"


def test_answer_refuses_single_term_query_even_when_a_document_matches(
    tmp_path: Path,
) -> None:
    source = tmp_path / "curated.jsonl"
    index_path = tmp_path / "knowledge.sqlite"
    _write_jsonl(source, _records())
    build_index([source], index_path)

    result = LocalKnowledgeIndex(index_path).answer("Берлин")
    assert result["found"] is False
    assert result["reason"] == "query_too_short"
    assert result["supporting_source_count"] == 0


def test_search_returns_only_one_chunk_per_document(tmp_path: Path) -> None:
    source = tmp_path / "long.jsonl"
    long_record = {
        "text": " ".join(
            f"Уникальный фрагмент {index} содержит данные о фотосинтезе и растениях."
            for index in range(80)
        ),
        "source": "fixture",
        "source_id": "one-long-document",
        "title": "Фотосинтез растений",
        "license": "CC0-1.0",
        "approved": True,
    }
    independent_record = {
        "text": (
            "Фотосинтез растений использует солнечный свет, воду и углекислый газ "
            "для образования органических веществ."
        ),
        "source": "independent-fixture",
        "source_id": "independent-document",
        "title": "Растения и фотосинтез",
        "license": "CC0-1.0",
        "approved": True,
    }
    _write_jsonl(source, [long_record, independent_record])
    index_path = tmp_path / "knowledge.sqlite"
    build_index([source], index_path, chunk_chars=250)

    results = LocalKnowledgeIndex(index_path).search("фотосинтез растений", limit=10)
    assert len(results) == 2
    assert {item["source_id"] for item in results} == {
        "one-long-document",
        "independent-document",
    }


def test_answer_reports_multiple_independent_supporting_documents(
    tmp_path: Path,
) -> None:
    source = tmp_path / "multiple-sources.jsonl"
    index_path = tmp_path / "knowledge.sqlite"
    _write_jsonl(
        source,
        [
            {
                "text": "Берлин является столицей Германии.",
                "source": "fixture-a",
                "source_id": "capital-a",
                "title": "Столица Германии",
                "source_url": "https://example.org/capital-a",
                "license": "CC0-1.0",
                "approved": True,
            },
            {
                "text": "Столица Германии — Берлин. Это крупнейший город страны.",
                "source": "fixture-b",
                "source_id": "capital-b",
                "title": "Германия и её столица",
                "source_url": "https://example.org/capital-b",
                "license": "CC0-1.0",
                "approved": True,
            },
        ],
    )
    build_index([source], index_path)

    result = LocalKnowledgeIndex(index_path).answer("Какая столица Германии?")
    assert result["found"] is True
    assert result["supporting_source_count"] == 2
    assert {item["source_id"] for item in result["sources"]} == {
        "capital-a",
        "capital-b",
    }
    assert {item["source_url"] for item in result["sources"]} == {
        "https://example.org/capital-a",
        "https://example.org/capital-b",
    }


def test_rejects_unlicensed_and_unapproved_rows_without_overwriting_existing_index(
    tmp_path: Path,
) -> None:
    source = tmp_path / "unapproved.jsonl"
    index_path = tmp_path / "knowledge.sqlite"
    _write_jsonl(source, _records())
    build_index([source], index_path)
    original = index_path.read_bytes()

    bad_source = tmp_path / "bad.jsonl"
    _write_jsonl(
        bad_source,
        [
            {
                "text": "This content is not approved.",
                "source": "unknown",
                "license": "All rights reserved",
                "approved": True,
            }
        ],
    )
    with pytest.raises(ValueError, match="No approved"):
        build_index([bad_source], index_path, overwrite=True)
    assert index_path.read_bytes() == original


def test_refuses_overwrite_without_explicit_permission(tmp_path: Path) -> None:
    source = tmp_path / "curated.jsonl"
    index_path = tmp_path / "knowledge.sqlite"
    _write_jsonl(source, _records())
    build_index([source], index_path)
    original = index_path.read_bytes()

    with pytest.raises(FileExistsError):
        build_index([source], index_path)
    assert index_path.read_bytes() == original


def test_rejects_unsafe_source_urls(tmp_path: Path) -> None:
    source = tmp_path / "unsafe.jsonl"
    _write_jsonl(
        source,
        [
            {
                "text": "A valid text record with enough searchable terms.",
                "source": "fixture",
                "source_id": "unsafe",
                "license": "CC0-1.0",
                "source_url": "file:///etc/passwd",
                "approved": True,
            }
        ],
    )
    with pytest.raises(ValueError, match="http or https"):
        build_index([source], tmp_path / "knowledge.sqlite")


@pytest.mark.parametrize(
    ("query", "limit"),
    [
        ("", 5),
        ("x" * 1001, 5),
        ("valid question", 0),
        ("valid question", 21),
        ("valid question", True),
    ],
)
def test_search_validates_query_and_result_limit(
    tmp_path: Path, query: str, limit: int,
) -> None:
    source = tmp_path / "curated.jsonl"
    _write_jsonl(source, _records())
    index_path = tmp_path / "knowledge.sqlite"
    build_index([source], index_path)

    with pytest.raises(ValueError):
        LocalKnowledgeIndex(index_path).search(query, limit=limit)


def test_search_and_answer_reject_queries_with_too_many_terms(tmp_path: Path) -> None:
    source = tmp_path / "curated.jsonl"
    index_path = tmp_path / "knowledge.sqlite"
    _write_jsonl(source, _records())
    build_index([source], index_path)
    index = LocalKnowledgeIndex(index_path)
    query = " ".join(f"term{value}" for value in range(65))

    with pytest.raises(ValueError, match="too many meaningful terms"):
        index.search(query)
    with pytest.raises(ValueError, match="too many meaningful terms"):
        index.answer(query)


def test_answer_validates_confidence_threshold(tmp_path: Path) -> None:
    source = tmp_path / "curated.jsonl"
    _write_jsonl(source, _records())
    index_path = tmp_path / "knowledge.sqlite"
    build_index([source], index_path)

    with pytest.raises(ValueError):
        LocalKnowledgeIndex(index_path).answer("Берлин", min_confidence=0.0)


def test_long_documents_are_split_into_bounded_chunks(tmp_path: Path) -> None:
    source = tmp_path / "long.jsonl"
    record = {
        "text": " ".join(
            f"Фрагмент {index} содержит проверяемую информацию о растениях."
            for index in range(80)
        ),
        "source": "fixture",
        "source_id": "long-document",
        "title": "Long source",
        "license": "CC0-1.0",
        "approved": True,
    }
    _write_jsonl(source, [record])
    index_path = tmp_path / "knowledge.sqlite"
    summary = build_index([source], index_path, chunk_chars=250)
    results = LocalKnowledgeIndex(index_path).search("проверяемую информацию")
    assert summary["chunks_indexed"] > 1
    assert results
    assert all(len(item["text"]) <= 250 for item in results)


def test_duplicate_documents_are_not_indexed_twice(tmp_path: Path) -> None:
    source = tmp_path / "duplicates.jsonl"
    record = {
        "text": "The same unique sentence appears in this approved source.",
        "source": "fixture",
        "license": "CC0-1.0",
        "approved": True,
    }
    _write_jsonl(source, [record, record])
    summary = build_index([source], tmp_path / "knowledge.sqlite")
    assert summary["documents_indexed"] == 1
    assert summary["duplicate_documents"] == 1

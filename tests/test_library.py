from __future__ import annotations

from pathlib import Path

import pytest

from brain.library import DocumentLibrary


def test_document_requires_explicit_retrieval_approval(tmp_path: Path) -> None:
    library = DocumentLibrary(tmp_path / "library.sqlite", import_root=tmp_path / "imports")
    with pytest.raises(PermissionError, match="explicit approval"):
        library.add_text(
            "Guide",
            "A reviewed test guide with enough useful content.",
            source_ref="user:guide",
            rights_basis="user-created",
        )


def test_document_library_adds_lists_searches_and_deletes(tmp_path: Path) -> None:
    library = DocumentLibrary(tmp_path / "library.sqlite", import_root=tmp_path / "imports")
    document = library.add_text(
        "Project guide",
        "Jarvis uses a local SQLite document library for approved source material.",
        source_ref="user:project-guide",
        rights_basis="user-created",
        tags=["jarvis", "architecture"],
        approved_for_retrieval=True,
    )

    assert library.document_count == 1
    assert library.get_document(document["id"])["content"].startswith("Jarvis uses")
    assert library.list_documents()[0]["title"] == "Project guide"
    results = library.search("SQLite document library")
    assert results
    assert results[0]["id"] == document["id"]
    assert library.delete_document(document["id"]) is True
    assert library.search("SQLite document library") == []


def test_library_import_is_limited_to_configured_root_and_utf8_text(tmp_path: Path) -> None:
    import_root = tmp_path / "imports"
    import_root.mkdir()
    (import_root / "notes.md").write_text(
        "# Local notes\nThe project uses explicit document retrieval approval.",
        encoding="utf-8",
    )
    library = DocumentLibrary(tmp_path / "library.sqlite", import_root=import_root)
    imported = library.import_file(
        "notes.md",
        rights_basis="user-owned local notes",
        tags=["notes"],
        approved_for_retrieval=True,
    )

    assert imported["source_ref"] == "file:notes.md"
    assert imported["title"] == "notes"


def test_library_import_rejects_path_traversal_and_unsupported_formats(tmp_path: Path) -> None:
    import_root = tmp_path / "imports"
    import_root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside document", encoding="utf-8")
    (import_root / "script.py").write_text("print('no')", encoding="utf-8")
    library = DocumentLibrary(tmp_path / "library.sqlite", import_root=import_root)

    with pytest.raises(ValueError, match="inside"):
        library.import_file(
            "../outside.txt",
            rights_basis="user-owned",
            approved_for_retrieval=True,
        )
    with pytest.raises(ValueError, match="unsupported"):
        library.import_file(
            "script.py",
            rights_basis="user-owned",
            approved_for_retrieval=True,
        )


def test_library_blocks_symlinks(tmp_path: Path) -> None:
    import_root = tmp_path / "imports"
    import_root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    try:
        (import_root / "linked.txt").symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation is not supported on this runner")
    library = DocumentLibrary(tmp_path / "library.sqlite", import_root=import_root)
    with pytest.raises(ValueError, match="symbolic links"):
        library.import_file(
            "linked.txt",
            rights_basis="user-owned",
            approved_for_retrieval=True,
        )


def test_library_duplicate_import_updates_instead_of_duplicating(tmp_path: Path) -> None:
    library = DocumentLibrary(tmp_path / "library.sqlite", import_root=tmp_path / "imports")
    args = {
        "title": "Repeat",
        "content": "The same document stays represented by one library record.",
        "source_ref": "user:repeat",
        "rights_basis": "user-created",
        "approved_for_retrieval": True,
    }
    one = library.add_text(**args)
    two = library.add_text(**args, tags=["deduplicated"])

    assert one["id"] == two["id"]
    assert library.document_count == 1
    assert library.get_document(one["id"])["tags"] == ["deduplicated"]


def test_library_does_not_accept_credentials_in_source_url(tmp_path: Path) -> None:
    library = DocumentLibrary(tmp_path / "library.sqlite", import_root=tmp_path / "imports")
    with pytest.raises(ValueError, match="credentials"):
        library.add_text(
            "Source",
            "A source with enough searchable words.",
            source_ref="source:1",
            source_url="https://user:password@example.org/page",
            rights_basis="user-created",
            approved_for_retrieval=True,
        )

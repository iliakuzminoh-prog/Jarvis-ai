from __future__ import annotations

import bz2
import gzip
import json
from pathlib import Path

import pytest

from brain.data import prepare_corpus
from brain.import_wikimedia import (
    WIKIMEDIA_LICENSE,
    clean_wikitext,
    import_wikimedia_dump,
)


def _article_page(
    *,
    title: str,
    page_id: int,
    revision_id: int,
    text: str,
    namespace: int = 0,
    modern_slots: bool = False,
) -> str:
    if modern_slots:
        revision_content = (
            "<slots><slot role='main'><text xml:space='preserve'>"
            + text
            + "</text></slot></slots>"
        )
    else:
        revision_content = (
            "<text xml:space='preserve'>" + text + "</text>"
        )
    return (
        "<page>"
        f"<title>{title}</title><ns>{namespace}</ns><id>{page_id}</id>"
        "<revision>"
        f"<id>{revision_id}</id>"
        "<timestamp>2026-11-30T12:00:00Z</timestamp>"
        + revision_content
        + "</revision></page>"
    )


def _write_dump(path: Path, pages: list[str], compression: str) -> Path:
    xml = (
        "<?xml version='1.0' encoding='utf-8'?>"
        "<mediawiki xmlns='http://www.mediawiki.org/xml/export-0.11/'>"
        + "".join(pages)
        + "</mediawiki>"
    )
    if compression == "bz2":
        path = path.with_suffix(".xml.bz2")
        path.write_bytes(bz2.compress(xml.encode("utf-8")))
    elif compression == "gz":
        path = path.with_suffix(".xml.gz")
        path.write_bytes(gzip.compress(xml.encode("utf-8")))
    else:
        path = path.with_suffix(".xml")
        path.write_text(xml, encoding="utf-8")
    return path


def test_clean_wikitext_keeps_visible_link_text_and_removes_markup() -> None:
    plain = clean_wikitext(
        "'''Заголовок''' и [[страница|видимая ссылка]]. <ref>Источник</ref>"
    )

    assert "Заголовок" in plain
    assert "видимая ссылка" in plain
    assert "[[" not in plain
    assert "''' " not in plain


@pytest.mark.parametrize("compression", ["xml", "bz2", "gz"])
def test_imports_main_namespace_articles_and_preserves_revision_provenance(
    tmp_path: Path,
    compression: str,
) -> None:
    useful_text = (
        "Это проверочная статья о физических явлениях. "
        "Она содержит достаточно текста, чтобы пройти небольшой тестовый порог. "
        "В тексте есть [[ссылка|читаемое название ссылки]] и '''выделенный термин'''."
    )
    pages = [
        _article_page(
            title="Проверочная статья",
            page_id=100,
            revision_id=200,
            text=useful_text,
        ),
        _article_page(
            title="Talk:Статья",
            page_id=101,
            revision_id=201,
            text=useful_text,
            namespace=1,
        ),
        (
            "<page><title>Перенаправление</title><ns>0</ns><id>102</id>"
            "<redirect title='Проверочная статья' />"
            "<revision><id>202</id><timestamp>2026-11-30T12:00:00Z</timestamp>"
            "<text>#REDIRECT [[Проверочная статья]]</text></revision></page>"
        ),
        _article_page(
            title="Статья со слотами",
            page_id=103,
            revision_id=203,
            text=useful_text,
            modern_slots=True,
        ),
    ]
    dump = _write_dump(tmp_path / "ruwiki-20261130", pages, compression)
    output = tmp_path / "wikimedia.jsonl"

    summary = import_wikimedia_dump(
        dump,
        output,
        language="ru",
        dump_date="20261130",
        minimum_article_chars=50,
    )

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert summary["counts"]["pages_seen"] == 4
    assert summary["counts"]["articles_exported"] == 2
    assert summary["counts"]["rejected_non_article_namespace"] == 1
    assert summary["counts"]["rejected_redirect"] == 1
    assert summary["approved_for_training"] is False

    record = records[0]
    assert record["approved"] is False
    assert record["review_status"] == "not_approved_for_training"
    assert record["source_id"] == "100:200"
    assert record["source_url"] == "https://ru.wikipedia.org/w/index.php?oldid=200"
    assert "action=history" in record["history_url"]
    assert record["license"] == WIKIMEDIA_LICENSE
    assert record["attribution"] == "Wikipedia contributors"
    assert "читаемое название ссылки" in record["text"]
    assert "[[ссылка" not in record["text"]


def test_explicit_training_approval_is_recorded_and_page_count_is_bounded(
    tmp_path: Path,
) -> None:
    long_text = "Содержательная энциклопедическая запись. " * 20
    pages = [
        _article_page(
            title=f"Статья {index}",
            page_id=300 + index,
            revision_id=400 + index,
            text=long_text,
        )
        for index in range(3)
    ]
    dump = _write_dump(tmp_path / "enwiki-20261130", pages, "bz2")
    output = tmp_path / "approved.jsonl"

    summary = import_wikimedia_dump(
        dump,
        output,
        language="en",
        dump_date="20261130",
        minimum_article_chars=50,
        max_articles=2,
        approve_for_training=True,
    )

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert summary["counts"]["articles_exported"] == 2
    assert summary["approved_for_training"] is True
    assert all(record["approved"] is True for record in records)
    assert all(
        record["review_status"] == "explicitly_approved_for_training"
        for record in records
    )


def test_rejects_bad_snapshot_date_and_unreviewed_overwrite(
    tmp_path: Path,
) -> None:
    dump = _write_dump(
        tmp_path / "ruwiki-20261130",
        [
            _article_page(
                title="Статья",
                page_id=1,
                revision_id=2,
                text="Достаточно длинный текст статьи для прохождения минимального порога.",
            )
        ],
        "xml",
    )
    output = tmp_path / "data.jsonl"
    output.write_text("keep existing data", encoding="utf-8")

    with pytest.raises(ValueError, match="YYYYMMDD"):
        import_wikimedia_dump(
            dump,
            tmp_path / "invalid.jsonl",
            language="ru",
            dump_date="2026-11-30",
            minimum_article_chars=50,
        )
    with pytest.raises(FileExistsError):
        import_wikimedia_dump(
            dump,
            output,
            language="ru",
            dump_date="20261130",
            minimum_article_chars=50,
        )
    assert output.read_text(encoding="utf-8") == "keep existing data"


def test_rejects_oversized_and_too_short_articles(tmp_path: Path) -> None:
    pages = [
        _article_page(
            title="Маленькая статья",
            page_id=10,
            revision_id=20,
            text="Коротко.",
        ),
        _article_page(
            title="Слишком большая статья",
            page_id=11,
            revision_id=21,
            text="Длинный текст " * 200,
        ),
    ]
    dump = _write_dump(tmp_path / "ruwiki-20261130", pages, "xml")

    with pytest.raises(RuntimeError, match="No eligible"):
        import_wikimedia_dump(
            dump,
            tmp_path / "empty.jsonl",
            language="ru",
            dump_date="20261130",
            minimum_article_chars=50,
            maximum_wikitext_chars=1_000,
        )
    assert not (tmp_path / "empty.jsonl").exists()


def test_malformed_xml_does_not_leave_partial_output(tmp_path: Path) -> None:
    dump = tmp_path / "broken.xml"
    dump.write_text("<mediawiki><page><title>Broken", encoding="utf-8")
    output = tmp_path / "broken.jsonl"

    with pytest.raises(Exception):
        import_wikimedia_dump(
            dump,
            output,
            language="ru",
            dump_date="20261130",
        )

    assert not output.exists()
    assert not list(tmp_path.glob(".broken.jsonl.*.tmp"))

def test_wikimedia_dump_flows_into_training_corpus_with_provenance(
    tmp_path: Path,
) -> None:
    pages = [
        _article_page(
            title=f"Science topic {index}",
            page_id=500 + index,
            revision_id=600 + index,
            text=(
                f"This is a substantial encyclopedia article about topic {index}. "
                "It contains enough carefully written explanatory text to pass the "
                "corpus minimum length and exercise the source metadata pipeline."
            ),
        )
        for index in range(3)
    ]
    dump = _write_dump(tmp_path / "enwiki-20261130", pages, "bz2")
    imported = tmp_path / "imported-wikipedia.jsonl"

    import_summary = import_wikimedia_dump(
        dump,
        imported,
        language="en",
        dump_date="20261130",
        minimum_article_chars=50,
        approve_for_training=True,
    )
    prepared = tmp_path / "prepared"
    corpus_summary = prepare_corpus([imported], prepared)

    provenance = [
        json.loads(line)
        for line in (prepared / "provenance.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert import_summary["counts"]["articles_exported"] == 3
    assert corpus_summary["counts"]["records_accepted"] == 3
    assert (prepared / "train.txt").stat().st_size > 0
    assert (prepared / "validation.txt").stat().st_size > 0
    assert len(provenance) == 3
    assert all(item["included_in_training"] is True for item in provenance)
    assert all(item["license"] == WIKIMEDIA_LICENSE for item in provenance)
    assert all(item["source_url"].startswith("https://en.wikipedia.org/") for item in provenance)
    assert {item["source_id"] for item in provenance} == {
        "500:600",
        "501:601",
        "502:602",
    }


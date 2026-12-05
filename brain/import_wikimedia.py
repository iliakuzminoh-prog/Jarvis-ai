"""Stream current Wikimedia Wikipedia dumps into provenance-preserving Jarvis JSONL.

The importer reads the latest revision from pages-articles XML dumps, keeps only
main-namespace articles, strips MediaWiki markup, and preserves revision URLs and
license metadata. Records are NOT approved for training unless the caller
explicitly opts in with --approve-for-training.
"""
from __future__ import annotations

import argparse
import bz2
import gzip
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO, Iterator
from urllib.parse import quote

WIKIMEDIA_LICENSE = "CC-BY-SA-4.0"
WIKIMEDIA_LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
SUPPORTED_LANGUAGES = {"en", "ru"}
_REDIRECT = re.compile(r"^\s*#\s*redirect\b", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")


def _local_name(tag: str) -> str:
    """Return an XML element's local name, ignoring an optional namespace."""
    return tag.rsplit("}", 1)[-1]


def _child(parent: ET.Element, name: str) -> ET.Element | None:
    return next(
        (element for element in parent if _local_name(element.tag) == name),
        None,
    )


def _child_text(parent: ET.Element, name: str, default: str = "") -> str:
    element = _child(parent, name)
    return (element.text or "").strip() if element is not None else default


def _revision_text(revision: ET.Element) -> str | None:
    """Support both legacy direct revision/text and modern content slots."""
    direct = _child(revision, "text")
    if direct is not None:
        if "deleted" in direct.attrib:
            return None
        return direct.text or ""

    slots = _child(revision, "slots")
    if slots is None:
        return None
    for slot in slots:
        if _local_name(slot.tag) != "slot":
            continue
        if slot.attrib.get("role", "main") != "main":
            continue
        text_element = _child(slot, "text")
        if text_element is None or "deleted" in text_element.attrib:
            return None
        return text_element.text or ""
    return None


def _open_dump(path: Path) -> BinaryIO:
    suffix = path.suffix.casefold()
    if suffix == ".bz2":
        return bz2.open(path, "rb")
    if suffix == ".gz":
        return gzip.open(path, "rb")
    if suffix == ".xml":
        return path.open("rb")
    raise ValueError(
        "Unsupported dump format. Use a Wikimedia .xml, .xml.gz or .xml.bz2 file."
    )


def clean_wikitext(raw: str) -> str:
    """Convert MediaWiki markup to normalized plain text using mwparserfromhell."""
    try:
        import mwparserfromhell
    except ImportError as error:
        raise RuntimeError(
            "Install the optional wiki parser with: "
            "python -m pip install 'mwparserfromhell>=0.6.6,<1.0'"
        ) from error

    parsed = mwparserfromhell.parse(raw)
    plain = parsed.strip_code(normalize=True, collapse=True)
    return _WHITESPACE.sub(" ", plain).strip()


def iter_pages(dump_path: str | Path) -> Iterator[ET.Element]:
    """Stream page elements from a compressed or uncompressed MediaWiki XML dump."""
    path = Path(dump_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    with _open_dump(path) as source:
        events = ET.iterparse(source, events=("start", "end"))
        try:
            _, root = next(events)
        except StopIteration:
            raise ValueError(f"Wikimedia dump is empty: {path}") from None

        for event, element in events:
            if event != "end" or _local_name(element.tag) != "page":
                continue
            yield element
            element.clear()
            # The root contains only completed page elements; clearing it prevents
            # ElementTree from retaining millions of empty nodes for large dumps.
            root.clear()


def _require_markup_parser() -> None:
    try:
        import mwparserfromhell  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "Install the optional wiki parser with: "
            "python -m pip install 'mwparserfromhell>=0.6.6,<1.0'"
        ) from error


def _validate_dump_date(value: str) -> str:
    if not re.fullmatch(r"\d{8}", value):
        raise ValueError("dump_date must use YYYYMMDD format")
    return value


def _build_record(
    page: ET.Element,
    *,
    language: str,
    dump_date: str,
    dump_name: str,
    minimum_article_chars: int,
    maximum_wikitext_chars: int,
    approve_for_training: bool,
) -> tuple[dict[str, Any] | None, str]:
    namespace = _child_text(page, "ns", "0")
    if namespace != "0":
        return None, "rejected_non_article_namespace"

    if _child(page, "redirect") is not None:
        return None, "rejected_redirect"

    title = _child_text(page, "title")
    page_id = _child_text(page, "id")
    revision = _child(page, "revision")
    if not title or not page_id or revision is None:
        return None, "rejected_missing_page_or_revision"

    revision_id = _child_text(revision, "id")
    timestamp = _child_text(revision, "timestamp")
    wikitext = _revision_text(revision)
    if not revision_id or not revision_id.isdigit() or not page_id.isdigit():
        return None, "rejected_invalid_ids"
    if not timestamp or wikitext is None:
        return None, "rejected_missing_or_deleted_text"
    if len(wikitext) > maximum_wikitext_chars:
        return None, "rejected_oversized_wikitext"
    if _REDIRECT.match(wikitext):
        return None, "rejected_redirect_text"

    try:
        plain = clean_wikitext(wikitext)
    except Exception:
        return None, "rejected_markup_parse_error"

    if len(plain) < minimum_article_chars:
        return None, "rejected_short_article"

    domain = f"{language}.wikipedia.org"
    encoded_title = quote(title.replace(" ", "_"), safe="()")
    revision_url = f"https://{domain}/w/index.php?oldid={revision_id}"
    history_url = (
        f"https://{domain}/w/index.php?title={encoded_title}&action=history"
    )
    source_id = f"{page_id}:{revision_id}"
    source = f"Wikimedia:{language}.wikipedia.org:{dump_date}"

    record: dict[str, Any] = {
        "text": f"{title}. {plain}",
        "source": source,
        "source_id": source_id,
        "source_dump": dump_name,
        "dataset_revision": f"{language}wiki-{dump_date}",
        "language": language,
        "title": title,
        "page_id": int(page_id),
        "revision_id": int(revision_id),
        "revision_timestamp": timestamp,
        "source_url": revision_url,
        "history_url": history_url,
        "attribution": "Wikipedia contributors",
        "license": WIKIMEDIA_LICENSE,
        "license_url": WIKIMEDIA_LICENSE_URL,
        "approved": approve_for_training,
        "review_status": (
            "explicitly_approved_for_training"
            if approve_for_training
            else "not_approved_for_training"
        ),
        "original_wikitext_chars": len(wikitext),
        "plain_text_chars": len(plain),
    }
    return record, "accepted"


def import_wikimedia_dump(
    dump_path: str | Path,
    output_path: str | Path,
    *,
    language: str,
    dump_date: str,
    minimum_article_chars: int = 400,
    maximum_wikitext_chars: int = 2_000_000,
    max_articles: int | None = None,
    approve_for_training: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Import a Wikimedia pages-articles dump into an atomic JSONL export.

    By default every row has approved=false. Setting approve_for_training=True is
    an explicit user decision to admit the selected text into the training corpus;
    it is not an automated legal review of possible third-party exceptions.
    """
    source_path = Path(dump_path)
    output = Path(output_path)
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            "The first importer release supports only Russian (ru) and English (en)."
        )
    date = _validate_dump_date(dump_date)
    _require_markup_parser()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if source_path.resolve() == output.resolve():
        raise ValueError("Output must not overwrite the source Wikimedia dump")
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output}. Pass overwrite=True to replace it."
        )
    if not 50 <= minimum_article_chars <= 100_000:
        raise ValueError("minimum_article_chars must be between 50 and 100000")
    if not 1_000 <= maximum_wikitext_chars <= 20_000_000:
        raise ValueError("maximum_wikitext_chars must be between 1000 and 20000000")
    if max_articles is not None and max_articles < 1:
        raise ValueError("max_articles must be positive")

    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".tmp",
        dir=output.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    counts: Counter[str] = Counter()

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as destination:
            for page in iter_pages(source_path):
                counts["pages_seen"] += 1
                record, reason = _build_record(
                    page,
                    language=language,
                    dump_date=date,
                    dump_name=source_path.name,
                    minimum_article_chars=minimum_article_chars,
                    maximum_wikitext_chars=maximum_wikitext_chars,
                    approve_for_training=approve_for_training,
                )
                counts[reason] += 1
                if record is None:
                    continue

                destination.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                counts["articles_exported"] += 1
                if max_articles is not None and counts["articles_exported"] >= max_articles:
                    break

            destination.flush()
            os.fsync(destination.fileno())

        if counts["articles_exported"] == 0:
            raise RuntimeError(
                "No eligible main-namespace articles were exported. "
                "Check the dump type, language, markup parser and size filters."
            )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "dataset": f"{language} Wikipedia",
        "dump_date": date,
        "dump_file": source_path.name,
        "license": WIKIMEDIA_LICENSE,
        "license_url": WIKIMEDIA_LICENSE_URL,
        "language": language,
        "approved_for_training": approve_for_training,
        "attribution_policy": (
            "Preserve source_url/history_url, title and Wikipedia contributors "
            "attribution in provenance.jsonl when preparing the training corpus."
        ),
        "counts": dict(counts),
        "output": str(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import a Russian/English Wikimedia pages-articles dump for Jarvis"
    )
    parser.add_argument("--dump", required=True, help="Local .xml, .xml.gz or .xml.bz2 dump")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--language", required=True, choices=sorted(SUPPORTED_LANGUAGES))
    parser.add_argument("--dump-date", required=True, help="Dump snapshot date as YYYYMMDD")
    parser.add_argument("--minimum-article-chars", type=int, default=400)
    parser.add_argument("--maximum-wikitext-chars", type=int, default=2_000_000)
    parser.add_argument("--max-articles", type=int, default=None)
    parser.add_argument(
        "--approve-for-training",
        action="store_true",
        help="Explicitly mark exported records approved=true after your rights/content review",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary = import_wikimedia_dump(
        args.dump,
        args.output,
        language=args.language,
        dump_date=args.dump_date,
        minimum_article_chars=args.minimum_article_chars,
        maximum_wikitext_chars=args.maximum_wikitext_chars,
        max_articles=args.max_articles,
        approve_for_training=args.approve_for_training,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

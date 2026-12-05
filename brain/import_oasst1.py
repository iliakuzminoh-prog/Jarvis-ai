"""Import reviewed Russian/English OASST1 conversations into Jarvis JSONL.

OASST1 is a supervised conversation dataset, not a broad pretraining corpus.
This importer uses its train split only; Jarvis creates its own held-out split
later during corpus preparation.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

DATASET_ID = "OpenAssistant/oasst1"
DATASET_REVISION = "a4992e1595393714c9e6c567b1ed645bbf7d00ee"
DATASET_LICENSE = "Apache-2.0"
BLOCKED_LABELS = {
    "spam",
    "lang_mismatch",
    "pii",
    "not_appropriate",
    "hate_speech",
    "sexual_content",
}


def _label_values(raw: Any) -> dict[str, float]:
    """Accept both dict-style labels and the dataset's list-of-struct form."""
    result: dict[str, float] = {}
    if isinstance(raw, dict):
        items = raw.items()
        for name, value in items:
            if isinstance(value, dict):
                score = value.get("value")
            else:
                score = value
            try:
                result[str(name)] = float(score)
            except (TypeError, ValueError):
                continue
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            try:
                score = float(item.get("value"))
            except (TypeError, ValueError):
                continue
            if isinstance(name, str):
                result[name] = score
    return result


def _clean_message(message: dict[str, Any]) -> tuple[bool, str]:
    if message.get("deleted") is True:
        return False, "deleted"
    if message.get("review_result") is not True:
        return False, "not_review_approved"
    if message.get("synthetic") is True:
        return False, "synthetic"
    text = message.get("text")
    if not isinstance(text, str) or not text.strip():
        return False, "empty_text"

    labels = _label_values(message.get("labels"))
    if any(labels.get(name, 0.0) > 0.0 for name in BLOCKED_LABELS):
        return False, "safety_or_quality_label"
    return True, "accepted"


def iter_conversation_pairs(
    rows: Iterable[dict[str, Any]],
    *,
    languages: set[str] | None = None,
    max_pairs: int | None = None,
    stats: Counter[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield clean direct prompter→assistant pairs, preserving message provenance."""
    language_set = {"en", "ru"} if languages is None else {
        str(language).strip().lower() for language in languages if str(language).strip()
    }
    if not language_set:
        raise ValueError("At least one language code must be selected")
    if max_pairs is not None and max_pairs < 1:
        raise ValueError("max_pairs must be positive")

    # Retain row order as well as the parent lookup so one-shot iterators work.
    messages = list(rows)
    messages_by_id: dict[str, dict[str, Any]] = {}
    for message in messages:
        message_id = message.get("message_id")
        if isinstance(message_id, str) and message_id:
            messages_by_id[message_id] = message

    counts = stats if stats is not None else Counter()
    produced = 0
    seen_pairs: set[str] = set()

    for answer in messages:
        if max_pairs is not None and produced >= max_pairs:
            break
        counts["assistant_messages_seen"] += 1
        if str(answer.get("role", "")).lower() != "assistant":
            counts["non_assistant_rows"] += 1
            continue

        answer_ok, answer_reason = _clean_message(answer)
        if not answer_ok:
            counts[f"answer_rejected_{answer_reason}"] += 1
            continue

        language = str(answer.get("lang", "")).lower()
        if language not in language_set:
            counts["rejected_language"] += 1
            continue

        answer_message_id = answer.get("message_id")
        if not isinstance(answer_message_id, str) or not answer_message_id:
            counts["rejected_missing_message_id"] += 1
            continue
        if answer_message_id in seen_pairs:
            counts["duplicate_message_id"] += 1
            continue

        # Walk the full parent chain, validating every prior message before
        # converting it into a supervised multi-turn context.
        reverse_history: list[dict[str, Any]] = []
        visited = {answer_message_id}
        current = answer
        expected_parent_role = "prompter"
        rejected = False
        while True:
            parent_id = current.get("parent_id")
            if not isinstance(parent_id, str) or not parent_id:
                break
            if parent_id in visited:
                counts["rejected_parent_cycle"] += 1
                rejected = True
                break
            visited.add(parent_id)
            parent = messages_by_id.get(parent_id)
            if parent is None:
                counts["rejected_missing_parent"] += 1
                rejected = True
                break
            parent_role = str(parent.get("role", "")).lower()
            if parent_role != expected_parent_role:
                counts["rejected_parent_role"] += 1
                rejected = True
                break
            if str(parent.get("lang", "")).lower() != language:
                counts["rejected_language_mismatch"] += 1
                rejected = True
                break
            parent_ok, parent_reason = _clean_message(parent)
            if not parent_ok:
                counts[f"parent_rejected_{parent_reason}"] += 1
                rejected = True
                break
            parent_text = parent.get("text")
            if not isinstance(parent_text, str) or len(parent_text.strip()) < 3:
                counts["rejected_too_short"] += 1
                rejected = True
                break

            reverse_history.append(parent)
            current = parent
            expected_parent_role = (
                "assistant" if parent_role == "prompter" else "prompter"
            )

        if rejected:
            continue
        history = list(reversed(reverse_history))
        if not history or str(history[0].get("role", "")).lower() != "prompter":
            counts["rejected_invalid_history"] += 1
            continue
        if str(history[-1].get("role", "")).lower() != "prompter":
            counts["rejected_invalid_history"] += 1
            continue

        response = str(answer["text"]).strip()
        if len(response) < 3:
            counts["rejected_too_short"] += 1
            continue

        conversation_messages = [
            {
                "role": "user" if str(message["role"]).lower() == "prompter" else "assistant",
                "content": str(message["text"]).strip(),
            }
            for message in history
        ]
        prompt = conversation_messages[-1]["content"]
        immediate_parent = history[-1]
        labels = _label_values(answer.get("labels"))
        parent_labels = _label_values(immediate_parent.get("labels"))
        record = {
            "prompt": prompt,
            "messages": conversation_messages,
            "group_id": str(history[0].get("message_id", "")),
            "answer": response,
            "source": DATASET_ID,
            "source_url": "https://huggingface.co/datasets/OpenAssistant/oasst1",
            "source_id": answer_message_id,
            "parent_source_id": str(immediate_parent.get("message_id", "")),
            "license": DATASET_LICENSE,
            "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
            "approved": True,
            "language": language,
            "dataset_revision": DATASET_REVISION,
            "answer_quality_label": labels.get("quality"),
            "prompt_quality_label": parent_labels.get("quality"),
        }
        seen_pairs.add(answer_message_id)
        counts["pairs_exported"] += 1
        counts["conversation_turns_exported"] += len(conversation_messages)
        produced += 1
        yield record

def import_oasst1(
    output_path: str | Path,
    *,
    languages: set[str] | None = None,
    max_pairs: int | None = None,
    revision: str = DATASET_REVISION,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download the pinned HF train split and atomically export clean pairs."""
    output = Path(output_path)
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output}. Pass overwrite=True to replace it."
        )
    if revision != DATASET_REVISION:
        raise ValueError(
            "Only the reviewed, pinned OASST1 revision is accepted by this importer"
        )
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Install the optional importer dependency with: "
            "python -m pip install 'datasets>=3.0,<5.0'"
        ) from error

    dataset = load_dataset(DATASET_ID, split="train", revision=revision)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".tmp",
        dir=output.parent,
        text=True,
    )
    counts: Counter[str] = Counter()
    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as destination:
            for record in iter_conversation_pairs(
                dataset,
                languages=languages,
                max_pairs=max_pairs,
                stats=counts,
            ):
                destination.write(json.dumps(record, ensure_ascii=False) + "\n")
            destination.flush()
            os.fsync(destination.fileno())

        if counts["pairs_exported"] == 0:
            raise RuntimeError(
                "No approved human-authored conversation pairs matched the selected filters"
            )
        os.replace(temporary_path, output)
    finally:
        temporary_path.unlink(missing_ok=True)

    return {
        "dataset": DATASET_ID,
        "revision": revision,
        "license": DATASET_LICENSE,
        "languages": sorted({"en", "ru"} if languages is None else languages),
        "counts": dict(counts),
        "output": str(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import reviewed OASST1 Russian/English conversation pairs"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--languages", nargs="+", default=["en", "ru"])
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--revision", default=DATASET_REVISION)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = import_oasst1(
        args.output,
        languages=set(args.languages),
        max_pairs=args.max_pairs,
        revision=args.revision,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

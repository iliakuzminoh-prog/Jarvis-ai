"""Streaming, deterministic typo/format stress-case generation for Jarvis benchmarks.

The generator creates test inputs; it does not claim that Jarvis has passed them.
It preserves provenance and reference answers so the resulting JSONL can be
reviewed and fed into a separate benchmark runner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterator

_REJECTED_LICENSES = {"unknown", "none", "unlicensed", "all rights reserved"}
_WORD = re.compile(r"[^\W_]+", flags=re.UNICODE)
_EN_KEYS = "qwertyuiop[]asdfghjkl;'zxcvbnm,./"
_RU_KEYS = "йцукенгшщзхъфывапролджэячсмитьбю."
_LAYOUT = dict(zip(_EN_KEYS, _RU_KEYS)) | dict(zip(_RU_KEYS, _EN_KEYS))
_HOMOGLYPHS = {
    "a": "а", "а": "a",
    "c": "с", "с": "c",
    "e": "е", "е": "e",
    "o": "о", "о": "o",
    "p": "р", "р": "p",
    "x": "х", "х": "x",
    "y": "у", "у": "y",
    "k": "к", "к": "k",
    "m": "м", "м": "m",
    "t": "т", "т": "t",
    "b": "в", "в": "b",
    "h": "н", "н": "h",
}
_KEY_ROWS = (
    "qwertyuiop",
    "asdfghjkl",
    "zxcvbnm",
    "йцукенгшщз",
    "фывапролдж",
    "ячсмитьбю",
)


def _word_spans(text: str, minimum: int = 1) -> list[tuple[int, int]]:
    return [
        (match.start(), match.end())
        for match in _WORD.finditer(text)
        if len(match.group(0)) >= minimum
    ]


def _replace_at(text: str, position: int, replacement: str) -> str:
    return text[:position] + replacement + text[position + 1:]


def _mutate_delete(text: str, rng: random.Random) -> str:
    spans = _word_spans(text, minimum=4)
    if not spans:
        return text
    start, end = rng.choice(spans)
    position = rng.randrange(start, end)
    return text[:position] + text[position + 1:]


def _mutate_transpose(text: str, rng: random.Random) -> str:
    spans = _word_spans(text, minimum=2)
    if not spans:
        return text
    start, end = rng.choice(spans)
    position = rng.randrange(start, end - 1)
    if text[position] == text[position + 1]:
        position = start
    if end - start < 2:
        return text
    chars = list(text)
    chars[position], chars[position + 1] = chars[position + 1], chars[position]
    return "".join(chars)


def _mutate_duplicate(text: str, rng: random.Random) -> str:
    spans = _word_spans(text)
    if not spans:
        return text
    start, end = rng.choice(spans)
    position = rng.randrange(start, end)
    return text[:position] + text[position] + text[position:]


def _neighbor(character: str, rng: random.Random) -> str | None:
    lower = character.lower()
    for row in _KEY_ROWS:
        if lower in row:
            position = row.index(lower)
            choices = []
            if position > 0:
                choices.append(row[position - 1])
            if position + 1 < len(row):
                choices.append(row[position + 1])
            if not choices:
                return None
            result = rng.choice(choices)
            return result.upper() if character.isupper() else result
    return None


def _mutate_keyboard_slip(text: str, rng: random.Random) -> str:
    candidates = [
        index for index, character in enumerate(text)
        if _neighbor(character, rng) is not None
    ]
    if not candidates:
        return text
    position = rng.choice(candidates)
    replacement = _neighbor(text[position], rng)
    return _replace_at(text, position, replacement or text[position])


def _mutate_layout(text: str, _rng: random.Random) -> str:
    result = "".join(
        _LAYOUT.get(character.lower(), character).upper()
        if character.isupper()
        else _LAYOUT.get(character, character)
        for character in text
    )
    return result


def _mutate_homoglyph(text: str, rng: random.Random) -> str:
    candidates = [index for index, char in enumerate(text) if char in _HOMOGLYPHS]
    if not candidates:
        return text
    position = rng.choice(candidates)
    return _replace_at(text, position, _HOMOGLYPHS[text[position]])


def _mutate_case(text: str, rng: random.Random) -> str:
    spans = _word_spans(text)
    if not spans:
        return text
    start, end = rng.choice(spans)
    word = text[start:end]
    mode = rng.choice(("upper", "lower", "swap"))
    changed = word.upper() if mode == "upper" else word.lower() if mode == "lower" else word.swapcase()
    if changed == word:
        changed = word.swapcase()
    return text[:start] + changed + text[end:]


def _mutate_whitespace(text: str, rng: random.Random) -> str:
    positions = [index for index, char in enumerate(text) if char.isspace()]
    if positions:
        position = rng.choice(positions)
        end = position + 1
        while end < len(text) and text[end].isspace():
            end += 1
        replacement = rng.choice(("", "  ", "\t", "\n"))
        return text[:position] + replacement + text[end:]
    if text:
        position = rng.randrange(1, len(text) + 1)
        return text[:position] + " " + text[position:]
    return text


def _mutate_punctuation(text: str, rng: random.Random) -> str:
    punctuation = ".,!?;:"
    positions = [index for index, char in enumerate(text) if char in punctuation]
    if positions and rng.random() < 0.6:
        position = rng.choice(positions)
        replacement = rng.choice([char for char in punctuation if char != text[position]])
        return _replace_at(text, position, replacement)
    return text + rng.choice((".", "?", "!", "...", ","))


def _mutate_insert(text: str, rng: random.Random) -> str:
    spans = _word_spans(text)
    if not spans:
        return _mutate_punctuation(text, rng)
    start, end = rng.choice(spans)
    position = rng.randrange(start, end + 1)
    source = text[min(position, end - 1)]
    inserted = _neighbor(source, rng) or source
    return text[:position] + inserted + text[position:]


_MUTATORS: tuple[tuple[str, Callable[[str, random.Random], str]], ...] = (
    ("character_deletion", _mutate_delete),
    ("adjacent_transposition", _mutate_transpose),
    ("character_duplication", _mutate_duplicate),
    ("keyboard_neighbor", _mutate_keyboard_slip),
    ("keyboard_layout", _mutate_layout),
    ("unicode_homoglyph", _mutate_homoglyph),
    ("letter_case", _mutate_case),
    ("whitespace", _mutate_whitespace),
    ("punctuation", _mutate_punctuation),
    ("character_insertion", _mutate_insert),
)


def mutate_prompt(prompt: str, *, seed: int) -> tuple[str, str]:
    """Apply one deterministic typo/format mutation and return (text, label)."""
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    rng = random.Random(seed)
    mutators = list(_MUTATORS)
    rng.shuffle(mutators)
    for name, operation in mutators:
        mutated = operation(prompt, rng)
        if mutated != prompt:
            return mutated, name
    # A non-empty prompt always has a deterministic punctuation fallback.
    return prompt + "?", "punctuation_fallback"


def iter_stress_cases(
    input_path: str | Path,
    *,
    variants_per_prompt: int,
    seed: int,
) -> Iterator[dict[str, Any]]:
    """Yield deterministic variants without retaining the corpus in memory."""
    if variants_per_prompt < 1:
        raise ValueError("variants_per_prompt must be positive")
    if not 0 <= seed <= 2**63 - 1:
        raise ValueError("seed must be between 0 and 2^63-1")

    source_path = Path(input_path)
    with source_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid benchmark JSONL at {source_path}:{line_number}: {error}"
                ) from error
            if not isinstance(item, dict):
                raise ValueError(f"Benchmark line {line_number} must be a JSON object")

            required = ("id", "source", "license", "reference_answer")
            missing = [
                key for key in required
                if not isinstance(item.get(key), str) or not item[key].strip()
            ]
            prompt = item.get("question", item.get("prompt"))
            if missing:
                raise ValueError(
                    f"Benchmark line {line_number} is missing: {', '.join(missing)}"
                )
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Benchmark line {line_number} has no question/prompt")
            if item.get("approved") is not True:
                raise ValueError(f"Benchmark line {line_number} is not approved")
            if item["license"].strip().casefold() in _REJECTED_LICENSES:
                raise ValueError(f"Benchmark line {line_number} has rejected license metadata")

            for variant_index in range(variants_per_prompt):
                mutation_seed_text = (
                    f"{seed}|{line_number}|{item['id']}|{variant_index}"
                )
                digest = hashlib.sha256(mutation_seed_text.encode("utf-8")).hexdigest()
                mutation_seed = int(digest[:16], 16)
                mutated, mutation = mutate_prompt(prompt, seed=mutation_seed)
                record: dict[str, Any] = {
                    "id": digest[:24],
                    "base_id": item["id"],
                    "variant_index": variant_index,
                    "seed": seed,
                    "question": mutated,
                    "base_question": prompt,
                    "mutation": mutation,
                    "reference_answer": item["reference_answer"],
                    "source": item["source"],
                    "license": item["license"],
                    "approved": False,
                    "source_benchmark_approved": True,
                    "review_status": "needs_semantic_equivalence_review",
                }
                if isinstance(item.get("category"), str):
                    record["category"] = item["category"]
                yield record


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(state, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def generate_stress_corpus(
    *,
    input_path: str | Path,
    output_path: str | Path,
    variants_per_prompt: int = 16,
    seed: int = 20261204,
    limit: int | None = None,
    batch_size: int = 500,
    resume: bool = False,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Generate a JSONL corpus with atomic progress checkpoints and resume support.

    max_batches is intended for controlled tests/interruption simulations. It is
    not exposed by the CLI.
    """
    if variants_per_prompt < 1:
        raise ValueError("variants_per_prompt must be positive")
    if not 0 <= seed <= 2**63 - 1:
        raise ValueError("seed must be between 0 and 2^63-1")
    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    state_path = output.with_suffix(output.suffix + ".state.json")
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == output or source == state_path:
        raise ValueError("Output and state files must not overwrite the source benchmark")
    if batch_size < 1 or batch_size > 100_000:
        raise ValueError("batch_size must be between 1 and 100000")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive")

    source_hash = _file_sha256(source)
    expected_config = {
        "version": 1,
        "input_sha256": source_hash,
        "variants_per_prompt": variants_per_prompt,
        "seed": seed,
        "limit": limit,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        if not output.is_file():
            raise FileNotFoundError("Resume requires the output JSONL file")
        if not state_path.is_file():
            if output.stat().st_size != 0:
                raise FileNotFoundError("Resume requires the output JSONL state file")
            state = {
                **expected_config,
                "completed_cases": 0,
                "output_offset": 0,
                "complete": False,
            }
            _save_state(state_path, state)
        else:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        for key, expected in expected_config.items():
            if state.get(key) != expected:
                raise ValueError(f"Cannot resume: stress configuration differs for {key}")
        completed = int(state.get("completed_cases", -1))
        output_offset = int(state.get("output_offset", -1))
        if completed < 0 or output_offset < 0:
            raise ValueError("Stress state file contains invalid progress values")
        with output.open("r+b") as destination:
            if output.stat().st_size < output_offset:
                raise ValueError("Stress output is shorter than its saved checkpoint")
            destination.truncate(output_offset)
            destination.seek(output_offset)
            if state.get("complete") is True:
                return {
                    "input": str(source),
                    "output": str(output),
                    "generated_this_run": 0,
                    "total_generated": completed,
                    "complete": True,
                    "resumed": True,
                    "state": str(state_path),
                }
            return _continue_generation(
                source=source,
                output=output,
                state_path=state_path,
                destination=destination,
                config=expected_config,
                completed=completed,
                batch_size=batch_size,
                max_batches=max_batches,
            )

    if output.exists() or state_path.exists():
        raise FileExistsError(
            "Output or state already exists. Choose another path or pass resume=True."
        )

    initial_state = {
        **expected_config,
        "completed_cases": 0,
        "output_offset": 0,
        "complete": False,
    }
    with output.open("w+b") as destination:
        _save_state(state_path, initial_state)
        return _continue_generation(
            source=source,
            output=output,
            state_path=state_path,
            destination=destination,
            config=expected_config,
            completed=0,
            batch_size=batch_size,
            max_batches=max_batches,
        )


def _continue_generation(
    *,
    source: Path,
    output: Path,
    state_path: Path,
    destination,
    config: dict[str, Any],
    completed: int,
    batch_size: int,
    max_batches: int | None,
) -> dict[str, Any]:
    generated_this_run = 0
    in_batch = 0
    batches = 0
    source_position = 0
    stopped_by_batch_limit = False

    for case in iter_stress_cases(
        source,
        variants_per_prompt=config["variants_per_prompt"],
        seed=config["seed"],
    ):
        if source_position < completed:
            source_position += 1
            continue
        if config["limit"] is not None and completed >= config["limit"]:
            break

        destination.write(
            (json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        )
        source_position += 1
        completed += 1
        generated_this_run += 1
        in_batch += 1

        if in_batch >= batch_size:
            destination.flush()
            os.fsync(destination.fileno())
            _save_state(
                state_path,
                {
                    **config,
                    "completed_cases": completed,
                    "output_offset": destination.tell(),
                    "complete": False,
                },
            )
            batches += 1
            in_batch = 0
            if max_batches is not None and batches >= max_batches:
                stopped_by_batch_limit = True
                break

    if source_position < completed:
        raise ValueError("Stress state claims more generated cases than the source can produce")

    destination.flush()
    os.fsync(destination.fileno())
    complete = (
        (config["limit"] is not None and completed >= config["limit"])
        or not stopped_by_batch_limit
    )
    _save_state(
        state_path,
        {
            **config,
            "completed_cases": completed,
            "output_offset": destination.tell(),
            "complete": complete,
        },
    )
    return {
        "input": str(source),
        "output": str(output),
        "generated_this_run": generated_this_run,
        "total_generated": completed,
        "complete": complete,
        "resumed": completed > generated_this_run,
        "state": str(state_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic, resumable Jarvis typo/format stress benchmarks"
    )
    parser.add_argument("--input", required=True, help="Approved benchmark JSONL")
    parser.add_argument("--output", required=True, help="Generated stress-case JSONL")
    parser.add_argument("--variants-per-prompt", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--limit", type=int, default=None, help="Maximum total variants to write")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = generate_stress_corpus(
        input_path=args.input,
        output_path=args.output,
        variants_per_prompt=args.variants_per_prompt,
        seed=args.seed,
        limit=args.limit,
        batch_size=args.batch_size,
        resume=args.resume,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Deterministic, fully offline synthetic curriculum for Jarvis SFT.

Every item is generated from project-owned templates and verified by a local
deterministic answer function. This is a narrow skills curriculum, not a
replacement for a broad human-reviewed language corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterator


_SOURCE = "Jarvis project-authored offline curriculum v1"
_LICENSE = "CC0-1.0"
_LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
_CATEGORIES = (
    "arithmetic",
    "percentages",
    "linear_equations",
    "sequences",
    "unit_conversion",
    "logic",
    "structured_output",
    "language",
    "code",
)


def _normalise(value: str) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", value).casefold().replace("ё", "е").split()
    )


def _example(category: str, index: int, rng: random.Random) -> dict[str, Any]:
    english = bool(rng.getrandbits(1))
    language = "en" if english else "ru"

    if category == "arithmetic":
        left = rng.randint(-500, 500)
        right = rng.randint(-100, 100)
        operation = rng.choice(("+", "-", "*"))
        value = {
            "+": left + right,
            "-": left - right,
            "*": left * right,
        }[operation]
        if english:
            question = f"Calculate {left} {operation} {right}. Reply with only the number."
        else:
            question = f"Вычисли {left} {operation} {right}. Ответь только числом."
        answer = str(value)

    elif category == "percentages":
        percent = rng.choice(range(5, 96, 5))
        amount = rng.randrange(1, 101) * 20
        value = percent * amount // 100
        if english:
            question = f"What is {percent} percent of {amount}? Reply with only the number."
        else:
            question = f"Сколько составляет {percent} процентов от {amount}? Ответь только числом."
        answer = str(value)

    elif category == "linear_equations":
        coefficient = rng.choice([value for value in range(-9, 10) if value != 0])
        solution = rng.randint(-30, 30)
        constant = rng.randint(-40, 40)
        result = coefficient * solution + constant
        if english:
            sign = "+" if constant >= 0 else "-"
            question = (
                f"Solve for x: {coefficient}x {sign} {abs(constant)} = {result}. "
                "Return only the integer value of x."
            )
        else:
            sign = "+" if constant >= 0 else "-"
            question = (
                f"Реши уравнение: {coefficient}x {sign} {abs(constant)} = {result}. "
                "Верни только целое значение x."
            )
        answer = str(solution)

    elif category == "sequences":
        if rng.getrandbits(1):
            start = rng.randint(-40, 40)
            step = rng.choice([value for value in range(-12, 13) if value != 0])
            sequence = [start + step * offset for offset in range(4)]
            next_value = start + step * 4
        else:
            start = rng.randint(1, 20)
            ratio = rng.randint(2, 4)
            sequence = [start * ratio**offset for offset in range(4)]
            next_value = start * ratio**4
        numbers = ", ".join(str(value) for value in sequence)
        if english:
            question = f"Continue the sequence {numbers}. Give only the next number."
        else:
            question = f"Продолжи последовательность: {numbers}. Ответь только следующим числом."
        answer = str(next_value)

    elif category == "unit_conversion":
        unit_case = rng.randrange(3)
        if unit_case == 0:
            minutes = rng.randint(1, 240)
            question = (
                f"How many seconds are in {minutes} minutes? Reply with only the number."
                if english
                else f"Сколько секунд в {minutes} минутах? Ответь только числом."
            )
            answer = str(minutes * 60)
        elif unit_case == 1:
            hours = rng.randint(1, 72)
            question = (
                f"How many minutes are in {hours} hours? Reply with only the number."
                if english
                else f"Сколько минут в {hours} часах? Ответь только числом."
            )
            answer = str(hours * 60)
        else:
            days = rng.randint(1, 30)
            question = (
                f"How many hours are in {days} days? Reply with only the number."
                if english
                else f"Сколько часов в {days} днях? Ответь только числом."
            )
            answer = str(days * 24)

    elif category == "logic":
        subject = rng.choice(
            [
                ("воробьи", "птицы", "животные"),
                ("квадраты", "прямоугольники", "четырёхугольники"),
                ("розы", "цветы", "растения"),
            ]
        )
        if english:
            subject = rng.choice(
                [
                    ("sparrows", "birds", "animals"),
                    ("squares", "rectangles", "quadrilaterals"),
                    ("roses", "flowers", "plants"),
                ]
            )
        first, second, third = subject
        task_id = f"{index:05d}"
        if english:
            question = (
                f"Logic exercise {task_id}. All {first} are {second}. "
                f"All {second} are {third}. Are all {first} also {third}? "
                "Reply only yes or no."
            )
            answer = "yes"
        else:
            question = (
                f"Логическая задача №{task_id}. Все {first} являются {second}. "
                f"Все {second} являются {third}. Являются ли все {first} также {third}? "
                "Ответь только да или нет."
            )
            answer = "да"

    elif category == "structured_output":
        count = rng.randint(1, 999)
        status = rng.choice(("ok", "ready", "complete"))
        expected = {"count": count, "status": status}
        if english:
            question = (
                f"Return only a JSON object with fields status='{status}' and count={count}. "
                "Do not add markdown or explanations."
            )
        else:
            question = (
                f"Верни только JSON-объект с полями status=\"{status}\" и count={count}. "
                "Не добавляй пояснения или markdown."
            )
        answer = json.dumps(expected, ensure_ascii=False, separators=(",", ":"), sort_keys=True)

    elif category == "language":
        pairs = (
            ("cat", "кошка"),
            ("dog", "собака"),
            ("water", "вода"),
            ("book", "книга"),
            ("tree", "дерево"),
            ("sun", "солнце"),
            ("apple", "яблоко"),
            ("window", "окно"),
            ("птица", "bird"),
            ("река", "river"),
            ("ночь", "night"),
            ("звезда", "star"),
            ("дом", "house"),
            ("снег", "snow"),
        )
        left, right = rng.choice(pairs)
        if english:
            source, target = (left, right) if left.isascii() else (right, left)
            question = (
                f"Vocabulary card {index:05d}: translate '{source}' into Russian. "
                "Reply with one word."
            )
            answer = target
        else:
            source, target = (right, left) if left.isascii() else (left, right)
            question = (
                f"Словарная карточка №{index:05d}: переведи слово «{source}» на английский. "
                "Ответь одним словом."
            )
            answer = target

    elif category == "code":
        operation = rng.choice(("add", "multiply", "square", "is_even"))
        function_name = f"{operation}_{index:05d}"
        if operation == "add":
            if english:
                question = (
                    f"Write a Python function named {function_name}(a, b) that returns a + b. "
                    "Return code only."
                )
            else:
                question = (
                    f"Напиши функцию Python {function_name}(a, b), возвращающую a + b. "
                    "Верни только код."
                )
            answer = f"def {function_name}(a, b):\n    return a + b"
        elif operation == "multiply":
            if english:
                question = (
                    f"Write a Python function named {function_name}(a, b) that returns a * b. "
                    "Return code only."
                )
            else:
                question = (
                    f"Напиши функцию Python {function_name}(a, b), возвращающую a * b. "
                    "Верни только код."
                )
            answer = f"def {function_name}(a, b):\n    return a * b"
        elif operation == "square":
            if english:
                question = (
                    f"Write a Python function {function_name}(n) that returns n squared. "
                    "Return code only."
                )
            else:
                question = (
                    f"Напиши функцию Python {function_name}(n), возвращающую квадрат n. "
                    "Верни только код."
                )
            answer = f"def {function_name}(n):\n    return n * n"
        else:
            if english:
                question = (
                    f"Write a Python function {function_name}(n) that returns True for even n. "
                    "Return code only."
                )
            else:
                question = (
                    f"Напиши функцию Python {function_name}(n), проверяющую чётность. "
                    "Верни только код."
                )
            answer = f"def {function_name}(n):\n    return n % 2 == 0"

    else:
        raise ValueError(f"Unknown curriculum category: {category}")

    sample_id = f"curriculum-v1-{index:08d}"
    return {
        "prompt": question,
        "answer": answer,
        "source": _SOURCE,
        "source_id": sample_id,
        "group_id": sample_id,
        "license": _LICENSE,
        "license_url": _LICENSE_URL,
        "attribution": "Jarvis project authors",
        "approved": True,
        "language": language,
        "category": category,
        "curriculum_version": 1,
    }


def iter_examples(count: int, seed: int = 42) -> Iterator[dict[str, Any]]:
    """Yield a balanced, deterministic stream of unique bilingual examples."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    if count > 1_000_000:
        raise ValueError("count cannot exceed 1000000")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    rng = random.Random(seed)
    seen_prompts: set[str] = set()
    emitted = 0
    attempts = 0
    while emitted < count:
        category = _CATEGORIES[emitted % len(_CATEGORIES)]
        record = _example(category, emitted, rng)
        prompt_digest = hashlib.sha256(
            _normalise(record["prompt"]).encode("utf-8")
        ).hexdigest()
        if prompt_digest in seen_prompts:
            attempts += 1
            if attempts > count * 100:
                raise RuntimeError("Unable to generate enough unique curriculum prompts")
            continue
        seen_prompts.add(prompt_digest)
        attempts = 0
        emitted += 1
        yield record


def build_curriculum(
    output_path: str | Path,
    *,
    count: int = 10_000,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write a reproducible local curriculum JSONL file atomically."""
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"Curriculum output already exists: {output}. Pass overwrite=True to replace it."
        )

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".jsonl.tmp",
        dir=output.parent,
    )
    os.close(fd)
    temporary = Path(temporary_name)
    category_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    digest = hashlib.sha256()
    written = 0
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as destination:
            for record in iter_examples(count, seed):
                line = json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ) + "\n"
                destination.write(line)
                digest.update(line.encode("utf-8"))
                category_counts[record["category"]] += 1
                language_counts[record["language"]] += 1
                written += 1
            destination.flush()
            os.fsync(destination.fileno())
        if written != count:
            raise RuntimeError(f"Curriculum wrote {written} rows, expected {count}")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "curriculum_version": 1,
        "records_written": written,
        "seed": seed,
        "category_counts": dict(sorted(category_counts.items())),
        "language_counts": dict(sorted(language_counts.items())),
        "source": _SOURCE,
        "license": _LICENSE,
        "output": str(output),
        "sha256": digest.hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a fully offline, project-authored Jarvis SFT curriculum"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = build_curriculum(
        args.output,
        count=args.count,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

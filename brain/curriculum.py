"""Offline procedural curriculum for Jarvis.

Questions are generated locally from deterministic task programs. Every reference
answer is calculated by the matching generator, so no website, remote model or
self-generated unverified answer is needed. The stream can address up to one
billion indexed tasks without holding the corpus in RAM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from .tool_protocol import CURRICULUM_TOOL_SYSTEM_PROMPT

CURRICULUM_VERSION = 2
SOURCE_NAME = "jarvis-offline-procedural-curriculum-v2"
SOURCE_LICENSE = "CC0-1.0"
MAX_CASES = 1_000_000_000
_FAMILIES = (
    "arithmetic",
    "linear_equation",
    "number_sequence",
    "boolean_logic",
    "proportion",
    "code_trace",
    "modular_arithmetic",
    "combinatorics",
    "tool_use",
)
_FAMILY_BUILDERS: dict[str, Callable[[random.Random, int, str], tuple[str, str, str]]] = {}


def _format(lang: str, ru: str, en: str) -> str:
    return ru if lang == "ru" else en


def _arithmetic(rng: random.Random, level: int, lang: str) -> tuple[str, str, str]:
    limit = (10, 100, 1_000, 10_000, 100_000)[level - 1]
    operation = rng.choice(("+", "-", "*", "/"))
    if operation == "+":
        a, b = rng.randint(-limit, limit), rng.randint(-limit, limit)
        answer = a + b
    elif operation == "-":
        a, b = rng.randint(-limit, limit), rng.randint(-limit, limit)
        answer = a - b
    elif operation == "*":
        scale = max(10, int(math.sqrt(limit)))
        a, b = rng.randint(-scale, scale), rng.randint(-scale, scale)
        answer = a * b
    else:
        divisor = rng.choice([n for n in range(2, min(limit, 100) + 1)])
        quotient = rng.randint(-limit, limit)
        a, b = divisor * quotient, divisor
        answer = quotient

    q = _format(
        lang,
        f"Вычисли точно: {a} {operation} {b}. Напиши только число.",
        f"Calculate exactly: {a} {operation} {b}. Return only the number.",
    )
    return q, str(answer), "integer"


def _linear_equation(rng: random.Random, level: int, lang: str) -> tuple[str, str, str]:
    coefficient_limit = (5, 10, 30, 100, 500)[level - 1]
    a = rng.choice([n for n in range(-coefficient_limit, coefficient_limit + 1) if n != 0])
    x = rng.randint(-coefficient_limit * 2, coefficient_limit * 2)
    b = rng.randint(-coefficient_limit * 5, coefficient_limit * 5)
    c = a * x + b
    sign = "+" if b >= 0 else "-"
    equation = f"{a}x {sign} {abs(b)} = {c}"
    q = _format(
        lang,
        f"Реши уравнение {equation}. Найди целое значение x. Напиши только число.",
        f"Solve the equation {equation}. Find the integer value of x. Return only the number.",
    )
    return q, str(x), "integer"


def _number_sequence(rng: random.Random, level: int, lang: str) -> tuple[str, str, str]:
    scale = (10, 50, 250, 1_000, 5_000)[level - 1]
    start = rng.randint(-scale, scale)
    step = rng.choice([n for n in range(-max(2, level * 10), max(2, level * 10) + 1) if n != 0])
    values = [start + step * index for index in range(5)]
    values[-1] = None
    sequence = ", ".join(str(value) if value is not None else "?" for value in values)
    q = _format(
        lang,
        f"Продолжи арифметическую последовательность: {sequence}. Какое число пропущено? Только число.",
        f"Continue the arithmetic sequence: {sequence}. Which number is missing? Return only the number.",
    )
    return q, str(start + step * 4), "integer"


def _boolean_logic(rng: random.Random, level: int, lang: str) -> tuple[str, str, str]:
    names = ("P", "Q", "R")
    values = {name: rng.choice((True, False)) for name in names}
    patterns = [
        ("P and not Q", values["P"] and not values["Q"]),
        ("P or Q", values["P"] or values["Q"]),
        ("(P and Q) or R", (values["P"] and values["Q"]) or values["R"]),
        ("not (P or Q) and R", not (values["P"] or values["Q"]) and values["R"]),
        ("(P or Q) and (not R)", (values["P"] or values["Q"]) and (not values["R"])),
        ("(P and not Q) or (Q and R)", (values["P"] and not values["Q"]) or (values["Q"] and values["R"])),
    ]
    expression, answer = rng.choice(patterns)
    assignments = ", ".join(f"{name}={str(value).lower()}" for name, value in values.items())
    q = _format(
        lang,
        f"Логика. Дано: {assignments}. Вычисли выражение {expression}. Ответь только true или false.",
        f"Boolean logic. Given: {assignments}. Evaluate {expression}. Return only true or false.",
    )
    return q, str(answer).lower(), "boolean"


def _proportion(rng: random.Random, level: int, lang: str) -> tuple[str, str, str]:
    scale = (5, 20, 100, 500, 2_000)[level - 1]
    numerator = rng.randint(1, scale)
    denominator = rng.randint(1, scale)
    multiple = rng.randint(1, scale)
    divisor = denominator // math.gcd(numerator, denominator)
    x = divisor * multiple
    right_numerator = numerator * x // denominator
    q = _format(
        lang,
        f"Реши пропорцию: {numerator}/{denominator} = {right_numerator}/x. Найди x. Только число.",
        f"Solve the proportion: {numerator}/{denominator} = {right_numerator}/x. Find x. Return only the number.",
    )
    return q, str(x), "integer"


def _code_trace(rng: random.Random, level: int, lang: str) -> tuple[str, str, str]:
    length = 3 + min(level, 5)
    values = [rng.randint(-20 * level, 20 * level) for _ in range(length)]
    multiplier = rng.randint(1, 5 + level)
    offset = rng.randint(-10, 10)
    if rng.choice((True, False)):
        answer = sum(value * multiplier + offset for value in values)
        snippet = (
            f"values = {values}\n"
            f"total = 0\n"
            f"for value in values:\n"
            f"    total += value * {multiplier} + ({offset})\n"
            f"print(total)"
        )
    else:
        threshold = rng.randint(-10 * level, 10 * level)
        selected = [value for value in values if value > threshold]
        answer = sum(selected)
        snippet = (
            f"values = {values}\n"
            f"total = 0\n"
            f"for value in values:\n"
            f"    if value > {threshold}:\n"
            f"        total += value\n"
            f"print(total)"
        )
    q = _format(
        lang,
        f"Не запускай код. Проследи его выполнение вручную и укажи значение print:\n{snippet}\nОтветь только числом.",
        f"Do not execute the code. Trace it manually and give the value printed:\n{snippet}\nReturn only the number.",
    )
    return q, str(answer), "integer"


def _modular_arithmetic(rng: random.Random, level: int, lang: str) -> tuple[str, str, str]:
    modulus = rng.randint(2, 10 + level * 20)
    a = rng.randint(-10**level, 10**level)
    b = rng.randint(-10**level, 10**level)
    operation = rng.choice(("+", "-", "*"))
    if operation == "+":
        value = a + b
    elif operation == "-":
        value = a - b
    else:
        value = a * b
    answer = value % modulus
    q = _format(
        lang,
        f"Найди неотрицательный остаток: ({a} {operation} {b}) mod {modulus}. Только число.",
        f"Find the non-negative remainder: ({a} {operation} {b}) mod {modulus}. Return only the number.",
    )
    return q, str(answer), "integer"


def _combinatorics(rng: random.Random, level: int, lang: str) -> tuple[str, str, str]:
    n = rng.randint(3, 5 + level * 2)
    k = rng.randint(1, n)
    operation = rng.choice(("permutation", "combination"))
    if operation == "permutation":
        answer = math.factorial(n) // math.factorial(n - k)
        ru = f"Сколькими способами можно выбрать и упорядочить {k} разных объектов из {n}? Напиши только число."
        en = f"How many ways can {k} distinct objects be selected and ordered from {n}? Return only the number."
    else:
        answer = math.comb(n, k)
        ru = f"Сколькими способами можно выбрать {k} объектов из {n}, если порядок не важен? Только число."
        en = f"How many ways can {k} objects be selected from {n} when order does not matter? Return only the number."
    return _format(lang, ru, en), str(answer), "integer"


def _tool_use(rng: random.Random, level: int, lang: str) -> tuple[str, str, str]:
    """Teach local workspace, document, memory and Windows desktop tool selection."""
    action_kind = (level - 1 + rng.randrange(15)) % 15

    if action_kind == 0:
        request_ru = "Покажи список файлов в текущей рабочей папке."
        request_en = "List the files in the current workspace directory."
        action = {
            "action": "tool_call",
            "tool": "workspace_list_files",
            "arguments": {"directory": "."},
        }
    elif action_kind == 1:
        filename = rng.choice(("notes.txt", "README.md", "plan.txt", "report.txt"))
        request_ru = f"Прочитай текстовый файл {filename} из рабочей папки."
        request_en = f"Read the text file {filename} from the workspace."
        action = {
            "action": "tool_call",
            "tool": "workspace_read_file",
            "arguments": {"path": filename},
        }
    elif action_kind == 2:
        term = rng.choice(("deadline", "Jarvis", "ошибка", "проект", "готово"))
        request_ru = f"Найди текст {term!r} во всех текстовых файлах рабочей папки."
        request_en = f"Search for the text {term!r} in the workspace text files."
        action = {
            "action": "tool_call",
            "tool": "workspace_search_text",
            "arguments": {"query": term, "directory": "."},
        }
    elif action_kind == 3:
        filename = rng.choice(("draft.txt", "summary.txt", "todo.txt"))
        note = rng.choice(
            (
                "Проверка локального инструмента.",
                "Jarvis должен проверить результат.",
                "Новая заметка проекта.",
                "Локальная задача сохранена.",
            )
        )
        request_ru = f"Создай файл {filename} и запиши в него текст: {note}"
        request_en = f"Create {filename} and write this text into it: {note}"
        action = {
            "action": "tool_call",
            "tool": "workspace_write_file",
            "arguments": {
                "path": filename,
                "content": note,
                "overwrite": False,
            },
        }
    elif action_kind == 4:
        filename = rng.choice(("summary.xlsx", "project.xlsx", "tasks.xlsx"))
        title = rng.choice(("Project summary", "Task report", "Local data"))
        rows = [
            ["Tasks", rng.randint(1, 100)],
            ["Status", rng.choice(("ready", "in progress", "review"))],
        ]
        request_ru = f"Создай Excel-файл {filename} с листом Summary, колонками Metric и Value, и двумя строками данных."
        request_en = f"Create an Excel file named {filename} with a Summary sheet, Metric and Value columns, and two data rows."
        action = {
            "action": "tool_call",
            "tool": "create_xlsx_workbook",
            "arguments": {
                "path": "reports/" + filename,
                "title": title,
                "sheets": [
                    {
                        "name": "Summary",
                        "headers": ["Metric", "Value"],
                        "rows": rows,
                    }
                ],
                "overwrite": False,
            },
        }
    elif action_kind == 5:
        filename = rng.choice(("summary.docx", "project.docx", "notes.docx"))
        title = rng.choice(("Project summary", "Jarvis notes", "Task report"))
        heading = rng.choice(("Overview", "Results", "Next steps"))
        paragraph = rng.choice(
            (
                "The local task has been recorded.",
                "The project is being checked.",
                "The document was created by a local tool.",
            )
        )
        request_ru = f"Создай документ Word {filename} с заголовком {title}, подзаголовком {heading} и одним абзацем."
        request_en = f"Create Word document {filename} with title {title}, section heading {heading}, and one paragraph."
        action = {
            "action": "tool_call",
            "tool": "create_docx_document",
            "arguments": {
                "path": "reports/" + filename,
                "title": title,
                "blocks": [
                    {"type": "heading", "level": 1, "text": heading},
                    {"type": "paragraph", "text": paragraph},
                ],
                "overwrite": False,
            },
        }
    elif action_kind == 6:
        filename = rng.choice(("summary.pdf", "project.pdf", "report.pdf"))
        title = rng.choice(("Project summary", "Jarvis report", "Local results"))
        paragraph = rng.choice(
            (
                "This PDF was produced by the local Jarvis workspace.",
                "The requested report is ready for review.",
                "This document contains the generated project summary.",
            )
        )
        request_ru = f"Создай PDF-файл {filename} с заголовком {title} и одним абзацем."
        request_en = f"Create PDF file {filename} with title {title} and one paragraph."
        action = {
            "action": "tool_call",
            "tool": "create_pdf_document",
            "arguments": {
                "path": "reports/" + filename,
                "title": title,
                "blocks": [
                    {"type": "heading", "level": 1, "text": title},
                    {"type": "paragraph", "text": paragraph},
                ],
                "page_size": "A4",
                "overwrite": False,
            },
        }

    elif action_kind == 7:
        topic = rng.choice(("NovaCraft", "проект Jarvis", "настройки Windows"))
        request_ru = f"Найди в сохранённой памяти сведения о теме {topic}."
        request_en = f"Search saved memory for information about {topic}."
        action = {
            "action": "tool_call",
            "tool": "jarvis_memory_search",
            "arguments": {"query": topic},
        }
    elif action_kind == 8:
        content = rng.choice((
            "Сначала проверяй результат, затем сообщай о готовности.",
            "Предпочитаю локальные инструменты без облачных API.",
            "Для файлов сначала показывай путь и не перезаписывай без разрешения.",
        ))
        request_ru = f"Запомни моё предпочтение: {content}"
        request_en = f"Remember my preference: {content}"
        action = {
            "action": "tool_call",
            "tool": "jarvis_memory_save",
            "arguments": {
                "content": content,
                "topic": "User preferences",
                "source_note": "The user explicitly asked Jarvis to remember this.",
                "user_confirmed": True,
            },
        }
    elif action_kind == 9:
        memory_id = rng.randint(1, 100)
        request_ru = f"Забудь сохранённую запись с номером {memory_id}."
        request_en = f"Forget saved memory entry number {memory_id}."
        action = {
            "action": "tool_call",
            "tool": "jarvis_memory_forget",
            "arguments": {"memory_id": memory_id, "user_confirmed": True},
        }
    elif action_kind == 10:
        request_ru = "Покажи список приложений, доступных через меню Пуск Windows."
        request_en = "List applications available through the Windows Start Menu."
        action = {
            "action": "tool_call",
            "tool": "desktop_list_apps",
            "arguments": {},
        }
    elif action_kind == 11:
        request_ru = "Покажи список открытых окон Windows и их идентификаторы."
        request_en = "List visible Windows windows and their IDs."
        action = {
            "action": "tool_call",
            "tool": "desktop_list_windows",
            "arguments": {},
        }
    elif action_kind == 12:
        app_id = "7f31a9d48c2e6b1054aa"
        request_ru = f"Открой приложение Windows с ID {app_id}."
        request_en = f"Open the Windows application with ID {app_id}."
        action = {
            "action": "tool_call",
            "tool": "desktop_open_app",
            "arguments": {"app_id": app_id, "user_confirmed": True},
        }
    elif action_kind == 13:
        window_id = rng.randint(1000, 99999)
        request_ru = f"Переключись на видимое окно Windows с ID {window_id}."
        request_en = f"Focus the visible Windows window with ID {window_id}."
        action = {
            "action": "tool_call",
            "tool": "desktop_focus_window",
            "arguments": {"window_id": window_id, "user_confirmed": True},
        }
    else:
        window_id = rng.randint(1000, 99999)
        text_to_type = rng.choice((
            "Привет! Это тест ввода текста.",
            "Проверьте, пожалуйста, этот документ.",
            "The local desktop text entry was requested.",
        ))
        request_ru = f"Напечатай в активном окне ID {window_id} текст: {text_to_type}"
        request_en = f"Type into active window ID {window_id} this text: {text_to_type}"
        action = {
            "action": "tool_call",
            "tool": "desktop_type_text",
            "arguments": {
                "target_window_id": window_id,
                "text": text_to_type,
                "user_confirmed": True,
            },
        }

    question = _format(lang, request_ru, request_en)
    answer = json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return question, answer, "json"

_FAMILY_BUILDERS.update({
    "arithmetic": _arithmetic,
    "linear_equation": _linear_equation,
    "number_sequence": _number_sequence,
    "boolean_logic": _boolean_logic,
    "proportion": _proportion,
    "code_trace": _code_trace,
    "modular_arithmetic": _modular_arithmetic,
    "combinatorics": _combinatorics,
    "tool_use": _tool_use,
})


def _case_seed(master_seed: int, index: int) -> int:
    digest = hashlib.sha256(f"{CURRICULUM_VERSION}:{master_seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def make_task(index: int, *, seed: int = 20261205, families: tuple[str, ...] = _FAMILIES) -> dict[str, Any]:
    """Create one reproducible question with an algorithmically verified answer."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("index must be a non-negative integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**63 - 1:
        raise ValueError("seed must be an integer between 0 and 2^63-1")
    if not families or any(family not in _FAMILY_BUILDERS for family in families):
        raise ValueError("families must contain supported task-family names")

    rng = random.Random(_case_seed(seed, index))
    family = families[index % len(families)]
    level = 1 + ((index // len(families)) % 5)
    language = "ru" if rng.random() < 0.7 else "en"
    question, answer, answer_type = _FAMILY_BUILDERS[family](rng, level, language)
    task_id = f"jpc{CURRICULUM_VERSION}-{seed:016x}-{index:012d}"
    task = {
        "id": task_id,
        "question": question,
        "prompt": question,
        "answer": answer,
        "reference_answer": answer,
        "source": SOURCE_NAME,
        "source_id": task_id,
        "license": SOURCE_LICENSE,
        "approved": True,
        "category": family,
        "difficulty": level,
        "language": language,
        "answer_type": answer_type,
        "verification": "deterministic_generator_v2",
        "seed": seed,
        "index": index,
    }
    if family == "tool_use":
        task["system_prompt"] = CURRICULUM_TOOL_SYSTEM_PROMPT
    return task


def iter_tasks(
    *,
    start_index: int = 0,
    count: int,
    seed: int = 20261205,
    families: tuple[str, ...] = _FAMILIES,
) -> Iterator[dict[str, Any]]:
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_CASES:
        raise ValueError(f"count must be between 1 and {MAX_CASES}")
    if start_index < 0 or start_index + count > MAX_CASES:
        raise ValueError(f"task index range must stay below {MAX_CASES}")
    for index in range(start_index, start_index + count):
        yield make_task(index, seed=seed, families=families)


def normalize_answer(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    value = value.replace("−", "-").replace(",", ".")
    return re.sub(r"\s+", "", value)


def check_answer(task: dict[str, Any], candidate: str) -> bool:
    """Strict exact checker for generated numeric, boolean and JSON actions."""
    if not isinstance(candidate, str):
        return False
    if task["answer_type"] == "json":
        raw = candidate.strip()
        fence = chr(96) * 3
        if raw.startswith(fence) and raw.endswith(fence):
            raw = raw[len(fence):-len(fence)].strip()
            if raw.lower().startswith("json"):
                raw = raw[4:].strip()
        try:
            actual_object = json.loads(raw)
            expected_object = json.loads(task["reference_answer"])
        except (json.JSONDecodeError, TypeError):
            return False
        return actual_object == expected_object

    expected = normalize_answer(str(task["reference_answer"]))
    actual = normalize_answer(candidate)
    if task["answer_type"] == "integer":
        return bool(re.fullmatch(r"[+-]?\d+", actual)) and actual == expected
    if task["answer_type"] == "boolean":
        aliases = {
            "true": {"true", "1", "да", "истина"},
            "false": {"false", "0", "нет", "ложь"},
        }
        return actual in aliases[expected]
    return actual == expected


def _save_state(path: Path, payload: dict[str, Any]) -> None:
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def generate_curriculum(
    *,
    output_path: str | Path,
    count: int,
    seed: int = 20261205,
    start_index: int = 0,
    families: tuple[str, ...] = _FAMILIES,
    batch_size: int = 1_000,
    max_output_bytes: int = 50_000_000_000,
    resume: bool = False,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Write deterministic questions in batches with restart-safe checkpoints.

    Up to one billion cases can be indexed. The default 50 GB output quota prevents
    accidentally exhausting a disk; increase it explicitly on a host prepared for
    larger datasets. max_batches exists for interruption tests, not for normal CLI use.
    """
    if not 1 <= count <= MAX_CASES:
        raise ValueError(f"count must be between 1 and {MAX_CASES}")
    if not 0 <= seed <= 2**63 - 1:
        raise ValueError("seed must be between 0 and 2^63-1")
    if start_index < 0 or start_index + count > MAX_CASES:
        raise ValueError("task index range exceeds the supported one-billion limit")
    if not 1 <= batch_size <= 100_000:
        raise ValueError("batch_size must be between 1 and 100000")
    if not 1_000_000 <= max_output_bytes <= 5_000_000_000_000:
        raise ValueError("max_output_bytes must be between 1 MB and 5 TB")
    if max_batches is not None and (isinstance(max_batches, bool) or max_batches < 1):
        raise ValueError("max_batches must be a positive integer")
    if not families or any(family not in _FAMILY_BUILDERS for family in families):
        raise ValueError("families contains an unsupported task family")

    output = Path(output_path).expanduser().resolve()
    state_path = output.with_suffix(output.suffix + ".state.json")
    config = {
        "version": CURRICULUM_VERSION,
        "seed": seed,
        "start_index": start_index,
        "count": count,
        "families": list(families),
        "batch_size": batch_size,
    }
    output.parent.mkdir(parents=True, exist_ok=True)

    if resume:
        if not output.is_file():
            raise FileNotFoundError("Resume requires an existing curriculum JSONL file")
        if not state_path.is_file():
            raise FileNotFoundError("Resume requires the curriculum state file")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for key, expected in config.items():
            if state.get(key) != expected:
                raise ValueError(f"Cannot resume: curriculum configuration differs for {key}")
        completed = int(state.get("completed", -1))
        offset = int(state.get("output_offset", -1))
        if not 0 <= completed <= count or not 0 <= offset <= output.stat().st_size:
            raise ValueError("Curriculum checkpoint has invalid progress values")
        with output.open("r+b") as destination:
            if output.stat().st_size < offset:
                raise ValueError("Curriculum file is shorter than its checkpoint")
            destination.truncate(offset)
            destination.seek(offset)
            if state.get("complete") is True:
                return {
                    "output": str(output), "state": str(state_path),
                    "generated_this_run": 0, "total_generated": completed,
                    "complete": True, "resumed": True, "bytes_written": offset,
                }
            return _continue_generation(
                destination=destination, output=output, state_path=state_path,
                config=config, completed=completed, max_output_bytes=max_output_bytes,
                max_batches=max_batches,
            )

    if output.exists() or state_path.exists():
        raise FileExistsError("Curriculum output exists; pass resume=True to continue")

    initial = {
        **config, "completed": 0, "output_offset": 0, "complete": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with output.open("w+b") as destination:
        _save_state(state_path, initial)
        return _continue_generation(
            destination=destination, output=output, state_path=state_path,
            config=config, completed=0, max_output_bytes=max_output_bytes,
            max_batches=max_batches,
        )


def _continue_generation(
    *,
    destination,
    output: Path,
    state_path: Path,
    config: dict[str, Any],
    completed: int,
    max_output_bytes: int,
    max_batches: int | None,
) -> dict[str, Any]:
    initial_offset = destination.tell()
    generated_this_run = 0
    in_batch = 0
    batches = 0
    stop_reason = "completed"

    for index in range(config["start_index"] + completed, config["start_index"] + config["count"]):
        task = make_task(index, seed=config["seed"], families=tuple(config["families"]))
        encoded = (
            json.dumps(task, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        current_offset = destination.tell()
        if current_offset + len(encoded) > max_output_bytes:
            stop_reason = "output_budget"
            break

        destination.write(encoded)
        completed += 1
        generated_this_run += 1
        in_batch += 1
        if in_batch >= config["batch_size"]:
            destination.flush()
            os.fsync(destination.fileno())
            _save_state(
                state_path,
                {
                    **config,
                    "completed": completed,
                    "output_offset": destination.tell(),
                    "complete": False,
                },
            )
            batches += 1
            in_batch = 0
            if max_batches is not None and batches >= max_batches:
                stop_reason = "batch_limit"
                break

    destination.flush()
    os.fsync(destination.fileno())
    complete = completed >= config["count"]
    _save_state(
        state_path,
        {
            **config,
            "completed": completed,
            "output_offset": destination.tell(),
            "complete": complete,
            "stop_reason": stop_reason,
        },
    )
    return {
        "output": str(output),
        "state": str(state_path),
        "generated_this_run": generated_this_run,
        "total_generated": completed,
        "requested": config["count"],
        "complete": complete,
        "stop_reason": "completed" if complete else stop_reason,
        "resumed": completed > generated_this_run,
        "bytes_written": destination.tell() - initial_offset,
        "total_bytes": destination.tell(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate verified offline Jarvis training questions"
    )
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--count", type=int, required=True, help="Number of questions, maximum 1 billion")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1_000)
    parser.add_argument("--max-output-gb", type=float, default=50.0)
    parser.add_argument("--families", nargs="+", choices=_FAMILIES, default=list(_FAMILIES))
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not math.isfinite(args.max_output_gb) or not 0.001 <= args.max_output_gb <= 5_000:
        raise SystemExit("--max-output-gb must be between 0.001 and 5000")
    result = generate_curriculum(
        output_path=args.output,
        count=args.count,
        seed=args.seed,
        start_index=args.start_index,
        families=tuple(args.families),
        batch_size=args.batch_size,
        max_output_bytes=int(args.max_output_gb * 1_000_000_000),
        resume=args.resume,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

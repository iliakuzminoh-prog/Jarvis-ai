from __future__ import annotations

import pytest

from brain.local_tools import (
    evaluate_arithmetic_expression,
    run_local_tool,
    solve_local_question,
)


@pytest.mark.parametrize(
    ("question", "expected", "tool"),
    [
        ("Ответь только числом: 19 + 23.", "42", "local_calculator"),
        ("144 разделить на 12", "12", "local_calculator"),
        ("Сколько составляет 15 процентов от 200?", "30", "local_calculator"),
        ("What is 25 percent of 80? Reply with only the number.", "20", "local_calculator"),
        ("Вычисли (3 + 5) * 2", "16", "local_calculator"),
        (
            "Прямоугольник имеет стороны 4 и 7. Найди периметр.",
            "22",
            "local_geometry",
        ),
        ("Найди периметр прямоугольника со сторонами 4 и 7", "22", "local_geometry"),
        ("Площадь прямоугольника со сторонами 4 и 7", "28", "local_geometry"),
        ("Продолжи последовательность: 3, 6, 12, 24.", "48", "local_sequence_solver"),
        (
            "Continue the sequence 5, 10, 20, 40. Give only the next number.",
            "80",
            "local_sequence_solver",
        ),
        ("Сколько секунд в трех минутах?", "180", "local_unit_converter"),
        ("How many minutes are in 2 hours?", "120", "local_unit_converter"),
        ("Сколько часов в двух днях?", "48", "local_unit_converter"),
    ],
)
def test_supported_questions_return_exact_answers(
    question: str, expected: str, tool: str
) -> None:
    result = solve_local_question(question)
    assert result is not None
    assert result.answer == expected
    assert result.tool_name == tool


@pytest.mark.parametrize(
    "question",
    [
        "Назови столицу Германии.",
        "Объясни фотосинтез простыми словами.",
        "Напиши функцию сортировки на Python.",
        "Продолжи последовательность: 1, 2, 4, 7.",
        "print(__import__('os').system('whoami'))",
    ],
)
def test_unsupported_or_ambiguous_questions_are_not_guessed(question: str) -> None:
    assert solve_local_question(question) is None


def test_arithmetic_parser_rejects_code_execution_and_unknown_nodes() -> None:
    with pytest.raises(ValueError):
        evaluate_arithmetic_expression("__import__('os').system('whoami')")
    with pytest.raises(ValueError):
        evaluate_arithmetic_expression("[1, 2, 3]")
    with pytest.raises(ValueError):
        evaluate_arithmetic_expression("2 ** 100")
    with pytest.raises(ValueError):
        evaluate_arithmetic_expression("(-1) ** 0.5")


def test_extreme_numeric_input_does_not_crash_tool_routing() -> None:
    huge = "9" * 400
    assert solve_local_question(f"{huge} percent of 200") is None
    assert solve_local_question(f"{huge} + 1") is None


def test_division_by_zero_returns_a_clear_local_answer() -> None:
    result = solve_local_question("Сколько будет 10 / 0?")
    assert result is not None
    assert result.answer == "Деление на ноль не определено."


def test_only_the_latest_user_message_is_used() -> None:
    uppercase_role = run_local_tool([{"role": " USER ", "content": "19 + 23"}])
    assert uppercase_role is not None
    assert uppercase_role.answer == "42"

    result = run_local_tool(
        [
            {"role": "user", "content": "19 + 23"},
            {"role": "assistant", "content": "42"},
            {"role": "user", "content": "Назови столицу Германии."},
        ]
    )
    assert result is None

    result = run_local_tool(
        [
            {"role": "user", "content": "Назови столицу Германии."},
            {"role": "assistant", "content": "Берлин."},
            {"role": "user", "content": "15 процентов от 200"},
        ]
    )
    assert result is not None
    assert result.answer == "30"

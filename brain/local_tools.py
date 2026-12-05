"""Small, deterministic tools that run inside Jarvis without network access.

The tools are intentionally narrow. They provide exact answers for supported
calculations and leave all other questions to Jarvis's local Transformer.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any


_NUMBER = r"(?:\d+(?:[.,]\d+)?|[.,]\d+)"
_NUMBER_WORDS = {
    "ноль": "0",
    "один": "1", "одна": "1", "одно": "1", "одну": "1", "одного": "1", "одной": "1",
    "два": "2", "две": "2", "двух": "2",
    "три": "3", "трех": "3", "трем": "3", "тремя": "3",
    "четыре": "4", "четырех": "4", "четырем": "4", "четырьмя": "4",
    "пять": "5", "пяти": "5", "пятью": "5",
    "шесть": "6", "шести": "6", "шестью": "6",
    "семь": "7", "семи": "7", "семью": "7",
    "восемь": "8", "восьми": "8", "восемью": "8",
    "девять": "9", "девяти": "9", "девятью": "9",
    "десять": "10", "десяти": "10",
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_ALLOWED_BINOPS = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
    ast.FloorDiv: lambda left, right: left // right,
    ast.Mod: lambda left, right: left % right,
    ast.Pow: lambda left, right: left ** right,
}


@dataclass(frozen=True)
class LocalToolResult:
    """A transparent result from one deterministic local tool."""

    tool_name: str
    answer: str


def _normalise_question(question: str) -> str:
    text = question.strip().lower().replace("ё", "е")
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    for word, number in _NUMBER_WORDS.items():
        text = re.sub(rf"\b{re.escape(word)}\b", number, text)
    return text


def _parse_number(value: str) -> float:
    numeric = float(value.replace(",", "."))
    if not math.isfinite(numeric) or abs(numeric) > 1e12:
        raise ValueError("Input number is outside the supported range")
    return numeric


def _format_number(value: int | float) -> str:
    numeric = float(value)
    if not math.isfinite(numeric) or abs(numeric) > 1e15:
        raise ValueError("Numeric result is outside the supported range")
    rounded = round(numeric, 10)
    if abs(rounded - round(rounded)) < 1e-10:
        return str(int(round(rounded)))
    return format(rounded, ".12g")


def evaluate_arithmetic_expression(expression: str) -> int | float:
    """Evaluate a deliberately tiny arithmetic grammar without eval()."""
    if not isinstance(expression, str) or not expression or len(expression) > 160:
        raise ValueError("Expression must contain between 1 and 160 characters")

    tree = ast.parse(expression, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > 64:
        raise ValueError("Expression is too complex")

    def visit(node: ast.AST, depth: int = 0) -> int | float:
        if depth > 16:
            raise ValueError("Expression is too deeply nested")
        if isinstance(node, ast.Expression):
            return visit(node.body, depth + 1)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
            if not math.isfinite(value) or abs(value) > 1e12:
                raise ValueError("Input number is outside the supported range")
            return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = visit(node.operand, depth + 1)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left = visit(node.left, depth + 1)
            right = visit(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(float(right)) > 8:
                raise ValueError("Exponent is outside the supported range")
            result = _ALLOWED_BINOPS[type(node.op)](left, right)
            if isinstance(result, complex):
                raise ValueError("Complex results are not supported")
            try:
                numeric_result = float(result)
            except (TypeError, OverflowError) as error:
                raise ValueError("Intermediate result is not a real number") from error
            if not math.isfinite(numeric_result) or abs(numeric_result) > 1e15:
                raise ValueError("Intermediate result is outside the supported range")
            return result
        raise ValueError(f"Unsupported arithmetic syntax: {type(node).__name__}")

    return visit(tree)


def _try_sequence(question: str) -> LocalToolResult | None:
    if not re.search(r"(?:последовательност|sequence)", question):
        return None
    if not re.search(r"(?:продолжи|следующ|continue|next)", question):
        return None

    raw_numbers = re.findall(_NUMBER, question)
    if not 3 <= len(raw_numbers) <= 8:
        return None
    values = [_parse_number(number) for number in raw_numbers]
    differences = [
        values[index + 1] - values[index]
        for index in range(len(values) - 1)
    ]
    if all(
        math.isclose(value, differences[0], rel_tol=1e-9, abs_tol=1e-9)
        for value in differences[1:]
    ):
        return LocalToolResult(
            "local_sequence_solver",
            _format_number(values[-1] + differences[0]),
        )

    if all(value != 0 for value in values[:-1]):
        ratios = [
            values[index + 1] / values[index]
            for index in range(len(values) - 1)
        ]
        if (
            abs(ratios[0]) <= 100
            and all(
                math.isclose(value, ratios[0], rel_tol=1e-9, abs_tol=1e-9)
                for value in ratios[1:]
            )
        ):
            return LocalToolResult(
                "local_sequence_solver",
                _format_number(values[-1] * ratios[0]),
            )
    return None


def _try_geometry(question: str) -> LocalToolResult | None:
    rectangle = r"(?:прямоугольник|rectangle)"
    dimensions = (
        rf"(?:сторон\w*|side\w*).{{0,24}}?({_NUMBER})\s*"
        rf"(?:и|and|,|x|\*)\s*({_NUMBER})"
    )
    operation_before = (
        rf"(?:периметр|perimeter).{{0,80}}?{rectangle}.{{0,40}}?"
        rf"({_NUMBER})\s*(?:и|and|,|x|\*)\s*({_NUMBER})"
    )
    operation_after = (
        rf"{rectangle}.{{0,80}}?{dimensions}.{{0,60}}?(?:периметр|perimeter)"
    )
    match = re.search(operation_before, question) or re.search(operation_after, question)
    if match:
        first, second = _parse_number(match.group(1)), _parse_number(match.group(2))
        return LocalToolResult("local_geometry", _format_number(2 * (first + second)))

    area_before = (
        rf"(?:площадь|area).{{0,80}}?{rectangle}.{{0,40}}?"
        rf"({_NUMBER})\s*(?:и|and|,|x|\*)\s*({_NUMBER})"
    )
    area_after = (
        rf"{rectangle}.{{0,80}}?{dimensions}.{{0,60}}?(?:площадь|area)"
    )
    match = re.search(area_before, question) or re.search(area_after, question)
    if match:
        first, second = _parse_number(match.group(1)), _parse_number(match.group(2))
        return LocalToolResult("local_geometry", _format_number(first * second))
    return None


def _try_unit_conversion(question: str) -> LocalToolResult | None:
    patterns = (
        (
            rf"(?:сколько\s+)?секунд\s+в\s+({_NUMBER})\s+минут\w*",
            60,
        ),
        (
            rf"(?:how many\s+)?seconds\s+(?:are\s+)?in\s+({_NUMBER})\s+minutes?",
            60,
        ),
        (
            rf"(?:сколько\s+)?минут\s+в\s+({_NUMBER})\s+час\w*",
            60,
        ),
        (
            rf"(?:how many\s+)?minutes\s+(?:are\s+)?in\s+({_NUMBER})\s+hours?",
            60,
        ),
        (
            rf"(?:сколько\s+)?часов\s+в\s+({_NUMBER})\s+дн\w*",
            24,
        ),
        (
            rf"(?:how many\s+)?hours\s+(?:are\s+)?in\s+({_NUMBER})\s+days?",
            24,
        ),
    )
    for pattern, multiplier in patterns:
        match = re.search(pattern, question)
        if match:
            amount = _parse_number(match.group(1))
            return LocalToolResult(
                "local_unit_converter",
                _format_number(amount * multiplier),
            )
    return None


def solve_local_question(question: str) -> LocalToolResult | None:
    """Answer only the narrow task types implemented here; otherwise return None."""
    if not isinstance(question, str) or not question.strip() or len(question) > 8_000:
        return None
    text = _normalise_question(question)

    try:
        sequence = _try_sequence(text)
        if sequence is not None:
            return sequence

        percentage = re.search(
            rf"({_NUMBER})\s*(?:%|процент(?:а|ов)?|percent(?:age)?|per\s+cent)"
            rf"\s*(?:от|of)\s*({_NUMBER})",
            text,
        )
        if percentage:
            value = _parse_number(percentage.group(1)) * _parse_number(percentage.group(2)) / 100
            return LocalToolResult("local_calculator", _format_number(value))

        geometry = _try_geometry(text)
        if geometry is not None:
            return geometry

        conversion = _try_unit_conversion(text)
        if conversion is not None:
            return conversion
    except (ValueError, OverflowError, TypeError):
        return None

    expression = text
    prefixes = (
        r"^\s*ответь\s+только\s+(?:числом|цифрой)\s*[:,-]?\s*",
        r"^\s*только\s+(?:числом|цифрой)\s*[:,-]?\s*",
        r"^\s*сколько\s+будет\s+",
        r"^\s*посчитай\s*[:,-]?\s*",
        r"^\s*вычисли\s*[:,-]?\s*",
        r"^\s*calculate\s*[:,-]?\s*",
        r"^\s*compute\s*[:,-]?\s*",
        r"^\s*what\s+is\s+",
        r"^\s*what's\s+",
        r"^\s*answer\s+with\s+only\s+the\s+number\s*[:,-]?\s*",
    )
    for prefix in prefixes:
        expression = re.sub(prefix, "", expression)

    replacements = (
        (r"\bумножить\s+на\b|\bумножь\s+на\b|\bумножить\b", "*"),
        (r"\bразделить\s+на\b|\bделить\s+на\b", "/"),
        (r"\bплюс\b|\bplus\b", "+"),
        (r"\bминус\b|\bminus\b", "-"),
        (r"\bумножено\s+на\b|\bумноженный\s+на\b", "*"),
        (r"\bmultiplied\s+by\b|\btimes\b", "*"),
        (r"\bdivided\s+by\b|\bdivide\s+by\b", "/"),
    )
    for pattern, replacement in replacements:
        expression = re.sub(pattern, replacement, expression)

    expression = expression.rstrip(" ?.!;:")
    expression = re.sub(r"(?<=\d),(?=\d)", ".", expression)
    if not re.fullmatch(r"[\d\s()+*/%.-]+", expression):
        return None
    if not re.search(r"[+*/%-]", expression):
        return None

    try:
        answer = _format_number(evaluate_arithmetic_expression(expression))
    except ZeroDivisionError:
        answer = (
            "Division by zero is undefined."
            if re.search(r"\b(?:what|calculate|compute|divide|divided)\b", text)
            else "Деление на ноль не определено."
        )
    except (ValueError, SyntaxError, OverflowError):
        return None
    return LocalToolResult("local_calculator", answer)


def run_local_tool(messages: list[dict[str, Any]]) -> LocalToolResult | None:
    """Inspect only the latest user message; never infer commands from assistant text."""
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, dict) or str(message.get("role", "")).strip().lower() != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return solve_local_question(content)
        return None
    return None

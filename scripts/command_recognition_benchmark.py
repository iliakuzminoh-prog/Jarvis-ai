"""Measure command recognition against a running local Jarvis API.

Dataset JSONL rows have this schema:
{"query": "natural-language request", "expected_command": "Saved command name"}
Use null for requests that should not activate any saved command.
The benchmark never creates, edits, or deletes saved commands.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_MAX_DATASET_BYTES = 1_000_000
_MAX_CASES = 250
_MAX_RESPONSE_BYTES = 2_000_000


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    dataset_path = Path(path).expanduser()
    raw = dataset_path.read_bytes()
    if len(raw) > _MAX_DATASET_BYTES:
        raise ValueError(f"dataset exceeds {_MAX_DATASET_BYTES} bytes")

    cases: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON on line {line_number}: {error.msg}") from error
        if not isinstance(item, dict):
            raise ValueError(f"line {line_number} must contain a JSON object")

        query = item.get("query")
        if not isinstance(query, str) or not query.strip() or len(query) > 1000:
            raise ValueError(
                f"line {line_number}: query must contain 1 to 1000 characters"
            )
        if "expected_command" not in item:
            raise ValueError(
                f"line {line_number}: expected_command is required; use null for no match"
            )
        expected = item["expected_command"]
        if expected is not None and (
            not isinstance(expected, str) or not expected.strip() or len(expected) > 80
        ):
            raise ValueError(
                f"line {line_number}: expected_command must be a command name or null"
            )
        case_id = item.get("id", str(line_number))
        if not isinstance(case_id, str) or not case_id.strip() or len(case_id) > 80:
            raise ValueError(f"line {line_number}: id must be short non-empty text")

        cases.append({
            "id": case_id,
            "query": query.strip(),
            "expected_command": expected.strip() if isinstance(expected, str) else None,
        })
        if len(cases) > _MAX_CASES:
            raise ValueError(f"dataset may contain at most {_MAX_CASES} cases")

    if not cases:
        raise ValueError("dataset contains no test cases")
    return cases


def request_match(
    base_url: str,
    query: str,
    *,
    api_key: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/api/v1/commands/match"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(
        url,
        data=json.dumps({"query": query, "limit": 3}, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(raw) > _MAX_RESPONSE_BYTES:
                raise RuntimeError("local API response exceeded the size limit")
            payload = json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read(1000).decode("utf-8", errors="replace")
        raise RuntimeError(f"local API returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"could not connect to local Jarvis API: {error.reason}") from error

    if not isinstance(payload, dict):
        raise RuntimeError("local API returned an invalid response")
    return payload


def score_results(
    cases: list[dict[str, Any]],
    responses: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(cases) != len(responses):
        raise ValueError("the number of API responses must equal the number of cases")

    rows: list[dict[str, Any]] = []
    modes: Counter[str] = Counter()
    exact_correct = 0
    expected_command_count = 0
    correct_command_count = 0
    predicted_command_count = 0
    expected_no_command_count = 0
    correct_no_command_count = 0

    for case, response in zip(cases, responses):
        expected = case["expected_command"]
        selected = response.get("selected_command")
        actual = selected.get("name") if isinstance(selected, dict) else None
        mode = str(response.get("selection_mode") or "unknown")
        modes[mode] += 1
        correct = actual == expected
        exact_correct += int(correct)

        if expected is None:
            expected_no_command_count += 1
            correct_no_command_count += int(actual is None)
        else:
            expected_command_count += 1
            correct_command_count += int(actual == expected)
        predicted_command_count += int(actual is not None)

        candidates = response.get("candidates")
        candidate_names = [
            str(item.get("name") or "")
            for item in candidates
            if isinstance(item, dict)
        ] if isinstance(candidates, list) else []
        rows.append({
            "id": case["id"],
            "query": case["query"],
            "expected_command": expected,
            "predicted_command": actual,
            "correct": correct,
            "selection_mode": mode,
            "candidate_names": candidate_names,
        })

    total = len(cases)
    return {
        "total_cases": total,
        "exact_accuracy": exact_correct / total if total else 0.0,
        "correct_cases": exact_correct,
        "expected_command_cases": expected_command_count,
        "correct_command_predictions": correct_command_count,
        "predicted_command_cases": predicted_command_count,
        "command_precision": (
            correct_command_count / predicted_command_count
            if predicted_command_count else None
        ),
        "command_recall": (
            correct_command_count / expected_command_count
            if expected_command_count else None
        ),
        "expected_no_command_cases": expected_no_command_count,
        "correct_no_command_predictions": correct_no_command_count,
        "no_match_specificity": (
            correct_no_command_count / expected_no_command_count
            if expected_no_command_count else None
        ),
        "selection_modes": dict(sorted(modes.items())),
        "cases": rows,
    }


def run_benchmark(
    base_url: str,
    cases: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    responses = [
        request_match(base_url, case["query"], api_key=api_key, timeout=timeout)
        for case in cases
    ]
    report = score_results(cases, responses)
    report["api_base_url"] = base_url.rstrip("/")
    report["endpoint"] = "/api/v1/commands/match"
    report["writes_saved_commands"] = False
    return report


def is_allowed_api_base_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
        hostname = parts.hostname
    except ValueError:
        return False
    if not hostname or parts.username is not None or parts.password is not None:
        return False
    if parts.scheme == "https":
        return True
    return parts.scheme == "http" and hostname.casefold() in {
        "localhost",
        "127.0.0.1",
        "::1",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark natural-language command matching against a running local Jarvis API."
    )
    parser.add_argument("--base-url", required=True, help="Local Jarvis API base URL")
    parser.add_argument("--dataset", required=True, help="JSONL file with labelled requests")
    parser.add_argument("--output", help="Optional path for the JSON report")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--api-key-env",
        default="JARVIS_API_KEY",
        help="Environment variable containing the local API key (default: JARVIS_API_KEY)",
    )
    args = parser.parse_args(argv)

    if not is_allowed_api_base_url(args.base_url):
        parser.error("--base-url must target localhost/loopback or use HTTPS without embedded credentials")
    if not 0.1 <= args.timeout <= 300:
        parser.error("--timeout must be between 0.1 and 300 seconds")

    try:
        cases = load_dataset(args.dataset)
        report = run_benchmark(
            args.base_url,
            cases,
            api_key=os.environ.get(args.api_key_env),
            timeout=args.timeout,
        )
        rendered = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            output_path = Path(args.output).expanduser()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered + "\n", encoding="utf-8")
            print(f"Benchmark report written to {output_path}")
        else:
            print(rendered)
        return 0
    except (OSError, UnicodeDecodeError, ValueError, RuntimeError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Interactive Python console client for Jarvis's localhost-only API."""
from __future__ import annotations

import argparse
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from typing import Any

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def validate_local_api_url(value: str) -> str:
    """Reject non-loopback hosts so the console never sends prompts over the Internet."""
    parsed = urlsplit(value)
    if parsed.scheme != "http":
        raise ValueError("Jarvis console accepts only local http:// URLs")
    if parsed.hostname not in _LOOPBACK_HOSTS:
        raise ValueError(
            "Jarvis console is localhost-only; hostname must be 127.0.0.1, localhost or ::1"
        )
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("API URL must not contain credentials, query parameters or fragments")
    if parsed.path not in ("", "/", "/api/v1/chat", "/api/v1/ask"):
        raise ValueError("API URL path must be empty, /, /api/v1/chat or /api/v1/ask")
    port = parsed.port or 8765
    host = parsed.hostname
    if host == "::1":
        authority = f"[::1]:{port}"
    else:
        authority = f"{host}:{port}"
    return f"http://{authority}/api/v1/ask"


def send_chat(
    api_url: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    api_key: str | None = None,
    allow_transformer_fallback: bool = False,
    use_web_research: bool = False,
    timeout: float = 120.0,
) -> dict[str, Any]:
    endpoint = validate_local_api_url(api_url)
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "allow_transformer_fallback": allow_transformer_fallback,
        "use_web_research": use_web_research,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Jarvis API returned HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(
            f"Cannot reach the local Jarvis API at {endpoint}: {error.reason}. "
            "Start brain.server first."
        ) from error

    if not isinstance(result, dict):
        raise RuntimeError("Jarvis API returned an invalid response")
    message = result.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        error = result.get("error")
        raise RuntimeError(
            str(error.get("message", "Jarvis API returned no assistant message"))
            if isinstance(error, dict)
            else "Jarvis API returned no assistant message"
        )
    return result


def run_console(
    api_url: str,
    *,
    api_key: str | None = None,
    max_tokens: int = 128,
    max_history_messages: int = 20,
) -> None:
    endpoint = validate_local_api_url(api_url)
    history: list[dict[str, str]] = []
    allow_transformer_fallback = False
    print("Jarvis Local Console")
    print(f"API: {endpoint}")
    print("Commands: /clear clears conversation, /fallback on|off, /exit closes console.")
    print("Requests are sent only to loopback localhost. Transformer fallback is off by default.\n")

    while True:
        try:
            question = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход из Jarvis Console.")
            return
        if not question:
            continue
        if question.casefold() in {"/exit", "/quit"}:
            print("Консоль закрыта.")
            return
        if question.casefold() == "/clear":
            history.clear()
            print("История очищена.\n")
            continue
        if question.casefold() in {"/fallback on", "/fallback off"}:
            allow_transformer_fallback = question.casefold().endswith("on")
            state = "включён" if allow_transformer_fallback else "выключен"
            print(f"Свободная генерация Transformer: {state}.\n")
            continue

        history.append({"role": "user", "content": question})
        if len(history) > max_history_messages:
            history = history[-max_history_messages:]
            while history and history[0]["role"] == "assistant":
                history.pop(0)
        try:
            result = send_chat(
                endpoint,
                history,
                max_tokens=max_tokens,
                api_key=api_key,
                allow_transformer_fallback=allow_transformer_fallback,
            )
        except (RuntimeError, ValueError) as error:
            history.pop()
            print(f"Ошибка: {error}\n", file=sys.stderr)
            continue

        answer = result["message"]["content"]
        history.append({"role": "assistant", "content": answer})
        usage = result.get("usage", {})
        engine = result.get("engine", "transformer")
        if engine == "transformer":
            engine_label = "локальный Transformer"
        elif engine == "local_retrieval":
            engine_label = "локальная база знаний"
        else:
            engine_label = f"локальный инструмент: {engine}"
        print(f"Jarvis: {answer}")
        sources = result.get("sources", [])
        if isinstance(sources, list):
            for source in sources:
                if not isinstance(source, dict):
                    continue
                title = source.get("title") or source.get("source") or "Локальный источник"
                source_url = source.get("source_url")
                license_name = source.get("license")
                details = [str(title)]
                if isinstance(license_name, str) and license_name:
                    details.append(f"лицензия: {license_name}")
                if isinstance(source_url, str) and source_url:
                    details.append(source_url)
                print("  Источник: " + " | ".join(details))
        if isinstance(usage, dict):
            print(
                f"[источник: {engine_label} | токенов запроса: {usage.get('prompt_tokens', '?')} | "
                f"токенов ответа: {usage.get('completion_tokens', '?')}]\n"
            )
        else:
            print(f"[источник: {engine_label}]\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask your Jarvis instance through its localhost-only Python API"
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8765",
        help="Local Jarvis API base URL (loopback only)",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-history-messages", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 512:
        raise SystemExit("--max-tokens must be between 1 and 512")
    if args.max_history_messages < 2:
        raise SystemExit("--max-history-messages must be at least 2")

    try:
        run_console(
            args.url,
            api_key=os.environ.get("JARVIS_API_KEY") or None,
            max_tokens=args.max_tokens,
            max_history_messages=args.max_history_messages,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()

"""Probe a local model server before connecting it to Jarvis's real tools."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Protocol

from .local_api_provider import LocalAPIProvider, LocalAPIProviderError


class ProbeProvider(Protocol):
    model_name: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ...


_PROBE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "jarvis_local_probe",
            "description": "A harmless diagnostic function. Call it once when asked to test tool calling.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ok": {"type": "boolean"},
                },
                "required": ["ok"],
                "additionalProperties": False,
            },
        },
    }
]


def probe_local_model(
    *,
    model: str,
    base_url: str = "http://127.0.0.1:11434/v1",
    api_key: str = "EMPTY",
    timeout: float = 30.0,
    provider: ProbeProvider | None = None,
) -> dict[str, Any]:
    """Test local text generation and one structured tool call without executing tools."""
    client = provider or LocalAPIProvider(
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        max_tokens=128,
    )
    model_name = str(getattr(client, "model_name", model))

    text_response = client.complete(
        [
            {
                "role": "system",
                "content": "You are running a local inference diagnostic. Answer in one short sentence.",
            },
            {
                "role": "user",
                "content": "Reply with the exact words: Jarvis local model ready.",
            },
        ],
        [],
    )
    text_content = text_response.get("content")
    if (
        text_response.get("role") != "assistant"
        or not isinstance(text_content, str)
        or not text_content.strip()
    ):
        raise LocalAPIProviderError(
            "The local model did not return a non-empty assistant text response"
        )

    tool_response = client.complete(
        [
            {
                "role": "system",
                "content": (
                    "This is a diagnostic only. You must call the provided "
                    "jarvis_local_probe function exactly once. Do not answer in prose."
                ),
            },
            {
                "role": "user",
                "content": "Run the diagnostic function now with ok set to true.",
            },
        ],
        _PROBE_TOOLS,
    )

    tool_calls = tool_response.get("tool_calls")
    tool_call_ok = False
    tool_call_name = None
    if isinstance(tool_calls, list):
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            if function.get("name") != "jarvis_local_probe":
                continue
            try:
                arguments = json.loads(function.get("arguments", "{}"))
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(arguments, dict) and arguments == {"ok": True}:
                tool_call_ok = True
                tool_call_name = "jarvis_local_probe"
                break

    return {
        "model": model_name,
        "endpoint_scope": "loopback-only",
        "text_generation": True,
        "text_response_characters": len(text_content),
        "structured_tool_call": tool_call_ok,
        "tool_name": tool_call_name,
        "real_tools_executed": False,
        "interpretation": (
            "The model passed both probes. Test it on a reviewed benchmark before relying on it."
            if tool_call_ok
            else (
                "Text generation works, but this model did not pass the structured tool-call probe. "
                "Do not rely on it for desktop or file actions yet."
            )
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check a local model's text generation and structured tool-call support"
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("JARVIS_MODEL_API_MODEL", "qwen3.5:0.8b"),
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get(
            "JARVIS_MODEL_API_BASE_URL",
            "http://127.0.0.1:11434/v1",
        ),
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("JARVIS_MODEL_API_KEY", "EMPTY"),
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        result = probe_local_model(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            timeout=args.timeout,
        )
    except (ValueError, LocalAPIProviderError) as error:
        raise SystemExit(f"Local model probe failed: {error}") from None
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

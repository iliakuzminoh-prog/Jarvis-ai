"""Local tool-calling adapter for Jarvis's own language-model checkpoint.

The language model emits a small JSON action protocol. This adapter validates
that protocol against the host-provided tool allow-list before Agent executes
anything. No remote model API is used.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Protocol

from .server import JarvisRuntime


class LocalRuntimeProtocol(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.92,
        top_k: int = 50,
    ) -> tuple[str, int, int]:
        ...


class LocalProviderError(RuntimeError):
    """A safe local model adapter error."""


class LocalJarvisToolProvider:
    """Expose local checkpoint generation through the Agent tool-call protocol."""

    def __init__(
        self,
        runtime: LocalRuntimeProtocol,
        *,
        max_new_tokens: int = 384,
        max_tool_schema_chars: int = 32_000,
    ) -> None:
        if not 16 <= max_new_tokens <= 2_048:
            raise ValueError("max_new_tokens must be between 16 and 2048")
        if not 1_000 <= max_tool_schema_chars <= 100_000:
            raise ValueError("max_tool_schema_chars must be between 1000 and 100000")
        self.runtime = runtime
        self.max_new_tokens = max_new_tokens
        self.max_tool_schema_chars = max_tool_schema_chars
        self.model_name = str(getattr(runtime, "model_name", "jarvis-local-checkpoint"))

    @staticmethod
    def _tool_definitions(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        definitions: list[dict[str, Any]] = []
        for item in tools:
            if not isinstance(item, dict) or item.get("type") != "function":
                continue
            function = item.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            parameters = function.get("parameters")
            description = function.get("description", "")
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name)
                or not isinstance(parameters, dict)
            ):
                continue
            definitions.append(
                {
                    "name": name,
                    "description": str(description)[:1_000],
                    "parameters": parameters,
                }
            )
        return definitions

    @staticmethod
    def _adapt_messages(
        messages: list[dict[str, Any]],
        tool_instruction: str | None,
    ) -> list[dict[str, str]]:
        adapted: list[dict[str, str]] = []
        inserted_instruction = False
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("Every conversation message must be an object")
            role = str(message.get("role", "")).lower()
            content = message.get("content", "")
            if content is None:
                content = ""
            if not isinstance(content, str):
                raise ValueError("Conversation message content must be text")

            if role == "system":
                if tool_instruction and not inserted_instruction:
                    content = content.rstrip() + "\n\n" + tool_instruction
                    inserted_instruction = True
                adapted.append({"role": "system", "content": content})
            elif role in {"user", "assistant"}:
                tool_calls = message.get("tool_calls")
                if tool_calls:
                    serializable = []
                    for call in tool_calls:
                        if not isinstance(call, dict):
                            continue
                        function = call.get("function", {})
                        serializable.append(
                            {
                                "name": function.get("name", "unknown"),
                                "arguments": function.get("arguments", "{}"),
                            }
                        )
                    content = (
                        "[Previous tool request]\n"
                        + json.dumps(serializable, ensure_ascii=False)
                    )
                if content.strip():
                    adapted.append({"role": role, "content": content})
            elif role == "tool":
                call_id = str(message.get("tool_call_id", "unknown"))[:100]
                adapted.append(
                    {
                        "role": "user",
                        "content": f"[Tool result {call_id}]\n{content}",
                    }
                )
            else:
                raise ValueError(f"Unsupported conversation role: {role}")

        if tool_instruction and not inserted_instruction:
            adapted.insert(0, {"role": "system", "content": tool_instruction})
        return adapted

    @staticmethod
    def _parse_action(raw: str) -> dict[str, Any] | None:
        candidate = raw.strip()
        fence = chr(96) * 3
        if candidate.startswith(fence) and candidate.endswith(fence):
            candidate = candidate[len(fence):-len(fence)].strip()
            if candidate.lower().startswith("json"):
                candidate = candidate[4:].strip()
        if not candidate.startswith("{"):
            return None
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        definitions = self._tool_definitions(tools)
        tool_instruction: str | None = None
        allowed: dict[str, dict[str, Any]] = {}

        if definitions:
            allowed = {item["name"]: item for item in definitions}
            schemas = json.dumps(definitions, ensure_ascii=False, separators=(",", ":"))
            if len(schemas) > self.max_tool_schema_chars:
                raise LocalProviderError(
                    "Available tool schemas exceed the local model prompt budget"
                )
            tool_instruction = (
                "LOCAL TOOL PROTOCOL. You may use only the tools listed below. "
                "Do not invent tool names or arguments. If a tool is needed, return exactly "
                "one JSON object and nothing else in this form: "
                '{"action":"tool_call","tool":"EXACT_TOOL_NAME","arguments":{}}. '
                "If no tool is needed, return exactly one JSON object in this form: "
                '{"action":"final","content":"your answer"}. '
                "Never claim a tool succeeded before its result is returned. "
                "Available tools and their JSON schemas:\n"
                + schemas
            )

        adapted = self._adapt_messages(messages, tool_instruction)
        try:
            raw, _prompt_tokens, _completion_tokens = self.runtime.complete(
                adapted,
                max_tokens=self.max_new_tokens,
                temperature=0.1 if definitions else 0.7,
                top_p=1.0 if definitions else 0.9,
                top_k=1 if definitions else 40,
            )
        except Exception as error:
            raise LocalProviderError(
                f"Local Jarvis inference failed: {error.__class__.__name__}"
            ) from None

        if not isinstance(raw, str):
            raise LocalProviderError("Local Jarvis runtime returned non-text output")

        if not definitions:
            return {"role": "assistant", "content": raw.strip()}

        action = self._parse_action(raw)
        if action is None:
            return {"role": "assistant", "content": raw.strip()}

        if action.get("action") == "final":
            content = action.get("content")
            if not isinstance(content, str):
                return {"role": "assistant", "content": raw.strip()}
            return {"role": "assistant", "content": content}

        if action.get("action") != "tool_call":
            return {"role": "assistant", "content": raw.strip()}

        tool_name = action.get("tool")
        arguments = action.get("arguments")
        if (
            not isinstance(tool_name, str)
            or tool_name not in allowed
            or not isinstance(arguments, dict)
        ):
            return {
                "role": "assistant",
                "content": (
                    "Я не выполнил запрос инструмента: имя или аргументы не прошли "
                    "проверку разрешённого реестра."
                ),
            }

        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "local-" + uuid.uuid4().hex,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(
                            arguments, ensure_ascii=False, separators=(",", ":")
                        ),
                    },
                }
            ],
        }


def load_local_provider(
    checkpoint_path: str,
    tokenizer_path: str,
    *,
    max_new_tokens: int = 384,
) -> LocalJarvisToolProvider:
    runtime = JarvisRuntime(checkpoint_path, tokenizer_path)
    return LocalJarvisToolProvider(
        runtime,
        max_new_tokens=max_new_tokens,
    )

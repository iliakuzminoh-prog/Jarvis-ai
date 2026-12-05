"""Local tool-calling adapter for Jarvis's own language-model checkpoint."""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Protocol

from .server import JarvisRuntime
from .server import format_messages
from .tool_protocol import build_tool_instruction, compact_tool_definitions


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
        max_new_tokens: int = 256,
        max_tool_schema_chars: int = 4_000,
    ) -> None:
        if not 16 <= max_new_tokens <= 2_048:
            raise ValueError("max_new_tokens must be between 16 and 2048")
        if not 500 <= max_tool_schema_chars <= 20_000:
            raise ValueError("max_tool_schema_chars must be between 500 and 20000")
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
                    "description": str(description)[:180],
                    "parameters": parameters,
                }
            )
        return compact_tool_definitions(definitions)

    @staticmethod
    def _adapt_messages(
        messages: list[dict[str, Any]],
        tool_instruction: str | None,
    ) -> list[dict[str, str]]:
        adapted: list[dict[str, str]] = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("Every conversation message must be an object")
            role = str(message.get("role", "")).lower()
            content = message.get("content", "")
            if content is None:
                content = ""
            if not isinstance(content, str):
                raise ValueError("Conversation message content must be text")

            if role in {"system", "user", "assistant"}:
                tool_calls = message.get("tool_calls")
                if role == "assistant" and tool_calls:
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

        if tool_instruction:
            # Put tool definitions near the end so a small context window keeps
            # them alongside the latest user request or tool result.
            adapted.append({"role": "system", "content": tool_instruction})
        return adapted

    def _context_limit(self) -> int | None:
        config = getattr(self.runtime, "config", None)
        value = getattr(config, "context_length", None)
        if isinstance(value, int) and value > 0:
            return value
        return None

    def _prompt_tokens(self, messages: list[dict[str, str]]) -> int | None:
        tokenizer = getattr(self.runtime, "tokenizer", None)
        encode = getattr(tokenizer, "encode", None)
        if not callable(encode):
            return None
        try:
            return len(encode(format_messages(messages), add_bos=True))
        except Exception as error:
            raise LocalProviderError(
                f"Could not measure local prompt length: {error.__class__.__name__}"
            ) from None

    def _fit_context(
        self,
        messages: list[dict[str, str]],
        *,
        tool_instruction: str | None,
    ) -> list[dict[str, str]]:
        context_limit = self._context_limit()
        if context_limit is None:
            return messages
        token_count = self._prompt_tokens(messages)
        if token_count is None or token_count <= context_limit:
            return messages

        system_messages = [
            item for item in messages
            if item["role"] == "system" and item["content"] != tool_instruction
        ]
        latest_system = system_messages[0] if system_messages else None
        user_messages = [
            item for item in messages
            if item["role"] == "user" and not item["content"].startswith("[Tool result ")
        ]
        tool_requests = [
            item for item in messages
            if item["role"] == "assistant" and item["content"].startswith("[Previous tool request]")
        ]
        tool_results = [
            item for item in messages
            if item["role"] == "user" and item["content"].startswith("[Tool result ")
        ]
        latest_user = user_messages[-1] if user_messages else None
        latest_tool_request = tool_requests[-1] if tool_requests else None
        latest_tool_result = tool_results[-1] if tool_results else None

        # Keep the actual user request and latest tool result. Older chat turns
        # are dropped first; large content is then clipped with an explicit marker.
        for user_limit, result_limit, system_limit in (
            (4_000, 4_000, 1_500),
            (2_000, 2_000, 1_000),
            (1_000, 1_000, 750),
            (600, 600, 500),
            (300, 300, 300),
            (150, 150, 200),
        ):
            candidate: list[dict[str, str]] = []
            if latest_system is not None:
                candidate.append({
                    "role": "system",
                    "content": latest_system["content"][:system_limit],
                })
            if latest_user is not None:
                user_text = latest_user["content"]
                if len(user_text) > user_limit:
                    user_text = user_text[:user_limit] + "\n[Earlier request text truncated to fit the local context.]"
                candidate.append({"role": "user", "content": user_text})
            if latest_tool_request is not None and latest_tool_result is not None:
                candidate.append({
                    "role": "assistant",
                    "content": latest_tool_request["content"],
                })
            if latest_tool_result is not None:
                result_text = latest_tool_result["content"]
                if len(result_text) > result_limit:
                    result_text = (
                        result_text[:result_limit]
                        + "\n[Tool output truncated to fit the local context.]"
                    )
                candidate.append({"role": "user", "content": result_text})
            if tool_instruction:
                candidate.append({"role": "system", "content": tool_instruction})

            measured = self._prompt_tokens(candidate)
            if measured is not None and measured <= context_limit:
                return candidate

        measured = self._prompt_tokens(messages)
        raise LocalProviderError(
            "The local checkpoint context is too small for the registered tool schemas "
            f"and latest request (context={context_limit}, prompt={measured or 'unknown'} tokens). "
            "Use a checkpoint trained with a context length of at least 1024 tokens."
        )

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
            tool_instruction = build_tool_instruction(definitions)

        adapted = self._adapt_messages(messages, tool_instruction)
        adapted = self._fit_context(adapted, tool_instruction=tool_instruction)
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
            final_content = action.get("content")
            if not isinstance(final_content, str):
                return {"role": "assistant", "content": raw.strip()}
            return {"role": "assistant", "content": final_content}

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
    max_new_tokens: int = 256,
) -> LocalJarvisToolProvider:
    runtime = JarvisRuntime(checkpoint_path, tokenizer_path)
    return LocalJarvisToolProvider(runtime, max_new_tokens=max_new_tokens)

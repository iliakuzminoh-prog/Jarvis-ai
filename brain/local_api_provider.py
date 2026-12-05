"""Loopback-only OpenAI-compatible provider for locally hosted language models.

This adapter talks only to an inference server bound to localhost. It is suitable
for local Ollama, vLLM, or SGLang deployments; it never sends prompts to a hosted
provider and refuses non-loopback URLs and HTTP redirects.
"""
from __future__ import annotations

import json
import uuid
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from typing import Any


class LocalAPIProviderError(RuntimeError):
    """Raised when a local inference endpoint violates the provider contract."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        return None


class LocalAPIProvider:
    """OpenAI-chat-completions adapter restricted to an HTTP loopback endpoint."""

    inference_mode = "local-model-server"

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        timeout: float = 120.0,
        max_tokens: int = 1024,
        max_request_bytes: int = 2_000_000,
        max_response_bytes: int = 2_000_000,
    ) -> None:
        if not isinstance(model, str) or not model.strip() or len(model) > 256:
            raise ValueError("model must be a non-empty model identifier of at most 256 characters")
        if not isinstance(api_key, str) or not api_key or len(api_key) > 512:
            raise ValueError("api_key must be a non-empty string of at most 512 characters")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 600:
            raise ValueError("timeout must be between 1 and 600 seconds")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 16 <= max_tokens <= 32768:
            raise ValueError("max_tokens must be between 16 and 32768")
        for value, name in (
            (max_request_bytes, "max_request_bytes"),
            (max_response_bytes, "max_response_bytes"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 1_024 <= value <= 20_000_000:
                raise ValueError(f"{name} must be between 1024 and 20000000")

        self.model = model.strip()
        self.model_name = self.model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.max_tokens = max_tokens
        self.max_request_bytes = max_request_bytes
        self.max_response_bytes = max_response_bytes
        self.endpoint = self._make_endpoint(base_url)
        self._opener = build_opener(_NoRedirect())

    @staticmethod
    def _make_endpoint(base_url: str) -> str:
        if not isinstance(base_url, str) or len(base_url) > 2_048:
            raise ValueError("base_url must be a valid loopback URL")
        try:
            parsed = urlsplit(base_url.strip())
            hostname = (parsed.hostname or "").lower()
            port = parsed.port
        except ValueError:
            raise ValueError("base_url must be a valid loopback URL") from None

        if (
            parsed.scheme != "http"
            or hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or (port is not None and not 1 <= port <= 65_535)
        ):
            raise ValueError(
                "The local model endpoint must use plain HTTP and a loopback host: 127.0.0.1, localhost, or ::1"
            )

        path = parsed.path.rstrip("/")
        if path not in {"", "/v1"}:
            raise ValueError("base_url path must be empty or end in /v1")
        root = f"http://{parsed.netloc}"
        return root + (path if path == "/v1" else "/v1") + "/chat/completions"

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not isinstance(messages, list) or not messages:
            raise LocalAPIProviderError("The local model request must contain messages")
        if not isinstance(tools, list) or len(tools) > 64:
            raise LocalAPIProviderError("The local model tool list is invalid")

        allowed_tools: set[str] = set()
        for item in tools:
            if not isinstance(item, dict) or item.get("type") != "function":
                raise LocalAPIProviderError("A local tool definition has an invalid shape")
            function = item.get("function")
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise LocalAPIProviderError("A local tool definition has no function name")
            allowed_tools.add(function["name"])

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": 0.2,
            "top_p": 0.9,
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        try:
            body = json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError):
            raise LocalAPIProviderError("The local model request is not valid JSON") from None

        if len(body) > self.max_request_bytes:
            raise LocalAPIProviderError("The local model request exceeds its configured size limit")

        request = Request(
            self.endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                response_body = response.read(self.max_response_bytes + 1)
        except HTTPError as error:
            # Redirects are deliberately not followed; the target must remain local.
            raise LocalAPIProviderError(
                f"Local inference server returned HTTP {error.code}"
            ) from None
        except (URLError, TimeoutError, OSError):
            raise LocalAPIProviderError(
                "Cannot reach the local inference server. Start the configured local model runtime."
            ) from None

        if len(response_body) > self.max_response_bytes:
            raise LocalAPIProviderError("The local inference response exceeds its configured size limit")

        try:
            result = json.loads(response_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise LocalAPIProviderError("The local inference server returned invalid JSON") from None
        if not isinstance(result, dict):
            raise LocalAPIProviderError("The local inference response must be a JSON object")

        choices = result.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LocalAPIProviderError("The local inference response contains no completion choice")
        message = choices[0].get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise LocalAPIProviderError("The local inference response has no assistant message")

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise LocalAPIProviderError("The local inference response content must be text or null")

        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise LocalAPIProviderError("The local inference tool_calls field must be an array")
        if not raw_calls:
            if content is None:
                raise LocalAPIProviderError("The local inference response is empty")
            return {"role": "assistant", "content": content}

        normalized_calls: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for raw_call in raw_calls:
            if not isinstance(raw_call, dict):
                raise LocalAPIProviderError("The local inference response contains an invalid tool call")
            call_id = raw_call.get("id")
            if not isinstance(call_id, str) or not call_id:
                call_id = "local-" + uuid.uuid4().hex
            if len(call_id) > 128 or call_id in seen_ids:
                raise LocalAPIProviderError("The local inference response contains an invalid tool-call id")
            seen_ids.add(call_id)

            function = raw_call.get("function")
            if not isinstance(function, dict):
                raise LocalAPIProviderError("The local inference response contains an invalid function call")
            name = function.get("name")
            if not isinstance(name, str) or name not in allowed_tools:
                raise LocalAPIProviderError(
                    "The local model requested a tool that Jarvis did not register"
                )

            arguments = function.get("arguments", "{}")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    raise LocalAPIProviderError("The local model returned invalid tool arguments") from None
            if not isinstance(arguments, dict):
                raise LocalAPIProviderError("Local tool arguments must be a JSON object")

            normalized_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(
                            arguments,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        ),
                    },
                }
            )

        return {
            "role": "assistant",
            "content": content,
            "tool_calls": normalized_calls,
        }

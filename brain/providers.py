"""OpenAI-compatible chat-completions provider using only the Python standard library."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .agent import AgentError


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so Authorization credentials stay on the configured host."""

    def redirect_request(self, req, fp, code, msg, headers, new_url):
        return None


class ProviderError(RuntimeError):
    """A safe, user-presentable provider failure."""


class OpenAICompatibleProvider:
    """Connects Jarvis to a compatible model endpoint without shipping keys to Android."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 75.0,
        max_response_bytes: int = 4_000_000,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url.strip())
        if parsed.scheme not in {"https", "http"} or not parsed.hostname:
            raise ValueError("Model endpoint must be a valid HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Model endpoint must not contain credentials, query or fragment")
        local_hosts = {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme != "https" and parsed.hostname.lower() not in local_hosts:
            raise ValueError("Remote model endpoints must use HTTPS")
        if not model.strip() or len(model) > 256:
            raise ValueError("Model name must contain 1-256 characters")
        if not 1 <= timeout_seconds <= 600:
            raise ValueError("timeout_seconds must be between 1 and 600")
        if not 1_024 <= max_response_bytes <= 32_000_000:
            raise ValueError("max_response_bytes is outside the supported range")

        path = parsed.path.rstrip("/")
        if path.endswith("/chat/completions"):
            endpoint = urllib.parse.urlunsplit(
                (parsed.scheme, parsed.netloc, path, "", "")
            )
        elif path.endswith("/v1"):
            endpoint = urllib.parse.urlunsplit(
                (parsed.scheme, parsed.netloc, path + "/chat/completions", "", "")
            )
        else:
            endpoint = urllib.parse.urlunsplit(
                (parsed.scheme, parsed.netloc, path + "/v1/chat/completions", "", "")
            )

        self.endpoint = endpoint
        self.model = model.strip()
        self.api_key = api_key.strip() if api_key else None
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "stream": False,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = urllib.request.Request(
            self.endpoint,
            data=raw,
            headers=headers,
            method="POST",
        )

        try:
            opener = urllib.request.build_opener(_NoRedirectHandler())
            with opener.open(request, timeout=self.timeout_seconds) as response:
                response_body = response.read(self.max_response_bytes + 1)
        except urllib.error.HTTPError as error:
            # Do not echo request headers or credentials. Provider error bodies can contain
            # internal details, so expose only a short status-based message.
            raise ProviderError(f"Model provider returned HTTP {error.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            reason = getattr(error, "reason", None)
            if isinstance(reason, TimeoutError) or isinstance(error, TimeoutError):
                raise ProviderError("Model provider request timed out") from None
            raise ProviderError("Could not reach the configured model provider") from None

        if len(response_body) > self.max_response_bytes:
            raise ProviderError("Model provider response exceeded the configured size limit")
        try:
            payload = json.loads(response_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ProviderError("Model provider returned invalid JSON") from None

        if not isinstance(payload, dict):
            raise ProviderError("Model provider returned an invalid response object")
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderError("Model provider response did not contain a completion")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ProviderError("Model provider response did not contain an assistant message")
        if message.get("role") not in {None, "assistant"}:
            raise ProviderError("Model provider returned an unexpected message role")
        normalized = dict(message)
        normalized["role"] = "assistant"
        return normalized

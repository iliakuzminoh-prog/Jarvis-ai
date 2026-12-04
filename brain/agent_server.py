"""HTTP endpoint for the Jarvis tool-using agent.

The configured foundation model must support OpenAI-compatible function/tool calls.
Provider credentials stay on this server and are never sent to the Android client.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .agent import Agent, AgentConfig, AgentError, ToolRegistry
from .providers import OpenAICompatibleProvider, ProviderError
from .workspace import WorkspaceTools
from .web_search import BraveContextSearch
from .artifacts import SpreadsheetTools
from .document_artifacts import DocumentTools
from .build_runner import ContainerBuildTools
from .image_generation import build_image_tool


class JarvisAgentRequestHandler(BaseHTTPRequestHandler):
    agent: Agent
    model_name: str
    api_key: str | None

    def log_message(self, format_string: str, *args: Any) -> None:
        # Prompts, credentials and generated file contents must not enter access logs.
        return

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def authorized(self) -> bool:
        if not self.api_key:
            return True
        supplied = self.headers.get("Authorization", "")
        return hmac.compare_digest(supplied, "Bearer " + self.api_key)

    def do_GET(self) -> None:
        if self.path != "/health":
            self.send_json(404, {"error": {"message": "Not found", "type": "not_found"}})
            return
        if not self.authorized():
            self.send_json(401, {"error": {"message": "Unauthorized", "type": "authentication_error"}})
            return
        self.send_json(
            200,
            {
                "status": "ok",
                "model": self.model_name,
                "agent_tools": list(self.agent.registry.names()),
                "max_steps": self.agent.config.max_steps,
                "max_tool_calls": self.agent.config.max_tool_calls,
                "max_calls_per_tool": self.agent.config.max_calls_per_tool,
            },
        )

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_json(404, {"error": {"message": "Not found", "type": "not_found"}})
            return
        if not self.authorized():
            self.send_json(401, {"error": {"message": "Unauthorized", "type": "authentication_error"}})
            return

        try:
            raw_length = self.headers.get("Content-Length", "")
            if not raw_length.isdigit():
                raise ValueError("Content-Length must be a positive integer")
            length = int(raw_length)
            if not 1 <= length <= 1_000_000:
                raise ValueError("Request body must be between 1 byte and 1 MB")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Request JSON must be an object")
            messages = payload.get("messages")
            if not isinstance(messages, list):
                raise ValueError("messages must be a JSON array")

            result = self.agent.run(messages)
            self.send_json(
                200,
                {
                    "id": f"jarvis-agent-{uuid.uuid4().hex}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": self.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": result.content},
                            "finish_reason": "stop",
                        }
                    ],
                    "jarvis_agent": {
                        "usage_available": False,
                        "steps": result.steps,
                        "tool_calls": result.tool_calls,
                        "stop_reason": result.stop_reason,
                        "tools": list(result.tool_events),
                    },
                },
            )
        except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError, AgentError) as error:
            self.send_json(
                400,
                {"error": {"message": str(error)[:1_000], "type": "invalid_request_error"}},
            )
        except ProviderError as error:
            self.send_json(
                502,
                {"error": {"message": str(error)[:500], "type": "model_provider_error"}},
            )
        except Exception:
            # Do not expose stack traces, local paths, provider URLs or secrets.
            self.send_json(
                500,
                {"error": {"message": "Internal Jarvis agent error", "type": "server_error"}},
            )


def build_agent(
    *,
    base_url: str,
    model_name: str,
    provider_api_key: str | None,
    workspace: str | Path,
    max_steps: int = 8,
    max_tool_calls: int = 12,
    brave_api_key: str | None = None,
) -> Agent:
    provider = OpenAICompatibleProvider(
        base_url=base_url,
        model=model_name,
        api_key=provider_api_key,
    )
    registry = ToolRegistry()
    workspace_tools = WorkspaceTools(workspace)
    workspace_tools.register(registry)
    SpreadsheetTools(workspace_tools).register(registry)
    DocumentTools(workspace_tools).register(registry)
    ContainerBuildTools(workspace_tools).register(registry)
    image_tools = build_image_tool(workspace_tools)
    if image_tools is not None:
        image_tools.register(registry)
    search_key = brave_api_key or os.environ.get("BRAVE_SEARCH_API_KEY", "")
    if search_key.strip():
        BraveContextSearch(search_key).register(registry)
    return Agent(
        provider,
        registry,
        AgentConfig(max_steps=max_steps, max_tool_calls=max_tool_calls),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Jarvis's bounded tool-using agent API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--workspace", default="./jarvis-workspace")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tool-calls", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.port <= 65_535:
        raise SystemExit("port must be between 1 and 65535")

    base_url = os.environ.get("JARVIS_MODEL_BASE_URL", "").strip()
    model_name = os.environ.get("JARVIS_MODEL_NAME", "").strip()
    if not base_url or not model_name:
        raise SystemExit(
            "Set JARVIS_MODEL_BASE_URL and JARVIS_MODEL_NAME to a function-calling model endpoint"
        )

    api_key = os.environ.get("JARVIS_API_KEY", "").strip()
    loopback_hosts = {"127.0.0.1", "localhost", "::1"}
    if args.host.strip().lower() not in loopback_hosts and len(api_key) < 24:
        raise SystemExit(
            "Binding beyond localhost requires JARVIS_API_KEY with at least 24 characters. "
            "Put this HTTP server behind a trusted HTTPS reverse proxy."
        )

    try:
        agent = build_agent(
            base_url=base_url,
            model_name=model_name,
            provider_api_key=os.environ.get("JARVIS_MODEL_API_KEY"),
            workspace=args.workspace,
            max_steps=args.max_steps,
            max_tool_calls=args.max_tool_calls,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None

    handler = type(
        "ConfiguredJarvisAgentHandler",
        (JarvisAgentRequestHandler,),
        {"agent": agent, "model_name": model_name, "api_key": api_key or None},
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    print(
        f"Jarvis agent listening on http://{args.host}:{args.port}; "
        f"model={model_name}; tools={len(agent.registry.names())}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Jarvis agent")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

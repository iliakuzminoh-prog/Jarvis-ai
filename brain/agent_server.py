"""Local HTTP endpoint for Jarvis's own checkpoint-backed tool-using agent.

The request/response shape is OpenAI-compatible for the Android transport only.
Model inference and tool-call selection run locally using Jarvis checkpoint weights.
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

from .agent import Agent, AgentConfig, AgentError, ChatProvider, ToolRegistry
from .build_runner import ContainerBuildTools
from .document_artifacts import DocumentTools
from .local_provider import LocalJarvisToolProvider, LocalProviderError
from .local_api_provider import LocalAPIProvider, LocalAPIProviderError
from .server import JarvisRuntime
from .workspace import WorkspaceTools
from .artifacts import SpreadsheetTools
from .memory import MemoryStore
from .desktop_tools import DesktopTools


class JarvisAgentRequestHandler(BaseHTTPRequestHandler):
    agent: Agent
    model_name: str
    api_key: str | None
    inference_mode: str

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
                "inference": getattr(self.agent.provider, "inference_mode", "local-checkpoint"),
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
                        "inference": getattr(self.agent.provider, "inference_mode", "local-checkpoint"),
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
        except (LocalProviderError, LocalAPIProviderError) as error:
            self.send_json(
                500,
                {"error": {"message": str(error)[:500], "type": "local_model_error"}},
            )
        except Exception:
            # Do not expose stack traces, local paths, or private file contents.
            self.send_json(
                500,
                {"error": {"message": "Internal Jarvis agent error", "type": "server_error"}},
            )


def build_agent(
    *,
    workspace: str | Path,
    checkpoint_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    max_steps: int = 8,
    max_tool_calls: int = 12,
    backend: str = "native",
    local_api_base_url: str = "http://127.0.0.1:8000/v1",
    local_api_model: str = "jarvis-local-model",
    local_api_key: str = "EMPTY",
    local_api_timeout: float = 120.0,
    provider: ChatProvider | None = None,
) -> Agent:
    """Build Jarvis with either its native checkpoint or a loopback-only model server."""
    if provider is None:
        if backend == "native":
            checkpoint_value = str(
                checkpoint_path or os.environ.get("JARVIS_CHECKPOINT", "")
            ).strip()
            tokenizer_value = str(
                tokenizer_path or os.environ.get("JARVIS_TOKENIZER", "")
            ).strip()
            if not checkpoint_value or not tokenizer_value:
                raise ValueError(
                    "Native backend requires JARVIS_CHECKPOINT and JARVIS_TOKENIZER"
                )
            checkpoint = Path(checkpoint_value).expanduser()
            tokenizer = Path(tokenizer_value).expanduser()
            if not checkpoint.is_file() or not tokenizer.is_file():
                raise FileNotFoundError("Jarvis checkpoint or tokenizer file does not exist")
            runtime = JarvisRuntime(checkpoint, tokenizer)
            provider = LocalJarvisToolProvider(runtime)
        elif backend == "local-api":
            provider = LocalAPIProvider(
                model=local_api_model,
                base_url=local_api_base_url,
                api_key=local_api_key,
                timeout=local_api_timeout,
            )
        else:
            raise ValueError("backend must be 'native' or 'local-api'")

    registry = ToolRegistry()
    workspace_tools = WorkspaceTools(workspace)
    workspace_tools.register(registry)
    SpreadsheetTools(workspace_tools).register(registry)
    DocumentTools(workspace_tools).register(registry)
    ContainerBuildTools(workspace_tools).register(registry)
    MemoryStore(workspace_tools.root).register(registry)
    DesktopTools().register(registry)
    return Agent(
        provider,
        registry,
        AgentConfig(max_steps=max_steps, max_tool_calls=max_tool_calls),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Jarvis with a local model and local tools")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--workspace", default="./jarvis-workspace")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tool-calls", type=int, default=12)
    parser.add_argument(
        "--backend",
        choices=("native", "local-api"),
        default=os.environ.get("JARVIS_MODEL_BACKEND", "native"),
        help="native Jarvis checkpoint or OpenAI-compatible inference server on loopback",
    )
    parser.add_argument(
        "--model-api-base-url",
        default=os.environ.get("JARVIS_MODEL_API_BASE_URL", "http://127.0.0.1:8000/v1"),
    )
    parser.add_argument(
        "--model-api-model",
        default=os.environ.get("JARVIS_MODEL_API_MODEL", "jarvis-local-model"),
    )
    parser.add_argument(
        "--model-api-key",
        default=os.environ.get("JARVIS_MODEL_API_KEY", "EMPTY"),
    )
    parser.add_argument("--model-api-timeout", type=float, default=120.0)
    args = parser.parse_args()
    if not 1 <= args.port <= 65_535:
        raise SystemExit("port must be between 1 and 65535")

    checkpoint_path = args.checkpoint or os.environ.get("JARVIS_CHECKPOINT", "")
    tokenizer_path = args.tokenizer or os.environ.get("JARVIS_TOKENIZER", "")
    if args.backend == "native" and (not checkpoint_path or not tokenizer_path):
        raise SystemExit(
            "Native backend requires JARVIS_CHECKPOINT and JARVIS_TOKENIZER. "
            "Use --backend local-api for a loopback model server."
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
            checkpoint_path=checkpoint_path,
            tokenizer_path=tokenizer_path,
            workspace=args.workspace,
            max_steps=args.max_steps,
            max_tool_calls=args.max_tool_calls,
            backend=args.backend,
            local_api_base_url=args.model_api_base_url,
            local_api_model=args.model_api_model,
            local_api_key=args.model_api_key,
            local_api_timeout=args.model_api_timeout,
        )
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from None

    model_name = getattr(agent.provider, "model_name", "jarvis-local-checkpoint")
    handler = type(
        "ConfiguredJarvisAgentHandler",
        (JarvisAgentRequestHandler,),
        {
            "agent": agent,
            "model_name": model_name,
            "api_key": api_key or None,
            "inference_mode": getattr(agent.provider, "inference_mode", "local-checkpoint"),
        },
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    print(
        f"Jarvis local agent listening on http://{args.host}:{args.port}; "
        f"model={model_name}; backend={getattr(agent.provider, 'inference_mode', 'local-checkpoint')}; tools={len(agent.registry.names())}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Jarvis agent")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

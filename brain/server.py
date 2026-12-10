"""Local inference server backed only by Jarvis checkpoint weights.

The OpenAI-shaped endpoint is a transport adapter for the Android app. No
third-party model API is called during inference.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from .model import JarvisLanguageModel, ModelConfig
from .tokenizer import JarvisTokenizer

_RESERVED_MARKERS = ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")
_MAX_MESSAGES = 24
_MAX_MESSAGE_CHARS = 16_000
_MAX_TOTAL_MESSAGE_CHARS = 90_000


class InferenceBusyError(RuntimeError):
    """Raised when another request is already using the single model runtime."""


def escape_reserved_markers(content: str) -> str:
    for marker in _RESERVED_MARKERS:
        content = content.replace(marker, marker.replace("<", "‹").replace(">", "›"))
    return content


def format_messages(messages: list[dict[str, Any]]) -> str:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty JSON array")
    if len(messages) > _MAX_MESSAGES:
        raise ValueError(f"messages cannot contain more than {_MAX_MESSAGES} items")

    parts: list[str] = []
    has_user = False
    total_characters = 0
    allowed_roles = {"system", "user", "assistant"}
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Each message must be a JSON object")
        role = str(message.get("role", "")).strip().lower()
        if role not in allowed_roles:
            raise ValueError(f"Unsupported message role: {role or '(empty)'}")
        content = message.get("content", "")
        if not isinstance(content, str):
            raise ValueError("Message content must be text")
        content = content.strip()
        if len(content) > _MAX_MESSAGE_CHARS:
            raise ValueError(
                f"One message cannot exceed {_MAX_MESSAGE_CHARS:,} characters"
            )
        total_characters += len(content)
        if total_characters > _MAX_TOTAL_MESSAGE_CHARS:
            raise ValueError(
                f"Combined messages cannot exceed {_MAX_TOTAL_MESSAGE_CHARS:,} characters"
            )
        content = escape_reserved_markers(content)
        if not content:
            continue
        if role == "system":
            parts.append(f"<|system|>\n{content}\n")
        elif role == "user":
            has_user = True
            parts.append(f"<|user|>\n{content}\n")
        else:
            parts.append(f"<|assistant|>\n{content}\n<|end|>\n")
    if not has_user:
        raise ValueError("At least one non-empty user message is required")
    return "".join(parts) + "<|assistant|>\n"


class JarvisRuntime:
    def __init__(
        self,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        *,
        dtype: str = "auto",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        requested_dtype = dtype.strip().lower()
        if requested_dtype not in {"auto", "float32", "bfloat16"}:
            raise ValueError("dtype must be auto, float32 or bfloat16")
        if requested_dtype == "auto":
            use_bfloat16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            inference_dtype = torch.bfloat16 if use_bfloat16 else torch.float32
        elif requested_dtype == "bfloat16":
            if self.device.type != "cuda" or not torch.cuda.is_bf16_supported():
                raise RuntimeError("bfloat16 inference requires a CUDA device with bf16 support")
            inference_dtype = torch.bfloat16
        else:
            inference_dtype = torch.float32

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if checkpoint.get("format_version") != 2:
            raise ValueError("Unsupported Jarvis checkpoint format")
        self.config = ModelConfig.from_dict(checkpoint["config"])
        self.model = JarvisLanguageModel(self.config)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(device=self.device, dtype=inference_dtype)
        del checkpoint
        self.inference_dtype = str(inference_dtype).replace("torch.", "")
        self.model.eval()
        self.tokenizer = JarvisTokenizer(tokenizer_path)
        if self.tokenizer.vocab_size != self.config.vocab_size:
            raise ValueError("Tokenizer vocabulary does not match model checkpoint")
        self.end_token_id = self.tokenizer.id_for("<|end|>")
        self.model_name = "jarvis-own-checkpoint"
        self.lock = threading.Lock()

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.92,
        top_k: int = 50,
    ) -> tuple[str, int, int]:
        prompt_ids = self.tokenizer.encode(
            format_messages(messages),
            add_bos=True,
        )
        if not prompt_ids:
            raise ValueError("The prompt produced no tokens")
        if len(prompt_ids) > self.config.context_length:
            prompt_ids = prompt_ids[-self.config.context_length:]

        if not self.lock.acquire(blocking=False):
            raise InferenceBusyError(
                "Собственное ядро уже обрабатывает запрос. Повтори попытку через несколько секунд."
            )
        try:
            generated = self.model.generate(
                prompt_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                eos_id=self.end_token_id,
            )
        finally:
            self.lock.release()
        new_ids = generated[len(prompt_ids):]
        if self.end_token_id in new_ids:
            new_ids = new_ids[:new_ids.index(self.end_token_id)]
        return self.tokenizer.decode(new_ids).strip(), len(prompt_ids), len(new_ids)


class JarvisRequestHandler(BaseHTTPRequestHandler):
    runtime: JarvisRuntime
    api_key: str | None

    def log_message(self, format_string: str, *args: Any) -> None:
        # Never log user prompts, authorization headers, or credentials.
        return

    def send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(raw)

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
                "engine": "jarvis-transformer",
                "model": self.runtime.model_name,
                "device": str(self.runtime.device),
                "dtype": self.runtime.inference_dtype,
                "parameters": self.runtime.model.parameter_count(),
                "architecture": self.runtime.model.architecture_summary(),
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

            max_tokens = int(payload.get("max_tokens", 128))
            temperature = float(payload.get("temperature", 0.8))
            top_p = float(payload.get("top_p", 0.92))
            top_k = int(payload.get("top_k", 50))
            if not 1 <= max_tokens <= 512:
                raise ValueError("max_tokens must be between 1 and 512")
            if not 0.0 < temperature <= 2.0:
                raise ValueError("temperature must be greater than 0 and at most 2")
            if not 0.0 < top_p <= 1.0:
                raise ValueError("top_p must be in (0, 1]")
            if not 0 <= top_k <= self.runtime.config.vocab_size:
                raise ValueError("top_k is outside the model vocabulary range")

            answer, prompt_tokens, completion_tokens = self.runtime.complete(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            self.send_json(
                200,
                {
                    "id": f"jarvis-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "engine": "jarvis-transformer",
                    "model": self.runtime.model_name,
                    "architecture": self.runtime.model.architecture_summary(),
                    "inference_dtype": self.runtime.inference_dtype,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop" if completion_tokens < max_tokens else "length",
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                },
            )
        except InferenceBusyError as error:
            self.send_json(
                429,
                {"error": {"message": str(error), "type": "server_busy"}},
                headers={"Retry-After": "3"},
            )
        except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as error:
            self.send_json(400, {"error": {"message": str(error), "type": "invalid_request_error"}})
        except Exception:
            # Do not expose local filesystem paths, stack traces, or model internals.
            self.send_json(500, {"error": {"message": "Internal model error", "type": "server_error"}})


class BoundedThreadingHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server with a hard cap on concurrent request handlers."""

    request_queue_size = 16

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        *,
        max_workers: int = 8,
    ) -> None:
        if not 1 <= max_workers <= 64:
            raise ValueError("max_workers must be between 1 and 64")
        self._worker_slots = threading.BoundedSemaphore(max_workers)
        super().__init__(server_address, RequestHandlerClass)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._worker_slots.acquire(blocking=False):
            body = json.dumps(
                {
                    "error": {
                        "message": "Сервер Jarvis перегружен. Повтори попытку через несколько секунд.",
                        "type": "server_busy",
                    }
                },
                ensure_ascii=False,
            ).encode("utf-8")
            response = (
                b"HTTP/1.1 503 Service Unavailable\r\n"
                b"Content-Type: application/json; charset=utf-8\r\n"
                b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
                b"Retry-After: 3\r\n"
                b"Connection: close\r\n\r\n"
                + body
            )
            try:
                request.sendall(response)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return

        try:
            super().process_request(request, client_address)
        except BaseException:
            self._worker_slots.release()
            self.shutdown_request(request)
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._worker_slots.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Jarvis's own language-model checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="auto")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.port <= 65_535:
        raise SystemExit("port must be between 1 and 65535")
    if not 1 <= args.max_workers <= 64:
        raise SystemExit("--max-workers must be between 1 and 64")

    api_key = os.environ.get("JARVIS_API_KEY", "").strip()
    loopback_hosts = {"127.0.0.1", "localhost", "::1"}
    if args.host.strip().lower() not in loopback_hosts and len(api_key) < 24:
        raise SystemExit(
            "Binding beyond localhost requires JARVIS_API_KEY with at least 24 characters. "
            "Put this HTTP server behind a trusted HTTPS reverse proxy."
        )

    runtime = JarvisRuntime(args.checkpoint, args.tokenizer, dtype=args.dtype)
    handler = type(
        "ConfiguredJarvisHandler",
        (JarvisRequestHandler,),
        {"runtime": runtime, "api_key": api_key or None},
    )
    server = BoundedThreadingHTTPServer(
        (args.host, args.port),
        handler,
        max_workers=args.max_workers,
    )
    server.daemon_threads = True
    print(
        f"Jarvis own-model server listening on http://{args.host}:{args.port}; "
        f"device={runtime.device}; dtype={runtime.inference_dtype}; "
        f"parameters={runtime.model.parameter_count():,}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Jarvis server")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

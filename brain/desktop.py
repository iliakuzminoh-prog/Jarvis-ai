"""Desktop chat UI for the local Jarvis API (Tkinter, no extra UI packages).

Run:
    python -m brain.desktop --url http://127.0.0.1:8765

Start brain.server separately with a local Jarvis checkpoint first. The desktop
client deliberately accepts only loopback HTTP URLs and never calls a hosted
model provider directly.
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import webbrowser
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

from .console import send_chat, validate_local_api_url


SYSTEM_PROMPT = (
    "Ты Jarvis, локальный ИИ-помощник. Учитывай историю диалога, отвечай на языке "
    "пользователя, не выдумывай источники и не заявляй о выполненных действиях, "
    "которые фактически не выполнялись. Разделяй подтверждённые сведения и предположения."
)
MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_CHARS = 18_000
MAX_SINGLE_MESSAGE_CHARS = 8_000
MAX_DISPLAYED_SOURCES = 5


def select_history_window(
    messages: list[dict[str, str]],
    *,
    max_messages: int = MAX_HISTORY_MESSAGES,
    max_chars: int = MAX_HISTORY_CHARS,
    max_message_chars: int = MAX_SINGLE_MESSAGE_CHARS,
) -> list[dict[str, str]]:
    """Bound conversation context without dropping the latest user request."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    if min(max_messages, max_chars, max_message_chars) < 1:
        raise ValueError("history limits must be positive")

    cleaned: list[dict[str, str]] = []
    for index, item in enumerate(messages):
        if not isinstance(item, dict):
            raise ValueError(f"message {index} must be an object")
        role = item.get("role")
        content = item.get("content")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"message {index} has an unsupported role")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"message {index} must contain text")
        text = content.strip()
        if len(text) > max_message_chars:
            text = text[-max_message_chars:]
        cleaned.append({"role": role, "content": text})

    system = cleaned[:1] if cleaned[0]["role"] == "system" else []
    conversation = cleaned[1:] if system else cleaned[:]
    if not conversation or conversation[-1]["role"] != "user":
        raise ValueError("the latest conversation message must be from the user")

    while len(conversation) > max_messages or (
        len(system) + len(conversation) > max_messages
    ):
        if len(conversation) <= 1:
            break
        conversation.pop(0)
        if conversation and conversation[0]["role"] == "assistant":
            conversation.pop(0)

    def total_chars() -> int:
        return sum(len(item["content"]) for item in system + conversation)

    while total_chars() > max_chars and len(conversation) > 1:
        conversation.pop(0)
        if conversation and conversation[0]["role"] == "assistant":
            conversation.pop(0)

    if total_chars() > max_chars:
        latest = conversation[-1]
        remaining = max(1, max_chars - sum(len(item["content"]) for item in system))
        latest["content"] = latest["content"][-remaining:]

    return system + conversation


def safe_source_url(value: Any) -> str | None:
    """Only allow normal HTTPS URLs to be opened from untrusted source metadata."""
    if not isinstance(value, str) or not value or len(value) > 2_048:
        return None
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None
        return value
    except ValueError:
        return None


def engine_description(engine: Any, knowledge_found: Any) -> str:
    name = str(engine or "unknown")
    if name == "local_retrieval":
        return (
            "Локальная база знаний: найдены совпадающие фрагменты"
            if knowledge_found is True
            else "Локальная база знаний: подтверждений недостаточно"
        )
    if name == "transformer":
        return (
            "Jarvis Transformer: ответ без подтверждённых локальных источников"
            if knowledge_found is False
            else "Jarvis Transformer"
        )
    return "Локальный инструмент: " + name


def _source_title(item: dict[str, Any]) -> str:
    value = item.get("title") or item.get("source") or "Локальный источник"
    return str(value).strip()[:240] or "Локальный источник"


class JarvisDesktop:
    """Tkinter chat window with non-blocking local API requests."""

    def __init__(
        self,
        *,
        api_url: str,
        max_tokens: int = 128,
        api_key: str | None = None,
    ) -> None:
        try:
            import tkinter as tk
            from tkinter import font
        except ImportError as error:
            raise RuntimeError(
                "Tkinter is unavailable in this Python installation. "
                "Install the Python distribution with Tcl/Tk support."
            ) from error

        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise ValueError("max_tokens must be an integer")
        if not 1 <= max_tokens <= 512:
            raise ValueError("max_tokens must be between 1 and 512")

        self.tk = tk
        self.font = font
        self.api_url = validate_local_api_url(api_url)
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.allow_transformer_fallback = False
        self.history: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="jarvis-desktop-api",
        )
        self.request_in_progress = False
        self.closing = False
        self.root = tk.Tk()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(80, self._poll_events)

    def _build_ui(self) -> None:
        tk = self.tk
        self.root.title("JARVIS | Локальный ассистент")
        self.root.geometry("1020x760")
        self.root.minsize(720, 560)
        self.root.configure(bg="#0b1019")

        default_font = self.font.nametofont("TkDefaultFont")
        default_font.configure(family="Segoe UI", size=10)
        text_font = self.font.Font(family="Segoe UI", size=11)
        title_font = self.font.Font(family="Segoe UI", size=18, weight="bold")

        shell = tk.Frame(self.root, bg="#0b1019")
        shell.pack(fill="both", expand=True, padx=22, pady=18)

        header = tk.Frame(shell, bg="#121a29", highlightthickness=1,
                          highlightbackground="#26344d")
        header.pack(fill="x")
        brand = tk.Frame(header, bg="#121a29")
        brand.pack(side="left", padx=18, pady=13)
        tk.Label(
            brand,
            text="JARVIS",
            bg="#121a29",
            fg="#f4f7ff",
            font=title_font,
        ).pack(anchor="w")
        tk.Label(
            brand,
            text="LOCAL INTELLIGENCE  •  БЕЗ ВНЕШНИХ МОДЕЛЕЙ",
            bg="#121a29",
            fg="#8fa1c0",
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(2, 0))

        self.status_var = tk.StringVar(value="Ожидание локального API")
        tk.Label(
            header,
            textvariable=self.status_var,
            bg="#121a29",
            fg="#9bb6ec",
            font=("Segoe UI", 9),
        ).pack(side="right", padx=18)

        api_row = tk.Frame(shell, bg="#0b1019")
        api_row.pack(fill="x", pady=(10, 10))
        tk.Label(
            api_row,
            text="ЛОКАЛЬНЫЙ API",
            bg="#0b1019",
            fg="#8192ad",
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left")
        tk.Label(
            api_row,
            text=self.api_url,
            bg="#0b1019",
            fg="#9bb6ec",
            font=("Consolas", 9),
        ).pack(side="left", padx=(10, 0))
        self.clear_button = tk.Button(
            api_row,
            text="Очистить диалог",
            command=self.clear_history,
            bg="#1a2435",
            fg="#d7e1f4",
            activebackground="#253652",
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            padx=14,
            pady=6,
            cursor="hand2",
        )
        self.clear_button.pack(side="right")

        conversation_frame = tk.Frame(
            shell,
            bg="#111927",
            highlightthickness=1,
            highlightbackground="#25334a",
        )
        conversation_frame.pack(fill="both", expand=True)

        self.transcript = tk.Text(
            conversation_frame,
            wrap="word",
            state="disabled",
            bg="#111927",
            fg="#e7edf8",
            insertbackground="#ffffff",
            selectbackground="#294777",
            relief="flat",
            padx=18,
            pady=16,
            font=text_font,
            spacing1=2,
            spacing3=3,
        )
        scrollbar = tk.Scrollbar(
            conversation_frame,
            command=self.transcript.yview,
            bg="#172236",
            troughcolor="#111927",
            activebackground="#4265a4",
            relief="flat",
        )
        self.transcript.configure(yscrollcommand=scrollbar.set)
        self.transcript.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.transcript.tag_configure(
            "user", foreground="#9fc1ff", font=("Segoe UI", 10, "bold"),
            spacing1=14,
        )
        self.transcript.tag_configure(
            "assistant", foreground="#7fa7ff", font=("Segoe UI", 10, "bold"),
            spacing1=14,
        )
        self.transcript.tag_configure(
            "body", foreground="#e7edf8", font=text_font,
            lmargin1=2, lmargin2=2, spacing1=4, spacing3=4,
        )
        self.transcript.tag_configure(
            "meta", foreground="#93a2bb", font=("Segoe UI", 8),
            spacing1=6, spacing3=5,
        )
        self.transcript.tag_configure(
            "source", foreground="#8bb4ff", font=("Segoe UI", 9, "underline"),
            lmargin1=18, lmargin2=18, spacing1=2, spacing3=2,
        )
        self.transcript.tag_configure(
            "error", foreground="#ff9a9a", font=("Segoe UI", 9),
            spacing1=6, spacing3=8,
        )

        footer = tk.Frame(shell, bg="#0b1019")
        footer.pack(fill="x", pady=(12, 0))

        options = tk.Frame(footer, bg="#0b1019")
        options.pack(fill="x", pady=(0, 8))
        self.fallback_var = tk.BooleanVar(value=False)
        self.fallback_check = tk.Checkbutton(
            options,
            text="Разрешить свободную генерацию без источников",
            variable=self.fallback_var,
            command=self._toggle_fallback,
            bg="#0b1019",
            fg="#a6b4ca",
            activebackground="#0b1019",
            activeforeground="#ffffff",
            selectcolor="#172236",
            font=("Segoe UI", 9),
        )
        self.fallback_check.pack(side="left")
        tk.Label(
            options,
            text="По умолчанию Jarvis не выдаёт догадки за найденные факты",
            bg="#0b1019",
            fg="#71819c",
            font=("Segoe UI", 8),
        ).pack(side="right")

        composer = tk.Frame(
            footer,
            bg="#151f30",
            highlightthickness=1,
            highlightbackground="#2a3d5d",
        )
        composer.pack(fill="x")
        self.input = tk.Text(
            composer,
            height=3,
            wrap="word",
            bg="#151f30",
            fg="#f4f7ff",
            insertbackground="#ffffff",
            relief="flat",
            padx=14,
            pady=11,
            font=text_font,
        )
        self.input.pack(side="left", fill="both", expand=True)
        self.input.bind("<Control-Return>", self._send_from_event)
        self.send_button = tk.Button(
            composer,
            text="ОТПРАВИТЬ",
            command=self.send,
            bg="#3d72e8",
            fg="#ffffff",
            activebackground="#5588ff",
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            padx=18,
            pady=12,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.send_button.pack(side="right", padx=10, pady=10)

        self._append(
            "assistant",
            "Jarvis готов к работе через локальный API. История остаётся в памяти "
            "этого окна до его закрытия. Подключи локальный чекпойнт через brain.server.",
        )

    def _toggle_fallback(self) -> None:
        self.allow_transformer_fallback = bool(self.fallback_var.get())
        self.status_var.set(
            "Свободная генерация включена"
            if self.allow_transformer_fallback
            else "Режим подтверждённых источников"
        )

    def _append(
        self,
        role: str,
        content: str,
        *,
        engine: str | None = None,
        knowledge_found: bool | None = None,
        sources: list[dict[str, Any]] | None = None,
    ) -> None:
        self.transcript.configure(state="normal")
        label = "ВЫ" if role == "user" else "JARVIS"
        tag = "user" if role == "user" else "assistant"
        self.transcript.insert("end", label + "\n", tag)
        self.transcript.insert("end", content.strip() + "\n", "body")

        if role == "assistant" and engine:
            self.transcript.insert(
                "end",
                engine_description(engine, knowledge_found) + "\n",
                "meta",
            )

        if role == "assistant" and sources:
            for index, source in enumerate(sources[:MAX_DISPLAYED_SOURCES]):
                title = _source_title(source)
                license_name = str(source.get("license") or "").strip()
                url = safe_source_url(source.get("source_url"))
                suffix = "  ·  " + license_name if license_name else ""
                line = "↗  " + title + suffix
                start = self.transcript.index("end-1c")
                self.transcript.insert("end", line + "\n", "source")
                end = self.transcript.index("end-1c")
                if url:
                    tag_name = "source-url-" + str(id(source)) + "-" + str(index)
                    self.transcript.tag_add(tag_name, start, end)
                    self.transcript.tag_configure(
                        tag_name,
                        foreground="#8bb4ff",
                        underline=True,
                    )
                    self.transcript.tag_bind(
                        tag_name,
                        "<Button-1>",
                        lambda _event, link=url: webbrowser.open(link),
                    )
                    self.transcript.tag_bind(
                        tag_name,
                        "<Enter>",
                        lambda _event: self.transcript.configure(cursor="hand2"),
                    )
                    self.transcript.tag_bind(
                        tag_name,
                        "<Leave>",
                        lambda _event: self.transcript.configure(cursor=""),
                    )

        self.transcript.insert("end", "\n")
        self.transcript.configure(state="disabled")
        self.transcript.see("end")

    def send(self) -> None:
        if self.request_in_progress or self.closing:
            return
        question = self.input.get("1.0", "end").strip()
        if not question:
            return
        if len(question) > MAX_SINGLE_MESSAGE_CHARS:
            self.status_var.set(
                "Сообщение слишком длинное. Максимум " +
                str(MAX_SINGLE_MESSAGE_CHARS) + " символов."
            )
            return

        self.history.append({"role": "user", "content": question})
        self._append("user", question)
        self.input.delete("1.0", "end")
        try:
            request_history = select_history_window(self.history)
        except ValueError as error:
            self.history.pop()
            self.status_var.set(str(error))
            return

        self.request_in_progress = True
        self.send_button.configure(state="disabled", text="ОЖИДАНИЕ…")
        self.input.configure(state="disabled")
        self.status_var.set("Jarvis обрабатывает запрос…")
        future = self.executor.submit(
            send_chat,
            self.api_url,
            request_history,
            max_tokens=self.max_tokens,
            api_key=self.api_key,
            allow_transformer_fallback=self.allow_transformer_fallback,
        )
        future.add_done_callback(self._queue_result)

    def _send_from_event(self, _event: Any) -> str:
        self.send()
        return "break"

    def _queue_result(self, future: Future[dict[str, Any]]) -> None:
        try:
            self.events.put(("success", future.result()))
        except Exception as error:
            self.events.put(("failure", str(error)))

    def _poll_events(self) -> None:
        if self.closing:
            return
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break

            self.request_in_progress = False
            self.send_button.configure(state="normal", text="ОТПРАВИТЬ")
            self.input.configure(state="normal")
            self.input.focus_set()

            if kind == "failure":
                if self.history and self.history[-1]["role"] == "user":
                    self.history.pop()
                self._append("assistant", "Ошибка локального API: " + str(payload)[:600])
                self.status_var.set("Ошибка запроса")
                continue

            result = payload
            message = result.get("message", {})
            answer = message.get("content") if isinstance(message, dict) else None
            if not isinstance(answer, str) or not answer.strip():
                if self.history and self.history[-1]["role"] == "user":
                    self.history.pop()
                self._append("assistant", "API не вернул текстовый ответ.")
                self.status_var.set("Некорректный ответ API")
                continue

            engine = str(result.get("engine") or "unknown")
            knowledge_found = result.get("knowledge_found")
            sources = result.get("sources")
            if not isinstance(sources, list):
                sources = []
            assistant_message = {
                "role": "assistant",
                "content": answer,
            }
            self.history.append(assistant_message)
            self._append(
                "assistant",
                answer,
                engine=engine,
                knowledge_found=knowledge_found if isinstance(knowledge_found, bool) else None,
                sources=[item for item in sources if isinstance(item, dict)],
            )
            source_count = sum(
                1 for item in sources
                if isinstance(item, dict) and safe_source_url(item.get("source_url"))
            )
            self.status_var.set(
                "Готово • " + engine + " • открываемых источников: " + str(source_count)
            )

        self.root.after(80, self._poll_events)

    def clear_history(self) -> None:
        if self.request_in_progress:
            self.status_var.set("Нельзя очистить историю во время запроса")
            return
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.configure(state="disabled")
        self._append("assistant", "История этого окна очищена. Серверный чекпойнт не изменялся.")
        self.status_var.set("Новый диалог")

    def close(self) -> None:
        if self.closing:
            return
        self.closing = True
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Desktop UI for the local Jarvis API or a self-hosted Jarvis checkpoint"
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Existing local Jarvis API base URL (loopback only)",
    )
    parser.add_argument("--checkpoint", default=None, help="Local Jarvis model checkpoint")
    parser.add_argument("--tokenizer", default=None, help="Local SentencePiece tokenizer")
    parser.add_argument(
        "--knowledge-index",
        default=None,
        help="Optional local SQLite knowledge index",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 512:
        raise SystemExit("--max-tokens must be between 1 and 512")
    if not 1 <= args.port <= 65535:
        raise SystemExit("--port must be between 1 and 65535")

    self_hosted = any(
        value is not None
        for value in (args.checkpoint, args.tokenizer, args.knowledge_index)
    )
    if self_hosted and (not args.checkpoint or not args.tokenizer):
        raise SystemExit("--checkpoint and --tokenizer must be provided together")
    if self_hosted and args.url:
        raise SystemExit("Use either --url or --checkpoint/--tokenizer, not both")

    local_server = None
    server_thread = None
    try:
        if self_hosted:
            from .server import JarvisRuntime, create_server

            runtime = JarvisRuntime(
                args.checkpoint,
                args.tokenizer,
                device=args.device,
                knowledge_index_path=args.knowledge_index,
            )
            local_server = create_server(
                runtime,
                host="127.0.0.1",
                port=args.port,
            )
            server_thread = threading.Thread(
                target=local_server.serve_forever,
                name="jarvis-desktop-local-api",
                daemon=True,
            )
            server_thread.start()
            api_url = "http://127.0.0.1:" + str(local_server.server_address[1])
        else:
            api_url = args.url or "http://127.0.0.1:8765"

        app = JarvisDesktop(
            api_url=api_url,
            max_tokens=args.max_tokens,
            api_key=os.environ.get("JARVIS_API_KEY") or None,
        )
        app.run()
    except (RuntimeError, ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    finally:
        if local_server is not None:
            local_server.shutdown()
            local_server.server_close()
        if server_thread is not None:
            server_thread.join(timeout=3)


if __name__ == "__main__":
    main()

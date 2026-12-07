"""Windows-first desktop workspace for the local Jarvis API.

The interface is built with Python's standard Tkinter library. It uses original
vector shapes drawn at runtime and does not bundle third-party images, fonts,
sounds, web assets, or hosted UI services.

Run:
    python -m brain.desktop --url http://127.0.0.1:8765

Or start a local checkpoint and its API with the desktop:
    python -m brain.desktop --checkpoint PATH --tokenizer PATH --device auto
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import urllib.error
import urllib.request
import webbrowser
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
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

COLORS = {
    "background": "#080D16",
    "sidebar": "#0B1220",
    "surface": "#101A2A",
    "surface_alt": "#142136",
    "surface_hover": "#1A2B43",
    "border": "#22334D",
    "border_soft": "#1B2A40",
    "text": "#F1F5FC",
    "muted": "#9AAAC1",
    "subtle": "#6F829F",
    "accent": "#6FA8FF",
    "accent_bright": "#8DBBFF",
    "accent_dark": "#244C83",
    "green": "#63D5B0",
    "amber": "#E7BC73",
    "red": "#F08E98",
}

NAV_ITEMS = (
    ("overview", "Обзор", "⌂", "Главная панель"),
    ("chat", "Диалог", "◉", "Работа с локальной моделью"),
    ("browser", "Браузер", "◎", "Поиск, чтение и открытие публичных веб-страниц"),
    ("brain", "Мои команды", "◇", "Команды и пользовательские сценарии"),
    ("capabilities", "Возможности", "✣", "Реестр подключённых функций и инструментов"),
    ("memory", "Память", "◷", "История и заметки"),
    ("files", "Файлы и проекты", "▧", "Рабочие материалы"),
    ("pc", "Проверка проектов", "⌘", "Сборка и тестирование кода"),
    ("settings", "Настройки", "⚙", "Параметры приложения"),
)

SECTION_DETAILS = {
    "brain": (
        "Мозг Jarvis",
        "Здесь будет управление локальными моделями, проверка их состояния и оценка качества.",
        "МЕНЕДЖЕР МОДЕЛЕЙ ЕЩЁ НЕ ПОДКЛЮЧЁН",
        "Сейчас приложение загружает модель, указанную при запуске. Интерфейс не подменяет "
        "её другой моделью и не заявляет о качестве, которое ещё не измерено.",
    ),
    "memory": (
        "Память Jarvis",
        "Управление контекстом диалогов и будущей долговременной памятью.",
        "ДОЛГОВРЕМЕННАЯ ПАМЯТЬ НЕ ПОДКЛЮЧЕНА",
        "Текущий диалог хранится в оперативной памяти окна и исчезает после его закрытия. "
        "Эта страница пока ничего не сохраняет на диск.",
    ),
    "files": (
        "Файлы и проекты",
        "Рабочее пространство для документов, исходного кода и результатов задач.",
        "ФАЙЛОВЫЕ ОПЕРАЦИИ НЕ ПОДКЛЮЧЕНЫ",
        "Пока Jarvis не создаёт и не изменяет файлы из этой страницы. Здесь нет фиктивных "
        "кнопок, которые обещают действие, но ничего не делают.",
    ),
    "pc": (
        "Управление компьютером",
        "Панель разрешённых локальных действий Windows.",
        "АГЕНТ УПРАВЛЕНИЯ ПК НЕ ПОДКЛЮЧЁН",
        "Ни одна команда Windows не выполняется из этого раздела. Перед подключением агента "
        "нужны перечень разрешений, предварительный просмотр действий и журнал результатов.",
    ),
    "settings": (
        "Настройки",
        "Состояние локального подключения и параметры текущего окна.",
        "БАЗОВЫЕ ПАРАМЕТРЫ",
        "Адрес API проверяется как loopback-адрес. Свободная генерация без источников "
        "по умолчанию выключена и переключается только в разделе «Диалог».",
    ),
}


def desktop_sections() -> tuple[str, ...]:
    """Return stable navigation keys for the desktop shell and its tests."""
    return tuple(item[0] for item in NAV_ITEMS)


def normalize_local_api_urls(value: str) -> tuple[str, str]:
    """Return (API base URL, chat endpoint URL) from a loopback-only input."""
    chat_url = validate_local_api_url(value)
    suffix = "/api/v1/ask"
    if not chat_url.endswith(suffix):
        raise ValueError("validated chat API URL has an unexpected endpoint path")
    return chat_url[:-len(suffix)], chat_url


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
    if name == "web_research+transformer":
        return "Интернет-источники + локальная языковая модель"
    if name == "document_library+transformer":
        return "Локальная библиотека документов + языковая модель"
    if name == "transformer":
        return (
            "Локальная языковая модель: ответ без подтверждённых локальных источников"
            if knowledge_found is False
            else "Локальная языковая модель"
        )
    return "Локальный инструмент: " + name


def _source_title(item: dict[str, Any]) -> str:
    value = item.get("title") or item.get("source") or "Локальный источник"
    return str(value).strip()[:240] or "Локальный источник"


class JarvisDesktop:
    """A responsive Windows desktop shell backed by the local Jarvis API."""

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
                "Install Python for Windows with Tcl/Tk support."
            ) from error

        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise ValueError("max_tokens must be an integer")
        if not 1 <= max_tokens <= 512:
            raise ValueError("max_tokens must be between 1 and 512")

        self.tk = tk
        self.font = font
        self.api_base_url, self.api_url = normalize_local_api_urls(api_url)
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.allow_transformer_fallback = False
        self.use_web_research = False
        self.web_research_available = False
        self.memory_available = False
        self.library_available = False
        self.workspace_available = False
        self.coding_agent_available = False
        self.custom_commands_available = False
        self.custom_commands: list[dict[str, Any]] = []
        self.capabilities: list[dict[str, Any]] = []
        self.browser_results: list[dict[str, Any]] = []
        self.selected_command_id: str | None = None
        self.coding_session_id: str | None = None
        self.coding_proposal: dict[str, Any] | None = None
        self.coding_review_passed = False
        self.tool_action_in_progress = False
        self.memory_entries: list[dict[str, Any]] = []
        self.library_documents: list[dict[str, Any]] = []
        self.library_results: list[dict[str, Any]] = []
        self.workspace_files: list[dict[str, Any]] = []
        self.pending_workspace_preview: dict[str, Any] | None = None
        self.api_connected = False
        self.current_page = "overview"
        self.last_engine = "Пока нет ответов"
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
        self.last_engine_var = tk.StringVar(master=self.root, value=self.last_engine)
        self.overview_api_var = tk.StringVar(master=self.root, value="Проверяется…")
        self.overview_engine_var = tk.StringVar(master=self.root, value="Ожидает проверки")
        self.overview_knowledge_var = tk.StringVar(master=self.root, value="Проверяется…")
        self.overview_history_var = tk.StringVar(master=self.root, value="Проверяется…")
        self.overview_memory_var = tk.StringVar(master=self.root, value="Проверяется…")
        self.overview_library_var = tk.StringVar(master=self.root, value="Проверяется…")
        self.overview_commands_var = tk.StringVar(master=self.root, value="Проверяется…")
        self.overview_workspace_var = tk.StringVar(master=self.root, value="Проверяется…")
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(80, self._poll_events)
        self._probe_api()

    def _font(self, size: int, weight: str = "normal") -> tuple[str, int, str]:
        return ("Segoe UI", size, weight)

    def _build_ui(self) -> None:
        tk = self.tk
        self.root.title("JARVIS | Рабочее пространство")
        self.root.geometry("1440x900")
        self.root.minsize(1000, 680)
        self.root.configure(bg=COLORS["background"])

        try:
            self.font.nametofont("TkDefaultFont").configure(
                family="Segoe UI", size=10
            )
            self.font.nametofont("TkTextFont").configure(
                family="Segoe UI", size=10
            )
        except self.tk.TclError:
            pass

        shell = tk.Frame(self.root, bg=COLORS["background"])
        shell.pack(fill="both", expand=True)
        shell.grid_columnconfigure(1, weight=1)
        shell.grid_rowconfigure(0, weight=1)

        self._build_sidebar(shell)

        workspace = tk.Frame(shell, bg=COLORS["background"])
        workspace.grid(row=0, column=1, sticky="nsew")
        workspace.grid_columnconfigure(0, weight=1)
        workspace.grid_rowconfigure(1, weight=1)

        self.page_title_var = tk.StringVar(value="Обзор")
        self.global_status_var = tk.StringVar(value="Проверка локального API…")
        self._build_topbar(workspace)

        self.pages_host = tk.Frame(workspace, bg=COLORS["background"])
        self.pages_host.grid(row=1, column=0, sticky="nsew")
        self.pages_host.grid_columnconfigure(0, weight=1)
        self.pages_host.grid_rowconfigure(0, weight=1)

        self.pages: dict[str, Any] = {}
        for page in desktop_sections():
            frame = tk.Frame(self.pages_host, bg=COLORS["background"])
            frame.grid(row=0, column=0, sticky="nsew")
            self.pages[page] = frame

        self._build_overview_page(self.pages["overview"])
        self._build_chat_page(self.pages["chat"])
        self._build_browser_page(self.pages["browser"])
        self._build_memory_page(self.pages["memory"])
        self._build_files_page(self.pages["files"])
        self._build_pc_page(self.pages["pc"])
        self._build_commands_page(self.pages["brain"])
        self._build_capabilities_page(self.pages["capabilities"])
        self._build_info_page(self.pages["settings"], "settings")

        self.show_page("overview")

    def _build_sidebar(self, shell: Any) -> None:
        tk = self.tk
        sidebar = tk.Frame(
            shell,
            bg=COLORS["sidebar"],
            width=244,
            highlightthickness=1,
            highlightbackground=COLORS["border_soft"],
        )
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(2, weight=1)

        brand = tk.Frame(sidebar, bg=COLORS["sidebar"])
        brand.grid(row=0, column=0, sticky="ew", padx=20, pady=(22, 28))
        self._draw_mark(brand, size=48).pack(side="left")
        wordmark = tk.Frame(brand, bg=COLORS["sidebar"])
        wordmark.pack(side="left", padx=(12, 0))
        tk.Label(
            wordmark,
            text="JARVIS",
            bg=COLORS["sidebar"],
            fg=COLORS["text"],
            font=self._font(17, "bold"),
        ).pack(anchor="w")
        tk.Label(
            wordmark,
            text="DESKTOP INTELLIGENCE",
            bg=COLORS["sidebar"],
            fg=COLORS["subtle"],
            font=self._font(7, "bold"),
        ).pack(anchor="w", pady=(1, 0))

        tk.Label(
            sidebar,
            text="РАБОЧЕЕ ПРОСТРАНСТВО",
            bg=COLORS["sidebar"],
            fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).grid(row=1, column=0, sticky="w", padx=22, pady=(0, 12))

        nav = tk.Frame(sidebar, bg=COLORS["sidebar"])
        nav.grid(row=2, column=0, sticky="new", padx=12)
        self.nav_controls: dict[str, tuple[Any, Any]] = {}

        for key, label, glyph, _description in NAV_ITEMS:
            holder = tk.Frame(nav, bg=COLORS["sidebar"])
            holder.pack(fill="x", pady=2)
            indicator = tk.Frame(holder, bg=COLORS["sidebar"], width=3)
            indicator.pack(side="left", fill="y", padx=(0, 7))
            button = tk.Button(
                holder,
                text=f"{glyph}   {label}",
                anchor="w",
                command=lambda selected=key: self.show_page(selected),
                bg=COLORS["sidebar"],
                fg=COLORS["muted"],
                activebackground=COLORS["surface_hover"],
                activeforeground=COLORS["text"],
                relief="flat",
                bd=0,
                padx=13,
                pady=11,
                font=self._font(10, "bold"),
                cursor="hand2",
                highlightthickness=0,
            )
            button.pack(side="left", fill="x", expand=True)
            self.nav_controls[key] = (button, indicator)

        divider = tk.Frame(sidebar, bg=COLORS["border_soft"], height=1)
        divider.grid(row=3, column=0, sticky="ew", padx=20, pady=(16, 14))

        local_card = tk.Frame(
            sidebar,
            bg=COLORS["surface"],
            highlightthickness=1,
            highlightbackground=COLORS["border_soft"],
        )
        local_card.grid(row=4, column=0, sticky="ew", padx=14, pady=(0, 16))
        tk.Label(
            local_card,
            text="ЛОКАЛЬНЫЙ УЗЕЛ",
            bg=COLORS["surface"],
            fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w", padx=13, pady=(12, 5))
        self.sidebar_api_var = tk.StringVar(value="Проверка подключения…")
        tk.Label(
            local_card,
            textvariable=self.sidebar_api_var,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=self._font(9),
            wraplength=190,
            justify="left",
        ).pack(anchor="w", padx=13, pady=(0, 12))

    def _draw_mark(self, parent: Any, *, size: int = 48) -> Any:
        tk = self.tk
        canvas = tk.Canvas(
            parent,
            width=size,
            height=size,
            bg=COLORS["sidebar"],
            highlightthickness=0,
            bd=0,
        )
        center = size / 2
        canvas.create_oval(
            4, 4, size - 4, size - 4,
            outline="#29486E",
            width=1,
        )
        canvas.create_oval(
            10, 10, size - 10, size - 10,
            outline="#527FB6",
            width=1,
        )
        canvas.create_oval(
            center - 7, center - 7, center + 7, center + 7,
            fill="#8CBFFF",
            outline="#D5E8FF",
            width=1,
        )
        for dx, dy in ((-15, -8), (13, -13), (15, 11), (-12, 15)):
            x, y = center + dx, center + dy
            canvas.create_line(center, center, x, y, fill="#456A98", width=1)
            canvas.create_oval(
                x - 2, y - 2, x + 2, y + 2,
                fill="#A5CBF8",
                outline="",
            )
        return canvas

    def _build_topbar(self, parent: Any) -> None:
        tk = self.tk
        topbar = tk.Frame(
            parent,
            bg=COLORS["background"],
            height=76,
            highlightthickness=0,
        )
        topbar.grid(row=0, column=0, sticky="ew", padx=30)
        topbar.grid_columnconfigure(0, weight=1)
        topbar.grid_propagate(False)

        heading = tk.Frame(topbar, bg=COLORS["background"])
        heading.grid(row=0, column=0, sticky="w", pady=(16, 10))
        tk.Label(
            heading,
            textvariable=self.page_title_var,
            bg=COLORS["background"],
            fg=COLORS["text"],
            font=self._font(19, "bold"),
        ).pack(anchor="w")
        tk.Label(
            heading,
            text="ЛОКАЛЬНАЯ СРЕДА  /  WINDOWS",
            bg=COLORS["background"],
            fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w", pady=(1, 0))

        status = tk.Frame(
            topbar,
            bg=COLORS["surface"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        status.grid(row=0, column=1, sticky="e", pady=(17, 15))
        self.status_dot = tk.Canvas(
            status,
            width=12,
            height=12,
            bg=COLORS["surface"],
            highlightthickness=0,
        )
        self.status_dot.pack(side="left", padx=(11, 5), pady=8)
        self.status_dot.create_oval(2, 2, 10, 10, fill=COLORS["amber"], outline="")
        tk.Label(
            status,
            textvariable=self.global_status_var,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=self._font(9, "bold"),
        ).pack(side="left", padx=(0, 12), pady=8)

    def _page_heading(self, parent: Any, title: str, subtitle: str) -> None:
        tk = self.tk
        block = tk.Frame(parent, bg=COLORS["background"])
        block.pack(fill="x", pady=(0, 18))
        tk.Label(
            block,
            text=title,
            bg=COLORS["background"],
            fg=COLORS["text"],
            font=self._font(23, "bold"),
        ).pack(anchor="w")
        tk.Label(
            block,
            text=subtitle,
            bg=COLORS["background"],
            fg=COLORS["muted"],
            font=self._font(10),
            wraplength=900,
            justify="left",
        ).pack(anchor="w", pady=(5, 0))

    def _card(self, parent: Any, *, padding: int = 18, background: str | None = None) -> Any:
        return self.tk.Frame(
            parent,
            bg=background or COLORS["surface"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=padding,
            pady=padding,
        )

    def _action_button(
        self,
        parent: Any,
        text: str,
        command: Any,
        *,
        primary: bool = False,
    ) -> Any:
        tk = self.tk
        bg = COLORS["accent_dark"] if primary else COLORS["surface_alt"]
        fg = "#FFFFFF" if primary else COLORS["text"]
        hover = "#315F9E" if primary else COLORS["surface_hover"]
        button = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=hover,
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=17,
            pady=10,
            font=self._font(9, "bold"),
            cursor="hand2",
            highlightthickness=0,
        )
        button.bind("<Enter>", lambda _event: button.configure(bg=hover))
        button.bind("<Leave>", lambda _event: button.configure(bg=bg))
        return button

    def _build_overview_page(self, parent: Any) -> None:
        tk = self.tk
        outer = tk.Frame(parent, bg=COLORS["background"])
        outer.pack(fill="both", expand=True, padx=30, pady=(14, 28))
        self._page_heading(
            outer,
            "Твой рабочий центр",
            "Одна среда для диалога, локальной модели и инструментов Jarvis. "
            "Состояние функций отображается честно, без декоративной имитации готовности.",
        )

        hero = self._card(outer, padding=0)
        hero.pack(fill="x")
        hero.grid_columnconfigure(0, weight=1)
        hero.grid_columnconfigure(1, minsize=250)
        copy = tk.Frame(hero, bg=COLORS["surface"])
        copy.grid(row=0, column=0, sticky="nsew", padx=28, pady=27)
        tk.Label(
            copy,
            text="ПЕРСОНАЛЬНЫЙ ЛОКАЛЬНЫЙ ИИ",
            bg=COLORS["surface"],
            fg=COLORS["accent"],
            font=self._font(8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            copy,
            text="Меньше шума.\nБольше полезной работы.",
            bg=COLORS["surface"],
            fg=COLORS["text"],
            font=self._font(27, "bold"),
            justify="left",
        ).pack(anchor="w", pady=(12, 10))
        tk.Label(
            copy,
            text="Jarvis работает через локальный API и загруженную на этом компьютере "
                 "модель. Для фактов используй источники, а для действий требуй "
                 "проверяемый результат.",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=self._font(10),
            justify="left",
            wraplength=560,
        ).pack(anchor="w")
        actions = tk.Frame(copy, bg=COLORS["surface"])
        actions.pack(anchor="w", pady=(20, 0))
        self._action_button(
            actions, "Открыть диалог  →", lambda: self.show_page("chat"), primary=True
        ).pack(side="left")
        self._action_button(
            actions, "Состояние мозга", lambda: self.show_page("brain")
        ).pack(side="left", padx=(9, 0))

        visual = tk.Canvas(
            hero,
            width=250,
            height=236,
            bg=COLORS["surface"],
            highlightthickness=0,
        )
        visual.grid(row=0, column=1, sticky="nsew", padx=(0, 16), pady=10)
        self._draw_orb(visual)

        cards = tk.Frame(outer, bg=COLORS["background"])
        cards.pack(fill="x", pady=(18, 0))
        for column in range(3):
            cards.grid_columnconfigure(column, weight=1, uniform="status")
        self._overview_stat(
            cards, 0, "ЛОКАЛЬНЫЙ API", self.overview_api_var, "Запросы остаются на этом ПК"
        )
        self._overview_stat(
            cards, 1, "ЯДРО МОДЕЛИ", self.overview_engine_var, "Используется выбранный чекпойнт"
        )
        self._overview_stat(
            cards, 2, "ИСТОРИЯ ДИАЛОГА", self.overview_history_var, "Пока без постоянного хранения"
        )

        lower = tk.Frame(outer, bg=COLORS["background"])
        lower.pack(fill="both", expand=True, pady=(18, 0))
        lower.grid_columnconfigure(0, weight=3)
        lower.grid_columnconfigure(1, weight=2)
        lower.grid_rowconfigure(0, weight=1)

        activity = self._card(lower, padding=20)
        activity.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        tk.Label(
            activity,
            text="БЫСТРЫЙ ДОСТУП",
            bg=COLORS["surface"],
            fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w")
        self._quick_link(activity, "Диалог", "Задать вопрос локальной модели", "chat")
        self._quick_link(activity, "Файлы и проекты", "Личная библиотека и кодовая папка", "files")
        self._quick_link(activity, "Управление ПК", "Действия появятся после настройки разрешений", "pc")

        readiness = self._card(lower, padding=20)
        readiness.grid(row=0, column=1, sticky="nsew", padx=(9, 0))
        tk.Label(
            readiness,
            text="СОСТОЯНИЕ ПРОЕКТА",
            bg=COLORS["surface"],
            fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w")
        self._readiness_line(readiness, "Диалог с локальной моделью", "Ожидает ответа API", COLORS["amber"])
        self._readiness_line(readiness, "Проверенная база знаний", self.overview_knowledge_var, COLORS["amber"])
        self._readiness_line(readiness, "Постоянная память", self.overview_memory_var, COLORS["amber"])
        self._readiness_line(readiness, "Библиотека документов", self.overview_library_var, COLORS["amber"])
        self._readiness_line(readiness, "Мои команды", self.overview_commands_var, COLORS["amber"])
        self._readiness_line(readiness, "Кодовая рабочая папка", self.overview_workspace_var, COLORS["amber"])

    def _draw_orb(self, canvas: Any) -> None:
        """Draw original abstract network artwork without external image assets."""
        cx, cy = 125, 116
        canvas.create_oval(16, 8, 234, 224, outline="#1E3553", width=1)
        canvas.create_oval(34, 26, 216, 206, outline="#29496F", width=1)
        canvas.create_oval(54, 46, 196, 186, outline="#345F8D", width=1)
        canvas.create_arc(
            30, 30, 220, 202, start=22, extent=138,
            outline="#76AFFF", width=2, style="arc",
        )
        canvas.create_arc(
            30, 30, 220, 202, start=202, extent=116,
            outline="#4779B3", width=2, style="arc",
        )
        canvas.create_oval(91, 82, 159, 150, fill="#16375D", outline="#7DB5FF", width=2)
        canvas.create_oval(105, 96, 145, 136, fill="#8FC2FF", outline="#D6E9FF", width=1)
        nodes = (
            (43, 82, "#7CB2F4"), (77, 36, "#527FAF"), (182, 50, "#80B8FA"),
            (209, 113, "#6597D0"), (171, 190, "#8FC2FF"), (62, 177, "#5C91CA"),
        )
        for x, y, color in nodes:
            canvas.create_line(cx, cy, x, y, fill="#29496F", width=1)
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline="")
        canvas.create_text(
            cx, 232, text="LOCAL  /  PRIVATE  /  CONTROLLED",
            fill=COLORS["subtle"], font=("Segoe UI", 7, "bold"),
        )

    def _overview_stat(
        self, parent: Any, column: int, title: str, value: Any, note: str
    ) -> None:
        tk = self.tk
        card = self._card(parent, padding=16)
        card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 6, 6))
        tk.Label(
            card, text=title, bg=COLORS["surface"], fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w")
        if hasattr(value, "get"):
            tk.Label(
                card, textvariable=value, bg=COLORS["surface"], fg=COLORS["text"],
                font=self._font(14, "bold"),
            ).pack(anchor="w", pady=(8, 2))
        else:
            tk.Label(
                card, text=value, bg=COLORS["surface"], fg=COLORS["text"],
                font=self._font(14, "bold"),
            ).pack(anchor="w", pady=(8, 2))
        tk.Label(
            card, text=note, bg=COLORS["surface"], fg=COLORS["muted"],
            font=self._font(8),
        ).pack(anchor="w")

    def _quick_link(self, parent: Any, title: str, description: str, page: str) -> None:
        tk = self.tk
        row = tk.Frame(parent, bg=COLORS["surface"])
        row.pack(fill="x", pady=(14, 0))
        button = tk.Button(
            row,
            text=title + "   →",
            command=lambda selected=page: self.show_page(selected),
            bg=COLORS["surface"],
            fg=COLORS["text"],
            activebackground=COLORS["surface_hover"],
            activeforeground=COLORS["accent_bright"],
            relief="flat",
            bd=0,
            padx=0,
            font=self._font(10, "bold"),
            cursor="hand2",
        )
        button.pack(anchor="w")
        tk.Label(
            row, text=description, bg=COLORS["surface"], fg=COLORS["muted"],
            font=self._font(8), wraplength=420, justify="left",
        ).pack(anchor="w", pady=(3, 0))

    def _readiness_line(self, parent: Any, title: str, state: Any, color: str) -> None:
        tk = self.tk
        row = tk.Frame(parent, bg=COLORS["surface"])
        row.pack(fill="x", pady=(13, 0))
        dot = tk.Canvas(row, width=12, height=12, bg=COLORS["surface"], highlightthickness=0)
        dot.pack(side="left", padx=(0, 8))
        dot.create_oval(2, 2, 10, 10, fill=color, outline="")
        labels = tk.Frame(row, bg=COLORS["surface"])
        labels.pack(side="left", fill="x", expand=True)
        tk.Label(
            labels, text=title, bg=COLORS["surface"], fg=COLORS["text"],
            font=self._font(9, "bold"),
        ).pack(anchor="w")
        if hasattr(state, "get"):
            tk.Label(
                labels, textvariable=state, bg=COLORS["surface"], fg=COLORS["muted"],
                font=self._font(8),
            ).pack(anchor="w", pady=(1, 0))
        else:
            tk.Label(
                labels, text=state, bg=COLORS["surface"], fg=COLORS["muted"],
                font=self._font(8),
            ).pack(anchor="w", pady=(1, 0))

    def _build_chat_page(self, parent: Any) -> None:
        tk = self.tk
        outer = tk.Frame(parent, bg=COLORS["background"])
        outer.pack(fill="both", expand=True, padx=30, pady=(12, 22))
        heading = tk.Frame(outer, bg=COLORS["background"])
        heading.pack(fill="x", pady=(0, 14))
        tk.Label(
            heading, text="Диалог", bg=COLORS["background"], fg=COLORS["text"],
            font=self._font(22, "bold"),
        ).pack(side="left")
        tk.Label(
            heading, text="КОНТЕКСТ ПОСЛЕДНИХ СООБЩЕНИЙ",
            bg=COLORS["background"], fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(side="left", padx=(14, 0), pady=(8, 0))
        self._action_button(heading, "Очистить диалог", self.clear_history).pack(
            side="right", pady=(0, 2)
        )

        body = tk.Frame(outer, bg=COLORS["background"])
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, minsize=245)
        body.grid_rowconfigure(0, weight=1)

        conversation = self._card(body, padding=0)
        conversation.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        conversation.grid_columnconfigure(0, weight=1)
        conversation.grid_rowconfigure(0, weight=1)

        self.transcript = tk.Text(
            conversation,
            wrap="word",
            state="disabled",
            bg=COLORS["surface"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            selectbackground=COLORS["accent_dark"],
            relief="flat",
            padx=24,
            pady=20,
            font=self._font(10),
            spacing1=3,
            spacing3=4,
            borderwidth=0,
            highlightthickness=0,
        )
        scrollbar = tk.Scrollbar(
            conversation,
            command=self.transcript.yview,
            bg=COLORS["surface_alt"],
            troughcolor=COLORS["surface"],
            activebackground=COLORS["accent_dark"],
            relief="flat",
            bd=0,
        )
        self.transcript.configure(yscrollcommand=scrollbar.set)
        self.transcript.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        self.transcript.tag_configure(
            "user", foreground=COLORS["accent_bright"],
            font=self._font(9, "bold"), spacing1=15,
        )
        self.transcript.tag_configure(
            "assistant", foreground=COLORS["green"],
            font=self._font(9, "bold"), spacing1=15,
        )
        self.transcript.tag_configure(
            "body", foreground=COLORS["text"], font=self._font(10),
            lmargin1=3, lmargin2=3, spacing1=5, spacing3=4,
        )
        self.transcript.tag_configure(
            "meta", foreground=COLORS["subtle"], font=self._font(8),
            spacing1=7, spacing3=4,
        )
        self.transcript.tag_configure(
            "source", foreground=COLORS["accent_bright"],
            font=self._font(8), lmargin1=18, lmargin2=18,
        )
        self.transcript.tag_configure(
            "error", foreground=COLORS["red"], font=self._font(9),
            spacing1=7, spacing3=5,
        )

        context = self._card(body, padding=16)
        context.grid(row=0, column=1, sticky="nsew")
        tk.Label(
            context, text="КОНТЕКСТ И РЕЖИМ",
            bg=COLORS["surface"], fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w")
        self.chat_api_state = tk.StringVar(value="Проверяем API…")
        self._context_value(context, "Подключение", self.chat_api_state)
        self._context_value(context, "Адрес API", self.api_base_url)
        self._context_value(context, "Последний движок", self.last_engine_var)
        self._context_value(context, "История", "В памяти текущего окна")

        divider = tk.Frame(context, bg=COLORS["border"], height=1)
        divider.pack(fill="x", pady=(17, 14))
        tk.Label(
            context, text="РЕЖИМ ОТВЕТА",
            bg=COLORS["surface"], fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w")
        self.fallback_var = tk.BooleanVar(value=False)
        self.fallback_check = tk.Checkbutton(
            context,
            text="Разрешить ответ без источников",
            variable=self.fallback_var,
            command=self._toggle_fallback,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            activebackground=COLORS["surface"],
            activeforeground=COLORS["text"],
            selectcolor=COLORS["surface_alt"],
            font=self._font(8),
            wraplength=190,
            justify="left",
        )
        self.fallback_check.pack(anchor="w", pady=(9, 0))
        self.web_research_var = tk.BooleanVar(value=False)
        self.web_research_check = tk.Checkbutton(
            context,
            text="Искать подтверждения в интернете",
            variable=self.web_research_var,
            command=self._toggle_web_research,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            activebackground=COLORS["surface"],
            activeforeground=COLORS["text"],
            selectcolor=COLORS["surface_alt"],
            font=self._font(8),
            wraplength=190,
            justify="left",
            state="disabled",
        )
        self.web_research_check.pack(anchor="w", pady=(11, 0))
        self.web_research_state = tk.StringVar(
            value="Недоступно: запусти сервер с --enable-web-research"
        )
        tk.Label(
            context,
            textvariable=self.web_research_state,
            bg=COLORS["surface"],
            fg=COLORS["subtle"],
            font=self._font(8),
            wraplength=195,
            justify="left",
        ).pack(anchor="w", pady=(5, 0))
        tk.Label(
            context,
            text="Выключено по умолчанию. При включении модель может ответить без "
                 "подтверждённых локальных материалов.",
            bg=COLORS["surface"],
            fg=COLORS["subtle"],
            font=self._font(8),
            wraplength=195,
            justify="left",
        ).pack(anchor="w", pady=(6, 0))

        tk.Label(
            context,
            text="ИСТОЧНИКИ",
            bg=COLORS["surface"],
            fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w", pady=(18, 5))
        tk.Label(
            context,
            text="Ссылки из ответа показываются под сообщением. Открываются только HTTPS-адреса.",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=self._font(8),
            wraplength=195,
            justify="left",
        ).pack(anchor="w")

        composer = self._card(outer, padding=12)
        composer.pack(fill="x", pady=(12, 0))
        composer.grid_columnconfigure(0, weight=1)
        self.input = tk.Text(
            composer,
            height=3,
            wrap="word",
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            padx=13,
            pady=10,
            font=self._font(10),
            borderwidth=0,
            highlightthickness=0,
        )
        self.input.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.input.bind("<Control-Return>", self._send_from_event)
        self.input.bind("<Control-KP_Enter>", self._send_from_event)
        controls = tk.Frame(composer, bg=COLORS["surface"])
        controls.grid(row=0, column=1, sticky="se")
        self.send_button = self._action_button(
            controls, "ОТПРАВИТЬ  ↑", self.send, primary=True
        )
        self.send_button.pack(anchor="e")
        tk.Label(
            controls,
            text="Ctrl + Enter",
            bg=COLORS["surface"],
            fg=COLORS["subtle"],
            font=self._font(7),
        ).pack(anchor="e", pady=(5, 0))

        self._append(
            "assistant",
            "Jarvis готов к диалогу через локальный API. История этого окна пока "
            "не сохраняется после закрытия приложения.",
        )

    def _context_value(self, parent: Any, label: str, value: Any) -> None:
        tk = self.tk
        row = tk.Frame(parent, bg=COLORS["surface"])
        row.pack(fill="x", pady=(12, 0))
        tk.Label(
            row, text=label.upper(), bg=COLORS["surface"],
            fg=COLORS["subtle"], font=self._font(7, "bold"),
        ).pack(anchor="w")
        text = value if isinstance(value, str) else value.get()
        variable = value if isinstance(value, str) else None
        if variable is None:
            tk.Label(
                row, textvariable=value, bg=COLORS["surface"],
                fg=COLORS["text"], font=self._font(9, "bold"),
                wraplength=195, justify="left",
            ).pack(anchor="w", pady=(3, 0))
        else:
            tk.Label(
                row, text=text, bg=COLORS["surface"],
                fg=COLORS["text"], font=self._font(9, "bold"),
                wraplength=195, justify="left",
            ).pack(anchor="w", pady=(3, 0))

    def _submit_api_action(
        self,
        action: str,
        endpoint: str,
        payload: dict[str, Any],
        *,
        timeout: float = 120.0,
    ) -> None:
        if self.closing:
            return
        if self.request_in_progress or self.tool_action_in_progress:
            self.global_status_var.set("Сначала заверши текущую операцию Jarvis")
            return
        if not self.api_connected:
            self.global_status_var.set("Локальный API недоступен")
            return

        self.tool_action_in_progress = True
        self.global_status_var.set("Jarvis выполняет: " + action)

        def execute() -> dict[str, Any]:
            endpoint_url = self.api_base_url.rstrip("/") + endpoint
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if self.api_key:
                headers["Authorization"] = "Bearer " + self.api_key
            request = urllib.request.Request(
                endpoint_url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    raw = response.read(2_000_001)
                    if len(raw) > 2_000_000:
                        raise RuntimeError("Ответ API превышает допустимый размер")
                    data = json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as error:
                try:
                    details = json.loads(error.read().decode("utf-8", errors="replace"))
                    message = details.get("error", {}).get("message", "Ошибка локального API")
                except (ValueError, AttributeError):
                    message = "Локальный API вернул HTTP " + str(error.code)
                raise RuntimeError(str(message)) from error
            except urllib.error.URLError as error:
                raise RuntimeError("Не удалось подключиться к локальному API: " + str(error.reason)) from error
            if not isinstance(data, dict):
                raise RuntimeError("Локальный API вернул некорректный ответ")
            return {"action": action, "data": data}

        future = self.executor.submit(execute)
        future.add_done_callback(self._queue_tool_result)

    def _queue_tool_result(self, future: Future[dict[str, Any]]) -> None:
        try:
            self.events.put(("tool_success", future.result()))
        except Exception as error:
            self.events.put(("tool_failure", {"error": str(error)[:700]}))

    def _build_browser_page(self, parent: Any) -> None:
        tk = self.tk
        outer = tk.Frame(parent, bg=COLORS["background"])
        outer.pack(fill="both", expand=True, padx=30, pady=(14, 24))
        self._page_heading(
            outer,
            "Браузер Jarvis",
            "Ищи по подключённым источникам, читай содержимое публичных HTTPS-страниц и открывай полный сайт в браузере Windows.",
        )

        controls = self._card(outer, padding=16)
        controls.pack(fill="x", pady=(8, 12))
        tk.Label(
            controls,
            text="ПОИСК В ИНТЕРНЕТЕ",
            bg=COLORS["surface"],
            fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w")
        search_row = tk.Frame(controls, bg=COLORS["surface"])
        search_row.pack(fill="x", pady=(7, 10))
        self.browser_query_entry = tk.Entry(
            search_row,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            font=self._font(10),
        )
        self.browser_query_entry.pack(side="left", fill="x", expand=True, ipady=8)
        self.browser_query_entry.bind("<Return>", lambda _event: self._browser_search())
        self._action_button(
            search_row, "Найти", self._browser_search, primary=True
        ).pack(side="left", padx=(8, 0))

        tk.Label(
            controls,
            text="АДРЕС СТРАНИЦЫ · HTTPS",
            bg=COLORS["surface"],
            fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w")
        address_row = tk.Frame(controls, bg=COLORS["surface"])
        address_row.pack(fill="x", pady=(7, 0))
        self.browser_url_entry = tk.Entry(
            address_row,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            font=self._font(9),
        )
        self.browser_url_entry.pack(side="left", fill="x", expand=True, ipady=8)
        self.browser_url_entry.bind("<Return>", lambda _event: self._browser_open_url())
        self._action_button(
            address_row, "Прочитать", self._browser_open_url
        ).pack(side="left", padx=(8, 0))
        self.browser_status_var = tk.StringVar(
            value="Поиск требует включённого веб-исследования. Прямое чтение HTTPS-страниц доступно отдельно."
        )
        tk.Label(
            controls,
            textvariable=self.browser_status_var,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=self._font(8),
            wraplength=950,
            justify="left",
        ).pack(anchor="w", pady=(10, 0))

        body = tk.Frame(outer, bg=COLORS["background"])
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=2, minsize=250)
        body.grid_columnconfigure(1, weight=5)
        body.grid_rowconfigure(0, weight=1)

        results_panel = self._card(body, padding=14)
        results_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        tk.Label(
            results_panel,
            text="РЕЗУЛЬТАТЫ ПОИСКА",
            bg=COLORS["surface"],
            fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w")
        self.browser_results_list = tk.Listbox(
            results_panel,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            selectbackground=COLORS["accent_dark"],
            selectforeground="#FFFFFF",
            relief="flat",
            highlightthickness=0,
            font=self._font(9),
            activestyle="none",
        )
        self.browser_results_list.pack(fill="both", expand=True, pady=(9, 8))
        self.browser_results_list.bind(
            "<Double-Button-1>", lambda _event: self._browser_open_selected()
        )
        self._action_button(
            results_panel,
            "Прочитать выбранную страницу",
            self._browser_open_selected,
            primary=True,
        ).pack(fill="x")
        self._action_button(
            results_panel,
            "Обновить поиск",
            self._browser_search,
        ).pack(fill="x", pady=(7, 0))

        reader = self._card(body, padding=14)
        reader.grid(row=0, column=1, sticky="nsew")
        self.browser_page_meta_var = tk.StringVar(value="Публичная страница не открыта")
        tk.Label(
            reader,
            textvariable=self.browser_page_meta_var,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=self._font(8),
            wraplength=800,
            justify="left",
        ).pack(anchor="w", pady=(0, 8))
        self.browser_page_text = tk.Text(
            reader,
            wrap="word",
            state="disabled",
            bg="#0A111C",
            fg=COLORS["text"],
            relief="flat",
            padx=14,
            pady=12,
            font=self._font(9),
        )
        self.browser_page_text.pack(fill="both", expand=True)
        self._action_button(
            reader,
            "Открыть полный сайт во внешнем браузере",
            self._browser_open_external,
        ).pack(anchor="w", pady=(8, 0))

    def _browser_search(self) -> None:
        query = self.browser_query_entry.get().strip()
        if not query:
            self.browser_status_var.set("Введи поисковый запрос.")
            return
        self.browser_status_var.set("Выполняется поиск по подключённым источникам…")
        self._submit_api_action(
            "Поиск браузера",
            "/api/v1/browser/search",
            {"query": query, "limit": 8},
            timeout=45.0,
        )

    def _browser_open_url(self) -> None:
        value = self.browser_url_entry.get().strip()
        if not value:
            self.browser_status_var.set("Введи HTTPS-адрес страницы.")
            return
        if not value.lower().startswith("https://"):
            self.browser_status_var.set("Разрешены только полные HTTPS-адреса.")
            return
        self.browser_status_var.set("Загружается и проверяется публичная страница…")
        self._submit_api_action(
            "Чтение веб-страницы",
            "/api/v1/browser/open",
            {"url": value},
            timeout=30.0,
        )

    def _browser_open_selected(self) -> None:
        selected = self.browser_results_list.curselection()
        if not selected or selected[0] >= len(self.browser_results):
            self.browser_status_var.set("Сначала выбери результат поиска.")
            return
        item = self.browser_results[selected[0]]
        url = str(item.get("url") or "")
        if not url.startswith("https://"):
            self.browser_status_var.set("Результат не содержит допустимого HTTPS-адреса.")
            return
        self.browser_url_entry.delete(0, "end")
        self.browser_url_entry.insert(0, url)
        self._browser_open_url()

    def _browser_open_external(self) -> None:
        value = self.browser_url_entry.get().strip()
        parsed = urlsplit(value)
        if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username or parsed.password:
            self.browser_status_var.set("Внешнее открытие разрешено только для HTTPS-ссылок.")
            return
        try:
            opened = webbrowser.open(value, new=2)
        except Exception as error:
            self.browser_status_var.set("Не удалось запустить браузер Windows: " + str(error)[:250])
            return
        self.browser_status_var.set(
            "Ссылка передана браузеру Windows." if opened
            else "Windows не подтвердил запуск браузера по умолчанию."
        )

    def _build_memory_page(self, parent: Any) -> None:
        tk = self.tk
        outer = tk.Frame(parent, bg=COLORS["background"])
        outer.pack(fill="both", expand=True, padx=30, pady=(14, 24))
        self._page_heading(
            outer,
            "Память Jarvis",
            "Только подтверждённые записи. Диалоги не сохраняются автоматически, а каждую запись можно посмотреть, экспортировать или удалить.",
        )

        body = tk.Frame(outer, bg=COLORS["background"])
        body.pack(fill="both", expand=True, pady=(14, 0))
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        editor = self._card(body, padding=18)
        editor.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        tk.Label(
            editor, text="НОВАЯ ЗАПИСЬ",
            bg=COLORS["surface"], fg=COLORS["subtle"], font=self._font(8, "bold")
        ).pack(anchor="w")
        tk.Label(
            editor, text="Что Jarvis должен помнить?",
            bg=COLORS["surface"], fg=COLORS["text"], font=self._font(12, "bold")
        ).pack(anchor="w", pady=(8, 5))
        self.memory_content = tk.Text(
            editor, height=8, wrap="word", bg=COLORS["surface_alt"],
            fg=COLORS["text"], insertbackground=COLORS["text"],
            relief="flat", padx=12, pady=10, font=self._font(10),
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        self.memory_content.pack(fill="x")
        fields = tk.Frame(editor, bg=COLORS["surface"])
        fields.pack(fill="x", pady=(12, 0))
        fields.grid_columnconfigure(1, weight=1)
        tk.Label(fields, text="Категория", bg=COLORS["surface"], fg=COLORS["muted"], font=self._font(9)).grid(row=0,column=0,sticky="w",pady=4)
        self.memory_category_entry = tk.Entry(fields,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(9))
        self.memory_category_entry.insert(0,"general")
        self.memory_category_entry.grid(row=0,column=1,sticky="ew",padx=(10,0),ipady=6)
        tk.Label(fields, text="Теги через запятую", bg=COLORS["surface"], fg=COLORS["muted"], font=self._font(9)).grid(row=1,column=0,sticky="w",pady=4)
        self.memory_tags_entry = tk.Entry(fields,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(9))
        self.memory_tags_entry.grid(row=1,column=1,sticky="ew",padx=(10,0),ipady=6)
        controls = tk.Frame(editor, bg=COLORS["surface"])
        controls.pack(fill="x", pady=(14, 0))
        self._action_button(controls,"Сохранить подтверждённую запись",self._save_memory,primary=True).pack(side="left")
        self._action_button(controls,"Экспортировать JSON",lambda:self._submit_api_action("Экспорт памяти","/api/v1/memory/export",{})).pack(side="left",padx=(8,0))
        self.memory_status_var = tk.StringVar(value="Ожидает подключения к API")
        tk.Label(editor,textvariable=self.memory_status_var,bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(9),wraplength=620,justify="left").pack(anchor="w",pady=(12,0))

        listing = self._card(body, padding=16)
        listing.grid(row=0, column=1, sticky="nsew")
        tk.Label(listing,text="СОХРАНЁННЫЕ ЗАПИСИ",bg=COLORS["surface"],fg=COLORS["subtle"],font=self._font(8,"bold")).pack(anchor="w")
        bar = tk.Frame(listing,bg=COLORS["surface"])
        bar.pack(fill="x",pady=(9,8))
        self._action_button(bar,"Обновить",self._refresh_memory).pack(side="left")
        self._action_button(bar,"Удалить выбранную",self._forget_selected_memory).pack(side="left",padx=(7,0))
        list_frame=tk.Frame(listing,bg=COLORS["surface"])
        list_frame.pack(fill="both",expand=True)
        self.memory_listbox=tk.Listbox(
            list_frame, bg=COLORS["surface_alt"], fg=COLORS["text"],
            selectbackground=COLORS["accent_dark"], selectforeground="#FFFFFF",
            relief="flat", highlightthickness=0, font=self._font(9),
            activestyle="none",
        )
        scroll=tk.Scrollbar(list_frame,command=self.memory_listbox.yview)
        self.memory_listbox.configure(yscrollcommand=scroll.set)
        self.memory_listbox.pack(side="left",fill="both",expand=True)
        scroll.pack(side="right",fill="y")
        self.memory_detail=tk.Text(listing,height=6,wrap="word",state="disabled",bg=COLORS["surface_alt"],fg=COLORS["muted"],relief="flat",padx=9,pady=8,font=self._font(9))
        self.memory_detail.pack(fill="x",pady=(10,0))
        self.memory_listbox.bind("<<ListboxSelect>>",self._show_selected_memory)

    def _refresh_memory(self) -> None:
        if not self.memory_available:
            self.memory_status_var.set("Память недоступна: проверь настройки локального API")
            return
        self._submit_api_action("Загрузка памяти","/api/v1/memory/list",{"limit":500})

    def _save_memory(self) -> None:
        content=self.memory_content.get("1.0","end").strip()
        category=self.memory_category_entry.get().strip() or "general"
        tags=[item.strip() for item in self.memory_tags_entry.get().split(",") if item.strip()]
        if not content:
            self.memory_status_var.set("Введите текст записи")
            return
        from tkinter import messagebox
        if not messagebox.askyesno(
            "Подтвердить сохранение",
            "Сохранить эту запись в постоянную память Jarvis?\n\n"
            "Она останется на этом компьютере до истечения срока или удаления. "
            "Не сохраняйте пароли, ключи и секреты.",
            parent=self.root,
        ):
            return
        self._submit_api_action(
            "Сохранение памяти",
            "/api/v1/memory/remember",
            {"content":content,"category":category,"tags":tags,"confirmed":True},
        )

    def _show_selected_memory(self, _event: Any = None) -> None:
        if not hasattr(self,"memory_listbox"):
            return
        selected=self.memory_listbox.curselection()
        if not selected or selected[0]>=len(self.memory_entries):
            return
        item=self.memory_entries[selected[0]]
        self.memory_detail.configure(state="normal")
        self.memory_detail.delete("1.0","end")
        self.memory_detail.insert("end",item["content"])
        self.memory_detail.configure(state="disabled")

    def _forget_selected_memory(self) -> None:
        selected=self.memory_listbox.curselection()
        if not selected or selected[0]>=len(self.memory_entries):
            self.memory_status_var.set("Сначала выберите запись")
            return
        item=self.memory_entries[selected[0]]
        from tkinter import messagebox
        if not messagebox.askyesno("Удалить запись?","Удалить эту запись из постоянной памяти?",parent=self.root):
            return
        self._submit_api_action(
            "Удаление записи памяти",
            "/api/v1/memory/forget",
            {"memory_id":item["id"]},
        )

    def _build_files_page(self, parent: Any) -> None:
        tk=self.tk
        outer=tk.Frame(parent,bg=COLORS["background"])
        outer.pack(fill="both",expand=True,padx=30,pady=(14,24))
        self._page_heading(
            outer,
            "Файлы и проекты",
            "Личная библиотека документов и отдельная папка проектов Jarvis. Источники индексируются отдельно от обучения модели.",
        )
        body=tk.Frame(outer,bg=COLORS["background"])
        body.pack(fill="both",expand=True,pady=(14,0))
        body.grid_columnconfigure(0,weight=1)
        body.grid_columnconfigure(1,weight=1)
        body.grid_rowconfigure(0,weight=1)

        library=self._card(body,padding=15)
        library.grid(row=0,column=0,sticky="nsew",padx=(0,8))
        tk.Label(library,text="БИБЛИОТЕКА ДОКУМЕНТОВ",bg=COLORS["surface"],fg=COLORS["subtle"],font=self._font(8,"bold")).pack(anchor="w")
        tk.Label(library,text="Добавить текстовый документ",bg=COLORS["surface"],fg=COLORS["text"],font=self._font(11,"bold")).pack(anchor="w",pady=(7,5))
        tk.Label(library,text="Название · ссылка на источник · основание хранения · лицензия",bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(8)).pack(anchor="w",pady=(0,5))
        fields=tk.Frame(library,bg=COLORS["surface"])
        fields.pack(fill="x")
        for column in range(2):
            fields.grid_columnconfigure(column,weight=1)
        self.library_title_entry=tk.Entry(fields,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(9))
        self.library_title_entry.grid(row=0,column=0,sticky="ew",padx=(0,5),ipady=6)
        self.library_source_entry=tk.Entry(fields,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(9))
        self.library_source_entry.grid(row=0,column=1,sticky="ew",padx=(5,0),ipady=6)
        self.library_rights_entry=tk.Entry(fields,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(9))
        self.library_rights_entry.grid(row=1,column=0,sticky="ew",padx=(0,5),pady=(6,0),ipady=6)
        self.library_license_entry=tk.Entry(fields,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(9))
        self.library_license_entry.grid(row=1,column=1,sticky="ew",padx=(5,0),pady=(6,0),ipady=6)
        self.library_content=tk.Text(library,height=7,wrap="word",bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",padx=9,pady=8,font=self._font(9))
        self.library_content.pack(fill="x",pady=(8,0))
        library_controls=tk.Frame(library,bg=COLORS["surface"])
        library_controls.pack(fill="x",pady=(8,0))
        self._action_button(library_controls,"Добавить документ",self._add_library_document,primary=True).pack(side="left")
        self._action_button(library_controls,"Обновить список",self._refresh_library).pack(side="left",padx=(7,0))
        self._action_button(library_controls,"Удалить выбранный",self._delete_selected_library_document).pack(side="left",padx=(7,0))
        tk.Label(library,text="Относительный путь в настроенной папке Documents",bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(8)).pack(anchor="w",pady=(10,3))
        self.library_import_entry=tk.Entry(library,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(9))
        self.library_import_entry.pack(fill="x",ipady=6)
        self._action_button(library,"Импортировать UTF-8 файл из Documents",self._import_library_file).pack(anchor="w",pady=(6,0))
        tk.Label(library,text="Поиск по личной библиотеке",bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(8)).pack(anchor="w",pady=(10,3))
        self.library_search_entry=tk.Entry(library,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(9))
        self.library_search_entry.pack(fill="x",ipady=6)
        self._action_button(library,"Найти документы",self._search_library).pack(anchor="w",pady=(6,0))
        self.library_listbox=tk.Listbox(library,bg=COLORS["surface_alt"],fg=COLORS["text"],selectbackground=COLORS["accent_dark"],selectforeground="#FFFFFF",relief="flat",highlightthickness=0,font=self._font(9),activestyle="none",height=6)
        self.library_listbox.pack(fill="both",expand=True,pady=(8,0))
        self.library_listbox.bind("<<ListboxSelect>>",self._show_selected_library_item)
        self.library_status_var=tk.StringVar(value="Ожидает подключения к API")
        tk.Label(library,textvariable=self.library_status_var,bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(8),wraplength=520,justify="left").pack(anchor="w",pady=(8,0))

        workspace=self._card(body,padding=15)
        workspace.grid(row=0,column=1,sticky="nsew",padx=(8,0))
        tk.Label(workspace,text="РАБОЧАЯ ПАПКА ПРОЕКТОВ",bg=COLORS["surface"],fg=COLORS["subtle"],font=self._font(8,"bold")).pack(anchor="w")
        tk.Label(workspace,text="Только файлы внутри JarvisWorkspace",bg=COLORS["surface"],fg=COLORS["text"],font=self._font(11,"bold")).pack(anchor="w",pady=(7,5))
        filebar=tk.Frame(workspace,bg=COLORS["surface"])
        filebar.pack(fill="x")
        self._action_button(filebar,"Обновить файлы",self._refresh_workspace).pack(side="left")
        self._action_button(filebar,"Открыть путь",self._read_workspace_file).pack(side="left",padx=(7,0))
        tk.Label(workspace,text="Относительный путь внутри JarvisWorkspace",bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(8)).pack(anchor="w",pady=(8,3))
        self.workspace_path_entry=tk.Entry(workspace,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=("Consolas",9))
        self.workspace_path_entry.pack(fill="x",ipady=6)
        self.workspace_file_list=tk.Listbox(workspace,bg=COLORS["surface_alt"],fg=COLORS["text"],selectbackground=COLORS["accent_dark"],selectforeground="#FFFFFF",relief="flat",highlightthickness=0,font=("Consolas",8),activestyle="none",height=6)
        self.workspace_file_list.pack(fill="x",pady=(8,0))
        self.workspace_file_list.bind("<<ListboxSelect>>",self._select_workspace_file)
        self.workspace_editor=tk.Text(workspace,wrap="none",bg="#0A111C",fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",padx=10,pady=8,font=("Consolas",9),height=15)
        self.workspace_editor.pack(fill="both",expand=True,pady=(8,0))
        workspace_controls=tk.Frame(workspace,bg=COLORS["surface"])
        workspace_controls.pack(fill="x",pady=(8,0))
        self._action_button(workspace_controls,"Предпросмотр и сохранение",self._preview_workspace_write,primary=True).pack(side="left")
        self.workspace_status_var=tk.StringVar(value="Изменения не применяются без подтверждения")
        tk.Label(workspace,textvariable=self.workspace_status_var,bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(8),wraplength=520,justify="left").pack(anchor="w",pady=(7,0))

    def _add_library_document(self) -> None:
        title=self.library_title_entry.get().strip()
        source_ref=self.library_source_entry.get().strip()
        rights=self.library_rights_entry.get().strip()
        content=self.library_content.get("1.0","end").strip()
        license_name=self.library_license_entry.get().strip()
        if not title or not source_ref or not rights or not content:
            self.library_status_var.set("Заполните название, источник, основание и текст документа")
            return
        from tkinter import messagebox
        if not messagebox.askyesno(
            "Подтвердить индексацию",
            "Добавить документ в личную библиотеку Jarvis для поиска?\n"
            "Он не попадёт в обучающие данные. Убедитесь, что у вас есть основание "
            "для локального хранения и обработки этого текста.",
            parent=self.root,
        ):
            return
        self._submit_api_action(
            "Добавление документа",
            "/api/v1/library/add",
            {
                "title":title,"content":content,"source_ref":source_ref,
                "rights_basis":rights,"license":license_name or None,
                "approved_for_retrieval":True,
            },
        )

    def _import_library_file(self) -> None:
        relative=self.library_import_entry.get().strip()
        rights=self.library_rights_entry.get().strip()
        license_name=self.library_license_entry.get().strip()
        if not relative or not rights:
            self.library_status_var.set("Укажите относительный путь и основание для хранения")
            return
        from tkinter import messagebox
        if not messagebox.askyesno(
            "Импортировать документ?",
            "Импортировать файл из настроенной папки Documents?\n"
            "Разрешены только UTF-8 текстовые форматы. PDF и Office пока не поддерживаются.",
            parent=self.root,
        ):
            return
        self._submit_api_action(
            "Импорт документа",
            "/api/v1/library/import",
            {
                "path":relative,"rights_basis":rights,
                "license":license_name or None,
                "approved_for_retrieval":True,
            },
        )

    def _delete_selected_library_document(self) -> None:
        selected=self.library_listbox.curselection()
        if not selected or selected[0]>=len(self.library_results):
            self.library_status_var.set("Сначала выберите документ")
            return
        item=self.library_results[selected[0]]
        from tkinter import messagebox
        if not messagebox.askyesno(
            "Удалить документ?",
            "Удалить этот документ из личной библиотеки Jarvis? Обучающие данные не затрагиваются.",
            parent=self.root,
        ):
            return
        self._submit_api_action(
            "Удаление документа",
            "/api/v1/library/delete",
            {"document_id":item["id"]},
        )

    def _refresh_library(self) -> None:
        if not self.library_available:
            self.library_status_var.set("Библиотека недоступна в текущем API")
            return
        self._submit_api_action("Загрузка библиотеки","/api/v1/library/list",{"limit":500})

    def _search_library(self) -> None:
        query=self.library_search_entry.get().strip()
        if not query or query=="Поиск по документам":
            self.library_status_var.set("Введите поисковый запрос")
            return
        self._submit_api_action("Поиск по библиотеке","/api/v1/library/search",{"query":query,"limit":10})

    def _show_selected_library_item(self, _event: Any = None) -> None:
        selected=self.library_listbox.curselection()
        if not selected or selected[0]>=len(self.library_results):
            return
        item=self.library_results[selected[0]]
        self._submit_api_action(
            "Открытие документа","/api/v1/library/get",{"document_id":item["id"]}
        )

    def _refresh_workspace(self) -> None:
        if not self.workspace_available:
            self.workspace_status_var.set("Рабочая папка недоступна в текущем API")
            return
        self._submit_api_action("Список файлов проекта","/api/v1/workspace/list",{"limit":500})

    def _select_workspace_file(self, _event: Any = None) -> None:
        selected=self.workspace_file_list.curselection()
        if selected and selected[0]<len(self.workspace_files):
            self.workspace_path_entry.delete(0,"end")
            self.workspace_path_entry.insert(0,self.workspace_files[selected[0]]["path"])

    def _read_workspace_file(self) -> None:
        path=self.workspace_path_entry.get().strip()
        if not path:
            self.workspace_status_var.set("Выберите файл проекта")
            return
        self._submit_api_action("Чтение файла проекта","/api/v1/workspace/read",{"path":path})

    def _preview_workspace_write(self) -> None:
        path=self.workspace_path_entry.get().strip()
        content=self.workspace_editor.get("1.0","end-1c")
        if not path:
            self.workspace_status_var.set("Укажите путь внутри рабочей папки")
            return
        self._submit_api_action(
            "Предпросмотр изменения",
            "/api/v1/workspace/preview-write",
            {"path":path,"content":content},
        )

    def _run_workspace_write_confirmation(self, preview: dict[str, Any]) -> None:
        if not preview.get("changed"):
            self.workspace_status_var.set("Файл не изменён")
            return
        from tkinter import messagebox
        diff=str(preview.get("diff") or "(нет текстового diff)")
        short_diff=diff[:6000]
        if len(diff)>6000:
            short_diff += "\n… diff обрезан в окне подтверждения"
        approved=messagebox.askyesno(
            "Подтвердить запись файла",
            "Jarvis собирается изменить:\n"+str(preview.get("path"))+
            "\n\nПроверьте diff:\n"+short_diff+
            "\n\nЗаписать эти изменения в рабочую папку?",
            parent=self.root,
        )
        if not approved:
            self.workspace_status_var.set("Изменения отменены")
            return
        payload={
            "path":preview["path"],
            "content":self.workspace_editor.get("1.0","end-1c"),
            "confirmed":True,
        }
        if preview.get("exists"):
            payload["expected_sha256"]=preview.get("current_sha256")
        self._submit_api_action("Запись файла проекта","/api/v1/workspace/write",payload)

    def _build_pc_page(self, parent: Any) -> None:
        tk=self.tk
        outer=tk.Frame(parent,bg=COLORS["background"])
        outer.pack(fill="both",expand=True,padx=30,pady=(14,24))
        self._page_heading(
            outer,
            "Агент программирования",
            "Планирование задачи, предложение патча, ревью и применение только после твоего подтверждения.",
        )

        agent_panel=self._card(outer,padding=18)
        agent_panel.pack(fill="both",expand=True,pady=(14,0))
        tk.Label(
            agent_panel,
            text="ЛОКАЛЬНЫЙ АГЕНТ · БЕЗ ВНЕШНЕЙ МОДЕЛИ",
            bg=COLORS["surface"],fg=COLORS["subtle"],font=self._font(8,"bold")
        ).pack(anchor="w")
        tk.Label(
            agent_panel,
            text=(                "Текущая модель может не справиться с большой задачей или вернуть "
                "неверный формат. В таком случае патч будет отклонён. Сейчас агент "
                "работает с небольшими файлами и не запускает код сам."
            ),
            bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(9),
            wraplength=950,justify="left",
        ).pack(anchor="w",pady=(7,9))
        self.coding_task=tk.Text(
            agent_panel,height=3,wrap="word",bg=COLORS["surface_alt"],
            fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",
            padx=10,pady=8,font=self._font(9),
        )
        self.coding_task.pack(fill="x")
        coding_actions=tk.Frame(agent_panel,bg=COLORS["surface"])
        coding_actions.pack(anchor="w",pady=(8,0))
        self._action_button(
            coding_actions,"1 · Составить план",self._coding_plan,primary=True
        ).pack(side="left")
        self._action_button(
            coding_actions,"2 · Предложить патч",self._coding_propose
        ).pack(side="left",padx=(7,0))
        self._action_button(
            coding_actions,"3 · Проверить патч",self._coding_review
        ).pack(side="left",padx=(7,0))
        self._action_button(
            coding_actions,"4 · Применить с подтверждением",self._coding_apply
        ).pack(side="left",padx=(7,0))
        self.coding_status_var=tk.StringVar(value="Сначала опиши небольшую задачу")
        tk.Label(
            agent_panel,textvariable=self.coding_status_var,bg=COLORS["surface"],
            fg=COLORS["muted"],font=self._font(9),wraplength=950,justify="left"
        ).pack(anchor="w",pady=(8,0))
        self.coding_output=tk.Text(
            agent_panel,height=11,wrap="word",state="disabled",
            bg="#0A111C",fg=COLORS["text"],relief="flat",
            padx=10,pady=8,font=("Consolas",8),
        )
        self.coding_output.pack(fill="both",expand=True,pady=(8,0))

        divider=tk.Frame(outer,bg=COLORS["border"],height=1)
        divider.pack(fill="x",pady=(14,10))
        tk.Label(
            outer,text="РУЧНЫЕ ПРОВЕРКИ ПРОЕКТА",
            bg=COLORS["background"],fg=COLORS["subtle"],font=self._font(8,"bold")
        ).pack(anchor="w")
        panel=self._card(outer,padding=18)
        panel.pack(fill="x",pady=(8,0))
        tk.Label(
            panel,text="ПЕРЕД ЗАПУСКОМ",bg=COLORS["surface"],fg=COLORS["subtle"],
            font=self._font(8,"bold")
        ).pack(anchor="w")
        tk.Label(
            panel,
            text=(
                "Компиляция проверяет синтаксис. Pytest выполняет код проекта с "
                "правами текущего пользователя Windows. Это не изолированная "
                "песочница. Не запускай неизвестные проекты."
            ),
            bg=COLORS["surface"],fg=COLORS["text"],font=self._font(9),
            wraplength=950,justify="left",
        ).pack(anchor="w",pady=(7,10))
        actions=tk.Frame(panel,bg=COLORS["surface"])
        actions.pack(anchor="w")
        self._action_button(
            actions,"Проверить синтаксис Python",
            lambda:self._run_workspace_check("python-compileall"),primary=True
        ).pack(side="left")
        self._action_button(
            actions,"Анализ проекта",self._inspect_project
        ).pack(side="left",padx=(8,0))
        self._action_button(
            actions,"Запустить pytest",
            lambda:self._run_workspace_check("python-pytest")
        ).pack(side="left",padx=(8,0))
        self.pc_status_var=tk.StringVar(value="Ожидает команды пользователя")
        tk.Label(
            panel,textvariable=self.pc_status_var,bg=COLORS["surface"],
            fg=COLORS["muted"],font=self._font(9)
        ).pack(anchor="w",pady=(10,0))
        self.pc_output=tk.Text(
            outer,height=9,wrap="word",state="disabled",
            bg="#0A111C",fg=COLORS["text"],relief="flat",
            padx=12,pady=10,font=("Consolas",9),
        )
        self.pc_output.pack(fill="both",expand=True,pady=(10,0))

    def _set_coding_output(self, value: str) -> None:
        self.coding_output.configure(state="normal")
        self.coding_output.delete("1.0", "end")
        self.coding_output.insert("end", value[:16_000])
        self.coding_output.configure(state="disabled")

    def _coding_plan(self) -> None:
        task=self.coding_task.get("1.0","end").strip()
        if not task:
            self.coding_status_var.set("Опиши небольшую задачу для агента")
            return
        if not self.coding_agent_available:
            self.coding_status_var.set("Агент кодирования не подключён к локальному API")
            return
        self.coding_session_id=None
        self.coding_proposal=None
        self.coding_review_passed=False
        self._submit_api_action(
            "Планирование задачи",
            "/api/v1/coding/plan",
            {"task":task},
            timeout=180.0,
        )

    def _coding_propose(self) -> None:
        if not self.coding_session_id:
            self.coding_status_var.set("Сначала составь план")
            return
        self.coding_proposal=None
        self.coding_review_passed=False
        self._submit_api_action(
            "Предложение патча",
            "/api/v1/coding/propose",
            {"session_id":self.coding_session_id},
            timeout=180.0,
        )

    def _coding_review(self) -> None:
        if not self.coding_session_id or self.coding_proposal is None:
            self.coding_status_var.set("Сначала запроси предложение патча")
            return
        self._submit_api_action(
            "Проверка патча",
            "/api/v1/coding/review",
            {"session_id":self.coding_session_id},
            timeout=90.0,
        )

    def _coding_apply(self) -> None:
        if not self.coding_session_id or self.coding_proposal is None:
            self.coding_status_var.set("Нет подготовленного патча")
            return
        if not self.coding_review_passed:
            self.coding_status_var.set("Сначала выполни успешное ревью патча")
            return
        from tkinter import messagebox
        diff_blocks=[]
        for item in self.coding_proposal.get("changes",[]):
            diff_blocks.append(
                "ФАЙЛ: "+str(item.get("path"))+"\n"+str(item.get("diff") or "")
            )
        full_diff="\n\n"+"="*50+"\n\n".join(diff_blocks)
        if len(full_diff)>8_000:
            full_diff=full_diff[:8_000]+"\n… diff обрезан в окне подтверждения"
        if not messagebox.askyesno(
            "Подтвердить изменение проекта",
            "Применить этот проверенный набор изменений?\n\n"
            + full_diff + "\n\n"
            + "Проверка синтаксиса не гарантирует правильную работу программы. "
            + "После применения запусти проверку проекта.",
            parent=self.root,
        ):
            self.coding_status_var.set("Применение патча отменено")
            return
        self._submit_api_action(
            "Применение патча",
            "/api/v1/coding/apply",
            {"session_id":self.coding_session_id,"confirmed":True},
            timeout=90.0,
        )

    def _inspect_project(self) -> None:
        if not self.workspace_available:
            self.pc_status_var.set("Рабочая папка недоступна в текущем API")
            return
        self.pc_status_var.set("Анализ структуры и инструментов разработки…")
        self._submit_api_action(
            "Инспекция проекта",
            "/api/v1/workspace/inspect",
            {"probe_toolchains": True},
            timeout=60.0,
        )

    def _run_workspace_check(self, profile: str) -> None:
        if not self.workspace_available:
            self.pc_status_var.set("Рабочая папка не подключена")
            return
        from tkinter import messagebox
        if profile=="python-pytest":
            warning=(
                "Запустить pytest в рабочей папке?\n\n"
                "Тесты выполняют код проекта с правами текущего пользователя Windows. "
                "Рабочая папка не является песочницей. Запускайте только свой код."
            )
        else:
            warning="Запустить compileall? Он проверит синтаксис Python в рабочей папке."
        if not messagebox.askyesno("Подтверждение проверки",warning,parent=self.root):
            return
        self._submit_api_action(
            "Проверка проекта",
            "/api/v1/workspace/check",
            {"profile":profile,"confirmed":True,"timeout_seconds":120},
            timeout=135.0,
        )

    def _handle_tool_success(self, payload: dict[str, Any]) -> None:
        action=str(payload.get("action") or "")
        data=payload.get("data") if isinstance(payload.get("data"),dict) else {}
        if action=="Загрузка памяти":
            self.memory_entries=[item for item in data.get("entries",[]) if isinstance(item,dict)]
            self.memory_listbox.delete(0,"end")
            for item in self.memory_entries:
                preview=str(item.get("content") or "").replace("\n"," ")[:95]
                self.memory_listbox.insert("end","["+str(item.get("category") or "general")+"] "+preview)
            self.memory_status_var.set("Записей в памяти: "+str(len(self.memory_entries)))
        elif action=="Сохранение памяти":
            self.memory_content.delete("1.0","end")
            self.memory_status_var.set("Запись сохранена в локальную память")
            self._refresh_memory()
        elif action=="Удаление записи памяти":
            self.memory_status_var.set("Запись удалена")
            self.memory_detail.configure(state="normal")
            self.memory_detail.delete("1.0","end")
            self.memory_detail.configure(state="disabled")
            self._refresh_memory()
        elif action=="Экспорт памяти":
            from tkinter import filedialog, messagebox
            destination=filedialog.asksaveasfilename(
                parent=self.root,defaultextension=".json",
                filetypes=[("JSON","*.json")],initialfile="jarvis-memory-export.json",
            )
            if destination:
                try:
                    with open(destination,"w",encoding="utf-8") as target:
                        json.dump(data,target,ensure_ascii=False,indent=2)
                    self.memory_status_var.set("Экспорт сохранён: "+destination)
                except OSError as error:
                    messagebox.showerror("Ошибка экспорта",str(error),parent=self.root)
        elif action in {"Загрузка библиотеки","Поиск по библиотеке"}:
            raw=data.get("documents") if action=="Загрузка библиотеки" else data.get("results")
            self.library_results=[item for item in (raw or []) if isinstance(item,dict)]
            self.library_listbox.delete(0,"end")
            for item in self.library_results:
                title=str(item.get("title") or "Без названия")
                ref=str(item.get("source_ref") or "")
                self.library_listbox.insert("end",title+"  ·  "+ref[:50])
            self.library_status_var.set("Найдено документов: "+str(len(self.library_results)))
            if action=="Загрузка библиотеки" and self.current_page=="files":
                self._refresh_workspace()
        elif action=="Удаление документа":
            self.library_status_var.set("Документ удалён из библиотеки")
            self._refresh_library()
        elif action in {"Добавление документа","Импорт документа"}:
            item=data.get("document") if isinstance(data.get("document"),dict) else {}
            self.library_status_var.set("Документ добавлен: "+str(item.get("title") or "без названия"))
            self._refresh_library()
        elif action=="Открытие документа":
            item=data.get("document") if isinstance(data.get("document"),dict) else {}
            content=str(item.get("content") or "")
            from tkinter import Toplevel
            window=Toplevel(self.root)
            window.title(str(item.get("title") or "Документ Jarvis"))
            window.geometry("760x620")
            viewer=self.tk.Text(window,wrap="word",bg=COLORS["surface"],fg=COLORS["text"],relief="flat",padx=16,pady=14,font=self._font(10))
            viewer.pack(fill="both",expand=True)
            viewer.insert("end",content)
            viewer.configure(state="disabled")
            self.library_status_var.set("Открыт документ: "+str(item.get("title") or ""))
        elif action=="Список файлов проекта":
            self.workspace_files=[item for item in data.get("files",[]) if isinstance(item,dict)]
            self.workspace_file_list.delete(0,"end")
            for item in self.workspace_files:
                self.workspace_file_list.insert("end",str(item.get("path") or ""))
            self.workspace_status_var.set("Файлов в рабочей папке: "+str(len(self.workspace_files)))
        elif action=="Чтение файла проекта":
            content=str(data.get("content") or "")
            self.workspace_editor.delete("1.0","end")
            self.workspace_editor.insert("1.0",content)
            self.workspace_status_var.set("Файл открыт: "+str(data.get("path") or ""))
        elif action=="Предпросмотр изменения":
            self._run_workspace_write_confirmation(data)
        elif action=="Запись файла проекта":
            self.workspace_status_var.set("Файл записан. SHA-256: "+str(data.get("sha256") or ""))
            self._refresh_workspace()
        elif action=="Загрузка команд":
            self.custom_commands=[item for item in data.get("commands",[]) if isinstance(item,dict)]
            self.command_listbox.delete(0,"end")
            for item in self.custom_commands:
                state="" if item.get("enabled") else " · выключена"
                self.command_listbox.insert("end",str(item.get("name") or "Без названия")+state)
            self.command_status_var.set("Сохранённых команд: "+str(len(self.custom_commands)))
        elif action=="Сохранение команды":
            item=data.get("command") if isinstance(data.get("command"),dict) else {}
            self.selected_command_id=str(item.get("id") or "")
            self.command_status_var.set("Команда сохранена: "+str(item.get("name") or ""))
            self._refresh_custom_commands()
        elif action=="Удаление команды":
            self.selected_command_id=None
            self.command_status_var.set("Команда удалена")
            self._clear_custom_command_form()
            self._refresh_custom_commands()
        elif action=="Проверка распознавания команды":
            candidates=data.get("candidates",[])
            selected=data.get("selected_command")
            lines=["РЕЖИМ: "+str(data.get("selection_mode") or "неизвестен"),"Кандидатов рассмотрено: "+str(len(candidates)),""]
            if isinstance(selected,dict):
                lines.extend(["ВЫБРАНА КОМАНДА: "+str(selected.get("name") or ""),str(selected.get("description") or ""),""])
                self.command_status_var.set("Распознана команда: "+str(selected.get("name") or ""))
            else:
                lines.extend(["КОМАНДА НЕ ВЫБРАНА","Не найдено достаточно подходящей команды. Обычный запрос останется обычным запросом."])
                self.command_status_var.set("Фраза не привязана ни к одной команде")
            lines.append("КАНДИДАТЫ:")
            for index,item in enumerate(candidates,start=1):
                lines.extend([
                    str(index)+". "+str(item.get("name") or ""),
                    "   Совпадение слов: "+str(item.get("match_score",0)),
                    "   Примеры: "+", ".join(str(value) for value in item.get("examples",[])),
                    "",
                ])
            self.command_match_output.configure(state="normal")
            self.command_match_output.delete("1.0","end")
            self.command_match_output.insert("end","\n".join(lines))
            self.command_match_output.configure(state="disabled")
        elif action=="Планирование задачи":
            self.coding_session_id=str(data.get("session_id") or "")
            lines=[
                "ПЛАН: "+str(data.get("summary") or ""),
                "",
                "ШАГИ:",
            ]
            lines.extend(
                str(index)+". "+str(step)
                for index,step in enumerate(data.get("steps",[]),start=1)
            )
            lines.extend([
                "",
                "ФАЙЛЫ:",
                *["• "+str(path) for path in data.get("files",[])],
                "",
                "ПРОВЕРКИ:",
                *["• "+str(item) for item in data.get("checks",[])],
                "",
                "Следующий шаг: «Предложить патч».",
            ])
            self._set_coding_output("\n".join(lines))
            self.coding_status_var.set("План создан. Файлы пока не изменены.")
        elif action=="Предложение патча":
            self.coding_proposal=data
            changes=data.get("changes",[])
            blocks=[]
            for item in changes:
                blocks.append(
                    "ФАЙЛ: "+str(item.get("path"))+
                    "\nОПИСАНИЕ: "+str(item.get("summary") or "")+
                    "\n\n"+str(item.get("diff") or "(diff пуст)")
                )
            self._set_coding_output(("\n\n"+"="*50+"\n\n").join(blocks))
            self.coding_status_var.set("Патч подготовлен. Следующий шаг: ревью.")
        elif action=="Проверка патча":
            self.coding_review_passed=bool(data.get("apply_allowed"))
            files=data.get("files",[])
            blocks=[]
            for item in files:
                state="OK" if not item.get("issues") else "ОШИБКА"
                issues="\n".join(str(issue) for issue in item.get("issues",[]))
                blocks.append(
                    state+" · "+str(item.get("path"))+
                    "\n"+str(item.get("summary") or "")+
                    ("\n"+issues if issues else "\nСинтаксис проверен.")+
                    "\n\n"+str(item.get("diff") or "")
                )
            self._set_coding_output("\n\n".join(blocks))
            self.coding_status_var.set(
                "Патч готов к подтверждению" if data.get("apply_allowed")
                else "Патч отклонён. Изменения не применены."
            )
        elif action=="Применение патча":
            self._set_coding_output(
                "ПАТЧ ПРИМЕНЁН\n\n"+
                "\n".join(
                    str(item.get("path"))+" · SHA-256 "+str(item.get("sha256"))
                    for item in data.get("applied",[])
                )+
                "\n\nСледующий шаг: открыть «Файлы и проекты» и запустить проверку проекта."
            )
            self.coding_status_var.set("Патч применён после подтверждения пользователя")
            self.coding_proposal=None
            self.coding_review_passed=False
        elif action=="Инспекция проекта":
            projects=data.get("projects",[])
            tools=data.get("toolchains",[])
            checks=data.get("checks",[])
            lines=[
                "ОТЧЁТ АНАЛИЗА ПРОЕКТА",
                "Рабочая папка: "+str(data.get("workspace_root") or "."),
                "Просмотрено файлов: "+str(data.get("scanned_files",0))+
                    (" · сканирование ограничено" if data.get("truncated") else ""),
                "Чувствительные файлы пропущены: "+str(data.get("omitted_sensitive_files",0)),
                "Символические ссылки пропущены: "+str(data.get("skipped_symbolic_links",0)),
                "",
                "ОБНАРУЖЕННЫЕ ПРОЕКТЫ:",
            ]
            if projects:
                for item in projects:
                    details=item.get("details",{}) if isinstance(item.get("details"),dict) else {}
                    lines.append("• "+str(item.get("language"))+" · "+str(item.get("root")))
                    for key in ("package_name","targetFramework","targetFrameworks","assemblyName","dotnet_sdk_pin","python_build_backend"):
                        if details.get(key):
                            lines.append("  "+key+": "+str(details[key]))
                    for warning in details.get("manifest_parse_warnings",[]):
                        lines.append("  ПРЕДУПРЕЖДЕНИЕ: "+str(warning))
            else:
                lines.append("Тип проекта по известным манифестам не распознан.")
            lines.extend(["","ИНСТРУМЕНТЫ РАЗРАБОТКИ:"])
            for item in tools:
                state="установлен" if item.get("available") else "не найден"
                lines.append("• "+str(item.get("tool"))+": "+state+
                    (" · "+str(item.get("version")) if item.get("version") else ""))
            lines.extend(["","ВОЗМОЖНЫЕ ПРОВЕРКИ:"])
            for item in checks:
                if item.get("runner_supported"):
                    state="доступна" if item.get("available") else "недоступна"
                else:
                    state="обнаружена, но запуск ещё не подключён" if item.get("available") else "нет нужного инструмента"
                lines.append("• "+str(item.get("profile"))+": "+state)
                lines.append("  "+str(item.get("purpose") or ""))
            lines.extend(["","ГРАНИЦЫ ПРОВЕРКИ:"])
            lines.extend("• "+str(item) for item in data.get("limitations",[]))
            lines.append("")
            lines.append("Код проекта при анализе не запускался.")
            output="\n".join(lines)
            self.pc_output.configure(state="normal")
            self.pc_output.delete("1.0","end")
            self.pc_output.insert("end",output[:24000])
            self.pc_output.configure(state="disabled")
            self.pc_status_var.set("Анализ завершён · "+str(len(projects))+" проект(ов) · "+str(len(tools))+" проверка(и) среды")
        elif action=="Проверка проекта":
            self.pc_status_var.set(
                "ПРОЙДЕНО" if data.get("passed") else
                ("ПРЕРВАНО ПО ТАЙМАУТУ" if data.get("timed_out") else "ОШИБКА ПРОВЕРКИ")
            )
            output=(
                "ПРОФИЛЬ: "+str(data.get("profile"))+
                "\nКОД ВЫХОДА: "+str(data.get("return_code"))+
                "\nДЛИТЕЛЬНОСТЬ: "+str(data.get("duration_seconds"))+" сек.\n\n"+
                str(data.get("stdout") or "")+"\n"+str(data.get("stderr") or "")+
                "\n\n"+str(data.get("warning") or "")
            )
            self.pc_output.configure(state="normal")
            self.pc_output.delete("1.0","end")
            self.pc_output.insert("end",output)
            self.pc_output.configure(state="disabled")
        elif action=="Поиск браузера":
            self.browser_results = [
                item for item in data.get("results", []) if isinstance(item, dict)
            ]
            self.browser_results_list.delete(0, "end")
            for item in self.browser_results:
                title = str(item.get("title") or "Без названия")[:110]
                provider = str(item.get("provider") or "Источник")
                date = str(item.get("published_at") or item.get("revised_at") or "дата не указана")
                self.browser_results_list.insert("end", title + "\n" + provider + " · " + date)
            providers = ", ".join(str(value) for value in data.get("providers", [])) or "нет данных"
            errors = data.get("provider_errors", {})
            error_note = (
                " · ошибки провайдеров: " + ", ".join(str(key) + " (" + str(value) + ")" for key, value in errors.items())
                if isinstance(errors, dict) and errors else ""
            )
            self.browser_status_var.set(
                "Найдено результатов: " + str(len(self.browser_results))
                + " · провайдеры: " + providers + error_note
            )
        elif action=="Чтение веб-страницы":
            title = str(data.get("title") or "Веб-страница")
            url = str(data.get("url") or data.get("requested_url") or "")
            self.browser_url_entry.delete(0, "end")
            self.browser_url_entry.insert(0, url)
            date = str(data.get("published_at") or "дата публикации не определена")
            fetched = str(data.get("fetched_at") or "")
            meta = (
                title + "\n" + url + "\n" + date + " · получено: " + fetched
                + " · слов: " + str(data.get("word_count", 0))
                + (" · текст ограничен по размеру" if data.get("truncated") else "")
            )
            self.browser_page_meta_var.set(meta[:2_000])
            body = str(data.get("description") or "")
            body += ("\n\n" if body else "") + str(data.get("text") or "")
            self.browser_page_text.configure(state="normal")
            self.browser_page_text.delete("1.0", "end")
            self.browser_page_text.insert("end", body[:38_000])
            self.browser_page_text.configure(state="disabled")
            self.browser_status_var.set("Страница прочитана. Скрипты не запускались, файлы не скачивались.")
        elif action=="Загрузка каталога возможностей":
            self.capabilities=[
                item for item in data.get("capabilities",[]) if isinstance(item,dict)
            ]
            available=int(data.get("available_count",0))
            total=int(data.get("total",len(self.capabilities)))
            self.capability_count_var.set(
                str(available)+" доступны · "+str(max(0,total-available))+" не подключены · всего "+str(total)
            )
            self._render_capabilities()
        self.global_status_var.set("Операция завершена: "+action)

    def _handle_tool_failure(self, payload: dict[str, Any]) -> None:
        error=str(payload.get("error") or "Неизвестная ошибка")
        for key in ("memory_status_var","library_status_var","workspace_status_var","pc_status_var","coding_status_var","command_status_var","browser_status_var"):
            value=getattr(self,key,None)
            if value is not None:
                value.set(error[:450])
        self.global_status_var.set("Ошибка операции Jarvis: "+error[:180])

    def _build_commands_page(self, parent: Any) -> None:
        tk=self.tk
        outer=tk.Frame(parent,bg=COLORS["background"])
        outer.pack(fill="both",expand=True,padx=30,pady=(14,24))
        self._page_heading(
            outer,
            "Мои команды",
            "Создавай свои сценарии обычным языком. Jarvis ищет похожие примеры, а локальная модель выбирает подходящую команду по смыслу.",
        )
        body=tk.Frame(outer,bg=COLORS["background"])
        body.pack(fill="both",expand=True,pady=(14,0))
        body.grid_columnconfigure(0,weight=3)
        body.grid_columnconfigure(1,weight=2)
        body.grid_rowconfigure(0,weight=1)

        editor=self._card(body,padding=18)
        editor.grid(row=0,column=0,sticky="nsew",padx=(0,10))
        tk.Label(editor,text="НОВАЯ ПОЛЬЗОВАТЕЛЬСКАЯ КОМАНДА",bg=COLORS["surface"],fg=COLORS["subtle"],font=self._font(8,"bold")).pack(anchor="w")
        tk.Label(editor,text="Название",bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(9)).pack(anchor="w",pady=(10,3))
        self.command_name_entry=tk.Entry(editor,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(10))
        self.command_name_entry.pack(fill="x",ipady=7)
        tk.Label(editor,text="Краткое описание назначения",bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(9)).pack(anchor="w",pady=(9,3))
        self.command_description_entry=tk.Entry(editor,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(9))
        self.command_description_entry.pack(fill="x",ipady=7)
        tk.Label(editor,text="Примеры фраз вызова · каждая с новой строки",bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(9)).pack(anchor="w",pady=(9,3))
        self.command_examples_text=tk.Text(editor,height=4,wrap="word",bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",padx=9,pady=7,font=self._font(9))
        self.command_examples_text.pack(fill="x")
        tk.Label(editor,text="Что Jarvis должен делать или учитывать",bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(9)).pack(anchor="w",pady=(9,3))
        self.command_instructions_text=tk.Text(editor,height=8,wrap="word",bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",padx=9,pady=7,font=self._font(9))
        self.command_instructions_text.pack(fill="both",expand=True)
        actions=tk.Frame(editor,bg=COLORS["surface"])
        actions.pack(fill="x",pady=(10,0))
        self._action_button(actions,"Сохранить команду",self._save_custom_command,primary=True).pack(side="left")
        self._action_button(actions,"Очистить форму",self._clear_custom_command_form).pack(side="left",padx=(7,0))
        self.command_status_var=tk.StringVar(value="Команды загружаются после подключения API")
        tk.Label(editor,textvariable=self.command_status_var,bg=COLORS["surface"],fg=COLORS["muted"],font=self._font(9),wraplength=620,justify="left").pack(anchor="w",pady=(10,0))

        listing=self._card(body,padding=16)
        listing.grid(row=0,column=1,sticky="nsew")
        tk.Label(listing,text="ТВОИ КОМАНДЫ",bg=COLORS["surface"],fg=COLORS["subtle"],font=self._font(8,"bold")).pack(anchor="w")
        controls=tk.Frame(listing,bg=COLORS["surface"])
        controls.pack(fill="x",pady=(9,8))
        self._action_button(controls,"Обновить",self._refresh_custom_commands).pack(side="left")
        self.command_toggle_button=self._action_button(controls,"Вкл./выкл.",self._toggle_custom_command)
        self.command_toggle_button.pack(side="left",padx=(7,0))
        self._action_button(controls,"Удалить выбранную",self._delete_custom_command).pack(side="left",padx=(7,0))
        list_frame=tk.Frame(listing,bg=COLORS["surface"])
        list_frame.pack(fill="both",expand=True)
        self.command_listbox=tk.Listbox(list_frame,bg=COLORS["surface_alt"],fg=COLORS["text"],selectbackground=COLORS["accent_dark"],selectforeground="#FFFFFF",relief="flat",highlightthickness=0,font=self._font(9),activestyle="none")
        scroll=tk.Scrollbar(list_frame,command=self.command_listbox.yview)
        self.command_listbox.configure(yscrollcommand=scroll.set)
        self.command_listbox.pack(side="left",fill="both",expand=True)
        scroll.pack(side="right",fill="y")
        self.command_listbox.bind("<<ListboxSelect>>",self._select_custom_command)

        divider=tk.Frame(listing,bg=COLORS["border"],height=1)
        divider.pack(fill="x",pady=(12,10))
        tk.Label(listing,text="ПРОВЕРКА РАСПОЗНАВАНИЯ",bg=COLORS["surface"],fg=COLORS["subtle"],font=self._font(8,"bold")).pack(anchor="w")
        self.command_match_entry=tk.Entry(listing,bg=COLORS["surface_alt"],fg=COLORS["text"],insertbackground=COLORS["text"],relief="flat",font=self._font(9))
        self.command_match_entry.pack(fill="x",pady=(7,0),ipady=7)
        self._action_button(listing,"Проверить эту фразу",self._test_custom_command_match).pack(anchor="w",pady=(7,0))
        self.command_match_output=tk.Text(listing,height=8,wrap="word",state="disabled",bg=COLORS["surface_alt"],fg=COLORS["muted"],relief="flat",padx=9,pady=7,font=self._font(8))
        self.command_match_output.pack(fill="both",expand=True,pady=(8,0))

    def _clear_custom_command_form(self) -> None:
        self.selected_command_id=None
        self.command_name_entry.delete(0,"end")
        self.command_description_entry.delete(0,"end")
        self.command_examples_text.delete("1.0","end")
        self.command_instructions_text.delete("1.0","end")
        self.command_status_var.set("Новая команда. Заполни поля и сохрани её.")

    def _refresh_custom_commands(self) -> None:
        if not self.custom_commands_available:
            self.command_status_var.set("Пользовательские команды недоступны в текущем API")
            return
        self._submit_api_action("Загрузка команд","/api/v1/commands/list",{"limit":100})

    def _save_custom_command(self) -> None:
        name=self.command_name_entry.get().strip()
        description=self.command_description_entry.get().strip()
        examples=[line.strip() for line in self.command_examples_text.get("1.0","end").splitlines() if line.strip()]
        instructions=self.command_instructions_text.get("1.0","end").strip()
        if not name or not examples or not instructions:
            self.command_status_var.set("Нужны название, минимум одна фраза и инструкция")
            return
        from tkinter import messagebox
        action="обновить" if self.selected_command_id else "создать"
        if not messagebox.askyesno(
            "Подтвердить команду",
            "Сохранить и "+action+" эту пользовательскую команду?\n\n"
            "Инструкция будет передаваться локальной модели как предпочтение пользователя. "
            "Она не получает права запускать произвольные команды Windows или обходить подтверждения.",
            parent=self.root,
        ):
            return
        selected_item=next(
            (item for item in self.custom_commands if item.get("id")==self.selected_command_id),
            None,
        )
        payload={
            "name":name,"description":description,"examples":examples,
            "instructions":instructions,
            "enabled":bool(selected_item.get("enabled",True)) if selected_item else True,
            "confirmed":True,
        }
        if self.selected_command_id:
            payload["command_id"]=self.selected_command_id
        self._submit_api_action("Сохранение команды","/api/v1/commands/save",payload)

    def _select_custom_command(self, _event: Any = None) -> None:
        selected=self.command_listbox.curselection()
        if not selected or selected[0]>=len(self.custom_commands):
            return
        item=self.custom_commands[selected[0]]
        self.selected_command_id=str(item["id"])
        self.command_name_entry.delete(0,"end")
        self.command_name_entry.insert(0,str(item["name"]))
        self.command_description_entry.delete(0,"end")
        self.command_description_entry.insert(0,str(item["description"]))
        self.command_examples_text.delete("1.0","end")
        self.command_examples_text.insert("1.0","\n".join(item["examples"]))
        self.command_instructions_text.delete("1.0","end")
        self.command_instructions_text.insert("1.0",str(item["instructions"]))
        self.command_status_var.set("Выбрана команда для редактирования: "+str(item["name"]))

    def _toggle_custom_command(self) -> None:
        selected=self.command_listbox.curselection()
        if not selected or selected[0]>=len(self.custom_commands):
            self.command_status_var.set("Сначала выбери команду")
            return
        item=self.custom_commands[selected[0]]
        enabled=not bool(item.get("enabled",True))
        from tkinter import messagebox
        action="включить" if enabled else "отключить"
        if not messagebox.askyesno(
            "Изменить состояние команды",
            "Действительно "+action+" команду «"+str(item["name"])+"»?\n\n"
            "Отключённые команды сохраняются, но больше не участвуют в распознавании.",
            parent=self.root,
        ):
            return
        self._submit_api_action(
            "Сохранение команды",
            "/api/v1/commands/save",
            {
                "command_id":item["id"],
                "name":item["name"],
                "description":item["description"],
                "instructions":item["instructions"],
                "examples":item["examples"],
                "enabled":enabled,
                "confirmed":True,
            },
        )

    def _delete_custom_command(self) -> None:
        selected=self.command_listbox.curselection()
        if not selected or selected[0]>=len(self.custom_commands):
            self.command_status_var.set("Сначала выбери команду")
            return
        item=self.custom_commands[selected[0]]
        from tkinter import messagebox
        if not messagebox.askyesno("Удалить команду?","Удалить пользовательскую команду «"+str(item["name"])+"»?",parent=self.root):
            return
        self._submit_api_action(
            "Удаление команды","/api/v1/commands/delete",
            {"command_id":item["id"],"confirmed":True},
        )

    def _test_custom_command_match(self) -> None:
        query=self.command_match_entry.get().strip()
        if not query:
            self.command_status_var.set("Введи фразу для проверки")
            return
        self._submit_api_action(
            "Проверка распознавания команды",
            "/api/v1/commands/match",
            {"query":query,"limit":5},
        )

    def _build_capabilities_page(self, parent: Any) -> None:
        tk = self.tk
        outer = tk.Frame(parent, bg=COLORS["background"])
        outer.pack(fill="both", expand=True, padx=30, pady=(14, 24))
        self._page_heading(
            outer,
            "Возможности Jarvis",
            "Реестр реальных функций. Здесь видно, что реализовано, какие локальные сервисы подключены и какие действия требуют отдельного подтверждения.",
        )

        panel = self._card(outer, padding=18)
        panel.pack(fill="both", expand=True, pady=(14, 0))

        header = tk.Frame(panel, bg=COLORS["surface"])
        header.pack(fill="x")
        self.capability_count_var = tk.StringVar(value="Ожидает подключения к API")
        tk.Label(
            header,
            textvariable=self.capability_count_var,
            bg=COLORS["surface"],
            fg=COLORS["text"],
            font=self._font(11, "bold"),
        ).pack(side="left")
        self._action_button(
            header, "Обновить каталог", self._refresh_capabilities, primary=True
        ).pack(side="right")

        filter_row = tk.Frame(panel, bg=COLORS["surface"])
        filter_row.pack(fill="x", pady=(14, 10))
        tk.Label(
            filter_row, text="ПОИСК ПО ФУНКЦИЯМ",
            bg=COLORS["surface"], fg=COLORS["subtle"],
            font=self._font(8, "bold"),
        ).pack(anchor="w")
        self.capability_filter_var = tk.StringVar(value="")
        self.capability_filter_entry = tk.Entry(
            filter_row,
            textvariable=self.capability_filter_var,
            bg=COLORS["surface_alt"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief="flat",
            font=self._font(10),
        )
        self.capability_filter_entry.pack(fill="x", ipady=8, pady=(5, 0))
        self.capability_filter_entry.bind(
            "<KeyRelease>", lambda _event: self._render_capabilities()
        )

        body = tk.Frame(panel, bg=COLORS["surface"])
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)
        self.capability_output = tk.Text(
            body,
            wrap="word",
            state="disabled",
            bg="#0A111C",
            fg=COLORS["text"],
            relief="flat",
            padx=14,
            pady=12,
            font=self._font(9),
            spacing1=2,
            spacing3=3,
            borderwidth=0,
            highlightthickness=0,
        )
        scroll = tk.Scrollbar(body, command=self.capability_output.yview)
        self.capability_output.configure(yscrollcommand=scroll.set)
        self.capability_output.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.capability_output.tag_configure(
            "category", foreground=COLORS["accent_bright"],
            font=self._font(9, "bold"), spacing1=12,
        )
        self.capability_output.tag_configure(
            "ready", foreground=COLORS["green"],
            font=self._font(8, "bold"),
        )
        self.capability_output.tag_configure(
            "missing", foreground=COLORS["amber"],
            font=self._font(8, "bold"),
        )
        self.capability_output.tag_configure(
            "body", foreground=COLORS["text"], font=self._font(9),
        )
        self.capability_output.tag_configure(
            "meta", foreground=COLORS["muted"], font=self._font(8),
        )
        self.capability_status_var = tk.StringVar(
            value="Каталог ещё не загружен. Сначала подключи локальный API."
        )
        tk.Label(
            panel,
            textvariable=self.capability_status_var,
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=self._font(8),
            wraplength=950,
            justify="left",
        ).pack(anchor="w", pady=(9, 0))

    def _refresh_capabilities(self) -> None:
        if not self.api_connected:
            self.capability_status_var.set("Локальный API недоступен")
            return
        self._submit_api_action(
            "Загрузка каталога возможностей",
            "/api/v1/capabilities/list",
            {},
            timeout=30.0,
        )

    def _render_capabilities(self) -> None:
        if not hasattr(self, "capability_output"):
            return
        query = self.capability_filter_var.get().strip().casefold()
        items = [
            item for item in self.capabilities
            if not query or query in " ".join(
                str(item.get(key) or "")
                for key in ("name", "category", "description", "capability_id", "endpoint")
            ).casefold()
        ]
        output = self.capability_output
        output.configure(state="normal")
        output.delete("1.0", "end")

        current_category = None
        for item in items:
            category = str(item.get("category") or "Прочее")
            if category != current_category:
                current_category = category
                output.insert("end", "\n" + category.upper() + "\n", "category")
            available = bool(item.get("available"))
            output.insert(
                "end",
                ("● ДОСТУПНА  " if available else "○ НЕ ПОДКЛЮЧЕНА  "),
                "ready" if available else "missing",
            )
            output.insert(
                "end",
                str(item.get("name") or item.get("capability_id") or "Без названия") + "\n",
                "body",
            )
            description = str(item.get("description") or "").strip()
            if description:
                output.insert("end", "  " + description + "\n", "meta")
            endpoint = str(item.get("endpoint") or "").strip()
            if endpoint:
                output.insert("end", "  " + endpoint + "\n", "meta")
            confirmation = str(item.get("confirmation") or "").strip()
            if confirmation and confirmation != "Не требуется":
                output.insert("end", "  Защита: " + confirmation + "\n", "meta")
            reason = str(item.get("availability_reason") or "").strip()
            if not available and reason:
                output.insert("end", "  Причина: " + reason + "\n", "missing")
            output.insert("end", "\n", "meta")

        if not items:
            output.insert(
                "end",
                "По этому запросу ничего не найдено. Проверь название или очисти фильтр.\n",
                "meta",
            )
        output.configure(state="disabled")
        self.capability_status_var.set(
            "Показано: " + str(len(items)) + " из " + str(len(self.capabilities))
            + " зарегистрированных возможностей."
        )

    def _build_info_page(self, parent: Any, key: str) -> None:
        tk = self.tk
        title, subtitle, status, detail = SECTION_DETAILS[key]
        outer = tk.Frame(parent, bg=COLORS["background"])
        outer.pack(fill="both", expand=True, padx=30, pady=(14, 28))
        self._page_heading(outer, title, subtitle)

        panel = self._card(outer, padding=26)
        panel.pack(fill="x")
        tk.Label(
            panel, text=status, bg=COLORS["surface"],
            fg=COLORS["amber"], font=self._font(8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            panel, text=detail, bg=COLORS["surface"],
            fg=COLORS["text"], font=self._font(12),
            justify="left", wraplength=850,
        ).pack(anchor="w", pady=(13, 0))

        if key == "settings":
            divider = tk.Frame(panel, bg=COLORS["border"], height=1)
            divider.pack(fill="x", pady=(22, 16))
            tk.Label(
                panel, text="ЛОКАЛЬНЫЙ API", bg=COLORS["surface"],
                fg=COLORS["subtle"], font=self._font(8, "bold"),
            ).pack(anchor="w")
            tk.Label(
                panel, text=self.api_base_url, bg=COLORS["surface"],
                fg=COLORS["accent_bright"], font=("Consolas", 10),
            ).pack(anchor="w", pady=(6, 0))
            tk.Label(
                panel,
                text="Адрес проверяется функцией loopback-only. Удалённые и публичные "
                     "адреса для этого клиента не принимаются.",
                bg=COLORS["surface"], fg=COLORS["muted"],
                font=self._font(9), wraplength=850, justify="left",
            ).pack(anchor="w", pady=(7, 0))

        if key == "brain":
            self._info_note(
                outer,
                "Важно",
                "Поддержка загрузки модели уже есть в ядре. Эта страница пока "
                "информирует о состоянии интеграции, но не делает вид, будто "
                "переключает модели или оценивает их качество.",
            )
        elif key == "memory":
            self._info_note(
                outer,
                "Текущий режим",
                "Контекст передаётся локальному API ограниченным окном сообщений. "
                "Шифрованное долговременное хранилище для Windows-клиента ещё не реализовано.",
            )
        elif key == "pc":
            self._info_note(
                outer,
                "Принцип безопасности",
                "Будущий агент должен показывать план, запрашивать подтверждение "
                "опасных изменений и возвращать проверяемый результат. Сейчас "
                "системные команды не запускаются.",
            )

    def _info_note(self, parent: Any, title: str, description: str) -> None:
        tk = self.tk
        note = self._card(parent, padding=22, background=COLORS["surface_alt"])
        note.pack(fill="x", pady=(16, 0))
        tk.Label(
            note, text=title.upper(), bg=COLORS["surface_alt"],
            fg=COLORS["accent"], font=self._font(8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            note, text=description, bg=COLORS["surface_alt"],
            fg=COLORS["muted"], font=self._font(10),
            wraplength=850, justify="left",
        ).pack(anchor="w", pady=(8, 0))

    def show_page(self, key: str) -> None:
        if key not in self.pages:
            raise ValueError("unknown desktop page: " + str(key))
        self.current_page = key
        self.pages[key].tkraise()
        labels = {item[0]: item[1] for item in NAV_ITEMS}
        self.page_title_var.set(labels[key])
        for page, (button, indicator) in self.nav_controls.items():
            active = page == key
            button.configure(
                bg=COLORS["surface_alt"] if active else COLORS["sidebar"],
                fg=COLORS["text"] if active else COLORS["muted"],
            )
            indicator.configure(
                bg=COLORS["accent"] if active else COLORS["sidebar"]
            )
        if key == "chat" and hasattr(self, "input"):
            self.input.focus_set()
        elif key == "memory" and self.api_connected:
            self._refresh_memory()
        elif key == "files" and self.api_connected:
            if self.library_available:
                self._refresh_library()
            elif self.workspace_available:
                self._refresh_workspace()
        elif key == "brain" and self.api_connected:
            self._refresh_custom_commands()
        elif key == "capabilities" and self.api_connected:
            self._refresh_capabilities()

    def _toggle_fallback(self) -> None:
        self.allow_transformer_fallback = bool(self.fallback_var.get())
        self.global_status_var.set(
            "Свободная генерация включена"
            if self.allow_transformer_fallback
            else ("Локальный API подключён" if self.api_connected else "API недоступен")
        )

    def _toggle_web_research(self) -> None:
        self.use_web_research = bool(
            self.web_research_var.get() and self.web_research_available
        )
        state = "включён" if self.use_web_research else "выключен"
        self.global_status_var.set("Поиск по открытым источникам " + state)

    def clear_history(self) -> None:
        """Clear the visible transcript and keep only Jarvis's system prompt."""
        if self.request_in_progress or self.tool_action_in_progress:
            self.global_status_var.set(
                "Нельзя очистить историю, пока Jarvis выполняет операцию"
            )
            return

        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.last_engine = "Пока нет ответов"
        self.last_engine_var.set(self.last_engine)
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.configure(state="disabled")
        self._append(
            "assistant",
            "История диалога очищена. Начинаем новый разговор.",
        )
        self.global_status_var.set("История текущего диалога очищена")

    def _append(
        self,
        role: str,
        content: str,
        *,
        engine: str | None = None,
        knowledge_found: bool | None = None,
        sources: list[dict[str, Any]] | None = None,
    ) -> None:
        if not hasattr(self, "transcript"):
            return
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
                metadata: list[str] = []
                license_name = str(source.get("license") or "").strip()
                attribution = str(source.get("attribution") or "").strip()
                revised_at = str(source.get("revised_at") or "").strip()
                published_at = str(source.get("published_at") or "").strip()
                if license_name:
                    metadata.append(license_name)
                rights_basis = str(source.get("rights_basis") or "").strip()
                if rights_basis:
                    metadata.append("основание: " + rights_basis)
                if attribution:
                    metadata.append(attribution)
                if revised_at:
                    metadata.append("редакция: " + revised_at)
                elif published_at:
                    metadata.append("опубликовано: " + published_at)
                url = safe_source_url(source.get("source_url"))
                suffix = "  ·  " + "  ·  ".join(metadata) if metadata else ""
                line = "↗  " + title + suffix
                start = self.transcript.index("end-1c")
                self.transcript.insert("end", line + "\n", "source")
                end = self.transcript.index("end-1c")
                if url:
                    tag_name = "source-url-" + str(id(source)) + "-" + str(index)
                    self.transcript.tag_add(tag_name, start, end)
                    self.transcript.tag_configure(
                        tag_name, foreground=COLORS["accent_bright"], underline=True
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

    def _probe_api(self) -> None:
        def check() -> dict[str, Any]:
            endpoint = self.api_base_url.rstrip("/") + "/api/v1/health"
            request = urllib.request.Request(
                endpoint, headers={"Accept": "application/json"}, method="GET"
            )
            if self.api_key:
                request.add_header("Authorization", "Bearer " + self.api_key)
            try:
                with urllib.request.urlopen(request, timeout=2.5) as response:
                    payload = response.read(64 * 1024)
                    try:
                        data = json.loads(payload.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        data = {}
                    return {"ok": 200 <= response.status < 300, "data": data}
            except (OSError, urllib.error.URLError, TimeoutError) as error:
                return {"ok": False, "error": str(error)[:180]}

        future = self.executor.submit(check)
        future.add_done_callback(self._queue_health_result)

    def _queue_health_result(self, future: Future[dict[str, Any]]) -> None:
        try:
            self.events.put(("health", future.result()))
        except Exception as error:
            self.events.put(("health", {"ok": False, "error": str(error)[:180]}))

    def send(self) -> None:
        if self.request_in_progress or self.tool_action_in_progress or self.closing:
            return
        question = self.input.get("1.0", "end").strip()
        if not question:
            return
        if len(question) > MAX_SINGLE_MESSAGE_CHARS:
            self.global_status_var.set(
                "Сообщение слишком длинное. Максимум "
                + str(MAX_SINGLE_MESSAGE_CHARS) + " символов."
            )
            return

        self.history.append({"role": "user", "content": question})
        self._append("user", question)
        self.input.delete("1.0", "end")
        try:
            request_history = select_history_window(self.history)
        except ValueError as error:
            self.history.pop()
            self.global_status_var.set(str(error))
            return

        self.request_in_progress = True
        self.send_button.configure(state="disabled", text="ОЖИДАНИЕ…")
        self.input.configure(state="disabled")
        self.global_status_var.set("Jarvis обрабатывает запрос…")
        future = self.executor.submit(
            send_chat,
            self.api_url,
            request_history,
            max_tokens=self.max_tokens,
            api_key=self.api_key,
            allow_transformer_fallback=self.allow_transformer_fallback,
            use_web_research=self.use_web_research,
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

            if kind == "health":
                self.api_connected = bool(payload.get("ok"))
                if self.api_connected:
                    state = "Подключён"
                    status = "Локальный API подключён"
                    color = COLORS["green"]
                else:
                    state = "Не отвечает"
                    status = "Локальный API недоступен"
                    color = COLORS["amber"]
                self.sidebar_api_var.set(state + "\n" + self.api_base_url)
                self.overview_api_var.set(state)
                health_data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
                if self.api_connected:
                    self.web_research_available = bool(
                        health_data.get("web_research_enabled", False)
                    )
                    self.web_research_check.configure(
                        state="normal" if self.web_research_available else "disabled"
                    )
                    if self.web_research_available:
                        providers = ", ".join(
                            str(item) for item in health_data.get("web_research_providers", [])
                        )
                        self.web_research_state.set("Подключено: " + providers[:120])
                    else:
                        self.web_research_var.set(False)
                        self.use_web_research = False
                        self.web_research_state.set(
                            "Недоступно: запусти сервер с --enable-web-research"
                        )
                    self.memory_available = bool(health_data.get("persistent_memory_enabled", False))
                    self.library_available = bool(health_data.get("document_library_enabled", False))
                    self.workspace_available = bool(health_data.get("workspace_enabled", False))
                    self.coding_agent_available = bool(health_data.get("coding_agent_enabled", False))
                    self.custom_commands_available = bool(health_data.get("custom_commands_enabled", False))
                    self.overview_history_var.set(
                        "Записей в памяти: " + str(health_data.get("memory_entries", 0))
                        if self.memory_available else "Память недоступна"
                    )
                    self.overview_memory_var.set(
                        "Подключена · записей: " + str(health_data.get("memory_entries", 0))
                        if self.memory_available else "Не подключена"
                    )
                    self.overview_library_var.set(
                        "Подключена · документов: " + str(health_data.get("library_documents", 0))
                        if self.library_available else "Не подключена"
                    )
                    self.overview_commands_var.set(
                        "Подключены · команд: " + str(health_data.get("custom_command_count", 0))
                        if self.custom_commands_available else "Не подключены"
                    )
                    self.overview_workspace_var.set(
                        "Подключена · подтверждение обязательно"
                        if self.workspace_available else "Не подключена"
                    )
                    model_name = str(health_data.get("model") or "Модель загружена")
                    self.overview_engine_var.set(model_name[:80])
                    if bool(health_data.get("knowledge_available")):
                        document_count = health_data.get("knowledge_documents", 0)
                        self.overview_knowledge_var.set(
                            "Индекс доступен · документов: " + str(document_count)
                        )
                    else:
                        self.overview_knowledge_var.set("Индекс знаний не подключён")
                else:
                    self.memory_available = False
                    self.library_available = False
                    self.workspace_available = False
                    self.coding_agent_available = False
                    self.custom_commands_available = False
                    self.overview_engine_var.set("Нет данных API")
                    self.overview_knowledge_var.set("Нет данных API")
                    self.overview_memory_var.set("Нет данных API")
                    self.overview_library_var.set("Нет данных API")
                    self.overview_commands_var.set("Нет данных API")
                    self.overview_workspace_var.set("Нет данных API")
                self.global_status_var.set(status)
                self.status_dot.delete("all")
                self.status_dot.create_oval(2, 2, 10, 10, fill=color, outline="")
                if hasattr(self, "chat_api_state"):
                    self.chat_api_state.set(state)
                continue

            if kind == "tool_success":
                self.tool_action_in_progress = False
                self._handle_tool_success(payload)
                continue
            if kind == "tool_failure":
                self.tool_action_in_progress = False
                self._handle_tool_failure(payload)
                continue

            self.request_in_progress = False
            self.send_button.configure(state="normal", text="ОТПРАВИТЬ  ↑")
            self.input.configure(state="normal")
            self.input.focus_set()

        self.root.after(80, self._poll_events)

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
        description="Windows desktop workspace for the local Jarvis API"
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Existing local Jarvis API base URL (loopback only)",
    )
    parser.add_argument("--checkpoint", default=None, help="Local model checkpoint")
    parser.add_argument("--tokenizer", default=None, help="Tokenizer path")
    parser.add_argument(
        "--knowledge-index",
        default=None,
        help="Optional local SQLite knowledge index",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    from .server import default_data_directory
    data_dir = default_data_directory()
    parser.add_argument("--memory-db", default=str(data_dir / "memory.sqlite"))
    parser.add_argument("--library-db", default=str(data_dir / "documents.sqlite"))
    parser.add_argument("--document-import-root", default=str(Path.home() / "Documents"))
    parser.add_argument("--workspace", default=str(Path.home() / "JarvisWorkspace"))
    parser.add_argument("--commands-db", default=str(data_dir / "commands.sqlite"))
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
                memory_db_path=args.memory_db,
                document_library_path=args.library_db,
                document_import_root=args.document_import_root,
                workspace_root=args.workspace,
                commands_db_path=args.commands_db,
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
        if args.smoke_test:
            # Exercise the same close callback used by the window's title-bar X.
            app.root.after(5000, app.close)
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
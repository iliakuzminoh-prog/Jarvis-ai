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
    ("brain", "Мозг", "◇", "Модель и интеллект"),
    ("memory", "Память", "◷", "История и заметки"),
    ("files", "Файлы и проекты", "▧", "Рабочие материалы"),
    ("pc", "Управление ПК", "⌘", "Разрешённые действия"),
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
        self.api_url = validate_local_api_url(api_url)
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.allow_transformer_fallback = False
        self.use_web_research = False
        self.web_research_available = False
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
        self.overview_history_var = tk.StringVar(master=self.root, value="В памяти окна")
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
        for page in ("brain", "memory", "files", "pc", "settings"):
            self._build_info_page(self.pages[page], page)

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
        self._quick_link(activity, "Файлы и проекты", "Рабочий раздел пока не подключён", "files")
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
        self._readiness_line(readiness, "Постоянная память", "Не подключена", COLORS["amber"])
        self._readiness_line(readiness, "Управление Windows", "Не подключено", COLORS["amber"])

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
        self._context_value(context, "Адрес API", self.api_url)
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
                panel, text=self.api_url, bg=COLORS["surface"],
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
            endpoint = self.api_url.rstrip("/") + "/api/v1/health"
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
        if self.request_in_progress or self.closing:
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
                self.sidebar_api_var.set(state + "\n" + self.api_url)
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
                    self.overview_engine_var.set("Нет данных API")
                    self.overview_knowledge_var.set("Нет данных API")
                self.global_status_var.set(status)
                self.status_dot.delete("all")
                self.status_dot.create_oval(2, 2, 10, 10, fill=color, outline="")
                if hasattr(self, "chat_api_state"):
                    self.chat_api_state.set(state)
                continue

            self.request_in_progress = False
            self.send_button.configure(state="normal", text="ОТПРАВИТЬ  ↑")
            self.input.configure(state="normal")
            self.input.focus_set()

            if kind == "failure":
                if self.history and self.history[-1]["role"] == "user":
                    self.history.pop()
                self._append("assistant", "Ошибка локального API: " + str(payload)[:600])
                self.global_status_var.set("Ошибка запроса")
                continue

            result = payload
            message = result.get("message", {})
            answer = message.get("content") if isinstance(message, dict) else None
            if not isinstance(answer, str) or not answer.strip():
                if self.history and self.history[-1]["role"] == "user":
                    self.history.pop()
                self._append("assistant", "API не вернул текстовый ответ.")
                self.global_status_var.set("Некорректный ответ API")
                continue

            engine = str(result.get("engine") or "unknown")
            self.last_engine = engine
            self.last_engine_var.set(engine)
            knowledge_found = result.get("knowledge_found")
            sources = result.get("sources")
            if not isinstance(sources, list):
                sources = []
            assistant_message = {"role": "assistant", "content": answer}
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
            self.global_status_var.set(
                "Готово  ·  " + engine + "  ·  HTTPS-источников: " + str(source_count)
            )

        self.root.after(80, self._poll_events)

    def clear_history(self) -> None:
        if self.request_in_progress:
            self.global_status_var.set("Нельзя очистить историю во время запроса")
            return
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.configure(state="disabled")
        self._append("assistant", "История этого окна очищена. Серверный чекпойнт не изменялся.")
        self.global_status_var.set("Новый диалог")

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

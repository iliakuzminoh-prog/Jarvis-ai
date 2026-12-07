"""A small, read-only research browser for public HTTPS pages.

Search delegates to configured research providers. Page opening is deliberately
read-only: no scripts are executed, files are downloaded, or page text is stored
in the training corpus. DNS/IP checks and redirect validation reduce SSRF risk.
"""
from __future__ import annotations

import codecs
import ipaddress
import json
import re
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import Message
from html.parser import HTMLParser
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    ProxyHandler,
    build_opener,
)

from .research import ResearchService


MAX_URL_CHARS = 2_048
MAX_PAGE_BYTES = 2_000_000
MAX_PAGE_CHARS = 36_000
DEFAULT_TIMEOUT_SECONDS = 12.0
MAX_REDIRECTS = 5
_ALLOWED_CONTENT_TYPES = {
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "application/json",
}
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".lan")
_LOOPBACK_NAMES = {"localhost", "localhost.localdomain"}


class BrowserError(Exception):
    """A safe, user-displayable browser error with an HTTP status."""

    def __init__(self, message: str, *, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _resolve_addresses(hostname: str, port: int) -> set[str]:
    try:
        records = socket.getaddrinfo(
            hostname,
            port,
            type=socket.SOCK_STREAM,
        )
    except OSError as error:
        raise BrowserError(
            "Не удалось определить публичный адрес сайта.",
            status_code=502,
        ) from error

    addresses = {
        str(record[4][0]).split("%", 1)[0]
        for record in records
        if record and len(record) > 4 and record[4]
    }
    if not addresses:
        raise BrowserError("У сайта не найден IP-адрес.", status_code=502)
    return addresses


def validate_public_https_url(
    value: str,
    *,
    resolver: Callable[[str, int], set[str]] = _resolve_addresses,
) -> str:
    """Accept only public HTTPS URLs on port 443, rejecting local/private targets."""
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_URL_CHARS:
        raise BrowserError("Укажи корректный URL длиной до 2048 символов.", status_code=400)

    try:
        parsed = urlsplit(value.strip())
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise BrowserError("Адрес сайта имеет некорректный формат.", status_code=400) from error

    if (
        parsed.scheme.lower() != "https"
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
    ):
        raise BrowserError(
            "Браузер принимает только публичные HTTPS-адреса на стандартном порту.",
            status_code=400,
        )

    host = hostname.rstrip(".").casefold()
    if host in _LOOPBACK_NAMES or any(host.endswith(suffix) for suffix in _BLOCKED_HOST_SUFFIXES):
        raise BrowserError("Локальные и внутренние адреса запрещены.", status_code=400)

    try:
        literal_address = ipaddress.ip_address(host)
    except ValueError:
        addresses = resolver(host, 443)
    else:
        addresses = {str(literal_address)}

    if not addresses:
        raise BrowserError("У сайта не найден публичный IP-адрес.", status_code=502)

    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError as error:
            raise BrowserError("DNS вернул некорректный IP-адрес.", status_code=502) from error
        if not ip.is_global:
            raise BrowserError(
                "Переход к локальным, частным или зарезервированным IP-адресам заблокирован.",
                status_code=400,
            )

    # Fragments are client-side only and are not needed by the page reader.
    return urlunsplit(
        ("https", parsed.netloc, parsed.path or "/", parsed.query, "")
    )


class _ValidatedRedirectHandler(HTTPRedirectHandler):
    """Validate every redirect target before urllib follows it."""

    max_redirections = MAX_REDIRECTS
    max_repeats = 3

    def __init__(self, resolver: Callable[[str, int], set[str]]) -> None:
        super().__init__()
        self._resolver = resolver

    def redirect_request(self, request, response, code, message, headers, new_url):
        target = urljoin(request.full_url, new_url)
        validate_public_https_url(target, resolver=self._resolver)
        return super().redirect_request(
            request,
            response,
            code,
            message,
            headers,
            target,
        )


class _VisibleTextParser(HTMLParser):
    """Extract readable text and basic metadata while ignoring active content."""

    _SKIP_TAGS = {
        "script", "style", "noscript", "svg", "canvas", "iframe", "form",
        "nav", "footer", "aside", "button", "template",
    }
    _BLOCK_TAGS = {
        "address", "article", "blockquote", "br", "dd", "div", "dl", "dt",
        "h1", "h2", "h3", "h4", "h5", "h6", "hr", "li", "main", "ol",
        "p", "pre", "section", "table", "tr", "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.description = ""
        self.published_at: str | None = None
        self.parts: list[str] = []
        self._in_title = False
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key.casefold(): value or "" for key, value in attrs}
        if self._skip_depth:
            if tag in self._SKIP_TAGS:
                self._skip_depth += 1
            return
        if tag in self._SKIP_TAGS:
            self._skip_depth = 1
            return
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            key = (
                values.get("property", "").casefold()
                or values.get("name", "").casefold()
                or values.get("itemprop", "").casefold()
            )
            content = values.get("content", "").strip()
            if key in {"description", "og:description", "twitter:description"} and content:
                if not self.description:
                    self.description = content[:1_200]
            if key in {
                "article:published_time",
                "date",
                "datepublished",
                "pubdate",
                "parsely-pub-date",
            } and content:
                self.published_at = content[:100]
        elif tag == "time" and values.get("datetime") and not self.published_at:
            self.published_at = values["datetime"][:100]
        if tag in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            if tag in self._SKIP_TAGS:
                self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag == "title":
            self._in_title = False
        if tag in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        cleaned = data.strip()
        if not cleaned:
            return
        if self._in_title:
            self.title_parts.append(cleaned)
        else:
            self.parts.append(cleaned)


@dataclass(frozen=True)
class BrowserPage:
    requested_url: str
    final_url: str
    title: str
    description: str
    text: str
    content_type: str
    status_code: int
    fetched_at: str
    published_at: str | None
    word_count: int
    truncated: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "object": "jarvis.browser_page",
            "requested_url": self.requested_url,
            "url": self.final_url,
            "title": self.title,
            "description": self.description,
            "text": self.text,
            "content_type": self.content_type,
            "status_code": self.status_code,
            "fetched_at": self.fetched_at,
            "published_at": self.published_at,
            "word_count": self.word_count,
            "truncated": self.truncated,
        }


class PublicPageReader:
    """Fetch and render a bounded text view of a public HTTPS page."""

    def __init__(
        self,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_bytes: int = MAX_PAGE_BYTES,
        max_chars: int = MAX_PAGE_CHARS,
        opener: Any | None = None,
        resolver: Callable[[str, int], set[str]] = _resolve_addresses,
    ) -> None:
        if not 1.0 <= float(timeout) <= 30.0:
            raise ValueError("timeout must be between 1 and 30 seconds")
        if not 1_024 <= max_bytes <= MAX_PAGE_BYTES:
            raise ValueError("max_bytes is outside the supported range")
        if not 1_000 <= max_chars <= MAX_PAGE_CHARS:
            raise ValueError("max_chars is outside the supported range")
        self.timeout = float(timeout)
        self.max_bytes = max_bytes
        self.max_chars = max_chars
        self.resolver = resolver
        self.opener = opener or build_opener(
            ProxyHandler({}),
            _ValidatedRedirectHandler(resolver),
        )

    def fetch(self, url: str) -> dict[str, Any]:
        safe_url = validate_public_https_url(url, resolver=self.resolver)
        request = Request(
            safe_url,
            headers={
                "User-Agent": "JarvisResearchBrowser/1.0 (+read-only public page reader)",
                "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.8",
                "Accept-Encoding": "identity",
            },
            method="GET",
        )

        try:
            response = self.opener.open(request, timeout=self.timeout)
        except HTTPError as error:
            raise BrowserError(
                "Сайт вернул HTTP " + str(error.code) + ".",
                status_code=502,
            ) from error
        except (URLError, TimeoutError, OSError) as error:
            raise BrowserError(
                "Не удалось открыть сайт: " + type(error).__name__ + ".",
                status_code=502,
            ) from error

        with response:
            status = getattr(response, "status", None) or response.getcode()
            headers = getattr(response, "headers", None)
            raw_content_type = (
                headers.get("Content-Type", "text/html")
                if headers is not None else "text/html"
            )
            message = Message()
            message["content-type"] = raw_content_type
            content_type = (message.get_content_type() or "").casefold()
            if content_type not in _ALLOWED_CONTENT_TYPES:
                raise BrowserError(
                    "Этот тип страницы не поддерживается. Разрешены HTML, текст и JSON.",
                    status_code=415,
                )
            declared_length = headers.get("Content-Length") if headers is not None else None
            if declared_length:
                try:
                    if int(declared_length) > self.max_bytes:
                        raise BrowserError("Страница превышает лимит размера.", status_code=413)
                except ValueError:
                    pass

            raw = response.read(self.max_bytes + 1)
            if len(raw) > self.max_bytes:
                raw = raw[:self.max_bytes]
                was_byte_truncated = True
            else:
                was_byte_truncated = False
            final_url = response.geturl() if hasattr(response, "geturl") else safe_url
            final_url = validate_public_https_url(final_url, resolver=self.resolver)

        charset = message.get_content_charset() or "utf-8"
        try:
            codecs.lookup(charset)
        except LookupError:
            charset = "utf-8"
        decoded = raw.decode(charset, errors="replace")

        title = ""
        description = ""
        published_at = None
        if content_type in {"text/html", "application/xhtml+xml"}:
            parser = _VisibleTextParser()
            try:
                parser.feed(decoded)
                parser.close()
            except Exception:
                # Malformed HTML should not hide a page that can still be read.
                pass
            title = " ".join(parser.title_parts).strip()
            description = parser.description
            published_at = parser.published_at
            text = "\n".join(
                re.sub(r"[ \t\f\v]+", " ", line).strip()
                for line in "".join(parser.parts).splitlines()
                if re.sub(r"[ \t\f\v]+", " ", line).strip()
            )
        elif content_type == "application/json":
            try:
                parsed_json = json.loads(decoded)
                text = json.dumps(parsed_json, ensure_ascii=False, indent=2)
            except json.JSONDecodeError:
                text = decoded
            title = urlsplit(final_url).hostname or "JSON"
        else:
            text = decoded
            title = urlsplit(final_url).hostname or "Текстовая страница"

        title = title[:500] or (urlsplit(final_url).hostname or "Без заголовка")
        description = description[:1_200]
        was_truncated = was_byte_truncated or len(text) > self.max_chars
        text = text[:self.max_chars]
        if not text.strip():
            raise BrowserError("На странице не найден читаемый текст.", status_code=422)

        page = BrowserPage(
            requested_url=safe_url,
            final_url=final_url,
            title=title,
            description=description,
            text=text,
            content_type=content_type,
            status_code=int(status),
            fetched_at=datetime.now(timezone.utc).isoformat(),
            published_at=published_at,
            word_count=len(text.split()),
            truncated=was_truncated,
        )
        return page.as_dict()


class BrowserService:
    """Shared browser API service used by Windows and Android clients."""

    def __init__(
        self,
        *,
        research_service: ResearchService | None,
        page_reader: PublicPageReader | None = None,
    ) -> None:
        self.research_service = research_service
        self.page_reader = page_reader or PublicPageReader()

    @property
    def search_available(self) -> bool:
        return self.research_service is not None

    def search(self, query: str, *, limit: int = 8) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise BrowserError("Поисковый запрос должен содержать от 1 до 500 символов.", status_code=400)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
            raise BrowserError("Число результатов должно быть от 1 до 10.", status_code=400)
        if self.research_service is None:
            raise BrowserError(
                "Поиск отключён. Запусти Jarvis с --enable-web-research и настрой SearXNG для общего поиска.",
                status_code=503,
            )
        report = self.research_service.search(query, limit=limit)
        return {
            **report.as_dict(),
            "object": "jarvis.browser_search",
        }

    def open(self, url: str) -> dict[str, Any]:
        return self.page_reader.fetch(url)

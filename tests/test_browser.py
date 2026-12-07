from __future__ import annotations

import socket
from email.message import Message
from urllib.request import Request

import pytest

from brain.browser import (
    BrowserError,
    BrowserService,
    PublicPageReader,
    _ValidatedRedirectHandler,
    validate_public_https_url,
)
from brain.research import ResearchService, SearchResult


def public_resolver(host: str, port: int) -> set[str]:
    assert port == 443
    return {"93.184.216.34"}


class FakeResponse:
    def __init__(self, body: bytes, *, content_type: str = "text/html; charset=utf-8", url: str = "https://example.com/article") -> None:
        self.body = body
        self.status = 200
        self.url = url
        self.headers = Message()
        self.headers["Content-Type"] = content_type
        self.headers["Content-Length"] = str(len(body))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self, size: int = -1) -> bytes:
        return self.body if size < 0 else self.body[:size]

    def geturl(self) -> str:
        return self.url

    def getcode(self) -> int:
        return self.status


class FakeOpener:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.request: Request | None = None
        self.timeout: float | None = None

    def open(self, request: Request, *, timeout: float):
        self.request = request
        self.timeout = timeout
        return self.response


def test_validate_public_https_url_accepts_public_https_and_removes_fragment() -> None:
    result = validate_public_https_url(
        "https://example.com/article?q=one#section",
        resolver=public_resolver,
    )
    assert result == "https://example.com/article?q=one"


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://user:password@example.com/",
        "https://example.com:8443/",
        "https://localhost/",
        "https://service.internal/",
        "https://127.0.0.1/",
        "https://192.168.1.5/",
    ],
)
def test_validate_public_https_url_rejects_unsafe_targets(url: str) -> None:
    with pytest.raises(BrowserError):
        validate_public_https_url(url, resolver=public_resolver)


def test_validate_public_https_url_rejects_dns_that_resolves_to_private_ip() -> None:
    def private_resolver(_host: str, _port: int) -> set[str]:
        return {"10.0.0.5"}

    with pytest.raises(BrowserError, match="локальным"):
        validate_public_https_url("https://example.com/", resolver=private_resolver)


def test_redirect_handler_rejects_redirects_to_non_https_or_private_targets() -> None:
    handler = _ValidatedRedirectHandler(public_resolver)
    request = Request("https://example.com/start")

    with pytest.raises(BrowserError):
        handler.redirect_request(
            request,
            None,
            302,
            "Found",
            {},
            "http://127.0.0.1/admin",
        )


def test_public_page_reader_extracts_visible_text_and_metadata() -> None:
    html = (
        b"<!doctype html><html><head><title>Example story</title>"
        b'<meta name="description" content="A useful summary.">'
        b'<meta property="article:published_time" content="2026-12-01T10:00:00Z">'
        b"<script>secretFunction()</script><style>.hidden{}</style></head>"
        b"<body><nav>Navigation noise</nav><main><h1>Research</h1>"
        b"<p>Visible paragraph with useful facts.</p></main></body></html>"
    )
    opener = FakeOpener(FakeResponse(html))
    reader = PublicPageReader(opener=opener, resolver=public_resolver)

    result = reader.fetch("https://example.com/article")

    assert result["title"] == "Example story"
    assert result["description"] == "A useful summary."
    assert result["published_at"] == "2026-12-01T10:00:00Z"
    assert "Visible paragraph with useful facts." in result["text"]
    assert "secretFunction" not in result["text"]
    assert "Navigation noise" not in result["text"]
    assert result["word_count"] > 0
    assert opener.timeout == 12.0
    assert opener.request is not None
    assert opener.request.get_method() == "GET"


def test_public_page_reader_rejects_unsupported_content_type() -> None:
    opener = FakeOpener(FakeResponse(b"%PDF-1.7", content_type="application/pdf"))
    reader = PublicPageReader(opener=opener, resolver=public_resolver)

    with pytest.raises(BrowserError) as error:
        reader.fetch("https://example.com/document.pdf")

    assert error.value.status_code == 415


def test_public_page_reader_caps_extracted_page_text() -> None:
    body = ("<html><body><p>" + ("visible " * 800) + "</p></body></html>").encode()
    opener = FakeOpener(FakeResponse(body))
    reader = PublicPageReader(
        opener=opener,
        resolver=public_resolver,
        max_chars=1_000,
    )

    result = reader.fetch("https://example.com/article")

    assert len(result["text"]) <= 1_000
    assert result["truncated"] is True


def test_browser_service_reports_search_providers_and_partial_results() -> None:
    class Provider:
        name = "test-search"

        def search(self, query: str, *, limit: int):
            return [
                SearchResult(
                    provider=self.name,
                    title="Official reference",
                    url="https://example.com/reference",
                    snippet="Short verified-source lead.",
                    published_at="2026-12-02",
                )
            ]

    service = BrowserService(
        research_service=ResearchService([Provider()]),
        page_reader=PublicPageReader(
            opener=FakeOpener(FakeResponse(b"<html><body>Readable</body></html>")),
            resolver=public_resolver,
        ),
    )
    result = service.search("reference", limit=3)

    assert result["object"] == "jarvis.browser_search"
    assert result["status"] == "ok"
    assert result["providers"] == ["test-search"]
    assert result["results"][0]["published_at"] == "2026-12-02"


def test_browser_service_explicitly_reports_search_unavailable() -> None:
    service = BrowserService(research_service=None)

    with pytest.raises(BrowserError) as error:
        service.search("anything")

    assert error.value.status_code == 503

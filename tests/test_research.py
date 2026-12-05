from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from brain.research import (
    ResearchService,
    SearxngSearchProvider,
    SearchResult,
    WikipediaSearchProvider,
    build_research_service,
)


class FakeResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self.raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self.raw if size < 0 else self.raw[:size]


def fake_opener_for(payload: dict[str, Any]):
    calls: list[str] = []

    def opener(request, *, timeout):
        calls.append(request.full_url)
        assert request.get_header("User-agent").startswith("JarvisResearch/")
        assert timeout == 8.0
        return FakeResponse(payload)

    return opener, calls


def test_wikipedia_provider_preserves_license_and_revision_metadata() -> None:
    payload = {
        "query": {
            "pages": [
                {
                    "pageid": 42,
                    "title": "Берлин",
                    "fullurl": "https://ru.wikipedia.org/wiki/Berlin",
                    "extract": "Берлин — столица Германии.",
                    "revisions": [{"revid": 123, "timestamp": "2026-12-01T10:00:00Z"}],
                }
            ]
        }
    }
    opener, calls = fake_opener_for(payload)
    provider = WikipediaSearchProvider("ru", opener=opener)

    results = provider.search("столица Германии", limit=3)

    assert len(results) == 1
    assert results[0].title == "Берлин"
    assert results[0].license == "CC BY-SA 4.0"
    assert results[0].rights_status == "licensed_excerpt"
    assert results[0].attribution == "Wikipedia contributors"
    assert results[0].published_at is None
    assert results[0].revised_at == "2026-12-01T10:00:00Z"
    assert parse_qs(urlsplit(calls[0]).query)["gsrsearch"] == ["столица Германии"]


def test_wikipedia_provider_rejects_non_wikipedia_urls() -> None:
    payload = {
        "query": {
            "pages": [
                {
                    "title": "Injected",
                    "fullurl": "https://evil.example/fake",
                    "extract": "Not a Wikipedia passage.",
                }
            ]
        }
    }
    opener, _ = fake_opener_for(payload)
    provider = WikipediaSearchProvider("en", opener=opener)

    assert provider.search("test") == []


def test_searxng_provider_parses_snippets_without_claiming_reuse_rights() -> None:
    payload = {
        "results": [
            {
                "title": "<b>Python</b> documentation",
                "url": "https://docs.python.org/3/",
                "content": "<p>Official &amp; current documentation.</p>",
                "publishedDate": "2026-12-04",
            },
            {
                "title": "Unsafe link",
                "url": "javascript:alert(1)",
                "content": "Discard this URL.",
            },
        ]
    }
    opener, calls = fake_opener_for(payload)
    provider = SearxngSearchProvider("http://127.0.0.1:8080", opener=opener)

    results = provider.search("python docs", limit=5)

    assert len(results) == 1
    assert results[0].title == "Python documentation"
    assert results[0].snippet == "Official & current documentation."
    assert results[0].rights_status == "snippet_only"
    assert results[0].published_at == "2026-12-04"
    assert results[0].revised_at is None
    assert results[0].license is None
    assert calls[0].startswith("http://127.0.0.1:8080/search?")


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://search.example.org",
        "file:///etc/passwd",
        "https://user:password@search.example.org",
        "https://search.example.org/?token=secret",
    ],
)
def test_searxng_rejects_unsafe_endpoint_configuration(endpoint: str) -> None:
    with pytest.raises(ValueError):
        SearxngSearchProvider(endpoint)


def test_service_keeps_partial_results_when_one_provider_fails() -> None:
    class BrokenProvider:
        name = "broken"

        def search(self, query: str, *, limit: int):
            raise TimeoutError("do not expose this text")

    class GoodProvider:
        name = "good"

        def search(self, query: str, *, limit: int):
            return [
                SearchResult(
                    provider=self.name,
                    title="Source",
                    url="https://example.org/article",
                    snippet="A short result.",
                )
            ]

    service = ResearchService([BrokenProvider(), GoodProvider()])
    report = service.search("test", limit=3)

    assert report.status == "ok"
    assert report.provider_errors == {"broken": "TimeoutError"}
    assert report.results[0].title == "Source"


def test_service_interleaves_providers_and_deduplicates_urls() -> None:
    class Provider:
        def __init__(self, name: str, urls: list[str]) -> None:
            self.name = name
            self.urls = urls

        def search(self, query: str, *, limit: int):
            return [
                SearchResult(
                    self.name,
                    self.name + str(index),
                    url,
                    "Snippet",
                )
                for index, url in enumerate(self.urls[:limit])
            ]

    service = ResearchService(
        [
            Provider("first", ["https://example.org/a", "https://example.org/b"]),
            Provider("second", ["https://example.org/c", "https://example.org/a"]),
        ]
    )
    report = service.search("test", limit=3)

    assert report.count == 3
    assert [item.provider for item in report.results] == ["first", "second", "first"]


def test_build_research_service_is_free_of_api_key_requirements() -> None:
    service = build_research_service()
    assert service.provider_names == ("wikipedia-ru", "wikipedia-en")

from __future__ import annotations

import json
import urllib.error
import urllib.parse
from unittest.mock import patch

import pytest

from brain.agent import ToolRegistry
from brain.web_search import BraveContextSearch, WebSearchError


class FakeResponse:
    def __init__(self, value: dict):
        self.body = json.dumps(value).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size=-1):
        return self.body[:size] if size >= 0 else self.body


class FakeOpener:
    def __init__(self, result, callback=None):
        self.result = result
        self.callback = callback
        self.calls = 0

    def open(self, request, timeout):
        self.calls += 1
        if self.callback:
            self.callback(request, timeout)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def sample_response():
    url = "https://docs.example.test/official-guide"
    return {
        "grounding": {
            "generic": [
                {
                    "url": url,
                    "title": "Official Guide",
                    "snippets": [
                        "First extracted passage from the source.",
                        "Second extracted passage from the source.",
                    ],
                },
                {
                    "url": "javascript:alert(1)",
                    "title": "Unsafe link",
                    "snippets": ["Must be dropped."],
                },
                {
                    "url": url,
                    "title": "Duplicate",
                    "snippets": ["Must be deduplicated."],
                },
            ]
        },
        "sources": {
            url: {
                "title": "Official Guide",
                "hostname": "docs.example.test",
                "age": ["December 3, 2026", "2026-12-03", "1 day ago", "2026-12-03T10:00:00Z"],
                "fetched_content_timestamp": 1796292000,
                "site_name": "Example Documentation",
            }
        },
    }


def test_brave_search_sends_strict_safe_search_and_parses_grounded_sources():
    captured = {}

    def inspect(request, timeout):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["timeout"] = timeout

    opener = FakeOpener(FakeResponse(sample_response()), callback=inspect)
    search = BraveContextSearch("private-search-key", retries=0)
    with patch("urllib.request.build_opener", return_value=opener):
        result = search.search(
            {
                "query": "Jarvis official agent documentation",
                "search_lang": "en",
                "country": "ALL",
                "freshness": "pw",
            }
        )

    query = urllib.parse.parse_qs(urllib.parse.urlsplit(captured["url"]).query)
    headers = {key.lower(): value for key, value in captured["headers"].items()}
    assert urllib.parse.urlsplit(captured["url"]).path == "/res/v1/llm/context"
    assert query["q"] == ["Jarvis official agent documentation"]
    assert query["safesearch"] == ["strict"]
    assert query["context_threshold_mode"] == ["strict"]
    assert query["maximum_number_of_tokens"] == ["4096"]
    assert query["freshness"] == ["pw"]
    assert headers["x-subscription-token"] == "private-search-key"
    assert "private-search-key" not in captured["url"]
    assert captured["timeout"] == 30
    assert result["source_count"] == 1
    assert result["sources"][0]["url"] == "https://docs.example.test/official-guide"
    assert result["sources"][0]["hostname"] == "docs.example.test"
    assert result["sources"][0]["age"][1] == "2026-12-03"
    assert len(result["sources"][0]["snippets"]) == 2
    assert "evidence, not verified truth" in result["notice"]


def test_brave_search_registers_a_bounded_tool_schema():
    registry = ToolRegistry()
    BraveContextSearch("test-key", retries=0).register(registry)
    assert registry.names() == ("web_search",)

    with patch(
        "urllib.request.build_opener",
        return_value=FakeOpener(
            FakeResponse({"grounding": {"generic": []}, "sources": {}})
        ),
    ):
        outcome = registry.execute("web_search", {"query": "official documentation"})
    assert outcome.ok is True
    assert outcome.data["source_count"] == 0


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"query": ""},
        {"query": "x" * 601},
        {"query": "example", "maximum_number_of_tokens": 999},
        {"query": "example", "maximum_number_of_urls": 11},
        {"query": "example", "country": "USA"},
        {"query": "example", "search_lang": "english"},
        {"query": "example", "freshness": "yesterday"},
        {"query": "example", "context_threshold_mode": "disabled"},
    ],
)
def test_brave_search_rejects_invalid_tool_arguments(arguments):
    search = BraveContextSearch("test-key")
    with pytest.raises(ValueError):
        search._validate_query(arguments)


def test_brave_search_retries_rate_limits_and_stops_after_bounded_attempts():
    error = urllib.error.HTTPError(
        BraveContextSearch.ENDPOINT,
        429,
        "Too Many Requests",
        {"Retry-After": "0"},
        None,
    )
    opener = FakeOpener(error)
    search = BraveContextSearch("test-key", retries=2)
    with (
        patch("urllib.request.build_opener", return_value=opener),
        patch("time.sleep"),
    ):
        with pytest.raises(WebSearchError, match="HTTP 429"):
            search.search({"query": "test search"})
    assert opener.calls == 3


def test_brave_search_does_not_follow_redirects_or_leak_secret():
    error = urllib.error.HTTPError(
        BraveContextSearch.ENDPOINT,
        302,
        "Found",
        {"Location": "https://other.example.test/"},
        None,
    )
    opener = FakeOpener(error)
    secret = "very-private-search-key"
    search = BraveContextSearch(secret, retries=0)
    with patch("urllib.request.build_opener", return_value=opener):
        with pytest.raises(WebSearchError, match="HTTP 302") as caught:
            search.search({"query": "test search"})
    assert secret not in str(caught.value)
    assert "other.example.test" not in str(caught.value)
    assert opener.calls == 1


def test_brave_search_rejects_oversized_and_invalid_json_responses():
    search = BraveContextSearch("test-key", max_response_bytes=1_024, retries=0)
    oversized = FakeResponse({"padding": "x" * 2_000})
    with patch("urllib.request.build_opener", return_value=FakeOpener(oversized)):
        with pytest.raises(WebSearchError, match="size limit"):
            search.search({"query": "large response"})

    class InvalidJsonResponse(FakeResponse):
        def __init__(self):
            self.body = b"not-json"

    with patch(
        "urllib.request.build_opener",
        return_value=FakeOpener(InvalidJsonResponse()),
    ):
        with pytest.raises(WebSearchError, match="invalid JSON"):
            search.search({"query": "invalid response"})


def test_brave_search_handles_empty_grounding_without_fabricating_sources():
    opener = FakeOpener(FakeResponse({"grounding": {"generic": []}, "sources": {}}))
    search = BraveContextSearch("test-key", retries=0)
    with patch("urllib.request.build_opener", return_value=opener):
        result = search.search({"query": "query with no matches"})
    assert result["source_count"] == 0
    assert result["sources"] == []


def test_brave_search_discards_unsafe_urls_in_source_results():
    payload = {
        "grounding": {
            "generic": [
                {"url": "file:///etc/passwd", "title": "Invalid", "snippets": ["No"]},
                {"url": "https://user:pass@example.test/private", "title": "Invalid", "snippets": ["No"]},
                {"url": "https://ok.example.test/path", "title": "Valid", "snippets": ["Yes"]},
            ]
        },
        "sources": {},
    }
    search = BraveContextSearch("test-key", retries=0)
    with patch(
        "urllib.request.build_opener",
        return_value=FakeOpener(FakeResponse(payload)),
    ):
        result = search.search({"query": "validate sources"})
    assert [item["url"] for item in result["sources"]] == [
        "https://ok.example.test/path"
    ]

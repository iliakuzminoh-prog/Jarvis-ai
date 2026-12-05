"""Opt-in live research connectors for Jarvis.

Search results are ephemeral evidence with provenance. This module does not scrape
arbitrary pages, store third-party snippets in the training corpus, or call hosted
language models. General web search is provided by an explicitly configured
SearXNG instance; Wikimedia search is the built-in public-source fallback.
"""
from __future__ import annotations

import html
import ipaddress
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Protocol
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen


USER_AGENT = (
    "JarvisResearch/0.1 "
    "(https://github.com/iliakuzminoh-prog/Jarvis-ai; respectful public-source search)"
)
DEFAULT_TIMEOUT_SECONDS = 8.0
MAX_RESPONSE_BYTES = 1_000_000
MAX_QUERY_CHARS = 500
MAX_RESULTS = 10
MAX_TITLE_CHARS = 300
MAX_SNIPPET_CHARS = 900
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_WIKIPEDIA_LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"


class ResearchError(RuntimeError):
    """A provider configuration or response error safe to show to the user."""


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, *, limit: int) -> list["SearchResult"]:
        ...


@dataclass(frozen=True)
class SearchResult:
    provider: str
    title: str
    url: str
    snippet: str
    published_at: str | None = None
    revised_at: str | None = None
    rights_status: str = "snippet_only"
    license: str | None = None
    license_url: str | None = None
    attribution: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "published_at": self.published_at,
            "revised_at": self.revised_at,
            "rights_status": self.rights_status,
            "license": self.license,
            "license_url": self.license_url,
            "attribution": self.attribution,
        }


@dataclass(frozen=True)
class ResearchReport:
    query: str
    status: str
    providers: tuple[str, ...]
    results: tuple[SearchResult, ...]
    provider_errors: dict[str, str]

    @property
    def count(self) -> int:
        return len(self.results)

    def as_dict(self) -> dict[str, Any]:
        return {
            "object": "jarvis.research",
            "query": self.query,
            "status": self.status,
            "providers": list(self.providers),
            "results": [item.as_dict() for item in self.results],
            "provider_errors": dict(self.provider_errors),
            "count": self.count,
        }


def _validate_query(query: str) -> str:
    if not isinstance(query, str):
        raise ValueError("query must be text")
    value = query.strip()
    if not value or len(value) > MAX_QUERY_CHARS:
        raise ValueError(
            "query must contain between 1 and "
            + str(MAX_QUERY_CHARS)
            + " characters"
        )
    return value


def _safe_https_url(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > 2_048:
        return None
    try:
        parsed = urlsplit(value.strip())
        if (
            parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None
        return urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, ""))
    except ValueError:
        return None


def _strip_markup(value: Any, *, limit: int = MAX_SNIPPET_CHARS) -> str:
    if not isinstance(value, str):
        return ""
    text = html.unescape(value)
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]*>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def _fetch_json(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    opener: Callable[..., Any] = urlopen,
) -> dict[str, Any]:
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="GET",
    )
    try:
        with opener(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if not isinstance(status, int) or not 200 <= status < 300:
                raise ResearchError("Search provider returned a non-success status")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except ResearchError:
        raise
    except Exception as error:
        raise ResearchError(
            "Search provider could not be reached (" + type(error).__name__ + ")"
        ) from error

    if len(raw) > MAX_RESPONSE_BYTES:
        raise ResearchError("Search provider response exceeded the size limit")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ResearchError("Search provider returned invalid JSON") from error
    if not isinstance(payload, dict):
        raise ResearchError("Search provider returned an invalid response")
    return payload


def _local_http_allowed(hostname: str) -> bool:
    host = hostname.lower().strip("[]")
    if host in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class WikipediaSearchProvider:
    """Search one Wikimedia Wikipedia language edition through its public API."""

    def __init__(
        self,
        language: str = "ru",
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        opener: Callable[..., Any] = urlopen,
    ) -> None:
        if not isinstance(language, str) or not re.fullmatch(r"[a-z]{2,3}", language):
            raise ValueError("Wikipedia language must be a short language code")
        if not 1.0 <= float(timeout) <= 30.0:
            raise ValueError("timeout must be between 1 and 30 seconds")
        self.language = language
        self.name = "wikipedia-" + language
        self.timeout = float(timeout)
        self.opener = opener

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        value = _validate_query(query)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_RESULTS:
            raise ValueError("limit must be between 1 and " + str(MAX_RESULTS))

        host = self.language + ".wikipedia.org"
        parameters = {
            "action": "query",
            "generator": "search",
            "gsrsearch": value,
            "gsrnamespace": "0",
            "gsrlimit": str(limit),
            "prop": "extracts|info|revisions",
            "explaintext": "1",
            "exintro": "1",
            "exchars": "1200",
            "inprop": "url",
            "rvprop": "ids|timestamp",
            "format": "json",
            "formatversion": "2",
        }
        endpoint = "https://" + host + "/w/api.php?" + urlencode(parameters)
        payload = _fetch_json(endpoint, timeout=self.timeout, opener=self.opener)
        query_data = payload.get("query")
        pages = query_data.get("pages", []) if isinstance(query_data, dict) else []
        if not isinstance(pages, list):
            raise ResearchError("Wikipedia returned an unexpected page list")

        results: list[SearchResult] = []
        for page in pages[:limit]:
            if not isinstance(page, dict):
                continue
            title = _strip_markup(page.get("title"), limit=MAX_TITLE_CHARS)
            snippet = _strip_markup(page.get("extract"), limit=MAX_SNIPPET_CHARS)
            page_url = _safe_https_url(page.get("fullurl"))
            page_host = urlsplit(page_url).hostname if page_url else None
            if not title or not snippet or page_host != host:
                continue
            revisions = page.get("revisions")
            revision = revisions[0] if isinstance(revisions, list) and revisions else {}
            if not isinstance(revision, dict):
                revision = {}
            timestamp = revision.get("timestamp")
            if timestamp is not None and not isinstance(timestamp, str):
                timestamp = None
            results.append(
                SearchResult(
                    provider=self.name,
                    title=title,
                    url=page_url,
                    snippet=snippet,
                    revised_at=timestamp,
                    rights_status="licensed_excerpt",
                    license="CC BY-SA 4.0",
                    license_url=_WIKIPEDIA_LICENSE_URL,
                    attribution="Wikipedia contributors",
                )
            )
        return results


class SearxngSearchProvider:
    """Use a user-configured SearXNG JSON endpoint for general web search."""

    name = "searxng"

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        opener: Callable[..., Any] = urlopen,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("SearXNG URL must be non-empty text")
        try:
            parsed = urlsplit(base_url.strip())
            hostname = parsed.hostname
            if (
                parsed.scheme not in {"https", "http"}
                or not hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError
            if parsed.scheme == "http" and not _local_http_allowed(hostname):
                raise ValueError
            if parsed.port is not None and not 1 <= parsed.port <= 65_535:
                raise ValueError
        except ValueError as error:
            raise ValueError(
                "SearXNG must use HTTPS; plain HTTP is allowed only for localhost"
            ) from error
        if not 1.0 <= float(timeout) <= 30.0:
            raise ValueError("timeout must be between 1 and 30 seconds")

        clean_path = parsed.path.rstrip("/")
        endpoint_path = (
            clean_path if clean_path.endswith("/search") else clean_path + "/search"
        )
        self.endpoint = urlunsplit(
            (parsed.scheme, parsed.netloc, endpoint_path, "", "")
        )
        self.timeout = float(timeout)
        self.opener = opener

    def search(self, query: str, *, limit: int = 5) -> list[SearchResult]:
        value = _validate_query(query)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_RESULTS:
            raise ValueError("limit must be between 1 and " + str(MAX_RESULTS))
        url = self.endpoint + "?" + urlencode(
            {
                "q": value,
                "format": "json",
                "language": "all",
                "safesearch": "1",
                "categories": "general",
            }
        )
        payload = _fetch_json(url, timeout=self.timeout, opener=self.opener)
        raw_results = payload.get("results", [])
        if not isinstance(raw_results, list):
            raise ResearchError("SearXNG returned an unexpected result list")

        results: list[SearchResult] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            title = _strip_markup(item.get("title"), limit=MAX_TITLE_CHARS)
            snippet = _strip_markup(item.get("content"))
            source_url = _safe_https_url(item.get("url"))
            if not title or not source_url:
                continue
            published_at = item.get("publishedDate")
            if not isinstance(published_at, str) or len(published_at) > 80:
                published_at = None
            results.append(
                SearchResult(
                    provider=self.name,
                    title=title,
                    url=source_url,
                    snippet=snippet,
                    published_at=published_at,
                    rights_status="snippet_only",
                    attribution=(
                        "SearXNG search result; source-page rights remain applicable"
                    ),
                )
            )
            if len(results) >= limit:
                break
        return results


class ResearchService:
    """Query independent public-source providers and preserve their provenance."""

    def __init__(
        self,
        providers: list[SearchProvider] | tuple[SearchProvider, ...],
    ) -> None:
        if not providers:
            raise ValueError("At least one research provider is required")
        self.providers = tuple(providers)
        names = [provider.name for provider in self.providers]
        if len(set(names)) != len(names):
            raise ValueError("Research provider names must be unique")

    @property
    def provider_names(self) -> tuple[str, ...]:
        return tuple(provider.name for provider in self.providers)

    def search(self, query: str, *, limit: int = 5) -> ResearchReport:
        value = _validate_query(query)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_RESULTS:
            raise ValueError("limit must be between 1 and " + str(MAX_RESULTS))

        batches: list[list[SearchResult]] = []
        errors: dict[str, str] = {}
        for provider in self.providers:
            try:
                batches.append(provider.search(value, limit=limit))
            except Exception as error:
                errors[provider.name] = type(error).__name__
                batches.append([])

        results: list[SearchResult] = []
        seen_urls: set[str] = set()
        for index in range(limit):
            for batch in batches:
                if index >= len(batch):
                    continue
                result = batch[index]
                canonical = result.url.rstrip("/").casefold()
                if canonical in seen_urls:
                    continue
                seen_urls.add(canonical)
                results.append(result)
                if len(results) >= limit:
                    break
            if len(results) >= limit:
                break

        if results:
            status = "ok"
        elif errors:
            status = "unavailable"
        else:
            status = "no_results"
        return ResearchReport(
            query=value,
            status=status,
            providers=self.provider_names,
            results=tuple(results),
            provider_errors=errors,
        )


def build_research_service(
    *,
    searxng_url: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    opener: Callable[..., Any] = urlopen,
) -> ResearchService:
    """Create built-in Wikimedia providers and optional configured SearXNG."""
    providers: list[SearchProvider] = []
    if searxng_url:
        providers.append(
            SearxngSearchProvider(
                searxng_url,
                timeout=timeout,
                opener=opener,
            )
        )
    providers.extend(
        [
            WikipediaSearchProvider("ru", timeout=timeout, opener=opener),
            WikipediaSearchProvider("en", timeout=timeout, opener=opener),
        ]
    )
    return ResearchService(providers)

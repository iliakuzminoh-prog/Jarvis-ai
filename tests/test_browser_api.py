from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from urllib.request import Request, urlopen

from brain.server import create_server


class StubBrowserService:
    search_available = True

    def search(self, query: str, *, limit: int = 8):
        return {
            "object": "jarvis.browser_search",
            "query": query,
            "status": "ok",
            "providers": ["stub-search"],
            "count": 1,
            "results": [{
                "provider": "stub-search",
                "title": "Public reference",
                "url": "https://example.com/reference",
                "snippet": "A concise source excerpt.",
                "published_at": "2026-12-01",
            }],
            "provider_errors": {},
        }

    def open(self, url: str):
        return {
            "object": "jarvis.browser_page",
            "requested_url": url,
            "url": url,
            "title": "Public reference",
            "description": "A test page.",
            "text": "Visible page text.",
            "content_type": "text/html",
            "status_code": 200,
            "fetched_at": "2026-12-01T10:00:00+00:00",
            "published_at": "2026-11-30",
            "word_count": 3,
            "truncated": False,
        }


class StubRuntime:
    config = SimpleNamespace(vocab_size=512)
    browser_service = StubBrowserService()


def _post(base_url: str, path: str, payload: dict):
    raw = json.dumps(payload).encode("utf-8")
    request = Request(
        base_url + path,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=5) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def test_browser_search_and_open_api_routes() -> None:
    server = create_server(StubRuntime(), host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        search_status, search = _post(
            base_url,
            "/api/v1/browser/search",
            {"query": "public reference", "limit": 4},
        )
        assert search_status == 200
        assert search["results"][0]["url"] == "https://example.com/reference"
        assert search["results"][0]["published_at"] == "2026-12-01"

        open_status, page = _post(
            base_url,
            "/api/v1/browser/open",
            {"url": "https://example.com/reference"},
        )
        assert open_status == 200
        assert page["title"] == "Public reference"
        assert page["text"] == "Visible page text."
        assert page["published_at"] == "2026-11-30"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from brain.console import send_chat, validate_local_api_url
from brain.knowledge import build_index
from brain.research import ResearchService, SearchResult
from brain.memory import PersistentMemoryStore
from brain.library import DocumentLibrary
from brain.workspace import WorkspaceAgent
from brain.project_inspector import ProjectInspector
from brain.coding_agent import CodingAgent
from brain.commands import CustomCommandResolver, CustomCommandStore
from brain.model import JarvisLanguageModel, ModelConfig
from brain.server import JarvisRuntime, create_server
from brain.tokenizer import JarvisTokenizer


class FakeRuntime:
    completion_engine = "test-runtime"
    local_tool_names: tuple[str, ...] = ()
    model_name = "jarvis-test-checkpoint"
    device = "cpu"
    parameter_count = 12345
    config = SimpleNamespace(context_length=64, vocab_size=512)

    def complete(self, messages, **options):
        last_message = messages[-1]["content"]
        answer = "Jarvis local test reply: " + last_message
        return answer, 17, 6

    def route_question(self, question, *, messages=None, **options):
        assert messages
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == question
        return {
            "answer": "Jarvis local test reply: " + question,
            "engine": "test-runtime",
            "prompt_tokens": 17 + len(messages),
            "completion_tokens": 6,
            "knowledge_available": False,
            "knowledge_found": False,
            "knowledge_confidence": 0.0,
            "supporting_source_count": 0,
            "knowledge_reason": "knowledge_index_not_configured",
            "sources": [],
        }


@pytest.fixture
def local_api():
    server = create_server(FakeRuntime(), host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://127.0.0.1:{port}"
    try:
        yield base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.fixture
def local_api_with_capabilities(tmp_path: Path):
    runtime = FakeRuntime()
    runtime.memory_store = PersistentMemoryStore(tmp_path / "memory.sqlite")
    runtime.document_library = DocumentLibrary(
        tmp_path / "library.sqlite",
        import_root=tmp_path / "document-imports",
    )
    runtime.workspace_agent = WorkspaceAgent(tmp_path / "workspace")
    runtime.project_inspector = ProjectInspector(runtime.workspace_agent.root)

    class ApiFakeCodingGenerator:
        def __call__(self, prompt: str, max_tokens: int) -> str:
            if "JARVIS_CODING_PLAN" in prompt:
                return (
                    '{"summary":"Set the sample value to 42","steps":["Inspect main.py","Update the value"],'
                    '"files":["main.py"],"checks":["python-compileall"]}'
                )
            if "JARVIS_CODING_PATCH" in prompt:
                return '{"changes":[{"path":"main.py","summary":"Update the value","content":"value = 42\\n"}]}'
            raise AssertionError("Unexpected coding-agent prompt")

    runtime.coding_agent = CodingAgent(runtime.workspace_agent, ApiFakeCodingGenerator())
    runtime.command_store = CustomCommandStore(tmp_path / "commands.sqlite")

    class ApiFakeCommandSelector:
        def __call__(self, prompt: str, max_tokens: int) -> str:
            payload = json.loads(prompt.splitlines()[-1])
            query = payload["query"].casefold()
            candidates = payload["candidates"]
            relevant = any(
                marker in query
                for marker in ("компил", "сборк", "ошиб", "проект", "код")
            )
            selected_id = candidates[0]["id"] if relevant and candidates else None
            return json.dumps({"command_id": selected_id})

    runtime.command_resolver = CustomCommandResolver(
        runtime.command_store,
        ApiFakeCommandSelector(),
    )
    server = create_server(runtime, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def _request(url: str, *, method: str = "GET", payload: dict | None = None, key: str | None = None):
    headers = {}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if key:
        headers["Authorization"] = "Bearer " + key
    request = Request(url, data=data, headers=headers, method=method)
    with urlopen(request, timeout=5) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def test_coding_agent_api_plan_propose_review_and_apply_requires_confirmation(
    local_api_with_capabilities: str,
) -> None:
    base = local_api_with_capabilities
    _, listed = _request(
        base + "/api/v1/workspace/list",
        method="POST",
        payload={"limit": 20},
    )
    assert listed["count"] == 0
    _, created = _request(
        base + "/api/v1/workspace/write",
        method="POST",
        payload={
            "path": "main.py",
            "content": "value = 1\n",
            "confirmed": True,
        },
    )
    assert created["written"] is True

    _, plan = _request(
        base + "/api/v1/coding/plan",
        method="POST",
        payload={"task": "Set the sample value to 42."},
    )
    assert plan["status"] == "planned"
    session_id = plan["session_id"]

    _, proposal = _request(
        base + "/api/v1/coding/propose",
        method="POST",
        payload={"session_id": session_id},
    )
    assert proposal["status"] == "proposed"
    assert proposal["count"] == 1

    with pytest.raises(HTTPError) as not_reviewed:
        _request(
            base + "/api/v1/coding/apply",
            method="POST",
            payload={"session_id": session_id, "confirmed": True},
        )
    assert not_reviewed.value.code == 422

    _, review = _request(
        base + "/api/v1/coding/review",
        method="POST",
        payload={"session_id": session_id},
    )
    assert review["apply_allowed"] is True
    assert review["files"][0]["syntax_checked"] is True

    with pytest.raises(HTTPError) as denied:
        _request(
            base + "/api/v1/coding/apply",
            method="POST",
            payload={"session_id": session_id, "confirmed": False},
        )
    assert denied.value.code == 403

    _, applied = _request(
        base + "/api/v1/coding/apply",
        method="POST",
        payload={"session_id": session_id, "confirmed": True},
    )
    assert applied["status"] == "applied"
    _, file = _request(
        base + "/api/v1/workspace/read",
        method="POST",
        payload={"path": "main.py"},
    )
    assert file["content"] == "value = 42\n"


def test_custom_command_api_save_update_match_and_delete_requires_confirmation(
    local_api_with_capabilities: str,
) -> None:
    base = local_api_with_capabilities
    command = {
        "name": "Проверка проекта",
        "description": "Проверить сборку и найти причины ошибок.",
        "instructions": "Сначала изучи ошибки, затем объясни причину и предложи безопасное исправление.",
        "examples": [
            "проверь проект",
            "разберись со сбоями сборки",
            "почему не компилируется",
        ],
        "enabled": True,
    }

    with pytest.raises(HTTPError) as denied_save:
        _request(
            base + "/api/v1/commands/save",
            method="POST",
            payload={**command, "confirmed": False},
        )
    assert denied_save.value.code == 403

    status, saved = _request(
        base + "/api/v1/commands/save",
        method="POST",
        payload={**command, "confirmed": True},
    )
    assert status == 201
    command_id = saved["command"]["id"]

    _, matched = _request(
        base + "/api/v1/commands/match",
        method="POST",
        payload={"query": "проверь проектом", "limit": 5},
    )
    assert matched["count"] == 1
    assert matched["selected_command"]["id"] == command_id
    assert matched["selection_mode"] == "high_confidence_match"

    updated_command = {
        **command,
        "command_id": command_id,
        "name": "Анализ проекта",
        "description": "Аккуратно изучить структуру проекта.",
        "instructions": "Составь план исследования, не меняй файлы автоматически.",
        "examples": ["изучи проект", "разбери структуру приложения"],
        "confirmed": True,
    }
    status, updated = _request(
        base + "/api/v1/commands/save",
        method="POST",
        payload=updated_command,
    )
    assert status == 200
    assert updated["command"]["id"] == command_id
    assert updated["command"]["name"] == "Анализ проекта"

    _, semantic = _request(
        base + "/api/v1/commands/match",
        method="POST",
        payload={"query": "помоги выяснить почему компилятор ломается при сборке", "limit": 5},
    )
    assert semantic["count"] == 1
    assert semantic["selection_mode"] == "local_model_semantic_review"
    assert semantic["selected_command"]["id"] == command_id

    _, unrelated = _request(
        base + "/api/v1/commands/match",
        method="POST",
        payload={"query": "объясни устройство атома простыми словами", "limit": 5},
    )
    assert unrelated["selected_command"] is None
    assert unrelated["selection_mode"] == "model_no_match"

    _, disabled = _request(
        base + "/api/v1/commands/save",
        method="POST",
        payload={
            **updated_command,
            "enabled": False,
        },
    )
    assert disabled["command"]["enabled"] is False
    _, no_match = _request(
        base + "/api/v1/commands/match",
        method="POST",
        payload={"query": "изучи проект", "limit": 5},
    )
    assert no_match["selected_command"] is None
    assert no_match["count"] == 0
    assert no_match["selection_mode"] == "no_commands"

    with pytest.raises(HTTPError) as denied_delete:
        _request(
            base + "/api/v1/commands/delete",
            method="POST",
            payload={"command_id": command_id, "confirmed": False},
        )
    assert denied_delete.value.code == 403

    _, deleted = _request(
        base + "/api/v1/commands/delete",
        method="POST",
        payload={"command_id": command_id, "confirmed": True},
    )
    assert deleted["deleted"] is True


def test_memory_api_requires_confirmation_persists_recalls_and_deletes(
    local_api_with_capabilities: str,
) -> None:
    base = local_api_with_capabilities
    with pytest.raises(HTTPError) as denied:
        _request(
            base + "/api/v1/memory/remember",
            method="POST",
            payload={"content": "User prefers Russian interface.", "confirmed": False},
        )
    assert denied.value.code == 403

    status, stored = _request(
        base + "/api/v1/memory/remember",
        method="POST",
        payload={
            "content": "User prefers a Russian interface and concise answers.",
            "category": "preferences",
            "tags": ["language", "style"],
            "confirmed": True,
        },
    )
    assert status == 201
    memory_id = stored["entry"]["id"]

    _, recalled = _request(
        base + "/api/v1/memory/recall",
        method="POST",
        payload={"query": "Russian interface", "limit": 3},
    )
    assert recalled["count"] == 1
    assert recalled["entries"][0]["id"] == memory_id

    _, deleted = _request(
        base + "/api/v1/memory/forget",
        method="POST",
        payload={"memory_id": memory_id},
    )
    assert deleted["deleted"] is True


def test_document_library_api_requires_approval_and_indexes_private_sources(
    local_api_with_capabilities: str,
) -> None:
    base = local_api_with_capabilities
    payload = {
        "title": "Project architecture",
        "content": "Jarvis uses a local document library with SQLite full text search.",
        "source_ref": "user:architecture-note",
        "rights_basis": "user-created private note",
        "tags": ["jarvis", "architecture"],
    }
    with pytest.raises(HTTPError) as denied:
        _request(
            base + "/api/v1/library/add",
            method="POST",
            payload={**payload, "approved_for_retrieval": False},
        )
    assert denied.value.code == 403

    status, added = _request(
        base + "/api/v1/library/add",
        method="POST",
        payload={**payload, "approved_for_retrieval": True},
    )
    assert status == 201
    document_id = added["document"]["id"]

    _, searched = _request(
        base + "/api/v1/library/search",
        method="POST",
        payload={"query": "SQLite document library"},
    )
    assert searched["count"] == 1
    assert searched["results"][0]["id"] == document_id

    _, deleted = _request(
        base + "/api/v1/library/delete",
        method="POST",
        payload={"document_id": document_id},
    )
    assert deleted["deleted"] is True



def test_project_inspection_api_is_read_only_and_returns_project_evidence(
    local_api_with_capabilities: str,
) -> None:
    base = local_api_with_capabilities
    _, created = _request(
        base + "/api/v1/workspace/write",
        method="POST",
        payload={
            "path": "sample/package.json",
            "content": json.dumps({
                "name": "sample-ui",
                "scripts": {"build": "vite build", "test": "vitest"},
            }),
            "confirmed": True,
        },
    )
    assert created["written"] is True

    _, report = _request(
        base + "/api/v1/workspace/inspect",
        method="POST",
        payload={"probe_toolchains": False},
    )
    assert report["object"] == "jarvis.project_inspection"
    assert report["executed_project_code"] is False
    assert report["scanned_files"] == 1
    assert report["projects"][0]["language"] == "Node.js"
    assert report["projects"][0]["details"]["package_name"] == "sample-ui"



def test_capability_catalog_reports_only_real_runtime_services(
    local_api_with_capabilities: str,
) -> None:
    base = local_api_with_capabilities
    status, catalog = _request(
        base + "/api/v1/capabilities/list",
        method="POST",
        payload={},
    )
    assert status == 200
    assert catalog["object"] == "jarvis.capability_catalog"
    assert catalog["total"] == len(catalog["capabilities"])
    assert catalog["available_count"] + catalog["unavailable_count"] == catalog["total"]

    items = {item["capability_id"]: item for item in catalog["capabilities"]}
    assert items["memory.remember"]["available"] is True
    assert items["library.search"]["available"] is True
    assert items["workspace.inspect"]["available"] is True
    assert items["coding.plan"]["available"] is True
    assert items["research.web"]["available"] is False
    assert items["knowledge.search"]["available"] is False
    assert items["workspace.write"]["confirmation"] != "Не требуется"

    ids = [item["capability_id"] for item in catalog["capabilities"]]
    assert len(ids) == len(set(ids))


def test_workspace_preview_accepts_files_above_default_api_body_limit(
    local_api_with_capabilities: str,
) -> None:
    base = local_api_with_capabilities
    content = "x" * 1_100_000
    _, preview = _request(
        base + "/api/v1/workspace/preview-write",
        method="POST",
        payload={"path": "large-notes.txt", "content": content},
    )
    assert preview["exists"] is False
    assert preview["changed"] is True
    assert preview["proposed_sha256"] == hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def test_workspace_api_previews_writes_and_requires_confirmation_for_checks(
    local_api_with_capabilities: str,
) -> None:
    base = local_api_with_capabilities
    code = "value = 42\n"
    _, preview = _request(
        base + "/api/v1/workspace/preview-write",
        method="POST",
        payload={"path": "src/main.py", "content": code},
    )
    assert preview["exists"] is False
    assert preview["changed"] is True

    with pytest.raises(HTTPError) as denied_write:
        _request(
            base + "/api/v1/workspace/write",
            method="POST",
            payload={"path": "src/main.py", "content": code, "confirmed": False},
        )
    assert denied_write.value.code == 403

    _, written = _request(
        base + "/api/v1/workspace/write",
        method="POST",
        payload={"path": "src/main.py", "content": code, "confirmed": True},
    )
    assert written["written"] is True

    _, read = _request(
        base + "/api/v1/workspace/read",
        method="POST",
        payload={"path": "src/main.py"},
    )
    assert read["content"] == code

    with pytest.raises(HTTPError) as denied_check:
        _request(
            base + "/api/v1/workspace/check",
            method="POST",
            payload={"profile": "python-compileall", "confirmed": False},
        )
    assert denied_check.value.code == 403

    _, checked = _request(
        base + "/api/v1/workspace/check",
        method="POST",
        payload={
            "profile": "python-compileall",
            "confirmed": True,
            "timeout_seconds": 30,
        },
    )
    assert checked["passed"] is True
    assert checked["shell_used"] is False


def test_ask_api_forwards_selected_custom_command_to_desktop_client() -> None:
    class RuntimeWithSelectedCommand(FakeRuntime):
        def route_question(self, question, *, messages=None, **options):
            result = super().route_question(
                question,
                messages=messages,
                **options,
            )
            result["custom_command"] = {
                "id": "test-command-id",
                "name": "Проверка проекта",
                "selection_mode": "local_model_semantic_review",
            }
            return result

    server = create_server(RuntimeWithSelectedCommand(), host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        _, response = _request(
            base_url + "/api/v1/ask",
            method="POST",
            payload={"question": "Разберись с проектом.", "max_tokens": 16},
        )
        assert response["custom_command"] == {
            "id": "test-command-id",
            "name": "Проверка проекта",
            "selection_mode": "local_model_semantic_review",
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_local_health_models_and_openapi(local_api: str) -> None:
    status, health = _request(local_api + "/api/v1/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["offline_inference"] is True
    assert health["model"] == "jarvis-test-checkpoint"
    assert health["local_tools"] == []
    assert health["knowledge_available"] is False
    assert health["knowledge_documents"] == 0
    assert health["project_inspector_enabled"] is False

    status, models = _request(local_api + "/api/v1/models")
    assert status == 200
    assert models["data"][0]["owned_by"] == "jarvis"
    assert models["data"][0]["parameters"] == 12345

    status, spec = _request(local_api + "/api/v1/openapi.json")
    assert status == 200
    assert spec["info"]["title"] == "Jarvis Local API"
    assert "/api/v1/coding/plan" in spec["paths"]
    assert "/api/v1/coding/propose" in spec["paths"]
    assert "/api/v1/coding/review" in spec["paths"]
    assert "/api/v1/coding/apply" in spec["paths"]
    assert "/api/v1/commands/list" in spec["paths"]
    assert "/api/v1/commands/save" in spec["paths"]
    assert "/api/v1/commands/delete" in spec["paths"]
    assert "/api/v1/commands/match" in spec["paths"]
    assert "/api/v1/workspace/inspect" in spec["paths"]
    assert "use_web_research" in spec["paths"]["/api/v1/ask"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]
    assert "/api/v1/chat" in spec["paths"]
    assert "/api/v1/generate" in spec["paths"]
    assert "/api/v1/ask" in spec["paths"]
    assert "/api/v1/knowledge/search" in spec["paths"]
    assert "/api/v1/knowledge/answer" in spec["paths"]
    ask_schema = spec["paths"]["/api/v1/ask"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    assert {
        tuple(sorted(item["required"]))
        for item in ask_schema["oneOf"]
    } == {("messages",), ("question",)}


def test_native_chat_and_generate_endpoints(local_api: str) -> None:
    status, chat = _request(
        local_api + "/api/v1/chat",
        method="POST",
        payload={
            "messages": [{"role": "user", "content": "Привет, Jarvis"}],
            "max_tokens": 16,
            "top_k": 1,
        },
    )
    assert status == 200
    assert chat["object"] == "jarvis.chat"
    assert chat["engine"] == "test-runtime"
    assert chat["message"]["role"] == "assistant"
    assert "Привет, Jarvis" in chat["message"]["content"]
    assert chat["usage"]["prompt_tokens"] == 17

    status, generated = _request(
        local_api + "/api/v1/generate",
        method="POST",
        payload={"prompt": "Сделай краткое резюме", "max_tokens": 12},
    )
    assert status == 200
    assert generated["object"] == "jarvis.generation"
    assert generated["engine"] == "test-runtime"
    assert "Сделай краткое резюме" in generated["text"]


def test_openai_shaped_compatibility_route_is_only_a_local_adapter(local_api: str) -> None:
    status, response = _request(
        local_api + "/v1/chat/completions",
        method="POST",
        payload={"messages": [{"role": "user", "content": "test"}], "max_tokens": 4},
    )
    assert status == 200
    assert response["object"] == "chat.completion"
    assert response["engine"] == "test-runtime"
    assert response["knowledge_found"] is False
    assert response["choices"][0]["message"]["role"] == "assistant"


def test_ask_accepts_conversation_history_and_rejects_ambiguous_payloads(
    local_api: str,
) -> None:
    history = [
        {"role": "user", "content": "Первый вопрос"},
        {"role": "assistant", "content": "Первый ответ"},
        {"role": "user", "content": "Проверь сохранение контекста"},
    ]
    status, response = _request(
        local_api + "/api/v1/ask",
        method="POST",
        payload={"messages": history, "max_tokens": 16},
    )
    assert status == 200
    assert response["message"]["content"] == (
        "Jarvis local test reply: Проверь сохранение контекста"
    )
    assert response["engine"] == "test-runtime"
    assert response["usage"]["prompt_tokens"] == 20

    with pytest.raises(HTTPError) as both_inputs:
        _request(
            local_api + "/api/v1/ask",
            method="POST",
            payload={
                "question": "Вопрос",
                "messages": history,
            },
        )
    assert both_inputs.value.code == 400

    with pytest.raises(HTTPError) as invalid_history:
        _request(
            local_api + "/api/v1/ask",
            method="POST",
            payload={
                "messages": [
                    {"role": "user", "content": "Вопрос"},
                    {"role": "assistant", "content": "Ответ"},
                ],
            },
        )
    assert invalid_history.value.code == 400


def test_compatibility_route_rejects_history_that_does_not_end_with_user(
    local_api: str,
) -> None:
    with pytest.raises(HTTPError) as invalid:
        _request(
            local_api + "/v1/chat/completions",
            method="POST",
            payload={
                "messages": [
                    {"role": "user", "content": "Question"},
                    {"role": "assistant", "content": "Previous answer"},
                ]
            },
        )
    assert invalid.value.code == 400


def test_api_rejects_invalid_requests_and_unknown_routes(local_api: str) -> None:
    with pytest.raises(HTTPError) as bad_messages:
        _request(
            local_api + "/api/v1/chat",
            method="POST",
            payload={"messages": []},
        )
    assert bad_messages.value.code == 400
    error = json.loads(bad_messages.value.read().decode("utf-8"))
    assert error["error"]["type"] == "invalid_request_error"

    with pytest.raises(HTTPError) as unknown:
        _request(
            local_api + "/api/v1/not-a-route",
            method="POST",
            payload={"prompt": "test"},
        )
    assert unknown.value.code == 404


def test_live_research_is_opt_in_and_disabled_by_default(local_api: str) -> None:
    status, health = _request(local_api + "/api/v1/health")
    assert status == 200
    assert health["web_research_enabled"] is False
    assert health["web_research_providers"] == []

    with pytest.raises(HTTPError) as unavailable:
        _request(
            local_api + "/api/v1/ask",
            method="POST",
            payload={
                "question": "Find recent public information",
                "use_web_research": True,
            },
        )
    assert unavailable.value.code == 503
    error = json.loads(unavailable.value.read().decode("utf-8"))
    assert error["error"]["type"] == "web_research_unavailable"


def test_knowledge_routes_report_missing_local_index(local_api: str) -> None:
    for path, payload in (
        ("/api/v1/knowledge/search", {"query": "столица Германии"}),
        ("/api/v1/knowledge/answer", {"query": "столица Германии"}),
    ):
        with pytest.raises(HTTPError) as unavailable:
            _request(local_api + path, method="POST", payload=payload)
        assert unavailable.value.code == 503
        error = json.loads(unavailable.value.read().decode("utf-8"))
        assert error["error"]["type"] == "knowledge_index_unavailable"


def test_api_key_is_required_when_configured() -> None:
    key = "test-local-key-" + ("x" * 24)
    server = create_server(FakeRuntime(), host="127.0.0.1", port=0, api_key=key)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with pytest.raises(HTTPError) as unauthorized:
            _request(base_url + "/api/v1/health")
        assert unauthorized.value.code == 401
        status, response = _request(base_url + "/api/v1/health", key=key)
        assert status == 200
        assert response["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_console_sends_messages_only_to_loopback_api(local_api: str) -> None:
    response = send_chat(
        local_api,
        [{"role": "user", "content": "Проверь локальный API"}],
        max_tokens=8,
        top_k=1,
    )
    assert response["message"]["content"] == "Jarvis local test reply: Проверь локальный API"
    assert response["usage"]["completion_tokens"] == 6
    assert response["engine"] == "test-runtime"


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:8765",
        "http://example.com:8765",
        "http://192.168.1.2:8765",
        "http://user:pass@127.0.0.1:8765",
        "http://127.0.0.1:8765/path-that-calls-something",
    ],
)
def test_console_refuses_non_local_or_ambiguous_urls(url: str) -> None:
    with pytest.raises(ValueError):
        validate_local_api_url(url)


def test_console_normalizes_ipv4_local_url() -> None:
    assert validate_local_api_url("http://127.0.0.1:8765") == (
        "http://127.0.0.1:8765/api/v1/ask"
    )
    assert validate_local_api_url("http://127.0.0.1:8765/api/v1/chat") == (
        "http://127.0.0.1:8765/api/v1/ask"
    )



def test_real_jarvis_api_searches_local_knowledge_and_abstains(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "tokenizer-corpus.txt"
    corpus.write_text(
        "\n".join(
            [
                "<|user|> Привет, Jarvis.",
                "<|assistant|> Здравствуйте. Я локальная модель.",
                "<|user|> What is two plus two?",
                "<|assistant|> The answer is four.",
                "<|user|> Назови столицу Германии.",
                "<|assistant|> Берлин.",
            ]
        ),
        encoding="utf-8",
    )
    tokenizer = JarvisTokenizer.train(
        corpus,
        tmp_path / "jarvis-tokenizer",
        vocab_size=512,
    )
    tokenizer_path = tmp_path / "jarvis-tokenizer.model"
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=96,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=4,
        dropout=0.0,
    )
    model = JarvisLanguageModel(config)
    checkpoint_path = tmp_path / "jarvis-smoke.pt"
    import torch

    torch.save(
        {
            "format_version": 2,
            "config": config.to_dict(),
            "model_state": model.state_dict(),
            "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        },
        checkpoint_path,
    )

    source_path = tmp_path / "approved-knowledge.jsonl"
    source_path.write_text(
        json.dumps(
            {
                "text": (
                    "Берлин является столицей Германии. Он расположен на северо-востоке "
                    "страны и является крупнейшим городом Германии."
                ),
                "source": "jarvis-test-knowledge",
                "source_id": "de-capital-1",
                "title": "Столица Германии: Берлин",
                "source_url": "https://example.org/germany-capital",
                "license": "CC0-1.0",
                "approved": True,
                "language": "ru",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    knowledge_path = tmp_path / "knowledge.sqlite"
    build_index([source_path], knowledge_path)
    class FixtureResearchProvider:
        name = "fixture-web"

        def search(self, query: str, *, limit: int):
            return [
                SearchResult(
                    provider=self.name,
                    title="Fixture source about the future match",
                    url="https://example.org/fixture-match",
                    snippet="A deterministic test excerpt. It is not a real-world claim.",
                )
            ][:limit]

    runtime = JarvisRuntime(
        checkpoint_path,
        tokenizer_path,
        device="cpu",
        knowledge_index_path=knowledge_path,
        research_service=ResearchService([FixtureResearchProvider()]),
    )
    server = create_server(runtime, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        _, health = _request(base_url + "/api/v1/health")
        assert health["knowledge_available"] is True
        assert health["knowledge_documents"] == 1

        _, search = _request(
            base_url + "/api/v1/knowledge/search",
            method="POST",
            payload={"query": "Какая столица Германии?"},
        )
        assert search["engine"] == "local_retrieval"
        assert search["count"] >= 1
        assert search["results"][0]["title"] == "Столица Германии: Берлин"

        _, evidence = _request(
            base_url + "/api/v1/knowledge/answer",
            method="POST",
            payload={"query": "Какая столица Германии?"},
        )
        assert evidence["found"] is True
        assert evidence["policy"] == "extractive_local_evidence"
        assert evidence["reason"] == "local_source_passage_found"
        assert evidence["supporting_source_count"] == 1
        assert "Берлин" in evidence["answer"]
        assert evidence["sources"][0]["source_url"] == "https://example.org/germany-capital"

        _, answer = _request(
            base_url + "/api/v1/ask",
            method="POST",
            payload={"question": "Какая столица Германии?", "max_tokens": 8},
        )
        assert answer["engine"] == "local_retrieval"
        assert answer["knowledge_found"] is True
        assert answer["supporting_source_count"] == 1
        assert answer["knowledge_reason"] == "local_source_passage_found"
        assert "Берлин" in answer["message"]["content"]
        assert answer["sources"][0]["source_url"] == "https://example.org/germany-capital"

        _, android_compat = _request(
            base_url + "/v1/chat/completions",
            method="POST",
            payload={
                "messages": [
                    {"role": "user", "content": "Какая столица Германии?"}
                ],
                "max_tokens": 8,
            },
        )
        assert android_compat["engine"] == "local_retrieval"
        assert android_compat["knowledge_found"] is True
        assert "Берлин" in android_compat["choices"][0]["message"]["content"]
        assert android_compat["sources"][0]["source_url"] == "https://example.org/germany-capital"

        _, android_fallback = _request(
            base_url + "/v1/chat/completions",
            method="POST",
            payload={
                "messages": [
                    {"role": "user", "content": "Кто выиграет футбольный матч завтра?"}
                ],
                "max_tokens": 2,
            },
        )
        assert android_fallback["knowledge_found"] is False
        assert android_fallback["engine"] == "transformer"

        _, android_strict = _request(
            base_url + "/v1/chat/completions",
            method="POST",
            payload={
                "messages": [
                    {"role": "user", "content": "Кто выиграет футбольный матч завтра?"}
                ],
                "max_tokens": 2,
                "allow_transformer_fallback": False,
            },
        )
        assert android_strict["knowledge_found"] is False
        assert android_strict["engine"] == "local_retrieval"
        assert "не найдено достаточно подтверждений" in (
            android_strict["choices"][0]["message"]["content"].lower()
        )

        _, calculated = _request(
            base_url + "/api/v1/ask",
            method="POST",
            payload={"question": "Ответь только числом: 19 + 23.", "max_tokens": 8},
        )
        assert calculated["engine"] == "local_calculator"
        assert calculated["message"]["content"] == "42"

        _, unknown = _request(
            base_url + "/api/v1/ask",
            method="POST",
            payload={"question": "Кто выиграет футбольный матч завтра?", "max_tokens": 2},
        )
        assert unknown["knowledge_found"] is False
        assert unknown["knowledge_available"] is True
        assert unknown["engine"] == "local_retrieval"
        assert unknown["supporting_source_count"] == 0
        assert unknown["knowledge_reason"] == "no_matching_passages"
        assert "не найдено достаточно подтверждений" in unknown["message"]["content"].lower()
        assert unknown["sources"] == []

        _, researched = _request(
            base_url + "/api/v1/ask",
            method="POST",
            payload={
                "question": "Кто выиграет футбольный матч завтра?",
                "max_tokens": 2,
                "use_web_research": True,
            },
        )
        assert researched["engine"] == "web_research+transformer"
        assert researched["knowledge_found"] is False
        assert researched["supporting_source_count"] == 1
        assert researched["sources"][0]["source"] == "fixture-web"
        assert researched["sources"][0]["source_url"] == "https://example.org/fixture-match"
        assert researched["sources"][0]["published_at"] is None
        assert researched["sources"][0]["revised_at"] is None

        _, explicit_fallback = _request(
            base_url + "/api/v1/ask",
            method="POST",
            payload={
                "question": "Кто выиграет футбольный матч завтра?",
                "max_tokens": 2,
                "allow_transformer_fallback": True,
            },
        )
        assert explicit_fallback["knowledge_found"] is False
        assert explicit_fallback["engine"] == "transformer"

        with pytest.raises(HTTPError) as invalid_fallback:
            _request(
                base_url + "/api/v1/ask",
                method="POST",
                payload={
                    "question": "Кто выиграет футбольный матч завтра?",
                    "allow_transformer_fallback": "yes",
                },
            )
        assert invalid_fallback.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_jarvis_runtime_selects_custom_command_and_injects_only_the_selected_recipe(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "command-runtime-corpus.txt"
    corpus.write_text(
        "<|user|> Привет, Jarvis.\n<|assistant|> Здравствуйте.\n",
        encoding="utf-8",
    )
    tokenizer = JarvisTokenizer.train(
        corpus,
        tmp_path / "command-runtime-tokenizer",
        vocab_size=512,
    )
    tokenizer_path = tmp_path / "command-runtime-tokenizer.model"
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=4,
        dropout=0.0,
    )
    model = JarvisLanguageModel(config)
    checkpoint_path = tmp_path / "command-runtime.pt"
    import torch

    torch.save(
        {
            "format_version": 2,
            "config": config.to_dict(),
            "model_state": model.state_dict(),
            "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        },
        checkpoint_path,
    )

    runtime = JarvisRuntime(
        checkpoint_path,
        tokenizer_path,
        device="cpu",
        commands_db_path=tmp_path / "commands.sqlite",
    )
    command = runtime.command_store.save(
        name="Проверка проекта",
        description="Изучить ошибки сборки и объяснить причину.",
        instructions="Сначала составь краткий план, затем объясни найденные ошибки.",
        examples=["проверь проект", "разберись со сбоями сборки"],
        confirmed=True,
    )
    complete_calls: list[list[dict[str, Any]]] = []

    def fake_complete(messages, **options):
        complete_calls.append(messages)
        latest_user = next(
            item["content"] for item in reversed(messages)
            if item.get("role") == "user"
        )
        if "JARVIS_CUSTOM_COMMAND_SELECTION" in latest_user:
            return json.dumps({"command_id": command["id"]}), 12, 4
        return "Ответ обработан с пользовательской командой.", 14, 6

    runtime.complete = fake_complete
    result = runtime.route_question(
        "Could you investigate why this application fails?",
        max_tokens=16,
    )

    assert result["custom_command"] == {
        "id": command["id"],
        "name": "Проверка проекта",
        "selection_mode": "local_model_semantic_review",
    }
    assert result["answer"] == "Ответ обработан с пользовательской командой."
    assert len(complete_calls) == 2
    final_messages = complete_calls[-1]
    command_contexts = [
        item for item in final_messages
        if item.get("role") == "system"
        and "Сначала составь краткий план" in item.get("content", "")
    ]
    assert len(command_contexts) == 1

    # Deterministic tools run before semantic command selection and do not
    # trigger an unnecessary second model pass.
    complete_calls.clear()
    calculation = runtime.route_question("Сколько секунд в трех минутах?")
    assert calculation["engine"] == "local_unit_converter"
    assert calculation["custom_command"] is None
    assert complete_calls == []


def test_real_jarvis_checkpoint_answers_via_local_api(tmp_path: Path) -> None:
    """Smoke-test a real Jarvis model over loopback, without a hosted model."""
    corpus = tmp_path / "tokenizer-corpus.txt"
    corpus.write_text(
        "\n".join(
            [
                "<|user|> Привет, Jarvis.",
                "<|assistant|> Здравствуйте. Я локальная модель.",
                "<|user|> What is two plus two?",
                "<|assistant|> The answer is four.",
                "<|user|> Назови столицу Германии.",
                "<|assistant|> Берлин.",
                "<|user|> Explain a simple idea.",
                "<|assistant|> A clear explanation uses simple words.",
            ]
        ),
        encoding="utf-8",
    )
    tokenizer = JarvisTokenizer.train(
        corpus,
        tmp_path / "jarvis-tokenizer",
        vocab_size=512,
    )
    tokenizer_path = tmp_path / "jarvis-tokenizer.model"
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=4,
        dropout=0.0,
    )
    model = JarvisLanguageModel(config)
    digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    checkpoint_path = tmp_path / "jarvis-smoke.pt"
    import torch

    torch.save(
        {
            "format_version": 2,
            "config": config.to_dict(),
            "model_state": model.state_dict(),
            "tokenizer_sha256": digest,
        },
        checkpoint_path,
    )

    runtime = JarvisRuntime(
        checkpoint_path,
        tokenizer_path,
        device="cpu",
    )
    server = create_server(runtime, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        health_status, health = _request(base_url + "/api/v1/health")
        assert health_status == 200
        assert health["offline_inference"] is True
        assert health["parameters"] == model.parameter_count()

        questions = [
            ("Ответь только числом: 19 + 23.", "42", "local_calculator"),
            ("144 разделить на 12", "12", "local_calculator"),
            ("Сколько составляет 15 процентов от 200?", "30", "local_calculator"),
            ("What is 25 percent of 80? Reply with only the number.", "20", "local_calculator"),
            ("Вычисли (3 + 5) * 2", "16", "local_calculator"),
            (
                "Прямоугольник имеет стороны 4 и 7. Найди периметр.",
                "22",
                "local_geometry",
            ),
            ("Найди периметр прямоугольника со сторонами 4 и 7", "22", "local_geometry"),
            ("Площадь прямоугольника со сторонами 4 и 7", "28", "local_geometry"),
            (
                "Продолжи последовательность: 3, 6, 12, 24.",
                "48",
                "local_sequence_solver",
            ),
            (
                "Continue the sequence 5, 10, 20, 40. Give only the next number.",
                "80",
                "local_sequence_solver",
            ),
            ("Сколько секунд в трех минутах?", "180", "local_unit_converter"),
            ("How many minutes are in 2 hours?", "120", "local_unit_converter"),
            ("Сколько часов в двух днях?", "48", "local_unit_converter"),
        ]
        for question, expected, engine in questions:
            _, response = _request(
                base_url + "/api/v1/ask",
                method="POST",
                payload={
                    "question": question,
                    "max_tokens": 16,
                    "temperature": 0.7,
                    "top_k": 1,
                },
            )
            assert response["message"]["content"] == expected
            assert response["engine"] == engine
            assert response["model"] == "jarvis-own-checkpoint"
            assert response["knowledge_available"] is False
            assert response["usage"]["prompt_tokens"] > 0

        # Conversation history must not make an older tool result override
        # the latest user request.
        contextual = send_chat(
            base_url,
            [
                {"role": "user", "content": "19 + 23"},
                {"role": "assistant", "content": "42"},
                {"role": "user", "content": "15 процентов от 200"},
            ],
            max_tokens=8,
            temperature=0.7,
            top_k=1,
        )
        assert contextual["message"]["content"] == "30"
        assert contextual["engine"] == "local_calculator"

        # The same router exposed by /api/v1/ask uses deterministic tools first.
        _, routed_calculation = _request(
            base_url + "/api/v1/ask",
            method="POST",
            payload={"question": "Ответь только числом: 19 + 23.", "max_tokens": 8},
        )
        assert routed_calculation["engine"] == "local_calculator"
        assert routed_calculation["message"]["content"] == "42"
        assert routed_calculation["knowledge_available"] is False

        # A non-tool question must still go through the local Transformer.
        response = send_chat(
            base_url,
            [{"role": "user", "content": "Объясни фотосинтез простыми словами."}],
            max_tokens=4,
            temperature=0.7,
            top_k=1,
        )
        assert response["engine"] == "transformer"
        assert isinstance(response["message"]["content"], str)
        assert 0 <= response["usage"]["completion_tokens"] <= 4

        _, routed_generation = _request(
            base_url + "/api/v1/ask",
            method="POST",
            payload={
                "question": "Объясни фотосинтез простыми словами.",
                "max_tokens": 4,
            },
        )
        assert routed_generation["engine"] == "transformer"
        assert routed_generation["knowledge_available"] is False
        assert routed_generation["knowledge_found"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from brain.agent import Agent, AgentConfig, AgentResponse, ToolRegistry
from brain.agent_server import JarvisAgentRequestHandler, build_agent
from brain.providers import OpenAICompatibleProvider


class StubProvider:
    def complete(self, messages, tools):
        return {"role": "assistant", "content": "Jarvis test response."}


def make_server(api_key="server-test-key"):
    registry = ToolRegistry()
    registry.register(
        name="test_echo",
        description="Echo a string for an endpoint test.",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
            "additionalProperties": False,
        },
        handler=lambda args: {"echo": args["value"]},
    )
    agent = Agent(StubProvider(), registry, AgentConfig())
    handler = type(
        "TestJarvisAgentHandler",
        (JarvisAgentRequestHandler,),
        {"agent": agent, "model_name": "test-model", "api_key": api_key},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_health_endpoint_requires_auth_and_reports_registered_tools():
    server, thread = make_server()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        try:
            urllib.request.urlopen(base + "/health", timeout=2)
            assert False, "Expected unauthorized response"
        except urllib.error.HTTPError as error:
            assert error.code == 401

        request = urllib.request.Request(
            base + "/health",
            headers={"Authorization": "Bearer server-test-key"},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload["status"] == "ok"
        assert payload["model"] == "test-model"
        assert "test_echo" in payload["agent_tools"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_chat_endpoint_returns_openai_compatible_response():
    server, thread = make_server()
    base = f"http://127.0.0.1:{server.server_port}"
    body = json.dumps(
        {"messages": [{"role": "user", "content": "Hello"}]}
    ).encode("utf-8")
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer server-test-key",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload["choices"][0]["message"]["content"] == "Jarvis test response."
        assert payload["jarvis_agent"]["stop_reason"] == "completed"
        assert payload["jarvis_agent"]["usage_available"] is False
        assert "usage" not in payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_build_agent_registers_default_tools_without_optional_connectors(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("JARVIS_ENABLE_CONTAINER_BUILDS", raising=False)
    monkeypatch.delenv("JARVIS_DOTNET_BUILD_IMAGE", raising=False)
    monkeypatch.delenv("JARVIS_ANDROID_BUILD_IMAGE", raising=False)
    monkeypatch.delenv("JARVIS_IMAGE_API_KEY", raising=False)
    monkeypatch.delenv("JARVIS_IMAGE_MODEL", raising=False)
    monkeypatch.delenv("JARVIS_IMAGE_BASE_URL", raising=False)
    agent = build_agent(
        base_url="https://provider.example.test/v1",
        model_name="test-model",
        provider_api_key="not-used-until-request",
        workspace=tmp_path / "workspace",
    )
    assert isinstance(agent.provider, OpenAICompatibleProvider)
    assert set(agent.registry.names()) == {
        "workspace_list_files",
        "workspace_read_file",
        "workspace_write_file",
        "workspace_search_text",
        "create_xlsx_workbook",
        "create_docx_document",
        "create_pdf_document",
    }
    assert "build_dotnet_windows_exe" not in agent.registry.names()
    assert "build_android_debug_apk" not in agent.registry.names()



def test_build_agent_registers_brave_search_only_when_server_key_is_configured(
    tmp_path,
    monkeypatch,
):
    monkeypatch.delenv("JARVIS_IMAGE_API_KEY", raising=False)
    monkeypatch.delenv("JARVIS_IMAGE_MODEL", raising=False)
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "server-side-test-key")
    agent = build_agent(
        base_url="https://provider.example.test/v1",
        model_name="test-model",
        provider_api_key="model-provider-key",
        workspace=tmp_path / "workspace",
    )
    assert "web_search" in agent.registry.names()
    assert "workspace_read_file" in agent.registry.names()
    assert getattr(agent.provider, "api_key") == "model-provider-key"



def test_build_agent_exposes_container_builds_only_when_server_is_configured(
    tmp_path,
    monkeypatch,
):
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.setenv("JARVIS_ENABLE_CONTAINER_BUILDS", "1")
    monkeypatch.setenv("JARVIS_DOTNET_BUILD_IMAGE", "local/dotnet-sdk:8")
    monkeypatch.setenv("JARVIS_ANDROID_BUILD_IMAGE", "local/android-sdk:latest")
    with __import__("unittest.mock", fromlist=["patch"]).patch(
        "shutil.which", return_value="/usr/bin/docker"
    ):
        agent = build_agent(
            base_url="https://provider.example.test/v1",
            model_name="test-model",
            provider_api_key="not-used-until-request",
            workspace=tmp_path / "workspace",
        )
    assert "build_dotnet_windows_exe" in agent.registry.names()
    assert "build_android_debug_apk" in agent.registry.names()
    assert "run_dotnet_tests" in agent.registry.names()
    assert "run_android_unit_tests" in agent.registry.names()



def test_build_agent_registers_image_generation_only_when_configured(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("JARVIS_ENABLE_CONTAINER_BUILDS", raising=False)
    monkeypatch.delenv("JARVIS_DOTNET_BUILD_IMAGE", raising=False)
    monkeypatch.delenv("JARVIS_ANDROID_BUILD_IMAGE", raising=False)
    monkeypatch.setenv("JARVIS_IMAGE_API_KEY", "server-image-secret")
    monkeypatch.setenv("JARVIS_IMAGE_MODEL", "image-test-model")
    monkeypatch.setenv("JARVIS_IMAGE_BASE_URL", "https://images.example.test/v1")

    agent = build_agent(
        base_url="https://provider.example.test/v1",
        model_name="reasoning-model",
        provider_api_key="reasoning-secret",
        workspace=tmp_path / "workspace",
    )
    assert "generate_image" in agent.registry.names()
    assert getattr(agent.provider, "api_key") == "reasoning-secret"
    image_tool = agent.registry._tools["generate_image"]
    assert "server-image-secret" not in repr(agent.registry.schemas())
    adapter = image_tool.handler.__self__
    assert adapter.generator.model == "image-test-model"
    assert adapter.generator._api_key == "server-image-secret"

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from brain.agent import Agent, AgentConfig
from brain.agent_server import JarvisAgentRequestHandler, build_agent


class StubProvider:
    model_name = "jarvis-local-test-model"

    def complete(self, messages, tools):
        return {"role": "assistant", "content": "Jarvis test response."}


def make_server(api_key="server-test-key"):
    registry_agent = build_agent(
        workspace="./test-agent-workspace",
        provider=StubProvider(),
    )
    handler = type(
        "TestJarvisAgentHandler",
        (JarvisAgentRequestHandler,),
        {
            "agent": registry_agent,
            "model_name": registry_agent.provider.model_name,
            "api_key": api_key,
        },
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_health_endpoint_requires_auth_and_reports_local_tools():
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
        assert payload["model"] == "jarvis-local-test-model"
        assert payload["inference"] == "local-checkpoint"
        assert "workspace_read_file" in payload["agent_tools"]
        assert "web_search" not in payload["agent_tools"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_chat_endpoint_returns_openai_shaped_local_response():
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
        assert payload["jarvis_agent"]["inference"] == "local-checkpoint"
        assert payload["jarvis_agent"]["usage_available"] is False
        assert "usage" not in payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_build_agent_registers_only_local_workspace_and_artifact_tools(tmp_path):
    agent = build_agent(
        workspace=tmp_path / "workspace",
        provider=StubProvider(),
    )
    assert set(agent.registry.names()) == {
        "workspace_list_files",
        "workspace_read_file",
        "workspace_write_file",
        "workspace_search_text",
        "create_xlsx_workbook",
        "create_docx_document",
        "create_pdf_document",
        "jarvis_memory_search",
        "jarvis_memory_save",
        "jarvis_memory_forget",
        "desktop_list_apps",
        "desktop_list_windows",
        "desktop_open_app",
        "desktop_focus_window",
        "desktop_type_text",
        "desktop_list_controls",
        "desktop_click_control",
    }
    assert "web_search" not in agent.registry.names()
    assert "generate_image" not in agent.registry.names()
    assert "build_dotnet_windows_exe" not in agent.registry.names()
    assert "build_android_debug_apk" not in agent.registry.names()


def test_build_agent_rejects_missing_local_checkpoint_settings(tmp_path, monkeypatch):
    monkeypatch.delenv("JARVIS_CHECKPOINT", raising=False)
    monkeypatch.delenv("JARVIS_TOKENIZER", raising=False)
    with pytest.raises(ValueError, match="JARVIS_CHECKPOINT and JARVIS_TOKENIZER"):
        build_agent(workspace=tmp_path / "workspace")


def test_build_agent_rejects_missing_local_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint or tokenizer"):
        build_agent(
            checkpoint_path=tmp_path / "missing.pt",
            tokenizer_path=tmp_path / "missing.model",
            workspace=tmp_path / "workspace",
        )


def test_build_agent_exposes_container_builds_only_when_server_is_configured(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("JARVIS_ENABLE_CONTAINER_BUILDS", "1")
    monkeypatch.setenv("JARVIS_DOTNET_BUILD_IMAGE", "local/dotnet-sdk:8")
    monkeypatch.setenv("JARVIS_ANDROID_BUILD_IMAGE", "local/android-sdk:latest")
    from unittest.mock import patch

    with patch("shutil.which", return_value="/usr/bin/docker"):
        agent = build_agent(
            workspace=tmp_path / "workspace",
            provider=StubProvider(),
        )
    assert "build_dotnet_windows_exe" in agent.registry.names()
    assert "build_android_debug_apk" in agent.registry.names()
    assert "run_dotnet_tests" in agent.registry.names()
    assert "run_android_unit_tests" in agent.registry.names()



def test_build_agent_can_use_a_loopback_pretrained_model_provider_without_native_weights(
    tmp_path,
):
    agent = build_agent(
        workspace=tmp_path / "workspace",
        backend="local-api",
        local_api_base_url="http://127.0.0.1:8000/v1",
        local_api_model="jarvis-qwen35-2b",
    )
    assert agent.provider.model_name == "jarvis-qwen35-2b"
    assert agent.provider.inference_mode == "local-model-server"
    assert "workspace_read_file" in agent.registry.names()


def test_build_agent_rejects_non_loopback_pretrained_model_provider(tmp_path):
    with pytest.raises(ValueError, match="loopback"):
        build_agent(
            workspace=tmp_path / "workspace",
            backend="local-api",
            local_api_base_url="https://api.example.com/v1",
            local_api_model="remote-model",
        )

from __future__ import annotations

import json

from docx import Document
from openpyxl import load_workbook

from brain.agent_server import build_agent
from brain.local_provider import LocalJarvisToolProvider


class FakeRuntime:
    model_name = "jarvis-local-artifact-fixture"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def complete(
        self,
        messages,
        *,
        max_tokens=128,
        temperature=0.8,
        top_p=0.92,
        top_k=50,
    ):
        self.calls.append(messages)
        if not self.outputs:
            raise AssertionError("Unexpected local generation call")
        return self.outputs.pop(0), 10, 4


def _tool_request(name: str, arguments: dict) -> str:
    return json.dumps(
        {"action": "tool_call", "tool": name, "arguments": arguments},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def test_local_agent_creates_real_xlsx_via_model_selected_tool(tmp_path, monkeypatch):
    monkeypatch.delenv("JARVIS_ENABLE_CONTAINER_BUILDS", raising=False)
    monkeypatch.delenv("JARVIS_DOTNET_BUILD_IMAGE", raising=False)
    monkeypatch.delenv("JARVIS_ANDROID_BUILD_IMAGE", raising=False)
    arguments = {
        "path": "reports/metrics.xlsx",
        "title": "Project metrics",
        "sheets": [
            {
                "name": "Summary",
                "headers": ["Metric", "Value"],
                "rows": [["Tasks", 7], ["Status", "Ready"]],
            }
        ],
    }
    runtime = FakeRuntime(
        [
            _tool_request("create_xlsx_workbook", arguments),
            '{"action":"final","content":"Excel workbook создан и сохранён."}',
        ]
    )
    provider = LocalJarvisToolProvider(runtime)
    agent = build_agent(workspace=tmp_path, provider=provider)

    result = agent.run(
        [{"role": "user", "content": "Создай Excel-отчёт по задачам."}]
    )

    workbook_path = tmp_path / "reports" / "metrics.xlsx"
    workbook = load_workbook(workbook_path, data_only=False)
    assert result.content == "Excel workbook создан и сохранён."
    assert result.tool_calls == 1
    assert result.tool_events[0]["tool"] == "create_xlsx_workbook"
    assert result.tool_events[0]["ok"] is True
    assert workbook["Summary"]["B2"].value == 7
    assert workbook["Summary"]["A3"].value == "Status"


def test_local_agent_creates_real_docx_via_model_selected_tool(tmp_path, monkeypatch):
    monkeypatch.delenv("JARVIS_ENABLE_CONTAINER_BUILDS", raising=False)
    monkeypatch.delenv("JARVIS_DOTNET_BUILD_IMAGE", raising=False)
    monkeypatch.delenv("JARVIS_ANDROID_BUILD_IMAGE", raising=False)
    arguments = {
        "path": "reports/summary.docx",
        "title": "Jarvis project",
        "author": "Jarvis",
        "blocks": [
            {"type": "heading", "level": 1, "text": "Overview"},
            {"type": "paragraph", "text": "The project is running locally."},
        ],
    }
    runtime = FakeRuntime(
        [
            _tool_request("create_docx_document", arguments),
            '{"action":"final","content":"Word-документ создан."}',
        ]
    )
    agent = build_agent(
        workspace=tmp_path,
        provider=LocalJarvisToolProvider(runtime),
    )
    result = agent.run(
        [{"role": "user", "content": "Создай Word-документ с кратким описанием проекта."}]
    )

    document = Document(tmp_path / "reports" / "summary.docx")
    paragraph_text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert result.content == "Word-документ создан."
    assert result.tool_events[0]["tool"] == "create_docx_document"
    assert result.tool_events[0]["ok"] is True
    assert "Jarvis project" in paragraph_text
    assert "The project is running locally." in paragraph_text


def test_local_agent_creates_real_pdf_via_model_selected_tool(tmp_path, monkeypatch):
    monkeypatch.delenv("JARVIS_ENABLE_CONTAINER_BUILDS", raising=False)
    monkeypatch.delenv("JARVIS_DOTNET_BUILD_IMAGE", raising=False)
    monkeypatch.delenv("JARVIS_ANDROID_BUILD_IMAGE", raising=False)
    arguments = {
        "path": "reports/report.pdf",
        "title": "Jarvis report",
        "author": "Jarvis",
        "page_size": "A4",
        "blocks": [
            {"type": "heading", "level": 1, "text": "Results"},
            {"type": "paragraph", "text": "The local evaluation finished."},
        ],
    }
    runtime = FakeRuntime(
        [
            _tool_request("create_pdf_document", arguments),
            '{"action":"final","content":"PDF создан."}',
        ]
    )
    agent = build_agent(
        workspace=tmp_path,
        provider=LocalJarvisToolProvider(runtime),
    )
    result = agent.run(
        [{"role": "user", "content": "Сделай PDF-отчёт."}]
    )

    pdf_path = tmp_path / "reports" / "report.pdf"
    payload = pdf_path.read_bytes()
    assert result.content == "PDF создан."
    assert result.tool_events[0]["tool"] == "create_pdf_document"
    assert result.tool_events[0]["ok"] is True
    assert payload.startswith(b"%PDF-")
    assert payload.rstrip().endswith(b"%%EOF")

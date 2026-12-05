from __future__ import annotations

import math
import re
import shutil
import zipfile
from pathlib import Path

import pytest
from docx import Document
from reportlab.pdfbase.ttfonts import TTFont as ReportLabTTFont

from brain.agent import ToolRegistry
from brain.document_artifacts import DocumentArtifactError, DocumentTools
from brain.workspace import WorkspaceViolation, WorkspaceTools


def make_tools(
    tmp_path,
    *,
    max_file_bytes=20_000_000,
    max_total_cells=20_000,
    max_total_chars=500_000,
):
    workspace = WorkspaceTools(tmp_path / "workspace")
    tools = DocumentTools(
        workspace,
        max_file_bytes=max_file_bytes,
        max_total_cells=max_total_cells,
        max_total_chars=max_total_chars,
    )
    return workspace, tools


def sample_blocks():
    return [
        {"type": "heading", "level": 1, "text": "Project overview"},
        {
            "type": "paragraph",
            "text": "Jarvis creates real document files.\nThis paragraph contains a second line.",
        },
        {"type": "bullet", "text": "First requirement"},
        {"type": "bullet", "text": "Second requirement"},
        {"type": "numbered", "text": "First step"},
        {
            "type": "table",
            "headers": ["Component", "Status"],
            "rows": [["Agent", "Implemented"], ["Workspace", "Restricted"]],
        },
        {"type": "page_break"},
        {"type": "heading", "level": 2, "text": "Verification"},
        {"type": "paragraph", "text": "Tests verify the generated artifact."},
    ]


def test_creates_real_docx_with_headings_lists_tables_and_unicode(tmp_path):
    workspace, tools = make_tools(tmp_path)
    blocks = [
        {"type": "heading", "level": 1, "text": "Проверка проекта"},
        {"type": "paragraph", "text": "Привет, Jarvis. Кириллица должна сохраниться."},
        {"type": "bullet", "text": "Первое требование"},
        {
            "type": "table",
            "headers": ["Функция", "Статус"],
            "rows": [["Создание файлов", "Работает"], ["Проверки", "Выполняются"]],
        },
    ]
    result = tools.create_docx(
        {
            "path": "reports/project.docx",
            "title": "Отчёт Jarvis",
            "author": "Jarvis test",
            "blocks": blocks,
        }
    )

    output = workspace.root / "reports" / "project.docx"
    assert output.is_file()
    assert output.read_bytes().startswith(b"PK")
    assert result["format"] == "docx"
    assert result["block_count"] == 4
    assert result["table_cell_count"] == 6

    document = Document(output)
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "Отчёт Jarvis" in text
    assert "Проверка проекта" in text
    assert "Привет, Jarvis." in text
    assert len(document.tables) == 1
    assert document.tables[0].cell(0, 0).text == "Функция"
    assert document.tables[0].cell(1, 1).text == "Работает"
    assert document.core_properties.author == "Jarvis test"


def test_creates_valid_multi_page_pdf_with_tables_and_lists(tmp_path):
    workspace, tools = make_tools(tmp_path)
    result = tools.create_pdf(
        {
            "path": "reports/summary.pdf",
            "title": "Jarvis project report",
            "author": "Jarvis test",
            "page_size": "A4",
            "blocks": sample_blocks(),
        }
    )

    output = workspace.root / "reports" / "summary.pdf"
    payload = output.read_bytes()
    assert payload.startswith(b"%PDF-")
    assert payload.rstrip().endswith(b"%%EOF")
    assert len(re.findall(rb"/Type\s*/Page\b", payload)) >= 2
    assert result["format"] == "pdf"
    assert result["unicode_font_embedded"] is False
    assert result["block_count"] == len(sample_blocks())


def test_pdf_requires_a_unicode_font_for_russian_text(tmp_path):
    _workspace, tools = make_tools(tmp_path)
    with pytest.raises(DocumentArtifactError, match="TrueType font"):
        tools.create_pdf(
            {
                "path": "russian.pdf",
                "title": "Русский отчёт",
                "blocks": [{"type": "paragraph", "text": "Привет"}],
            }
        )


def test_pdf_embeds_a_configured_workspace_font_for_unicode(tmp_path):
    source_font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if not source_font.is_file():
        pytest.skip("System DejaVu Sans font is not available on this runner")
    workspace, tools = make_tools(tmp_path)
    font_target = workspace.root / "fonts" / "DejaVuSans.ttf"
    font_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_font, font_target)

    result = tools.create_pdf(
        {
            "path": "russian.pdf",
            "title": "Отчёт Jarvis",
            "font_path": "fonts/DejaVuSans.ttf",
            "blocks": [
                {"type": "heading", "level": 1, "text": "Проверка"},
                {"type": "paragraph", "text": "Текст на русском языке."},
            ],
        }
    )
    payload = (workspace.root / "russian.pdf").read_bytes()
    assert payload.startswith(b"%PDF-")
    assert result["unicode_font_embedded"] is True
    assert b"/FontFile2" in payload


def test_docx_and_pdf_tools_are_registered_for_agent(tmp_path):
    _workspace, tools = make_tools(tmp_path)
    registry = ToolRegistry()
    tools.register(registry)
    assert set(registry.names()) == {
        "create_docx_document",
        "create_pdf_document",
    }
    assert len(registry.schemas()) == 2


def test_document_tools_refuse_path_escape_and_overwrite(tmp_path):
    workspace, tools = make_tools(tmp_path)
    arguments = {
        "path": "../outside.docx",
        "blocks": [{"type": "paragraph", "text": "Do not escape"}],
    }
    with pytest.raises(WorkspaceViolation, match="parent-directory traversal"):
        tools.create_docx(arguments)

    arguments["path"] = "existing.docx"
    tools.create_docx(arguments)
    with pytest.raises(DocumentArtifactError, match="overwrite=true"):
        tools.create_docx(arguments)
    arguments["overwrite"] = True
    result = tools.create_docx(arguments)
    assert result["overwritten"] is True


def test_document_tools_reject_invalid_blocks_and_table_values(tmp_path):
    _workspace, tools = make_tools(tmp_path)
    with pytest.raises(DocumentArtifactError, match="Block 1 type"):
        tools.create_docx(
            {"path": "bad.docx", "blocks": [{"type": ["paragraph"], "text": "x"}]}
        )
    with pytest.raises(DocumentArtifactError, match="finite numbers"):
        tools.create_docx(
            {
                "path": "nan.docx",
                "blocks": [
                    {"type": "table", "headers": ["A"], "rows": [[math.nan]]}
                ],
            }
        )
    with pytest.raises(DocumentArtifactError, match="match the header"):
        tools.create_docx(
            {
                "path": "ragged.docx",
                "blocks": [
                    {"type": "table", "headers": ["A", "B"], "rows": [["only one"]]}
                ],
            }
        )


def test_document_tools_enforce_cell_and_text_budgets(tmp_path):
    _workspace, tools = make_tools(tmp_path, max_total_cells=4, max_total_chars=1_000)
    with pytest.raises(DocumentArtifactError, match="table cell limit"):
        tools.create_docx(
            {
                "path": "large.docx",
                "blocks": [
                    {
                        "type": "table",
                        "headers": ["A", "B"],
                        "rows": [["1", "2"], ["3", "4"]],
                    }
                ],
            }
        )

    _workspace2, text_limited = make_tools(tmp_path / "other", max_total_chars=1_000)
    text_limited.max_total_chars = 10
    with pytest.raises(DocumentArtifactError, match="text limit"):
        text_limited.create_pdf(
            {
                "path": "large.pdf",
                "blocks": [{"type": "paragraph", "text": "This paragraph is too long."}],
            }
        )


def test_document_tool_rejects_bad_pdf_font_paths(tmp_path):
    workspace, tools = make_tools(tmp_path)
    font_folder = workspace.root / "fonts"
    font_folder.mkdir()
    with pytest.raises(DocumentArtifactError, match="regular font file"):
        tools.create_pdf(
            {
                "path": "bad-font.pdf",
                "font_path": "fonts",
                "title": "ASCII",
                "blocks": [{"type": "paragraph", "text": "ASCII only"}],
            }
        )
    with pytest.raises(DocumentArtifactError, match="relative workspace path"):
        tools.create_pdf(
            {
                "path": "bad-font-2.pdf",
                "font_path": ["not", "a", "path"],
                "blocks": [{"type": "paragraph", "text": "ASCII only"}],
            }
        )

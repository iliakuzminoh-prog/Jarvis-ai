"""DOCX and PDF artifact generation inside the restricted Jarvis workspace."""
from __future__ import annotations

import math
import os
import re
from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

from .agent import ToolRegistry
from .workspace import WorkspaceTools

try:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt
except ImportError as error:  # pragma: no cover
    Document = None
    WD_TABLE_ALIGNMENT = WD_ALIGN_PARAGRAPH = Inches = Pt = None
    _DOCX_IMPORT_ERROR = error
else:
    _DOCX_IMPORT_ERROR = None

try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import A4, letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        ListFlowable,
        ListItem,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
except ImportError as error:  # pragma: no cover
    colors = TA_CENTER = TA_LEFT = A4 = letter = None
    ParagraphStyle = getSampleStyleSheet = mm = None
    pdfmetrics = TTFont = None
    ListFlowable = ListItem = PageBreak = Paragraph = None
    SimpleDocTemplate = Spacer = Table = TableStyle = None
    _PDF_IMPORT_ERROR = error
else:
    _PDF_IMPORT_ERROR = None


_XML_FORBIDDEN = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
_ALLOWED_BLOCK_TYPES = {"heading", "paragraph", "bullet", "numbered", "table", "page_break"}
_FONT_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,40}$")


class DocumentArtifactError(ValueError):
    """Raised when a document request is malformed or exceeds configured limits."""


def _validate_text(value: Any, label: str, *, maximum: int = 20_000) -> str:
    if not isinstance(value, str):
        raise DocumentArtifactError(f"{label} must be text")
    if len(value) > maximum:
        raise DocumentArtifactError(f"{label} cannot exceed {maximum} characters")
    if _XML_FORBIDDEN.search(value):
        raise DocumentArtifactError(f"{label} contains invalid XML control characters")
    return value


def _validate_blocks(
    blocks: Any,
    *,
    max_blocks: int = 500,
    max_total_cells: int = 20_000,
    max_total_chars: int = 500_000,
) -> tuple[list[dict[str, Any]], int]:
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= max_blocks:
        raise DocumentArtifactError(f"Document must contain between 1 and {max_blocks} blocks")

    normalized: list[dict[str, Any]] = []
    total_cells = 0
    total_chars = 0

    for index, block in enumerate(blocks, start=1):
        if not isinstance(block, dict):
            raise DocumentArtifactError(f"Block {index} must be an object")
        block_type = block.get("type")
        if not isinstance(block_type, str) or block_type not in _ALLOWED_BLOCK_TYPES:
            raise DocumentArtifactError(
                f"Block {index} type must be one of: {', '.join(sorted(_ALLOWED_BLOCK_TYPES))}"
            )

        if block_type == "page_break":
            if set(block) != {"type"}:
                raise DocumentArtifactError(f"Page-break block {index} accepts only type")
            normalized.append({"type": block_type})
            continue

        if block_type == "table":
            if set(block) != {"type", "headers", "rows"}:
                raise DocumentArtifactError(
                    f"Table block {index} accepts only type, headers and rows"
                )
            headers = block.get("headers")
            rows = block.get("rows", [])
            if not isinstance(headers, list) or not 1 <= len(headers) <= 20:
                raise DocumentArtifactError(
                    f"Table block {index} requires between 1 and 20 headers"
                )
            clean_headers = [
                _validate_text(header, f"Table {index} header", maximum=255).strip()
                for header in headers
            ]
            if any(not header for header in clean_headers):
                raise DocumentArtifactError(f"Table block {index} headers cannot be empty")
            if len({header.casefold() for header in clean_headers}) != len(clean_headers):
                raise DocumentArtifactError(f"Table block {index} headers must be unique")
            if not isinstance(rows, list) or len(rows) > 2_000:
                raise DocumentArtifactError(
                    f"Table block {index} may contain up to 2000 data rows"
                )

            clean_rows: list[list[str]] = []
            for row_number, row in enumerate(rows, start=1):
                if not isinstance(row, list) or len(row) != len(clean_headers):
                    raise DocumentArtifactError(
                        f"Table {index} row {row_number} must match the header column count"
                    )
                clean_row = [
                    _validate_text(cell, f"Table {index} cell", maximum=10_000)
                    if isinstance(cell, str)
                    else str(cell)
                    if isinstance(cell, (int, bool))
                    else str(cell)
                    if isinstance(cell, float) and math.isfinite(cell)
                    else ""
                    if cell is None
                    else (_raise_invalid_table_cell())
                    for cell in row
                ]
                if any(_XML_FORBIDDEN.search(cell) for cell in clean_row):
                    raise DocumentArtifactError(
                        f"Table {index} contains invalid XML control characters"
                    )
                clean_rows.append(clean_row)
            total_cells += len(clean_headers) * (1 + len(clean_rows))
            total_chars += sum(map(len, clean_headers))
            total_chars += sum(len(value) for row in clean_rows for value in row)
            normalized.append(
                {"type": block_type, "headers": clean_headers, "rows": clean_rows}
            )
        else:
            allowed_keys = {"type", "text"}
            if block_type == "heading":
                allowed_keys.add("level")
            if set(block) - allowed_keys or "text" not in block:
                raise DocumentArtifactError(
                    f"Block {index} has missing or unsupported properties"
                )
            text = _validate_text(block.get("text"), f"Block {index} text")
            if block_type != "heading" and not text.strip():
                raise DocumentArtifactError(f"Block {index} text cannot be empty")
            item: dict[str, Any] = {"type": block_type, "text": text}
            total_chars += len(text)
            if block_type == "heading":
                level = block.get("level", 1)
                if isinstance(level, bool) or not isinstance(level, int) or not 1 <= level <= 3:
                    raise DocumentArtifactError("Heading level must be an integer from 1 to 3")
                item["level"] = level
            normalized.append(item)

    if total_cells > max_total_cells:
        raise DocumentArtifactError(
            f"Document exceeds the table cell limit: {total_cells}; maximum is {max_total_cells}"
        )
    if total_chars > max_total_chars:
        raise DocumentArtifactError(
            f"Document exceeds the text limit: {total_chars}; maximum is {max_total_chars}"
        )
    return normalized, total_cells


def _raise_invalid_table_cell() -> str:
    raise DocumentArtifactError("Table cells must be text, finite numbers, booleans or null")


def _validate_common(
    arguments: dict[str, Any],
    extension: str,
    *,
    max_total_cells: int,
    max_total_chars: int,
) -> tuple[str, str, str, list[dict[str, Any]], bool, int]:
    path = arguments.get("path")
    if not isinstance(path, str) or not path.lower().endswith(extension):
        raise DocumentArtifactError(f"Document path must end with {extension}")
    title = _validate_text(arguments.get("title", "Jarvis document"), "title", maximum=255)
    author = _validate_text(arguments.get("author", "Jarvis"), "author", maximum=255)
    overwrite = arguments.get("overwrite", False)
    if not isinstance(overwrite, bool):
        raise DocumentArtifactError("overwrite must be a boolean")
    blocks, total_cells = _validate_blocks(
        arguments.get("blocks"),
        max_total_cells=max_total_cells,
        max_total_chars=max_total_chars,
    )
    return path, title, author, blocks, overwrite, total_cells


class DocumentTools:
    """Create native DOCX and PDF documents in a restricted workspace."""

    def __init__(
        self,
        workspace: WorkspaceTools,
        *,
        max_file_bytes: int = 20_000_000,
        max_total_cells: int = 20_000,
        max_total_chars: int = 500_000,
    ) -> None:
        self.workspace = workspace
        if not 1_024 <= max_file_bytes <= 100_000_000:
            raise ValueError("max_file_bytes must be between 1024 and 100000000")
        if not 1 <= max_total_cells <= 100_000:
            raise ValueError("max_total_cells must be between 1 and 100000")
        if not 1_000 <= max_total_chars <= 2_000_000:
            raise ValueError("max_total_chars must be between 1000 and 2000000")
        self.max_file_bytes = max_file_bytes
        self.max_total_cells = max_total_cells
        self.max_total_chars = max_total_chars

    def _validate_path(self, path: str, overwrite: bool) -> None:
        target = self.workspace._resolve(path)
        if target.exists() and not overwrite:
            raise DocumentArtifactError(
                "Document already exists; set overwrite=true to replace it"
            )
        if target.exists() and (target.is_dir() or target.is_symlink()):
            raise DocumentArtifactError("Only regular document files may be replaced")

    def create_docx(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if Document is None:
            raise RuntimeError(
                "DOCX support requires python-docx. Install the file-artifacts extra."
            ) from _DOCX_IMPORT_ERROR

        path, title, author, blocks, overwrite, total_cells = _validate_common(
            arguments,
            ".docx",
            max_total_cells=self.max_total_cells,
            max_total_chars=self.max_total_chars,
        )
        self._validate_path(path, overwrite)

        document = Document()
        document.core_properties.title = title
        document.core_properties.author = author
        document.core_properties.subject = "Generated by Jarvis"

        document.add_heading(title, level=0)
        for block in blocks:
            block_type = block["type"]
            if block_type == "heading":
                document.add_heading(block["text"], level=block["level"])
            elif block_type == "paragraph":
                paragraph = document.add_paragraph(block["text"])
                paragraph.paragraph_format.space_after = Pt(8)
            elif block_type == "bullet":
                document.add_paragraph(block["text"], style="List Bullet")
            elif block_type == "numbered":
                document.add_paragraph(block["text"], style="List Number")
            elif block_type == "page_break":
                document.add_page_break()
            elif block_type == "table":
                table = document.add_table(rows=1, cols=len(block["headers"]))
                table.style = "Light Shading Accent 1"
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                for cell, value in zip(table.rows[0].cells, block["headers"]):
                    cell.text = value
                    for run in cell.paragraphs[0].runs:
                        run.bold = True
                for row_values in block["rows"]:
                    row_cells = table.add_row().cells
                    for cell, value in zip(row_cells, row_values):
                        cell.text = value
                document.add_paragraph()

        buffer = BytesIO()
        document.save(buffer)
        payload = buffer.getvalue()
        if len(payload) > self.max_file_bytes:
            raise DocumentArtifactError(
                f"DOCX exceeds the {self.max_file_bytes} byte file-size limit"
            )
        result = self.workspace.atomic_write_bytes(path, payload, overwrite=overwrite)
        return {
            **result,
            "format": "docx",
            "block_count": len(blocks),
            "table_cell_count": total_cells,
        }

    def create_pdf(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if SimpleDocTemplate is None:
            raise RuntimeError(
                "PDF support requires reportlab. Install the file-artifacts extra."
            ) from _PDF_IMPORT_ERROR

        path, title, author, blocks, overwrite, total_cells = _validate_common(
            arguments,
            ".pdf",
            max_total_cells=self.max_total_cells,
            max_total_chars=self.max_total_chars,
        )
        self._validate_path(path, overwrite)

        page_size_name = arguments.get("page_size", "A4")
        if not isinstance(page_size_name, str):
            raise DocumentArtifactError("page_size must be A4 or LETTER")
        page_size = {"A4": A4, "LETTER": letter}.get(page_size_name)
        if page_size is None:
            raise DocumentArtifactError("page_size must be A4 or LETTER")

        font_name = "Helvetica"
        bold_font_name = "Helvetica-Bold"
        regular_font_path = arguments.get("font_path")
        bold_font_path = arguments.get("font_bold_path")
        if regular_font_path is not None and not isinstance(regular_font_path, str):
            raise DocumentArtifactError("font_path must be a relative workspace path")
        if bold_font_path is not None and not isinstance(bold_font_path, str):
            raise DocumentArtifactError("font_bold_path must be a relative workspace path")
        if bold_font_path and not regular_font_path:
            raise DocumentArtifactError("font_bold_path requires font_path")

        if regular_font_path:
            regular_path = self.workspace._resolve(regular_font_path)
            if not regular_path.is_file() or regular_path.is_symlink():
                raise DocumentArtifactError("font_path must be a regular font file in the workspace")
            if regular_path.stat().st_size > 20_000_000:
                raise DocumentArtifactError("PDF font file exceeds 20 MB")
            font_name = f"JarvisFont_{abs(hash(str(regular_path))):x}"
            pdfmetrics.registerFont(TTFont(font_name, str(regular_path)))
            if bold_font_path:
                bold_path = self.workspace._resolve(bold_font_path)
                if not bold_path.is_file() or bold_path.is_symlink():
                    raise DocumentArtifactError("font_bold_path must be a regular font file")
                if bold_path.stat().st_size > 20_000_000:
                    raise DocumentArtifactError("PDF bold font file exceeds 20 MB")
                bold_font_name = font_name + "_Bold"
                pdfmetrics.registerFont(TTFont(bold_font_name, str(bold_path)))
            else:
                bold_font_name = font_name
        else:
            text_values = [title, author]
            for block in blocks:
                text_values.extend(
                    [block.get("text", "")]
                    if block["type"] not in {"table", "page_break"}
                    else []
                )
                if block["type"] == "table":
                    text_values.extend(block["headers"])
                    text_values.extend(value for row in block["rows"] for value in row)
            if any(not value.isascii() for value in text_values):
                raise DocumentArtifactError(
                    "A TrueType font with Cyrillic/Unicode coverage is required. "
                    "Place a licensed .ttf inside the workspace and set font_path."
                )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "JarvisTitle",
            parent=styles["Title"],
            fontName=bold_font_name,
            fontSize=20,
            leading=25,
            spaceAfter=16,
        )
        heading_styles = {
            1: ParagraphStyle(
                "JarvisHeading1", parent=styles["Heading1"],
                fontName=bold_font_name, fontSize=16, leading=20, spaceBefore=12, spaceAfter=8
            ),
            2: ParagraphStyle(
                "JarvisHeading2", parent=styles["Heading2"],
                fontName=bold_font_name, fontSize=13, leading=17, spaceBefore=10, spaceAfter=6
            ),
            3: ParagraphStyle(
                "JarvisHeading3", parent=styles["Heading3"],
                fontName=bold_font_name, fontSize=11, leading=14, spaceBefore=8, spaceAfter=4
            ),
        }
        body_style = ParagraphStyle(
            "JarvisBody",
            parent=styles["BodyText"],
            fontName=font_name,
            fontSize=10,
            leading=14,
            alignment=TA_LEFT,
            spaceAfter=8,
        )
        cell_style = ParagraphStyle(
            "JarvisCell",
            parent=body_style,
            fontSize=8,
            leading=10,
            spaceAfter=0,
        )
        header_style = ParagraphStyle(
            "JarvisHeader",
            parent=cell_style,
            fontName=bold_font_name,
            textColor=colors.white,
        )

        story: list[Any] = [Paragraph(escape(title), title_style)]
        for block in blocks:
            block_type = block["type"]
            if block_type == "heading":
                story.append(
                    Paragraph(escape(block["text"]).replace("\n", "<br/>"), heading_styles[block["level"]])
                )
            elif block_type == "paragraph":
                story.append(Paragraph(escape(block["text"]).replace("\n", "<br/>"), body_style))
            elif block_type in {"bullet", "numbered"}:
                item = ListItem(
                    Paragraph(escape(block["text"]).replace("\n", "<br/>"), body_style),
                    leftIndent=12,
                )
                story.append(
                    ListFlowable(
                        [item],
                        bulletType="bullet" if block_type == "bullet" else "1",
                        start="1",
                        leftIndent=18,
                    )
                )
                story.append(Spacer(1, 4))
            elif block_type == "page_break":
                story.append(PageBreak())
            elif block_type == "table":
                data: list[list[Any]] = [
                    [Paragraph(escape(value), header_style) for value in block["headers"]]
                ]
                for row in block["rows"]:
                    data.append([Paragraph(escape(value).replace("\n", "<br/>"), cell_style) for value in row])
                table = Table(data, repeatRows=1, hAlign="LEFT", splitByRow=1)
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B53")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9AA5B1")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 5),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.extend([table, Spacer(1, 10)])

        buffer = BytesIO()
        document = SimpleDocTemplate(
            buffer,
            pagesize=page_size,
            title=title,
            author=author,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm,
            pageCompression=1,
        )
        document.build(story)
        payload = buffer.getvalue()
        if len(payload) > self.max_file_bytes:
            raise DocumentArtifactError(
                f"PDF exceeds the {self.max_file_bytes} byte file-size limit"
            )
        result = self.workspace.atomic_write_bytes(path, payload, overwrite=overwrite)
        return {
            **result,
            "format": "pdf",
            "page_size": page_size_name,
            "block_count": len(blocks),
            "table_cell_count": total_cells,
            "unicode_font_embedded": bool(regular_font_path),
        }

    def register(self, registry: ToolRegistry) -> None:
        base_block_schema = {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["heading", "paragraph", "bullet", "numbered", "table", "page_break"],
                },
                "text": {"type": "string", "maxLength": 20_000},
                "level": {"type": "integer", "minimum": 1, "maximum": 3},
                "headers": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 20,
                    "items": {"type": "string", "maxLength": 255},
                },
                "rows": {
                    "type": "array",
                    "maxItems": 2_000,
                    "items": {
                        "type": "array",
                        "maxItems": 20,
                        "items": {
                            "anyOf": [
                                {"type": "string", "maxLength": 10_000},
                                {"type": "number"},
                                {"type": "integer"},
                                {"type": "boolean"},
                                {"type": "null"},
                            ]
                        },
                    },
                },
            },
            "required": ["type"],
            "additionalProperties": False,
        }
        common_properties = {
            "path": {"type": "string", "minLength": 1, "maxLength": 1_000},
            "title": {"type": "string", "maxLength": 255},
            "author": {"type": "string", "maxLength": 255},
            "blocks": {
                "type": "array",
                "minItems": 1,
                "maxItems": 500,
                "items": base_block_schema,
            },
            "overwrite": {"type": "boolean"},
        }
        registry.register(
            name="create_docx_document",
            description=(
                "Create a real Microsoft Word .docx document in the Jarvis workspace. "
                "Supports headings, paragraphs, bullet/numbered lists, page breaks and tables."
            ),
            parameters={
                "type": "object",
                "properties": common_properties,
                "required": ["path", "blocks"],
                "additionalProperties": False,
            },
            handler=self.create_docx,
            max_output_chars=2_000,
        )
        pdf_properties = {
            **common_properties,
            "page_size": {"type": "string", "enum": ["A4", "LETTER"]},
            "font_path": {"type": "string", "maxLength": 1_000},
            "font_bold_path": {"type": "string", "maxLength": 1_000},
        }
        registry.register(
            name="create_pdf_document",
            description=(
                "Create a real PDF document in the Jarvis workspace. Supports headings, "
                "paragraphs, lists, page breaks and tables. For non-ASCII/Russian text, set "
                "font_path to a licensed TrueType font inside the workspace; otherwise only "
                "ASCII text is accepted."
            ),
            parameters={
                "type": "object",
                "properties": pdf_properties,
                "required": ["path", "blocks"],
                "additionalProperties": False,
            },
            handler=self.create_pdf,
            max_output_chars=2_000,
        )

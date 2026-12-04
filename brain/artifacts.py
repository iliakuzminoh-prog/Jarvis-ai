"""Structured binary artifact generation for Jarvis agent tools."""
from __future__ import annotations

import math
import re
from io import BytesIO
from typing import Any

from .agent import ToolRegistry
from .workspace import WorkspaceTools, WorkspaceViolation

try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
except ImportError as error:  # pragma: no cover - verified by optional-dependency tests
    Workbook = None
    Alignment = Font = PatternFill = get_column_letter = None
    _OPENPYXL_IMPORT_ERROR = error
else:
    _OPENPYXL_IMPORT_ERROR = None


_ALLOWED_FORMULA_FUNCTIONS = {
    "SUM", "AVERAGE", "MIN", "MAX", "COUNT", "COUNTA",
    "IF", "IFS", "AND", "OR", "NOT",
    "ROUND", "ROUNDUP", "ROUNDDOWN", "ABS", "INT", "MOD", "POWER", "SQRT",
    "CONCAT", "CONCATENATE", "LEFT", "RIGHT", "MID", "LEN", "TRIM",
    "UPPER", "LOWER", "PROPER",
    "VLOOKUP", "XLOOKUP", "INDEX", "MATCH",
    "SUMIF", "SUMIFS", "COUNTIF", "COUNTIFS", "SUBTOTAL",
}
_FORMULA_CHARS = re.compile(r'^=[A-Z0-9_.$()+\-*/%,:<>;=" ]+$', re.IGNORECASE)
_FORMULA_FUNCTION = re.compile(r"\b([A-Z_][A-Z0-9_]*)\s*\(", re.IGNORECASE)
_SHEET_NAME_FORBIDDEN = re.compile(r"[\[\]:*?/\\]")
_CELL_COORDINATE = re.compile(r"^[A-Z]{1,3}[1-9][0-9]{0,4}$", re.IGNORECASE)
_COLUMN_NAME = re.compile(r"^[A-Z]{1,3}$", re.IGNORECASE)
_XML_FORBIDDEN = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")


class ArtifactValidationError(ValueError):
    """Raised when an artifact request is malformed or exceeds safety limits."""


def _validate_formula(value: Any) -> str:
    if not isinstance(value, str) or not value.startswith("="):
        raise ArtifactValidationError("Formula values must be strings beginning with '='")
    if len(value) > 512:
        raise ArtifactValidationError("Formula exceeds the 512 character limit")
    if not _FORMULA_CHARS.fullmatch(value):
        raise ArtifactValidationError(
            "Formula contains unsupported characters or external references"
        )
    functions = {
        name.upper() for name in _FORMULA_FUNCTION.findall(value)
    }
    blocked = sorted(functions - _ALLOWED_FORMULA_FUNCTIONS)
    if blocked:
        raise ArtifactValidationError(
            "Formula function is not allowed: " + ", ".join(blocked)
        )
    if any(token in value.casefold() for token in ("http:", "https:", "file:", "dde")):
        raise ArtifactValidationError("External links and DDE formulas are not allowed")
    return value


def _validate_cell_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ArtifactValidationError("NaN and infinite numeric values are not allowed")
        return value
    if isinstance(value, str):
        if len(value) > 10_000:
            raise ArtifactValidationError("Cell text cannot exceed 10000 characters")
        if _XML_FORBIDDEN.search(value):
            raise ArtifactValidationError("Cell text contains invalid XML control characters")
        return value
    if isinstance(value, dict):
        if set(value) != {"formula"}:
            raise ArtifactValidationError(
                "Structured cell objects may contain only a formula property"
            )
        return {"formula": _validate_formula(value["formula"])}
    raise ArtifactValidationError(
        "Cell values must be text, finite numbers, booleans, null or a safe formula object"
    )


def _validate_sheet(sheet: Any, index: int) -> dict[str, Any]:
    if not isinstance(sheet, dict):
        raise ArtifactValidationError(f"Sheet {index} must be an object")
    allowed = {
        "name", "headers", "rows", "freeze_panes", "auto_filter",
        "column_widths", "number_formats",
    }
    unexpected = set(sheet) - allowed
    if unexpected:
        raise ArtifactValidationError(
            f"Sheet {index} has unsupported properties: {', '.join(sorted(unexpected))}"
        )

    name = sheet.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 31:
        raise ArtifactValidationError(f"Sheet {index} name must contain 1-31 characters")
    if _SHEET_NAME_FORBIDDEN.search(name):
        raise ArtifactValidationError(f"Sheet name {name!r} contains a forbidden character")

    headers = sheet.get("headers")
    if not isinstance(headers, list) or not 1 <= len(headers) <= 100:
        raise ArtifactValidationError(
            f"Sheet {name!r} must contain between 1 and 100 column headers"
        )
    normalized_headers: list[str] = []
    for header in headers:
        if not isinstance(header, str) or not header.strip():
            raise ArtifactValidationError("Column headers must be non-empty text")
        if len(header) > 255 or _XML_FORBIDDEN.search(header):
            raise ArtifactValidationError("Column headers must be valid text up to 255 characters")
        normalized_headers.append(header.strip())
    if len({header.casefold() for header in normalized_headers}) != len(normalized_headers):
        raise ArtifactValidationError("Column headers must be unique within a sheet")

    rows = sheet.get("rows", [])
    if not isinstance(rows, list) or len(rows) > 10_000:
        raise ArtifactValidationError(
            f"Sheet {name!r} must contain no more than 10000 data rows"
        )
    normalized_rows: list[list[Any]] = []
    for row_index, row in enumerate(rows, start=1):
        if not isinstance(row, list) or len(row) > len(headers):
            raise ArtifactValidationError(
                f"Row {row_index} in sheet {name!r} must be an array no wider than its headers"
            )
        normalized_rows.append([_validate_cell_value(value) for value in row])

    freeze_panes = sheet.get("freeze_panes", "A2")
    if freeze_panes is not None:
        if not isinstance(freeze_panes, str) or not _CELL_COORDINATE.fullmatch(freeze_panes):
            raise ArtifactValidationError(
                f"Sheet {name!r} freeze_panes must be a cell coordinate such as A2 or C3"
            )
        match = re.fullmatch(r"([A-Z]{1,3})([1-9][0-9]{0,4})", freeze_panes, re.IGNORECASE)
        column_number = 0
        for character in match.group(1).upper():
            column_number = column_number * 26 + ord(character) - ord("A") + 1
        row_number = int(match.group(2))
        if column_number > len(headers) + 1 or row_number > len(rows) + 2:
            raise ArtifactValidationError(
                "freeze_panes coordinate is outside the worksheet data bounds"
            )

    auto_filter = sheet.get("auto_filter", True)
    if not isinstance(auto_filter, bool):
        raise ArtifactValidationError("auto_filter must be a boolean")

    widths = sheet.get("column_widths", {})
    if not isinstance(widths, dict):
        raise ArtifactValidationError("column_widths must be an object keyed by column letters")
    normalized_widths: dict[str, float] = {}
    for column, width in widths.items():
        if not isinstance(column, str) or not _COLUMN_NAME.fullmatch(column):
            raise ArtifactValidationError("Column widths must use Excel column letters")
        if not isinstance(width, (int, float)) or isinstance(width, bool) or not 8 <= width <= 60:
            raise ArtifactValidationError("Column widths must be numbers between 8 and 60")
        column_number = 0
        for character in column.upper():
            column_number = column_number * 26 + ord(character) - ord("A") + 1
        if column_number > len(headers):
            raise ArtifactValidationError("column_widths references a column outside the sheet")
        normalized_widths[column.upper()] = float(width)

    formats = sheet.get("number_formats", {})
    if not isinstance(formats, dict):
        raise ArtifactValidationError("number_formats must be an object keyed by column letters")
    normalized_formats: dict[str, str] = {}
    for column, number_format in formats.items():
        if not isinstance(column, str) or not _COLUMN_NAME.fullmatch(column):
            raise ArtifactValidationError("Number formats must use Excel column letters")
        if not isinstance(number_format, str) or not number_format or len(number_format) > 100:
            raise ArtifactValidationError("Number formats must be non-empty strings up to 100 characters")
        if _XML_FORBIDDEN.search(number_format):
            raise ArtifactValidationError("Number format contains invalid control characters")
        column_number = 0
        for character in column.upper():
            column_number = column_number * 26 + ord(character) - ord("A") + 1
        if column_number > len(headers):
            raise ArtifactValidationError("number_formats references a column outside the sheet")
        normalized_formats[column.upper()] = number_format

    return {
        "name": name.strip(),
        "headers": normalized_headers,
        "rows": normalized_rows,
        "freeze_panes": freeze_panes,
        "auto_filter": auto_filter,
        "column_widths": normalized_widths,
        "number_formats": normalized_formats,
    }


class SpreadsheetTools:
    """Create native XLSX workbooks inside an existing restricted workspace."""

    def __init__(
        self,
        workspace: WorkspaceTools,
        *,
        max_sheets: int = 20,
        max_total_cells: int = 50_000,
        max_file_bytes: int = 20_000_000,
    ) -> None:
        self.workspace = workspace
        self.max_sheets = max_sheets
        self.max_total_cells = max_total_cells
        self.max_file_bytes = max_file_bytes

    def create_xlsx(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if Workbook is None:
            raise RuntimeError(
                "XLSX support requires the openpyxl package. Install the file-artifacts extra."
            ) from _OPENPYXL_IMPORT_ERROR

        path = arguments.get("path")
        if not isinstance(path, str) or not path.lower().endswith(".xlsx"):
            raise ArtifactValidationError("Workbook path must end with .xlsx")
        overwrite = arguments.get("overwrite", False)
        if not isinstance(overwrite, bool):
            raise ArtifactValidationError("overwrite must be a boolean")
        # Reject path traversal and existing targets before spending time building the workbook.
        target = self.workspace._resolve(path)
        if target.exists() and not overwrite:
            raise WorkspaceViolation(
                "Workbook already exists; set overwrite=true to replace it"
            )
        if target.exists() and (target.is_dir() or target.is_symlink()):
            raise WorkspaceViolation("Only regular workbook files may be replaced")
        sheets = arguments.get("sheets")
        if not isinstance(sheets, list) or not 1 <= len(sheets) <= self.max_sheets:
            raise ArtifactValidationError(
                f"Workbook must contain between 1 and {self.max_sheets} sheets"
            )

        normalized = [_validate_sheet(sheet, index) for index, sheet in enumerate(sheets, 1)]
        sheet_names = [sheet["name"].casefold() for sheet in normalized]
        if len(sheet_names) != len(set(sheet_names)):
            raise ArtifactValidationError("Worksheet names must be unique")

        total_cells = sum(
            len(sheet["headers"]) * (1 + len(sheet["rows"]))
            for sheet in normalized
        )
        if total_cells > self.max_total_cells:
            raise ArtifactValidationError(
                f"Workbook exceeds the cell limit: {total_cells} cells; maximum is {self.max_total_cells}"
            )

        workbook = Workbook()
        workbook.remove(workbook.active)
        workbook.properties.creator = "Jarvis"
        workbook.properties.title = str(arguments.get("title", "Jarvis workbook"))[:255]

        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(fill_type="solid", fgColor="243B53")
        header_alignment = Alignment(vertical="center", wrap_text=True)

        row_count = 0
        for sheet_data in normalized:
            worksheet = workbook.create_sheet(title=sheet_data["name"])
            headers = sheet_data["headers"]
            worksheet.append(headers)
            worksheet.row_dimensions[1].height = 24
            for cell in worksheet[1]:
                cell.data_type = "s"
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = header_alignment

            for row in sheet_data["rows"]:
                excel_row = worksheet.max_row + 1
                for column_index, value in enumerate(row, start=1):
                    cell = worksheet.cell(row=excel_row, column=column_index)
                    if isinstance(value, dict):
                        cell.value = value["formula"]
                    else:
                        cell.value = value
                        if isinstance(value, str):
                            # Always store user-provided strings as text. Formula cells
                            # require an explicit {"formula": "..."} object.
                            cell.data_type = "s"
                # Pad missing trailing cells without shifting column meaning.
                if len(row) < len(headers):
                    for column_index in range(len(row) + 1, len(headers) + 1):
                        worksheet.cell(row=excel_row, column=column_index, value=None)
                row_count += 1

            if sheet_data["freeze_panes"] is not None:
                worksheet.freeze_panes = sheet_data["freeze_panes"]

            if sheet_data["auto_filter"]:
                last_col = get_column_letter(len(headers))
                worksheet.auto_filter.ref = f"A1:{last_col}{max(1, worksheet.max_row)}"

            for column_index, header in enumerate(headers, start=1):
                column_letter = get_column_letter(column_index)
                if column_letter in sheet_data["column_widths"]:
                    width = sheet_data["column_widths"][column_letter]
                else:
                    values = [header]
                    values.extend(
                        str(row[column_index - 1])
                        for row in sheet_data["rows"]
                        if column_index <= len(row)
                    )
                    width = min(40, max(10, max(len(value) for value in values) + 2))
                worksheet.column_dimensions[column_letter].width = width

                number_format = sheet_data["number_formats"].get(column_letter)
                if number_format:
                    for row_index in range(2, worksheet.max_row + 1):
                        worksheet.cell(row=row_index, column=column_index).number_format = number_format

        buffer = BytesIO()
        workbook.save(buffer)
        payload = buffer.getvalue()
        if len(payload) > self.max_file_bytes:
            raise ArtifactValidationError(
                f"Generated workbook exceeds the {self.max_file_bytes} byte file-size limit"
            )

        result = self.workspace.atomic_write_bytes(
            path,
            payload,
            overwrite=overwrite,
        )
        return {
            **result,
            "sheet_count": len(normalized),
            "row_count": row_count,
            "cell_count": total_cells,
            "format": "xlsx",
        }

    def register(self, registry: ToolRegistry) -> None:
        registry.register(
            name="create_xlsx_workbook",
            description=(
                "Create a real Excel .xlsx workbook in the Jarvis workspace. Supports multiple "
                "sheets, typed cells, safe explicit formulas, headers, filters, frozen panes, "
                "column widths and number formats. Never place formula text in a normal string; "
                "use an explicit formula object."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "maxLength": 1_000},
                    "title": {"type": "string", "maxLength": 255},
                    "sheets": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 20,
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "minLength": 1, "maxLength": 31},
                                "headers": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": 100,
                                    "items": {"type": "string", "minLength": 1, "maxLength": 255},
                                },
                                "rows": {
                                    "type": "array",
                                    "maxItems": 10000,
                                    "items": {
                                        "type": "array",
                                        "maxItems": 100,
                                        "items": {
                                            "anyOf": [
                                                {"type": "string", "maxLength": 10000},
                                                {"type": "number"},
                                                {"type": "integer"},
                                                {"type": "boolean"},
                                                {"type": "null"},
                                                {
                                                    "type": "object",
                                                    "properties": {
                                                        "formula": {"type": "string", "maxLength": 512}
                                                    },
                                                    "required": ["formula"],
                                                    "additionalProperties": False,
                                                },
                                            ]
                                        },
                                    },
                                },
                                "freeze_panes": {"type": ["string", "null"]},
                                "auto_filter": {"type": "boolean"},
                                "column_widths": {"type": "object"},
                                "number_formats": {"type": "object"},
                            },
                            "required": ["name", "headers"],
                            "additionalProperties": False,
                        },
                    },
                    "overwrite": {"type": "boolean"},
                },
                "required": ["path", "sheets"],
                "additionalProperties": False,
            },
            handler=self.create_xlsx,
            max_output_chars=2_000,
        )

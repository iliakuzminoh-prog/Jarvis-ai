from __future__ import annotations

from pathlib import Path

import pytest
from openpyxl import load_workbook

from brain.agent import ToolRegistry
from brain.artifacts import ArtifactValidationError, SpreadsheetTools
from brain.workspace import WorkspaceTools, WorkspaceViolation


def make_tool(tmp_path, *, max_total_cells=50_000, max_file_bytes=20_000_000):
    workspace = WorkspaceTools(tmp_path / "workspace")
    tools = SpreadsheetTools(
        workspace,
        max_total_cells=max_total_cells,
        max_file_bytes=max_file_bytes,
    )
    return workspace, tools


def sample_workbook(path="reports/sales.xlsx"):
    return {
        "path": path,
        "title": "Quarterly sales",
        "sheets": [
            {
                "name": "Summary",
                "headers": ["Month", "Revenue", "Margin", "Notes"],
                "rows": [
                    [
                        "January",
                        1250.50,
                        0.25,
                        '=HYPERLINK("https://example.test","Open")',
                    ],
                    ["February", 1875, 0.30, "Normal text"],
                    ["Total", {"formula": "=SUM(B2:B3)"}, None, "Calculated in Excel"],
                ],
                "freeze_panes": "B2",
                "auto_filter": True,
                "column_widths": {"A": 18, "B": 16},
                "number_formats": {"B": "#,##0.00", "C": "0.0%"},
            },
            {
                "name": "Readme",
                "headers": ["Field", "Description"],
                "rows": [["Revenue", "Monthly revenue in source currency"]],
                "freeze_panes": "A2",
            },
        ],
    }


def test_creates_real_multi_sheet_xlsx_with_formatting_and_formulas(tmp_path):
    workspace, tools = make_tool(tmp_path)
    request = sample_workbook()
    result = tools.create_xlsx(request)

    output = workspace.root / request["path"]
    assert output.is_file()
    assert output.read_bytes().startswith(b"PK")
    assert result["format"] == "xlsx"
    assert result["sheet_count"] == 2
    assert result["row_count"] == 4
    assert result["bytes_written"] == output.stat().st_size

    workbook = load_workbook(output, data_only=False)
    assert workbook.sheetnames == ["Summary", "Readme"]
    sheet = workbook["Summary"]
    assert sheet["A1"].value == "Month"
    assert sheet["A1"].font.bold is True
    assert sheet["A1"].fill.fgColor.rgb.endswith("243B53")
    assert sheet.freeze_panes == "B2"
    assert sheet.auto_filter.ref == "A1:D4"
    assert sheet.column_dimensions["A"].width == 18
    assert sheet.column_dimensions["B"].width == 16
    assert sheet["B2"].number_format == "#,##0.00"
    assert sheet["C2"].number_format == "0.0%"
    assert sheet["B2"].value == 1250.5
    assert sheet["B4"].value == "=SUM(B2:B3)"
    assert sheet["B4"].data_type == "f"
    assert sheet["D2"].value == '=HYPERLINK("https://example.test","Open")'
    assert sheet["D2"].data_type == "s"
    assert workbook["Readme"]["B2"].value == "Monthly revenue in source currency"


def test_registers_xlsx_tool_and_creates_workbook_through_registry(tmp_path):
    workspace, tools = make_tool(tmp_path)
    registry = ToolRegistry()
    tools.register(registry)
    assert registry.names() == ("create_xlsx_workbook",)

    outcome = registry.execute(
        "create_xlsx_workbook",
        {
            "path": "generated.xlsx",
            "sheets": [
                {"name": "Data", "headers": ["A"], "rows": [[1], [2]]}
            ],
        },
    )
    assert outcome.ok is True
    assert outcome.data["sheet_count"] == 1
    assert (workspace.root / "generated.xlsx").is_file()


def test_formula_cells_require_explicit_safe_formula_objects(tmp_path):
    _workspace, tools = make_tool(tmp_path)
    request = sample_workbook()
    request["sheets"][0]["rows"][0][1] = {"formula": '=HYPERLINK("https://bad.test","bad")'}
    with pytest.raises(ArtifactValidationError, match="not allowed"):
        tools.create_xlsx(request)

    request = sample_workbook()
    request["sheets"][0]["rows"][0][1] = {"formula": "='[external.xlsx]Sheet1'!A1"}
    with pytest.raises(ArtifactValidationError, match="unsupported characters"):
        tools.create_xlsx(request)


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        {"formula": "=WEBSERVICE(\"https://example.test\")"},
        {"formula": "=SUM(A1:A2)!"},
        {"formula": "=1+2", "run": "anything"},
        ["nested", "array"],
    ],
)
def test_rejects_unsafe_or_invalid_cell_values(tmp_path, value):
    _workspace, tools = make_tool(tmp_path)
    request = {
        "path": "bad.xlsx",
        "sheets": [
            {"name": "Data", "headers": ["Value"], "rows": [[value]]}
        ],
    }
    with pytest.raises(ArtifactValidationError):
        tools.create_xlsx(request)


def test_refuses_path_traversal_and_non_xlsx_paths(tmp_path):
    _workspace, tools = make_tool(tmp_path)
    request = sample_workbook("../escape.xlsx")
    with pytest.raises(WorkspaceViolation, match="parent-directory traversal"):
        tools.create_xlsx(request)

    request = sample_workbook("reports/not-a-workbook.csv")
    with pytest.raises(ArtifactValidationError, match="end with .xlsx"):
        tools.create_xlsx(request)


def test_refuses_overwrite_unless_explicitly_requested(tmp_path):
    workspace, tools = make_tool(tmp_path)
    request = sample_workbook("report.xlsx")
    tools.create_xlsx(request)

    with pytest.raises(WorkspaceViolation, match="set overwrite=true"):
        tools.create_xlsx(request)

    request["overwrite"] = True
    result = tools.create_xlsx(request)
    assert result["overwritten"] is True
    assert (workspace.root / "report.xlsx").is_file()


def test_enforces_sheet_row_and_cell_limits(tmp_path):
    _workspace, tools = make_tool(tmp_path, max_total_cells=3)
    with pytest.raises(ArtifactValidationError, match="cell limit"):
        tools.create_xlsx(
            {
                "path": "too-large.xlsx",
                "sheets": [
                    {"name": "Data", "headers": ["A", "B"], "rows": [[1, 2]]}
                ],
            }
        )

    with pytest.raises(ArtifactValidationError, match="unique"):
        tools.create_xlsx(
            {
                "path": "duplicates.xlsx",
                "sheets": [
                    {"name": "Data", "headers": ["A", "A"], "rows": []}
                ],
            }
        )


def test_workspace_atomic_binary_write_enforces_workspace_boundary(tmp_path):
    workspace, _tools = make_tool(tmp_path)
    with pytest.raises(WorkspaceViolation, match="Absolute paths"):
        workspace.atomic_write_bytes(str(tmp_path / "outside.bin"), b"no")
    with pytest.raises(WorkspaceViolation, match="parent-directory traversal"):
        workspace.atomic_write_bytes("../outside.bin", b"no")


def test_cell_budget_counts_padded_empty_cells(tmp_path):
    _workspace, tools = make_tool(tmp_path, max_total_cells=4)
    request = {
        "path": "empty-rows.xlsx",
        "sheets": [
            {
                "name": "Data",
                "headers": ["A", "B"],
                "rows": [[], [], []],
            }
        ],
    }
    with pytest.raises(ArtifactValidationError, match="cell limit"):
        tools.create_xlsx(request)


@pytest.mark.parametrize(
    "sheet_overrides",
    [
        {"freeze_panes": "Z2"},
        {"freeze_panes": "A999"},
        {"column_widths": {"C": 20}},
        {"number_formats": {"C": "0.00"}},
    ],
)
def test_rejects_sheet_coordinates_outside_declared_columns_and_rows(tmp_path, sheet_overrides):
    _workspace, tools = make_tool(tmp_path)
    request = {
        "path": "bad-coordinates.xlsx",
        "sheets": [
            {
                "name": "Data",
                "headers": ["A", "B"],
                "rows": [[1, 2]],
                **sheet_overrides,
            }
        ],
    }
    with pytest.raises(ArtifactValidationError):
        tools.create_xlsx(request)

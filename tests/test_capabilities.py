from __future__ import annotations

from types import SimpleNamespace

from brain.capabilities import build_capability_catalog


def _fully_configured_runtime() -> SimpleNamespace:
    tools = (
        "local_calculator",
        "local_geometry",
        "local_sequence_solver",
        "local_unit_converter",
    )
    return SimpleNamespace(
        complete=lambda *_args, **_kwargs: ("answer", 1, 1),
        local_tool_names=tools,
        knowledge_index=object(),
        research_service=object(),
        browser_service=object(),
        memory_store=object(),
        document_library=object(),
        workspace_agent=object(),
        project_inspector=object(),
        coding_agent=object(),
        command_store=object(),
        command_resolver=object(),
    )


def test_capability_catalog_contains_only_stable_unique_implemented_ids() -> None:
    catalog = build_capability_catalog(_fully_configured_runtime())

    assert catalog["object"] == "jarvis.capability_catalog"
    assert catalog["schema_version"] == 1
    assert catalog["total"] >= 30
    assert catalog["available_count"] == catalog["total"]
    assert catalog["unavailable_count"] == 0

    items = catalog["capabilities"]
    ids = [item["capability_id"] for item in items]
    assert len(ids) == len(set(ids))
    assert ids == sorted(
        ids,
        key=lambda value: next(
            (
                item["category"].casefold() + "\0" + item["name"].casefold() + "\0" + value
                for item in items if item["capability_id"] == value
            ),
            value,
        ),
    )
    assert all(item["endpoint"].startswith("POST /api/v1/") for item in items)


def test_catalog_availability_tracks_real_services_and_tool_registration() -> None:
    runtime = _fully_configured_runtime()
    runtime.research_service = None
    runtime.knowledge_index = None
    runtime.local_tool_names = ("local_calculator",)

    catalog = build_capability_catalog(runtime)
    items = {item["capability_id"]: item for item in catalog["capabilities"]}

    assert items["conversation.chat"]["available"] is True
    assert items["tools.calculator"]["available"] is True
    assert items["tools.geometry"]["available"] is False
    assert items["knowledge.search"]["available"] is False
    assert items["research.web"]["available"] is False
    assert items["research.web"]["network"] is True
    assert "не настроены" in items["research.web"]["availability_reason"]
    assert catalog["available_count"] < catalog["total"]
    assert catalog["unavailable_count"] == catalog["total"] - catalog["available_count"]


def test_catalog_exposes_execution_and_confirmation_boundaries() -> None:
    catalog = build_capability_catalog(_fully_configured_runtime())
    items = {item["capability_id"]: item for item in catalog["capabilities"]}

    assert items["workspace.check"]["executes_project_code"] is True
    assert items["workspace.check"]["operation"] == "execute"
    assert "Обязательное подтверждение" in items["workspace.check"]["confirmation"]
    assert items["coding.apply"]["operation"] == "write"
    assert "отдельное подтверждение" in items["coding.apply"]["confirmation"]
    assert items["knowledge.search"]["executes_project_code"] is False
    assert items["knowledge.search"]["network"] is False
    assert items["browser.search"]["available"] is True
    assert items["browser.search"]["network"] is True
    assert items["browser.open"]["available"] is True

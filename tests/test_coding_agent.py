from __future__ import annotations

from pathlib import Path

import pytest

from brain.coding_agent import CodingAgent, CodingAgentError
from brain.workspace import WorkspaceAgent


class FakeGenerator:
    def __init__(self) -> None:
        self.responses: list[str] = []
        self.calls: list[tuple[str, int]] = []

    def __call__(self, prompt: str, max_tokens: int) -> str:
        self.calls.append((prompt, max_tokens))
        if not self.responses:
            raise AssertionError("FakeGenerator has no queued response")
        return self.responses.pop(0)


def test_coding_agent_plans_proposes_reviews_and_applies_one_file(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "main.py").write_text("value = 1\n", encoding="utf-8")

    generator = FakeGenerator()
    generator.responses = [
        '{"summary":"Update the example value","steps":["Inspect main.py","Change the value"],"files":["main.py"],"checks":["python-compileall"]}',
        '{"changes":[{"path":"main.py","summary":"Set the value to 42","content":"value = 42\\n"}]}',
    ]
    agent = CodingAgent(WorkspaceAgent(root), generator)

    plan = agent.plan("Set the example value to 42.")
    assert plan["status"] == "planned"
    assert plan["files"] == ["main.py"]

    proposal = agent.propose(plan["session_id"])
    assert proposal["status"] == "proposed"
    assert proposal["count"] == 1
    assert "value = 42" in proposal["changes"][0]["diff"]

    with pytest.raises(CodingAgentError, match="ревью патча"):
        agent.apply(plan["session_id"], confirmed=True)

    review = agent.review(plan["session_id"])
    assert review["apply_allowed"] is True
    assert review["files"][0]["syntax_checked"] is True

    with pytest.raises(PermissionError, match="explicit confirmation"):
        agent.apply(plan["session_id"], confirmed=False)

    applied = agent.apply(plan["session_id"], confirmed=True)
    assert applied["status"] == "applied"
    assert (root / "main.py").read_text(encoding="utf-8") == "value = 42\n"
    assert len(generator.calls) == 2
    assert all(call[1] == 512 for call in generator.calls)
    with pytest.raises(CodingAgentError, match="уже был применён"):
        agent.apply(plan["session_id"], confirmed=True)


def test_coding_agent_rejects_text_around_json_object() -> None:
    with pytest.raises(CodingAgentError, match="только один JSON-объект"):
        CodingAgent._parse_json_object(
            'Here is the plan: {"summary":"x","steps":["y"],"files":["a.py"]}'
        )
    with pytest.raises(CodingAgentError, match="только один JSON-объект"):
        CodingAgent._parse_json_object(
            '{"summary":"x","steps":["y"],"files":["a.py"]} trailing text'
        )


def test_coding_agent_rejects_bad_json_and_paths_outside_plan(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "main.py").write_text("value = 1\n", encoding="utf-8")
    generator = FakeGenerator()
    generator.responses = [
        '{"summary":"Update","steps":["Inspect"],"files":["main.py"],"checks":["python-compileall"]}',
        '{"changes":[{"path":"../outside.py","summary":"escape","content":"print(1)"}]}',
    ]
    agent = CodingAgent(WorkspaceAgent(root), generator)
    plan = agent.plan("Make a small safe change.")
    with pytest.raises(CodingAgentError, match="утверждённого плана"):
        agent.propose(plan["session_id"])


def test_coding_agent_review_blocks_invalid_python(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "main.py").write_text("value = 1\n", encoding="utf-8")
    generator = FakeGenerator()
    generator.responses = [
        '{"summary":"Update","steps":["Inspect"],"files":["main.py"],"checks":["python-compileall"]}',
        '{"changes":[{"path":"main.py","summary":"Broken syntax","content":"def broken(:\\n"}]}',
    ]
    agent = CodingAgent(WorkspaceAgent(root), generator)
    plan = agent.plan("Introduce a syntax error.")
    agent.propose(plan["session_id"])
    review = agent.review(plan["session_id"])
    assert review["apply_allowed"] is False
    assert "Ошибка синтаксиса" in review["files"][0]["issues"][0]
    with pytest.raises(CodingAgentError, match="статическую проверку"):
        agent.apply(plan["session_id"], confirmed=True)


def test_coding_agent_keeps_existing_sessions_until_a_new_plan_needs_a_slot(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "main.py").write_text("value = 1\n", encoding="utf-8")
    generator = FakeGenerator()
    plan_json = (
        '{"summary":"Update","steps":["Inspect"],'
        '"files":["main.py"],"checks":["python-compileall"]}'
    )
    generator.responses = [plan_json] * 8 + [
        '{"changes":[{"path":"main.py","summary":"Update","content":"value = 2\\n"}]}'
    ]
    agent = CodingAgent(WorkspaceAgent(root), generator)
    sessions = [agent.plan("A short task.")["session_id"] for _ in range(8)]

    # Looking up an existing session must not evict it merely because the cache is full.
    proposal = agent.propose(sessions[0])
    assert proposal["count"] == 1


def test_coding_agent_preflights_every_file_before_applying_any_patch(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "a.py").write_text("a = 1\n", encoding="utf-8")
    (root / "b.py").write_text("b = 1\n", encoding="utf-8")
    generator = FakeGenerator()
    generator.responses = [
        '{"summary":"Update two values","steps":["Inspect both files"],'
        '"files":["a.py","b.py"],"checks":["python-compileall"]}',
        '{"changes":['
        '{"path":"a.py","summary":"Change a","content":"a = 2\\n"},'
        '{"path":"b.py","summary":"Change b","content":"b = 2\\n"}]}',
    ]
    agent = CodingAgent(WorkspaceAgent(root), generator)
    plan = agent.plan("Update both example values.")
    agent.propose(plan["session_id"])
    agent.review(plan["session_id"])
    # Simulate another editor changing the second file after the proposal.
    (root / "b.py").write_text("b = 3\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="изменился после предложения патча"):
        agent.apply(plan["session_id"], confirmed=True)
    assert (root / "a.py").read_text(encoding="utf-8") == "a = 1\n"
    assert (root / "b.py").read_text(encoding="utf-8") == "b = 3\n"


def test_coding_agent_refuses_file_that_grows_after_plan(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    target = root / "main.py"
    target.write_text("value = 1\n", encoding="utf-8")
    generator = FakeGenerator()
    generator.responses = [
        '{"summary":"Update","steps":["Inspect"],"files":["main.py"],"checks":["python-compileall"]}'
    ]
    agent = CodingAgent(WorkspaceAgent(root), generator)
    plan = agent.plan("Make a small change.")
    target.write_text("# enlarged\n" + ("x" * 1400), encoding="utf-8")
    with pytest.raises(CodingAgentError, match="слишком велик"):
        agent.propose(plan["session_id"])


def test_coding_agent_rejects_expired_or_unknown_sessions(tmp_path: Path) -> None:
    current = [100.0]
    generator = FakeGenerator()
    generator.responses = [
        '{"summary":"Update","steps":["Inspect"],"files":["main.py"],"checks":["python-compileall"]}'
    ]
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "main.py").write_text("value = 1\n", encoding="utf-8")
    agent = CodingAgent(WorkspaceAgent(root), generator, clock=lambda: current[0])
    plan = agent.plan("A safe task.")
    current[0] += 31 * 60
    with pytest.raises(CodingAgentError, match="истекла"):
        agent.propose(plan["session_id"])

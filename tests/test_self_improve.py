from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import brain.self_improve as self_improve


def hardware(profile="cpu-small"):
    return {
        "platform": "test-platform",
        "memory": {"total_bytes": 24_000_000_000, "available_bytes": 12_000_000_000},
        "gpu": {"available": False, "name": None, "memory_bytes": None},
        "disk": {"free_bytes": 20_000_000_000, "total_bytes": 50_000_000_000},
        "recommendation": {
            "profile": profile,
            "can_train": True,
            "reason": "Test fixture.",
            "config": {
                "d_model": 128,
                "layers": 4,
                "heads": 4,
                "kv_heads": 2,
                "sequence_length": 1_024,
                "batch_size": 1,
                "gradient_accumulation": 2,
                "cpu_threads": 2,
            },
        },
    }


def install_fake_pipeline(monkeypatch, calls):
    def fake_generate_curriculum(**kwargs):
        calls["curriculum"] = kwargs
        path = Path(kwargs["output_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "id": "fixture",
                    "question": "2 + 2?",
                    "answer": "4",
                    "reference_answer": "4",
                    "source": "fixture-curriculum",
                    "license": "CC0-1.0",
                    "approved": True,
                }
            ) + "\n",
            encoding="utf-8",
        )
        return {
            "complete": True,
            "total_generated": kwargs["count"],
            "output": str(path),
        }

    def fake_prepare_corpus(input_paths, output_dir, *, validation_percent):
        calls["prepare"] = {
            "input_paths": [str(path) for path in input_paths],
            "validation_percent": validation_percent,
        }
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "train.txt").write_text("training text\n", encoding="utf-8")
        (directory / "validation.txt").write_text("held out validation text\n", encoding="utf-8")
        return {"counts": {"records_seen": 2, "records_accepted": 2}}

    class FakeTokenizer:
        vocab_size = 512

        def encode(self, text, *, add_bos=False):
            return [1] * (128 + (1 if add_bos else 0))

    def fake_tokenizer_train(corpus_path, model_prefix, *, vocab_size):
        calls["tokenizer"] = {
            "corpus_path": str(corpus_path),
            "vocab_size": vocab_size,
        }
        model_path = Path(model_prefix).with_suffix(".model")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(b"fake sentencepiece tokenizer")
        return FakeTokenizer()

    def fake_tokenize_text_file(tokenizer, text_path, token_path):
        calls.setdefault("tokenized", []).append(str(token_path))
        path = Path(token_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x01\x00\x00\x00" * 1000)
        return {"documents": 1, "tokens": 1000, "path": str(path)}

    def fake_train_model(args):
        calls["train"] = args
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        best = output / "jarvis-best.pt"
        latest = output / "jarvis-last.pt"
        best.write_bytes(b"fake best checkpoint")
        latest.write_bytes(b"fake latest checkpoint")
        (output / "training_summary.json").write_text(
            json.dumps(
                {
                    "checkpoint": str(best),
                    "steps_completed": args.steps,
                    "device": "cpu",
                }
            ),
            encoding="utf-8",
        )
        return best

    def fake_evaluation(**kwargs):
        calls["evaluation"] = kwargs
        output = Path(kwargs["output_path"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text('{"id":"heldout","correct":true}\n', encoding="utf-8")
        return {
            "complete": True,
            "correct": 9,
            "incorrect": 1,
            "accuracy": 0.9,
            "total_completed": kwargs["count"],
        }

    monkeypatch.setattr(self_improve, "generate_curriculum", fake_generate_curriculum)
    monkeypatch.setattr(self_improve, "prepare_corpus", fake_prepare_corpus)
    monkeypatch.setattr(self_improve.JarvisTokenizer, "train", fake_tokenizer_train)
    monkeypatch.setattr(self_improve, "tokenize_text_file", fake_tokenize_text_file)
    monkeypatch.setattr(self_improve, "train_model", fake_train_model)
    monkeypatch.setattr(self_improve, "run_local_curriculum", fake_evaluation)


def test_self_improve_runs_all_four_local_stages_and_uses_holdout_seed(tmp_path, monkeypatch):
    calls = {}
    install_fake_pipeline(monkeypatch, calls)
    run_dir = tmp_path / "run-001"

    report = self_improve.run_self_improve(
        run_dir=run_dir,
        curriculum_count=100,
        evaluation_count=20,
        steps=10,
        seed=1234,
        families=("arithmetic", "tool_use"),
        vocab_size=512,
        preflight_result=hardware(),
    )

    assert report["status"] == "completed"
    assert report["training_seed"] == 1234
    assert report["heldout_seed"] == 1235
    assert report["evaluation"]["accuracy"] == 0.9
    assert Path(report["checkpoint"]).is_file()
    assert Path(report["tokenizer"]).is_file()
    assert calls["curriculum"]["seed"] == 1234
    assert calls["evaluation"]["seed"] == 1235
    assert calls["train"].seed == 1234
    assert calls["train"].d_model == 128
    assert calls["train"].sequence_length == 1_024
    assert calls["prepare"]["validation_percent"] == 5

    state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert {
        name for name, stage in state["stages"].items()
        if stage["status"] == "completed"
    } == {"curriculum", "corpus", "training", "evaluation"}


def test_self_improve_completed_resume_does_not_repeat_training(tmp_path, monkeypatch):
    calls = {}
    install_fake_pipeline(monkeypatch, calls)
    run_dir = tmp_path / "run-resume"
    options = {
        "run_dir": run_dir,
        "curriculum_count": 40,
        "evaluation_count": 10,
        "steps": 8,
        "seed": 71,
        "families": ("arithmetic",),
        "vocab_size": 512,
        "preflight_result": hardware(),
    }
    first = self_improve.run_self_improve(**options)
    train_call_count = 1
    second = self_improve.run_self_improve(**options, resume=True)

    assert first["status"] == second["status"] == "completed"
    assert second["resumed"] is True
    assert "report" in second
    assert "train" in calls
    assert train_call_count == 1


def test_self_improve_refuses_resume_when_configuration_changes(tmp_path, monkeypatch):
    calls = {}
    install_fake_pipeline(monkeypatch, calls)
    run_dir = tmp_path / "run-config"
    options = {
        "run_dir": run_dir,
        "curriculum_count": 30,
        "evaluation_count": 5,
        "steps": 4,
        "seed": 12,
        "families": ("arithmetic",),
        "vocab_size": 512,
        "preflight_result": hardware(),
    }
    self_improve.run_self_improve(**options)
    with pytest.raises(ValueError, match="configuration or input hashes differ"):
        self_improve.run_self_improve(**{**options, "steps": 5}, resume=True)


def test_self_improve_stops_before_creating_run_when_hardware_is_insufficient(tmp_path):
    run_dir = tmp_path / "not-started"
    low_hardware = {
        "recommendation": {
            "profile": "inference-only",
            "can_train": False,
            "config": None,
            "reason": "Not enough memory.",
        }
    }
    with pytest.raises(self_improve.SelfImproveError, match="Not enough memory"):
        self_improve.run_self_improve(
            run_dir=run_dir,
            curriculum_count=10,
            evaluation_count=5,
            steps=1,
            preflight_result=low_hardware,
        )
    assert not run_dir.exists()


def test_self_improve_preserves_failed_stage_state_for_diagnosis(tmp_path, monkeypatch):
    monkeypatch.setattr(
        self_improve,
        "generate_curriculum",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("simulated generator failure")),
    )
    run_dir = tmp_path / "failed-run"

    with pytest.raises(RuntimeError, match="simulated generator failure"):
        self_improve.run_self_improve(
            run_dir=run_dir,
            curriculum_count=10,
            evaluation_count=5,
            steps=1,
            preflight_result=hardware(),
        )

    state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
    assert state["status"] == "failed"
    assert state["error"]["stage"] == "curriculum"
    assert state["error"]["type"] == "RuntimeError"


def test_self_improve_refuses_to_overwrite_an_existing_run_directory(tmp_path):
    run_dir = tmp_path / "already-used"
    run_dir.mkdir()
    with pytest.raises(FileExistsError, match="choose a new directory"):
        self_improve.run_self_improve(
            run_dir=run_dir,
            curriculum_count=10,
            evaluation_count=5,
            steps=1,
            preflight_result=hardware(),
        )


def test_self_improve_validates_that_training_and_holdout_seeds_are_distinct(tmp_path):
    with pytest.raises(ValueError, match="seed must be between"):
        self_improve.run_self_improve(
            run_dir=tmp_path / "bad-seed",
            curriculum_count=10,
            evaluation_count=5,
            steps=1,
            seed=2**63 - 1,
            preflight_result=hardware(),
        )



def test_self_improve_rejects_context_too_small_for_local_tool_use(tmp_path):
    small_context = hardware()
    small_context["recommendation"]["config"]["sequence_length"] = 512
    run_dir = tmp_path / "small-context"
    with pytest.raises(self_improve.SelfImproveError, match="less than 1024 context tokens"):
        self_improve.run_self_improve(
            run_dir=run_dir,
            curriculum_count=10,
            evaluation_count=5,
            steps=1,
            preflight_result=small_context,
        )
    assert not run_dir.exists()



def test_self_improve_allows_only_increasing_disk_quota_on_resume(tmp_path, monkeypatch):
    calls = {}
    install_fake_pipeline(monkeypatch, calls)
    original_generate = self_improve.generate_curriculum
    attempts = {"count": 0}

    def stop_once(**kwargs):
        attempts["count"] += 1
        path = Path(kwargs["output_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if attempts["count"] == 1:
            path.write_text('{"partial":true}\n', encoding="utf-8")
            return {
                "complete": False,
                "stop_reason": "output_budget",
                "output": str(path),
            }
        return original_generate(**kwargs)

    monkeypatch.setattr(self_improve, "generate_curriculum", stop_once)
    run_dir = tmp_path / "resume-quota"
    options = {
        "run_dir": run_dir,
        "curriculum_count": 40,
        "evaluation_count": 5,
        "steps": 4,
        "seed": 12,
        "families": ("arithmetic",),
        "vocab_size": 512,
        "max_output_gb": 1.0,
        "preflight_result": hardware(),
    }

    with pytest.raises(self_improve.SelfImproveError, match="stopped before completion"):
        self_improve.run_self_improve(**options)

    resumed = self_improve.run_self_improve(
        **{**options, "max_output_gb": 2.0},
        resume=True,
    )
    assert resumed["status"] == "completed"
    assert attempts["count"] == 2
    assert calls["curriculum"]["resume"] is True
    assert calls["curriculum"]["max_output_bytes"] == 2_000_000_000


def test_self_improve_does_not_allow_disk_quota_reduction_on_resume(tmp_path, monkeypatch):
    calls = {}
    install_fake_pipeline(monkeypatch, calls)
    run_dir = tmp_path / "quota-reduction"
    options = {
        "run_dir": run_dir,
        "curriculum_count": 20,
        "evaluation_count": 5,
        "steps": 4,
        "seed": 12,
        "families": ("arithmetic",),
        "vocab_size": 512,
        "max_output_gb": 2.0,
        "preflight_result": hardware(),
    }
    self_improve.run_self_improve(**options)
    with pytest.raises(ValueError, match="may only be increased"):
        self_improve.run_self_improve(
            **{**options, "max_output_gb": 1.0},
            resume=True,
        )



def test_self_improve_can_increase_heldout_evaluation_output_quota_on_resume(
    tmp_path,
    monkeypatch,
):
    calls = {}
    install_fake_pipeline(monkeypatch, calls)
    original_evaluate = self_improve.run_local_curriculum
    attempts = {"count": 0}

    def stop_evaluation_once(**kwargs):
        attempts["count"] += 1
        calls["evaluation"] = kwargs
        if attempts["count"] == 1:
            output = Path(kwargs["output_path"])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text('{"partial":true}\n', encoding="utf-8")
            return {
                "complete": False,
                "stop_reason": "output_budget",
                "total_completed": 1,
            }
        return original_evaluate(**kwargs)

    monkeypatch.setattr(self_improve, "run_local_curriculum", stop_evaluation_once)
    run_dir = tmp_path / "evaluation-quota"
    options = {
        "run_dir": run_dir,
        "curriculum_count": 40,
        "evaluation_count": 5,
        "steps": 4,
        "seed": 12,
        "families": ("arithmetic",),
        "vocab_size": 512,
        "max_output_gb": 1.0,
        "evaluation_output_gb": 1.0,
        "preflight_result": hardware(),
    }

    with pytest.raises(self_improve.SelfImproveError, match="Held-out evaluation did not complete"):
        self_improve.run_self_improve(**options)

    resumed = self_improve.run_self_improve(
        **{**options, "evaluation_output_gb": 2.0},
        resume=True,
    )
    assert resumed["status"] == "completed"
    assert attempts["count"] == 2
    assert calls["evaluation"]["resume"] is True
    assert calls["evaluation"]["max_output_bytes"] == 2_000_000_000


def test_self_improve_rejects_reducing_evaluation_output_quota_on_resume(
    tmp_path,
    monkeypatch,
):
    calls = {}
    install_fake_pipeline(monkeypatch, calls)
    run_dir = tmp_path / "evaluation-quota-reduction"
    options = {
        "run_dir": run_dir,
        "curriculum_count": 20,
        "evaluation_count": 5,
        "steps": 4,
        "seed": 12,
        "families": ("arithmetic",),
        "vocab_size": 512,
        "evaluation_output_gb": 2.0,
        "preflight_result": hardware(),
    }
    self_improve.run_self_improve(**options)
    with pytest.raises(ValueError, match="--evaluation-output-gb may only be increased"):
        self_improve.run_self_improve(
            **{**options, "evaluation_output_gb": 1.0},
            resume=True,
        )

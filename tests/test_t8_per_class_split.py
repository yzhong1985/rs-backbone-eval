"""CPU regression for the T8 per-class split gating (review 2026-12-15 P2)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "t8_per_class_eval.py"


def load_module():
    spec = importlib.util.spec_from_file_location("t8_per_class_eval_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_validation_does_not_require_the_locked_test_record() -> None:
    module = load_module()
    assert module.needs_locked_test_record("test") is True
    assert module.needs_locked_test_record("validation") is False


def test_per_class_forward_receives_the_embedding_valid_mask(monkeypatch) -> None:
    """Review 2026-12-16/17: R and Decoder both need decode_aef's valid mask."""
    import contextlib

    import torch

    module = load_module()
    image = torch.zeros(1, 4, 224, 224)
    codes = torch.zeros(1, 128, 16, 16, dtype=torch.int8)
    aef = torch.full((1, 128, 16, 16), 0.5)
    valid = torch.zeros(1, 1, 16, 16)
    valid[:, :, :8, :] = 1.0
    for arm in ("R", "Decoder"):
        captured: dict = {}

        def fake_decode(raw):
            assert raw.shape == codes.shape
            return aef, valid

        def fake_forward(encoder, model, image, aef_in, aef_valid=None, cap=captured):
            cap["aef"] = aef_in
            cap["valid"] = aef_valid
            return image

        monkeypatch.setattr(module, "decode_aef", fake_decode)
        monkeypatch.setattr(module, "forward", fake_forward)
        monkeypatch.setattr(module.torch, "autocast", lambda *a, **k: contextlib.nullcontext())
        module.predict_logits(None, None, image, codes, arm=arm, device="cpu")
        assert captured["aef"] is aef
        assert captured["valid"] is valid


def test_eval_record_credentials_bind_to_current_scoring_artifacts(tmp_path) -> None:
    """Review 2026-12-17 P2: auto and explicit eval records bind to both hashes."""
    import copy
    import json

    module = load_module()
    train_run = "train-run"
    checkpoint_sha = "a" * 64
    manifest_sha = "b" * 64
    runs = tmp_path / "runs"
    runs.mkdir()
    base = {
        "status": "completed",
        "model_checkpoint_sha256": checkpoint_sha,
        "dataset": {"manifest_sha256": manifest_sha},
        "tags": {"train_run": train_run, "test_evaluated": "yes", "smoke": "no"},
    }
    cases = {
        "eval-good": ({}, None),
        "eval-smoke": ({"tags": {"smoke": "yes"}}, "smoke"),
        "eval-superseded": ({"tags": {"superseded": "review"}}, "superseded"),
        "eval-not-evaluated": ({"tags": {"test_evaluated": "no"}}, "test_evaluated"),
        "eval-wrong-checkpoint": ({"model_checkpoint_sha256": "c" * 64}, "checkpoint hash"),
        "eval-wrong-manifest": (
            {"dataset": {"manifest_sha256": "d" * 64}},
            "manifest hash",
        ),
    }
    for name, (patch, _) in cases.items():
        payload = copy.deepcopy(base)
        for key, value in patch.items():
            if key == "tags":
                payload["tags"].update(value)
            else:
                payload[key] = value
        directory = runs / name
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps(payload), encoding="utf-8")

    kwargs = {"checkpoint_sha256": checkpoint_sha, "manifest_sha256": manifest_sha}
    assert module.find_eval_runs(runs, train_run, **kwargs) == ["eval-good"]
    for name, (_, needle) in cases.items():
        payload = json.loads((runs / name / "run.json").read_text(encoding="utf-8"))
        usable = module.is_usable_eval_record(payload, train_run=train_run, **kwargs)
        assert usable is (needle is None)
        if needle is None:
            module.validate_eval_record(payload, train_run, name, **kwargs)
        else:
            with pytest.raises(RuntimeError, match=needle):
                module.validate_eval_record(payload, train_run, name, **kwargs)

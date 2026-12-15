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

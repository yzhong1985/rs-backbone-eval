"""CPU checks for the T8 P0.3 perturbation helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "t8_p0_perturb.py"


def load_module():
    spec = importlib.util.spec_from_file_location("t8_p0_perturb_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _vectors(shape=(1, 4, 4, 4)):
    # Each valid spatial position carries a distinct constant 128-d vector pattern.
    batch, dims, height, width = shape
    aef = torch.zeros(batch, dims, height, width)
    valid = torch.zeros(batch, 1, height, width)
    for idx, (row, col) in enumerate(((0, 1), (1, 0), (1, 2), (3, 3))):
        valid[0, 0, row, col] = 1.0
        aef[0, :, row, col] = torch.arange(dims, dtype=torch.float32) + 100 * (idx + 1)
    return aef, valid


def test_shuffle_moves_whole_vectors_only_among_valid_positions():
    module = load_module()
    aef, valid = _vectors()
    ids = torch.tensor([7], dtype=torch.long)
    out = module.perturb_shuffle(aef, valid, ids, seed=3)
    valid_mask = valid[0, 0] > 0.5
    # Invalid positions stay exactly zero.
    assert torch.equal(out[0][:, ~valid_mask], torch.zeros_like(out[0][:, ~valid_mask]))
    # Each valid position still holds one complete original vector.
    original = [
        aef[0, :, r, c] for r, c in zip(*torch.nonzero(valid_mask, as_tuple=True), strict=True)
    ]
    for r, c in zip(*torch.nonzero(valid_mask, as_tuple=True), strict=True):
        vec = out[0, :, r, c]
        assert any(torch.equal(vec, old) for old in original)
    assert torch.equal(out, module.perturb_shuffle(aef, valid, ids, seed=3))


def test_chip_mean_broadcasts_valid_mean_and_keeps_invalid_zero():
    module = load_module()
    aef, valid = _vectors()
    out = module.perturb_mean(aef, valid)
    valid_mask = valid[0, 0] > 0.5
    mean = aef[0][:, valid_mask].mean(dim=1)
    for r, c in zip(*torch.nonzero(valid_mask, as_tuple=True), strict=True):
        assert torch.allclose(out[0, :, r, c], mean)
    assert torch.equal(out[0][:, ~valid_mask], torch.zeros_like(out[0][:, ~valid_mask]))

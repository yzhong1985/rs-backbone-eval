"""CPU checks for the T8 parent-confidence OE fusion (P0.4/P1-A)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
import torch  # noqa: E402
from lim_worker.t8_oe_gate import (  # noqa: E402
    FIVE_GROUPS,
    UNMAPPED_CLASSES,
    boundary_band_mask,
    bucketize_margin,
    fused_prediction,
    gate_masks,
    prepare_parent_gate,
    reconstruct_probs,
)


def _logits() -> tuple[torch.Tensor, torch.Tensor]:
    # Every pixel: built-up and farmland parent groups tie (low parent margin),
    # OE strongly predicts farmland (high confidence), all classes mapped.
    base = torch.zeros(1, 25, 4, 4)
    base[:, 1] = 5.0
    base[:, 3] = 5.0
    oe = torch.zeros(1, 25, 4, 4)
    oe[:, 2] = 10.0
    return base, oe


def test_parent_fusion_preserves_sum_unmapped_probs_and_closed_fallback():
    base, oe = _logits()
    valid = torch.ones(1, 4, 4, dtype=torch.bool)
    ctx = prepare_parent_gate(base, oe, valid)
    active, reasons = gate_masks(ctx)
    # Every pixel is eligible: m/r are ~1 and the top-1 class is mapped.
    assert bool(active.all())
    assert sum(mask.long() for mask in reasons.values()).max() == 1
    probs = reconstruct_probs(ctx, 0.25, active)
    assert torch.allclose(probs.sum(dim=1), torch.ones(1, 4, 4), atol=1e-5)
    # 0/16/17 probabilities stay untouched.
    assert torch.equal(probs[:, list(UNMAPPED_CLASSES)], ctx["p"][:, list(UNMAPPED_CLASSES)])
    # Reconstructed group mass equals m * R[g].
    for group, classes in enumerate(FIVE_GROUPS):
        mass = probs[:, list(classes)].sum(dim=1)
        expected = ctx["m"] * ((1 - 0.25) * ctx["B"][:, group] + 0.25 * ctx["O"][:, group])
        assert torch.allclose(mass, expected, atol=1e-5)
    # Gate-off / alpha=0 / ineligible pixels return the base probabilities exactly.
    closed = torch.zeros_like(active)
    assert torch.equal(reconstruct_probs(ctx, 0.25, closed), ctx["p"])
    assert torch.equal(reconstruct_probs(ctx, 0.0, active), ctx["p"])
    invalid = valid.clone()
    invalid[0, 0, 0] = False
    ctx_bad = prepare_parent_gate(base, oe, invalid)
    active_bad, _ = gate_masks(ctx_bad)
    assert not bool(active_bad[0, 0, 0])
    probs_bad = reconstruct_probs(ctx_bad, 0.25, active_bad)
    assert torch.isfinite(probs_bad).all()
    assert torch.equal(probs_bad[:, :, 0, 0], ctx_bad["p"][:, :, 0, 0])


def test_gate_thresholds_and_rejection_reasons_partition_pixels():
    base, oe = _logits()
    valid = torch.ones(1, 4, 4, dtype=torch.bool)
    valid[0, 0, 0] = False
    ctx = prepare_parent_gate(base, oe, valid)
    active, reasons = gate_masks(ctx, tau_lim=0.25, tau_oe=0.8)
    assert bool(active[0, 0, 1])  # valid pixel meets both thresholds
    assert not bool(active[0, 0, 0])  # invalid OE is rejected
    assert sum(mask.long() for mask in reasons.values()).max() == 1
    assert sum(mask.long() for mask in reasons.values()).min() == 1
    strict, _ = gate_masks(ctx, tau_lim=0.25, tau_oe=1.01)
    assert not bool(strict.any())
    pred, active2, _ = fused_prediction(ctx, 0.25, tau_lim=0.25, tau_oe=0.8)
    assert torch.equal(active, active2)
    assert pred.shape == (1, 4, 4)


def test_bucketize_edges_are_half_open_on_the_left():
    margin = torch.tensor([0.0, 0.049, 0.05, 0.099, 0.10, 0.199, 0.20, 0.399, 0.40, 1.0])
    assert bucketize_margin(margin).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_boundary_band_excludes_interior_ignore_and_edges():
    target = torch.ones(1, 9, 9, dtype=torch.long)
    target[:, :, 4:] = 2  # vertical boundary between columns 3 and 4
    target[:, 7:, 7:] = -1  # ignore corner; its border must not create a band
    boundary, interior = boundary_band_mask(target, radius=2)
    assert bool(boundary[0, 4, 2])  # within 2 px of the true class edge
    assert bool(boundary[0, 4, 5])
    assert not bool(boundary[0, 0, 0])
    assert not bool(interior[0, 4, 3])
    assert bool(interior[0, 0, 0])
    assert not bool(boundary[0, 8, 8])  # ignore pixel never in band/interior
    assert not bool(interior[0, 8, 8])

"""Parent-class confidence gating for T8 OE128 fusion (P0.4 / P1-A).

Pure PyTorch helpers shared by the validation diagnostics and CPU tests.
The fusion keeps class 0/16/17 probabilities untouched, mixes the five GID
parent probabilities, and reconstructs fine-class probabilities with a
group-conditional softmax computed directly from the LIM logits.  Gate-closed
or ineligible pixels return the original FT-B0 probabilities exactly.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rs_backbone_eval.evaluation.label_groups import GID5_LABEL_LUT

# Five GID parent groups over FBP fine-class ids (0/16/17 are the ignore bucket).
FIVE_GROUPS: tuple[tuple[int, ...], ...] = tuple(
    tuple(int(cls) for cls in range(25) if int(GID5_LABEL_LUT[cls]) == group)
    for group in range(1, 6)
)
UNMAPPED_CLASSES: tuple[int, ...] = tuple(
    int(cls) for cls in range(25) if int(GID5_LABEL_LUT[cls]) == 0
)
PARENT_NAMES = ("built-up", "farmland", "forest", "meadow", "water")
BUCKET_EDGES = (0.05, 0.10, 0.20, 0.40)
BUCKET_NAMES = ("[0,0.05)", "[0.05,0.10)", "[0.10,0.20)", "[0.20,0.40)", "[0.40,1]")


def _parent_probs(probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stacked = torch.stack([probs[:, list(classes)].sum(dim=1) for classes in FIVE_GROUPS], dim=1)
    mass = stacked.sum(dim=1)
    normalized = stacked / mass.clamp_min(1e-8).unsqueeze(1)
    return stacked, mass, normalized


def prepare_parent_gate(
    base_logits: torch.Tensor,
    oe_logits: torch.Tensor,
    valid_oe: torch.Tensor,
) -> dict:
    """Prepare reusable tensors for H1/H2 parent-confidence gating."""
    p = torch.softmax(base_logits.float(), dim=1)
    q = torch.softmax(torch.nan_to_num(oe_logits.float()), dim=1)
    parent_p, mass, parent_b = _parent_probs(p)
    parent_q, oe_mass, parent_o = _parent_probs(q)
    valid = valid_oe.bool()
    parent_o = parent_o * valid.unsqueeze(1).to(parent_o.dtype)
    oe_mass = oe_mass * valid.to(oe_mass.dtype)
    top_b = torch.topk(parent_b, k=2, dim=1).values
    margin_lim = top_b[:, 0] - top_b[:, 1]
    conf_oe = parent_o.max(dim=1).values
    base_pred = p.argmax(dim=1)
    class_in_m = torch.tensor(
        [int(GID5_LABEL_LUT[cls]) > 0 for cls in range(25)],
        dtype=torch.bool,
        device=base_logits.device,
    )
    top1_in_m = class_in_m[base_pred]
    conditionals = [
        torch.softmax(base_logits.float()[:, list(classes)], dim=1) for classes in FIVE_GROUPS
    ]
    return {
        "p": p,
        "q": q,
        "parent_p": parent_p,
        "m": mass,
        "B": parent_b,
        "parent_q": parent_q,
        "r": oe_mass,
        "O": parent_o,
        "margin_lim": margin_lim,
        "conf_oe": conf_oe,
        "base_pred": base_pred,
        "top1_in_m": top1_in_m,
        "valid_oe": valid,
        "c_lim": conditionals,
    }


def gate_masks(
    ctx: dict,
    *,
    tau_lim: float | None = None,
    tau_oe: float | None = None,
    m_min: float = 0.5,
    r_min: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return ``(active, reasons)`` with mutually exclusive rejection reasons."""
    valid = ctx["valid_oe"]
    m = ctx["m"]
    r = ctx["r"]
    m_ok = torch.isfinite(m) & (m >= m_min)
    r_ok = torch.isfinite(r) & (r >= r_min)
    top1 = ctx["top1_in_m"]
    invalid_oe = ~valid
    top1_outside = valid & ~top1
    m_low = valid & top1 & ~m_ok
    r_low = valid & top1 & m_ok & ~r_ok
    eligible = valid & top1 & m_ok & r_ok
    if tau_lim is None:
        margin_high = torch.zeros_like(eligible)
        oe_low = torch.zeros_like(eligible)
        active = eligible
    else:
        margin_ok = torch.isfinite(ctx["margin_lim"]) & (ctx["margin_lim"] <= float(tau_lim))
        margin_high = eligible & ~margin_ok
        after_margin = eligible & margin_ok
        if tau_oe is None:
            oe_low = torch.zeros_like(eligible)
            active = after_margin
        else:
            conf_ok = torch.isfinite(ctx["conf_oe"]) & (ctx["conf_oe"] >= float(tau_oe))
            oe_low = after_margin & ~conf_ok
            active = after_margin & conf_ok
    reasons = {
        "invalid_oe": invalid_oe,
        "top1_outside_M": top1_outside,
        "m_low": m_low,
        "r_low": r_low,
        "margin_lim_high": margin_high,
        "oe_conf_low": oe_low,
        "active": active,
    }
    return active, reasons


def reconstruct_probs(ctx: dict, alpha: float, active: torch.Tensor) -> torch.Tensor:
    """Rebuild fine-class probabilities; inactive pixels stay exactly FT-B0."""
    p = ctx["p"]
    if alpha == 0.0:
        return p
    out = p.clone()
    active_1 = active.unsqueeze(1)
    for group, classes in enumerate(FIVE_GROUPS):
        c = ctx["c_lim"][group]
        r = (1.0 - alpha) * ctx["B"][:, group : group + 1] + alpha * ctx["O"][:, group : group + 1]
        p_group = ctx["m"].unsqueeze(1) * r * c
        out[:, list(classes)] = torch.where(active_1, p_group, out[:, list(classes)])
    return out


def fused_prediction(
    ctx: dict,
    alpha: float,
    *,
    tau_lim: float | None = None,
    tau_oe: float | None = None,
    m_min: float = 0.5,
    r_min: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    active, reasons = gate_masks(ctx, tau_lim=tau_lim, tau_oe=tau_oe, m_min=m_min, r_min=r_min)
    probs = reconstruct_probs(ctx, alpha, active)
    return probs.argmax(dim=1), active, reasons


def bucketize_margin(margin: torch.Tensor) -> torch.Tensor:
    """Fixed half-open mIoU buckets ``[0,.05), [.05,.10), ... [.40,1]``."""
    value = torch.nan_to_num(margin.float(), nan=1.0, posinf=1.0, neginf=0.0)
    bucket = torch.zeros_like(value, dtype=torch.long)
    for edge in BUCKET_EDGES:
        bucket += (value >= edge).long()
    return bucket.clamp_(0, 4)


def boundary_band_mask(
    target: torch.Tensor, *, radius: int = 2
) -> tuple[torch.Tensor, torch.Tensor]:
    """True class-boundary band (both sides ~radius px), excluding ignore edges.

    ``target`` is ``[B,H,W]`` with -1/0 for ignore.  Boundaries come from valid
    class changes in the 4-neighbourhood; pixels near unlabelled cells are
    excluded from the band (ignore-region boundaries are not object edges).
    Returns ``(boundary, interior)`` where both are subsets of valid pixels.
    """
    valid = target >= 1
    edge = torch.zeros_like(valid)
    if target.shape[-1] > 1:
        diff = valid[:, :, :-1] & valid[:, :, 1:] & (target[:, :, :-1] != target[:, :, 1:])
        edge[:, :, :-1] |= diff
        edge[:, :, 1:] |= diff
    if target.shape[-2] > 1:
        diff = valid[:, :-1, :] & valid[:, 1:, :] & (target[:, :-1, :] != target[:, 1:, :])
        edge[:, :-1, :] |= diff
        edge[:, 1:, :] |= diff
    kernel = 2 * radius + 1
    band = (
        F.max_pool2d(edge.float().unsqueeze(1), kernel_size=kernel, stride=1, padding=radius)[:, 0]
        > 0
    )
    near_ignore = (
        F.max_pool2d((~valid).float().unsqueeze(1), kernel_size=kernel, stride=1, padding=radius)[
            :, 0
        ]
        > 0
    )
    boundary = band & valid & ~near_ignore
    interior = valid & ~boundary
    return boundary, interior

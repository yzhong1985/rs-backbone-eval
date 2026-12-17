#!/usr/bin/env python3
"""P0.4 confidence/boundary complementarity and P1-A parent-gate validation.

One full-validation pass over FT-B0 seed 17 and the archived OE-only 24-class
head.  It saves:
* P0.4: margin-bucket correctness counts (overall / class / group / boundary),
  oracle upper bound and replaceable-region confusions, 24-class and GID-5 mIoU;
* P1-A: fixed H0/H1/H2 confusion matrices and leave-one-footprint-group-out
  selection of H1/H2 configs, activation/rejection diagnostics and per-group
  deltas.

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_p0_conf_gate.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.arms import decode_aef  # noqa: E402
from lim_worker.t8 import chips_for, mean_iou  # noqa: E402
from lim_worker.t8_eval_common import (  # noqa: E402
    chip_keys,
    forward_bundle,
    load_t8_run,
)
from lim_worker.t8_oe_gate import (  # noqa: E402
    BUCKET_EDGES,
    BUCKET_NAMES,
    FIVE_GROUPS,
    PARENT_NAMES,
    boundary_band_mask,
    bucketize_margin,
    gate_masks,
    prepare_parent_gate,
    reconstruct_probs,
)

from rs_backbone_eval.evaluation.label_groups import (  # noqa: E402
    GID5_LABEL_LUT,
    merge_confusion,
)

DEFAULT_MANIFEST = (
    "/geodata/rs-eval/data/manifests/T8/"
    "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
)
DEFAULT_HEAD = "/home/yzhong/rs-eval/audits/t8_result_fusion_olmo128_s17.head.pt"
DEFAULT_SUMMARY = "/home/yzhong/rs-eval/audits/t8_result_fusion_olmo128_s17.json"
DEFAULT_OE_ROOT = "/home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract"
OUT_DIR = Path("/home/yzhong/rs-eval/audits/t8_oe128_v2_2026-12-17")
REASON_NAMES = (
    "invalid_oe",
    "top1_outside_M",
    "m_low",
    "r_low",
    "margin_lim_high",
    "oe_conf_low",
    "active",
)
CATEGORY_NAMES = ("both_correct", "lim_wrong_oe_correct", "lim_correct_oe_wrong", "both_wrong")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class EmbeddingMLPHead(nn.Module):
    """Archived OE-only 1x1 conv head (same architecture as t8_result_fusion.py)."""

    def __init__(self, embedding_dims: int = 128, hidden: int = 128, num_classes: int = 25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(int(embedding_dims), hidden, 1),
            nn.GroupNorm(_groups(hidden, 8), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, num_classes, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def _groups(channels: int, preferred: int = 8) -> int:
    for groups in (preferred, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def build_configs() -> list[dict]:
    configs = [{"name": "H0_base", "kind": "base", "alpha": 0.0, "tau_lim": None, "tau_oe": None}]
    for alpha in (0.10, 0.25):
        configs.append(
            {
                "name": f"H1_a{alpha:.2f}",
                "kind": "H1",
                "alpha": alpha,
                "tau_lim": None,
                "tau_oe": None,
            }
        )
    for alpha in (0.10, 0.25):
        for tau_lim in (0.10, 0.25):
            for tau_oe in (0.60, 0.80):
                configs.append(
                    {
                        "name": f"H2_a{alpha:.2f}_tl{tau_lim:.2f}_to{tau_oe:.2f}",
                        "kind": "H2",
                        "alpha": alpha,
                        "tau_lim": tau_lim,
                        "tau_oe": tau_oe,
                    }
                )
    return configs


def _metrics_from_confusion(matrix: np.ndarray | torch.Tensor) -> dict:
    m = torch.as_tensor(matrix, dtype=torch.int64)
    merged = merge_confusion(m.cpu().numpy(), GID5_LABEL_LUT, 6)
    rows = m.sum(axis=1).cpu().numpy()
    cols = m.sum(axis=0).cpu().numpy()
    diag = np.diag(m.cpu().numpy())
    per_class = {}
    for cls in range(1, 25):
        union = int(rows[cls] + cols[cls] - diag[cls])
        per_class[str(cls)] = {
            "iou": round(float(diag[cls] / union), 6) if union else None,
            "support": int(rows[cls]),
        }
    return {
        "miou": round(float(mean_iou(m, 0)), 6),
        "gid5_merged_miou": round(float(mean_iou(torch.from_numpy(merged), 1)), 6),
        "per_class": per_class,
        "confusion": m.tolist(),
    }


def _scatter_confusion(
    target: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """625 counts from full [B,H,W] tensors without boolean-index GPU syncs."""
    target = target.reshape(-1).long()
    pred = pred.reshape(-1).long()
    index = torch.where(target >= 1, target * 25 + pred, torch.zeros_like(target))
    if mask is None:
        weights = (target >= 1).to(torch.int64)
    else:
        weights = (mask.reshape(-1) & (target >= 1)).to(torch.int64)
    counts = torch.zeros(625, dtype=torch.int64, device=target.device)
    counts.scatter_add_(0, index, weights)
    return counts.reshape(25, 25)


def _add_bucket_counts(
    acc_cls: torch.Tensor,
    acc_group: torch.Tensor,
    acc_region: torch.Tensor,
    bucket: torch.Tensor,
    category: torch.Tensor,
    target: torch.Tensor,
    group_pixel: torch.Tensor,
    boundary: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    """Accumulate [bucket, class/group/region, category] counts without syncs."""
    b = bucket.reshape(-1).long()
    c = category.reshape(-1).long()
    t = target.reshape(-1).clamp_min(0).long()
    g = group_pixel.reshape(-1).long()
    r = boundary.reshape(-1).long()
    weights = mask.reshape(-1).to(torch.int64)

    def add(acc: torch.Tensor, index: torch.Tensor) -> None:
        counts = torch.zeros(acc.numel(), dtype=torch.int64, device=acc.device)
        counts.scatter_add_(0, index, weights)
        acc.view(-1).add_(counts)

    add(acc_cls, b * 25 * 4 + t * 4 + c)
    add(acc_group, b * acc_group.shape[1] * 4 + g * 4 + c)
    add(acc_region, b * 2 * 4 + r * 4 + c)


def _bucket_stats(
    acc_cls: torch.Tensor,
    acc_group: torch.Tensor,
    acc_region: torch.Tensor,
    group_names: list[str],
) -> dict:
    cls_np = acc_cls.cpu().numpy()
    grp_np = acc_group.cpu().numpy()
    reg_np = acc_region.cpu().numpy()
    overall = cls_np.sum(axis=1)  # [5,4]
    blocks = {}
    for b, name in enumerate(BUCKET_NAMES):

        def block(counts: np.ndarray) -> dict:
            pixels = int(counts.sum())
            fix = int(counts[1])
            hurt = int(counts[2])
            both_correct = int(counts[0])
            both_wrong = int(counts[3])
            lim_wrong = fix + both_wrong
            lim_correct = both_correct + hurt
            return {
                "pixels": pixels,
                "both_correct": both_correct,
                "lim_wrong_oe_correct": fix,
                "lim_correct_oe_wrong": hurt,
                "both_wrong": both_wrong,
                "replaceable_fraction": round(fix / pixels, 6) if pixels else None,
                "fix_rate_among_lim_wrong": round(fix / lim_wrong, 6) if lim_wrong else None,
                "risk_rate_among_lim_correct": round(hurt / lim_correct, 6)
                if lim_correct
                else None,
            }

        blocks[name] = {
            "overall": block(overall[b]),
            "by_class": {
                str(cls): block(cls_np[b, cls]) for cls in range(1, 25) if cls_np[b, cls].sum()
            },
            "by_group": {gname: block(grp_np[b, gi]) for gi, gname in enumerate(group_names)},
            "by_region": {
                "interior": block(reg_np[b, 0]),
                "boundary": block(reg_np[b, 1]),
            },
        }
    return {
        "bucket_edges": list(BUCKET_EDGES),
        "buckets": blocks,
    }


@torch.no_grad()
def run(args) -> int:
    manifest = args.manifest.expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    head_path = args.oe_head.expanduser().resolve()
    summary_path = args.oe_summary.expanduser().resolve()
    if not head_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"missing OE head/summary: {head_path} / {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    payload = torch.load(head_path, map_location="cpu", weights_only=True)
    if int(payload.get("embedding_dims", 0)) != 128 or int(payload.get("num_classes", 0)) != 25:
        raise RuntimeError("archived OE head is not the expected 128->25 classifier")
    head = EmbeddingMLPHead(
        embedding_dims=int(payload["embedding_dims"]),
        hidden=int(payload.get("hidden", 128)),
        num_classes=int(payload["num_classes"]),
    )
    head.load_state_dict(payload["state_dict"], strict=True)
    device = args.device
    head = head.to(device).eval()

    bundle = load_t8_run(args.base_run, args.runs_root, manifest, REPO / "configs", device=device)
    if bundle["arm"] != "B0":
        raise RuntimeError(f"P0.4/P1-A base run must be FT-B0, got {bundle['arm']}")
    if summary.get("base_run") != bundle["run_id"]:
        raise RuntimeError("OE head summary base_run does not match --base-run")
    if summary.get("base_checkpoint_sha256") != bundle["checkpoint_sha256"]:
        raise RuntimeError("OE head summary base checkpoint hash mismatch")
    if (
        summary.get("embedding_source") != "olmoearth"
        or int(summary.get("embedding_dims", 0)) != 128
    ):
        raise RuntimeError("OE head summary embedding source/dims mismatch")
    if summary.get("manifest") and Path(summary["manifest"]).resolve() != manifest:
        raise RuntimeError("OE head summary manifest does not match --manifest")
    embedding_root = (
        Path(
            summary.get("embedding_root")
            or os.environ.get("RS_EVAL_T8_OLMOEARTH_ROOT", DEFAULT_OE_ROOT)
        )
        .expanduser()
        .resolve()
    )
    if not embedding_root.is_dir():
        raise FileNotFoundError(embedding_root)
    scene_root = args.scene_root.expanduser().resolve()

    dataset = chips_for(
        manifest,
        "validation",
        scene_root,
        aef_root=embedding_root,
        aef_mode="real",
        aef_year=2017,
        aef_size=16,
        chip=224,
        embedding_source="olmoearth",
        embedding_dims=128,
    )
    dataset.set_chips(dataset.full_grid())
    keys = chip_keys(dataset)
    group_names = sorted(set(keys["group_id"].tolist()))
    group_lookup = {name: i for i, name in enumerate(group_names)}
    chip_group = np.asarray([group_lookup[str(name)] for name in keys["group_id"]], dtype=np.int64)
    n_groups = len(group_names)
    configs = build_configs()
    n_configs = len(configs)
    print(
        f"base={bundle['run_id']} chips={len(dataset)} groups={n_groups} "
        f"configs={n_configs} source={embedding_root}",
        flush=True,
    )

    # GPU accumulators.
    def zero(shape):
        return torch.zeros(shape, dtype=torch.int64, device=device)

    base_common_conf = zero((25, 25))
    oe_common_conf = zero((25, 25))
    oracle_common_conf = zero((25, 25))
    base_full_conf = zero((25, 25))
    oe_full_conf = zero((25, 25))
    replace_base_conf = zero((25, 25))
    replace_oe_conf = zero((25, 25))
    labelled_total = torch.zeros((), dtype=torch.int64, device=device)
    common_total = torch.zeros((), dtype=torch.int64, device=device)
    bucket_raw = (zero((5, 25, 4)), zero((5, n_groups, 4)), zero((5, 2, 4)))
    bucket_parent = (zero((5, 25, 4)), zero((5, n_groups, 4)), zero((5, 2, 4)))

    confusions = zero((n_configs, 25, 25))
    group_confusions = zero((n_configs, n_groups, 25, 25))
    boundary_confusions = zero((n_configs, 25, 25))
    group_boundary_confusions = zero((n_configs, n_groups, 25, 25))
    active_counts = zero((n_configs, n_groups))
    changed_counts = zero((n_configs, n_groups))
    fix_counts = zero((n_configs, n_groups))
    hurt_counts = zero((n_configs, n_groups))
    reason_counts = zero((n_configs, len(REASON_NAMES)))

    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.workers, shuffle=False
    )
    mean, std = bundle["mean"], bundle["std"]
    started = time.time()
    offset = 0
    for batch_index, batch in enumerate(loader, 1):
        image = batch["image"].to(device)
        target = batch["label"].to(device).long()
        codes = batch["aef"].to(device)
        bsz = int(image.shape[0])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            base_logits = forward_bundle(bundle, image, mean, std, None, None).float()
        features, valid = decode_aef(codes)
        oe_logits = F.interpolate(
            head(features).float(), size=(224, 224), mode="bilinear", align_corners=False
        )
        valid_up = F.interpolate(valid.float(), size=(224, 224), mode="nearest")[:, 0] > 0.5
        ctx = prepare_parent_gate(base_logits, oe_logits, valid_up)
        base_probs = ctx["p"]
        oe_probs = ctx["q"]
        base_pred = ctx["base_pred"]
        oe_pred = oe_probs.argmax(dim=1)
        label_mask = target >= 1
        labelled_total += label_mask.sum()
        common = label_mask & valid_up
        common_total += common.sum()
        boundary, _ = boundary_band_mask(target)
        group_pixel = (
            torch.as_tensor(chip_group[offset : offset + bsz], dtype=torch.long, device=device)
            .view(bsz, 1, 1)
            .expand_as(target)
        )

        # P0.4 aggregate matrices.
        base_full_conf += _scatter_confusion(target, base_pred)
        oe_full_conf += _scatter_confusion(target, oe_pred)
        base_common_conf += _scatter_confusion(target, base_pred, common)
        oe_common_conf += _scatter_confusion(target, oe_pred, common)
        oracle_pred = torch.where(base_pred == target, base_pred, oe_pred)
        oracle_common_conf += _scatter_confusion(target, oracle_pred, common)
        replace = common & (base_pred != target) & (oe_pred == target)
        replace_base_conf += _scatter_confusion(target, base_pred, replace)
        replace_oe_conf += _scatter_confusion(target, oe_pred, replace)

        base_correct = base_pred == target
        oe_correct = oe_pred == target
        category = torch.where(
            base_correct & oe_correct,
            torch.zeros_like(target),
            torch.where(
                (~base_correct) & oe_correct,
                torch.ones_like(target),
                torch.where(
                    base_correct & (~oe_correct),
                    torch.full_like(target, 2),
                    torch.full_like(target, 3),
                ),
            ),
        )
        raw_margin = torch.topk(base_probs, k=2, dim=1).values
        raw_margin = raw_margin[:, 0] - raw_margin[:, 1]
        bucket_raw_map = bucketize_margin(raw_margin)
        bucket_parent_map = bucketize_margin(ctx["margin_lim"])
        _add_bucket_counts(
            *bucket_raw,
            bucket_raw_map,
            category,
            target,
            group_pixel,
            boundary,
            common,
        )
        _add_bucket_counts(
            *bucket_parent,
            bucket_parent_map,
            category,
            target,
            group_pixel,
            boundary,
            common,
        )

        # P1-A fixed configs (H0/H1/H2).
        for ci, config in enumerate(configs):
            if config["kind"] == "base":
                pred = base_pred
                active = None
                reasons = None
            else:
                if config["kind"] == "H1":
                    active, reasons = gate_masks(ctx, m_min=0.5, r_min=0.5)
                else:
                    active, reasons = gate_masks(
                        ctx,
                        tau_lim=config["tau_lim"],
                        tau_oe=config["tau_oe"],
                        m_min=0.5,
                        r_min=0.5,
                    )
                probs = reconstruct_probs(ctx, float(config["alpha"]), active)
                pred = probs.argmax(dim=1)
            if reasons is not None:
                for ri, name in enumerate(REASON_NAMES):
                    reason_counts[ci, ri] += (reasons[name] & label_mask).sum()
            for j in range(bsz):
                m_j = label_mask[j]
                pred_j = pred[j]
                base_j = base_pred[j]
                target_j = target[j]
                counts = _scatter_confusion(target_j[None], pred_j[None], m_j[None])
                gid = int(chip_group[offset + j])
                confusions[ci] += counts
                group_confusions[ci, gid] += counts
                bmask = m_j & boundary[j]
                bcounts = _scatter_confusion(target_j[None], pred_j[None], bmask[None])
                boundary_confusions[ci] += bcounts
                group_boundary_confusions[ci, gid] += bcounts
                if active is not None:
                    active_counts[ci, gid] += (active[j] & m_j).sum()
                changed_counts[ci, gid] += ((pred_j != base_j) & m_j).sum()
                fix_counts[ci, gid] += ((base_j != target_j) & (pred_j == target_j) & m_j).sum()
                hurt_counts[ci, gid] += ((base_j == target_j) & (pred_j != target_j) & m_j).sum()
        offset += bsz
        if batch_index % 500 == 0:
            print(
                f"batch {batch_index}/{len(loader)} chips={offset} "
                f"elapsed={time.time() - started:.0f}s",
                flush=True,
            )
    if offset != len(dataset):
        raise RuntimeError(f"processed {offset} chips, expected {len(dataset)}")

    # ---- P0.4 report ----
    p04 = {
        "format": "t8-p0.4-confidence-boundary-v1",
        "base_run": bundle["run_id"],
        "base_seed": bundle["record"].get("seed"),
        "base_checkpoint_sha256": bundle["checkpoint_sha256"],
        "oe_head": str(head_path),
        "oe_head_sha256": _sha256(head_path),
        "oe_summary": str(summary_path),
        "git_commit": bundle["git_commit"],
        "manifest": str(manifest),
        "manifest_sha256": bundle["manifest_sha256"],
        "embedding_root": str(embedding_root),
        "chips": int(len(dataset)),
        "labelled_pixels": int(labelled_total.item()),
        "common_valid_labelled_pixels": int(common_total.item()),
        "common_valid_fraction": round(
            float(common_total.item() / max(labelled_total.item(), 1)), 6
        ),
        "n_configs": n_configs,
    }
    base_full = _metrics_from_confusion(base_full_conf.cpu().numpy())
    if (
        args.expected_base_miou is not None
        and abs(base_full["miou"] - args.expected_base_miou) > 2e-5
    ):
        raise RuntimeError(
            f"base full mIoU {base_full['miou']:.6f} != expected {args.expected_base_miou:.6f}"
        )
    oe_full = _metrics_from_confusion(oe_full_conf.cpu().numpy())
    base_common = _metrics_from_confusion(base_common_conf.cpu().numpy())
    oe_common = _metrics_from_confusion(oe_common_conf.cpu().numpy())
    oracle_common = _metrics_from_confusion(oracle_common_conf.cpu().numpy())
    p04.update(
        {
            "full_labels": {"base": base_full, "oe_only": oe_full},
            "common_valid": {
                "base": base_common,
                "oe_only": oe_common,
                "oracle_truth_selected": oracle_common,
                "oracle_note": "diagnostic upper bound: truth chooses base if correct else OE",
            },
            "replaceable_region": {
                "definition": "common valid & base wrong & OE correct",
                "pixels": int(replace_base_conf.sum().item()),
                "base_confusion": replace_base_conf.cpu().tolist(),
                "oe_confusion": replace_oe_conf.cpu().tolist(),
            },
            "margin_buckets": {
                "raw_lim": _bucket_stats(*bucket_raw, group_names),
                "parent_lim": _bucket_stats(*bucket_parent, group_names),
            },
            "bucket_definitions": list(BUCKET_NAMES),
            "boundary_definition": (
                "true-class 4-neighbour changes; Chebyshev radius 2 (~2 px / 20 m) "
                "band; pixels within 2 px of unlabelled cells excluded from boundary; "
                "interior = remaining labelled pixels"
            ),
        }
    )

    # ---- P1-A report ----
    conf_np = confusions.cpu().numpy()
    group_np = group_confusions.cpu().numpy()
    boundary_np = boundary_confusions.cpu().numpy()
    group_boundary_np = group_boundary_confusions.cpu().numpy()
    active_np = active_counts.cpu().numpy()
    changed_np = changed_counts.cpu().numpy()
    fix_np = fix_counts.cpu().numpy()
    hurt_np = hurt_counts.cpu().numpy()
    reason_np = reason_counts.cpu().numpy()
    labelled = int(labelled_total.item())
    config_reports = {}
    for ci, config in enumerate(configs):
        group_metrics = {}
        for gi, gname in enumerate(group_names):
            group_metrics[gname] = _metrics_from_confusion(group_np[ci, gi])["miou"]
        m = _metrics_from_confusion(conf_np[ci])
        boundary_m = _metrics_from_confusion(boundary_np[ci])
        interior_mat = conf_np[ci] - boundary_np[ci]
        interior_m = _metrics_from_confusion(interior_mat)
        entry = {
            **m,
            "boundary_miou": boundary_m["miou"],
            "interior_miou": interior_m["miou"],
            "per_group": group_metrics,
            "activation_rate_labelled": round(float(active_np[ci].sum() / max(labelled, 1)), 6),
            "prediction_change_rate_labelled": round(
                float(changed_np[ci].sum() / max(labelled, 1)), 6
            ),
            "corrected_pixels": int(fix_np[ci].sum()),
            "harmed_pixels": int(hurt_np[ci].sum()),
            "rejection_reasons": {
                REASON_NAMES[ri]: int(reason_np[ci, ri]) for ri in range(len(REASON_NAMES))
            },
        }
        config_reports[config["name"]] = entry

    # Leave-one-footprint-group-out selection among all fixed configs (H0 included
    # as the zero-change fallback; ties keep earlier/H0 configs).
    oof_conf = np.zeros((25, 25), dtype=np.int64)
    oof_boundary_conf = np.zeros((25, 25), dtype=np.int64)
    fold_reports = []
    selected_counts: dict[str, int] = {}
    for held_idx, held_name in enumerate(group_names):
        dev_groups = [i for i in range(n_groups) if i != held_idx]
        dev_scores = []
        for ci in range(n_configs):
            dev_mat = group_np[ci, dev_groups].sum(axis=0)
            dev_scores.append(float(mean_iou(torch.from_numpy(dev_mat), 0)))
        best_ci = max(range(n_configs), key=lambda i: dev_scores[i])
        config_name = configs[best_ci]["name"]
        selected_counts[config_name] = selected_counts.get(config_name, 0) + 1
        held_mat = group_np[best_ci, held_idx]
        base_held_mat = group_np[0, held_idx]
        oof_conf += held_mat
        oof_boundary_conf += group_boundary_np[best_ci, held_idx]
        fold_reports.append(
            {
                "held_group": held_name,
                "selected_config": config_name,
                "dev_miou_selected": round(dev_scores[best_ci], 6),
                "dev_miou_H0": round(dev_scores[0], 6),
                "held_miou_selected": round(float(mean_iou(torch.from_numpy(held_mat), 0)), 6),
                "held_miou_H0": round(float(mean_iou(torch.from_numpy(base_held_mat), 0)), 6),
                "held_delta_vs_H0": round(
                    float(mean_iou(torch.from_numpy(held_mat), 0))
                    - float(mean_iou(torch.from_numpy(base_held_mat), 0)),
                    6,
                ),
            }
        )
    oof_metrics = _metrics_from_confusion(oof_conf)
    oof_boundary_m = _metrics_from_confusion(oof_boundary_conf)
    oof_interior_m = _metrics_from_confusion(oof_conf - oof_boundary_conf)
    h0_metrics = _metrics_from_confusion(conf_np[0])
    p1a = {
        "format": "t8-p1a-parent-gate-v1",
        "base_run": bundle["run_id"],
        "base_seed": bundle["record"].get("seed"),
        "base_checkpoint_sha256": bundle["checkpoint_sha256"],
        "oe_head_sha256": _sha256(head_path),
        "manifest_sha256": bundle["manifest_sha256"],
        "chips": int(len(dataset)),
        "labelled_pixels": labelled,
        "groups": group_names,
        "n_groups": n_groups,
        "configs": configs,
        "thresholds": {
            "m_min": 0.5,
            "r_min": 0.5,
            "alpha_grid": [0.10, 0.25],
            "tau_lim_grid": [0.10, 0.25],
            "tau_oe_grid": [0.60, 0.80],
            "parent_groups": {
                PARENT_NAMES[gi]: list(classes) for gi, classes in enumerate(FIVE_GROUPS)
            },
        },
        "fixed_configs": config_reports,
        "h0_fixed_miou": h0_metrics["miou"],
        "oof_selection": {
            "folds": fold_reports,
            "selected_config_counts": selected_counts,
            "selected_fraction_folds": {
                name: round(count / n_groups, 4) for name, count in sorted(selected_counts.items())
            },
            "oof_miou": oof_metrics["miou"],
            "oof_gid5_merged_miou": oof_metrics["gid5_merged_miou"],
            "oof_per_class": oof_metrics["per_class"],
            "oof_boundary_miou": oof_boundary_m["miou"],
            "oof_interior_miou": oof_interior_m["miou"],
            "oof_delta_vs_H0": round(oof_metrics["miou"] - h0_metrics["miou"], 6),
            "oof_confusion": oof_metrics["confusion"],
            "n_folds_selecting_H0": int(selected_counts.get("H0_base", 0)),
            "n_folds_held_delta_positive": int(
                sum(1 for fold in fold_reports if fold["held_delta_vs_H0"] > 0)
            ),
        },
    }
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    p04["seconds"] = round(time.time() - started, 1)
    p1a["seconds"] = round(time.time() - started, 1)
    (out_dir / "p0_4_confidence_boundary.json").write_text(
        json.dumps(p04, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "p1a_parent_gate.json").write_text(
        json.dumps(p1a, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"P0.4 base_full={base_full['miou']:.6f} oe_full={oe_full['miou']:.6f} "
        f"base_common={base_common['miou']:.6f} oe_common={oe_common['miou']:.6f} "
        f"oracle_common={oracle_common['miou']:.6f} seconds={p04['seconds']}",
        flush=True,
    )
    print(
        f"P1-A H0={h0_metrics['miou']:.6f} OOF={oof_metrics['miou']:.6f} "
        f"delta={p1a['oof_selection']['oof_delta_vs_H0'] * 100:+.3f}pt "
        f"selected={selected_counts} held_positive="
        f"{p1a['oof_selection']['n_folds_held_delta_positive']}/{n_groups}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_RUNS_ROOT", "/geodata/rs-eval/runs")),
    )
    ap.add_argument("--base-run", default="lim_mit_huge-T8-lim_t8_finetune_cos-17-v3")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_MANIFEST", DEFAULT_MANIFEST)),
    )
    ap.add_argument(
        "--scene-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")),
    )
    ap.add_argument("--oe-head", type=Path, default=Path(DEFAULT_HEAD))
    ap.add_argument("--oe-summary", type=Path, default=Path(DEFAULT_SUMMARY))
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--expected-base-miou", type=float, default=None)
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

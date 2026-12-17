#!/usr/bin/env python3
"""AEF64-only vs OE128-only complementarity on the same full T8 validation grid.

Runs FT-B0 s17 and the two archived/same-head external 24-class probes once,
on the same 11,520 validation chips and common valid mask.  Writes aggregate
and per-footprint-group mIoU plus parent-margin / class / boundary correction
and harm counts.

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_p0_aef_oe_compare.py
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
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.arms import decode_aef  # noqa: E402
from lim_worker.t8 import T8AefChips, mean_iou  # noqa: E402
from lim_worker.t8_eval_common import chip_keys, forward_bundle, load_t8_run  # noqa: E402
from lim_worker.t8_oe_gate import (  # noqa: E402
    BUCKET_NAMES,
    FIVE_GROUPS,
    boundary_band_mask,
    bucketize_margin,
)

from rs_backbone_eval.evaluation.label_groups import (  # noqa: E402
    GID5_LABEL_LUT,
    merge_confusion,
)
from rs_backbone_eval.gf2_chips import load_split  # noqa: E402

DEFAULT_MANIFEST = (
    "/geodata/rs-eval/data/manifests/T8/"
    "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
)
DEFAULT_AEF_ROOT = "/home/yzhong/rs-eval-cache/t8-aef2017-v2/extract"
DEFAULT_OE_ROOT = "/home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract"
DEFAULT_OE_HEAD = "/home/yzhong/rs-eval/audits/t8_result_fusion_olmo128_s17.head.pt"
DEFAULT_OE_JSON = "/home/yzhong/rs-eval/audits/t8_result_fusion_olmo128_s17.json"
DEFAULT_AEF_HEAD = "/home/yzhong/rs-eval/audits/t8_followup_2026-12-17/aef64_only_s17.head.pt"
DEFAULT_AEF_JSON = "/home/yzhong/rs-eval/audits/t8_followup_2026-12-17/aef64_only_s17.json"
DEFAULT_OUT = Path("/home/yzhong/rs-eval/audits/t8_followup_2026-12-17/aef_oe_compare.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _groups(channels: int, preferred: int = 8) -> int:
    for groups in (preferred, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class EmbeddingMLPHead(nn.Module):
    def __init__(self, embedding_dims: int, hidden: int = 128, num_classes: int = 25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(int(embedding_dims), hidden, 1),
            nn.GroupNorm(_groups(hidden, 8), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, num_classes, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def load_head(path: Path, expected_dims: int, device: str) -> tuple[EmbeddingMLPHead, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        int(payload.get("embedding_dims", 0)) != expected_dims
        or int(payload.get("num_classes", 0)) != 25
    ):
        raise RuntimeError(f"{path}: unexpected embedding_dims/num_classes")
    head = EmbeddingMLPHead(
        int(payload["embedding_dims"]),
        hidden=int(payload.get("hidden", 128)),
        num_classes=25,
    )
    head.load_state_dict(payload["state_dict"], strict=True)
    return head.to(device).eval(), payload


class DualEmbeddingChips(Dataset):
    """Return one AEF-chip item plus the OE128 code window at the same origin."""

    def __init__(self, aef_dataset: T8AefChips, oe_dataset: T8AefChips):
        self.aef_dataset = aef_dataset
        self.oe_dataset = oe_dataset

    def __len__(self) -> int:
        return len(self.aef_dataset)

    def __getitem__(self, index: int) -> dict:
        item = self.aef_dataset[index]
        chip = self.aef_dataset.chips[index]
        index_map, windows, corners, _, cache = self.oe_dataset._scene_aef(chip.scene)
        position = index_map.get((int(chip.col), int(chip.row)))
        if position is None:
            raise KeyError(f"OE cache misses chip origin {(chip.col, chip.row)}")
        item["oe_codes"] = self.oe_dataset._window(chip.scene, position, windows, corners, cache)
        return item


def _counts(index: torch.Tensor, weights: torch.Tensor, size: int) -> torch.Tensor:
    counts = torch.zeros(size, dtype=torch.int64, device=index.device)
    counts.scatter_add_(0, index, weights)
    return counts


def _confusion(target: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    t = target.reshape(-1).long()
    p = pred.reshape(-1).long()
    index = torch.where(t >= 1, t * 25 + p, torch.zeros_like(t))
    weights = mask.reshape(-1).to(torch.int64)
    return _counts(index, weights, 625).reshape(25, 25)


def _metrics(matrix: np.ndarray | torch.Tensor) -> dict:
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


def _add_category_counts(
    acc_class: torch.Tensor,
    acc_group: torch.Tensor,
    acc_bucket: torch.Tensor,
    acc_region: torch.Tensor,
    target: torch.Tensor,
    base_correct: torch.Tensor,
    ext_correct: torch.Tensor,
    mask: torch.Tensor,
    *,
    group_pixel: torch.Tensor,
    bucket: torch.Tensor,
    boundary: torch.Tensor,
    n_groups: int,
) -> None:
    cat = torch.where(
        base_correct & ext_correct,
        torch.zeros_like(target),
        torch.where(
            (~base_correct) & ext_correct,
            torch.ones_like(target),
            torch.where(
                base_correct & (~ext_correct),
                torch.full_like(target, 2),
                torch.full_like(target, 3),
            ),
        ),
    )
    weights = mask.reshape(-1).to(torch.int64)
    c = cat.reshape(-1).long()
    t = target.reshape(-1).clamp_min(0).long()
    g = group_pixel.reshape(-1).long()
    b = bucket.reshape(-1).long()
    r = boundary.reshape(-1).long()
    acc_class.add_(_counts(t * 4 + c, weights, 25 * 4).reshape(25, 4))
    acc_group.add_(_counts(g * 4 + c, weights, n_groups * 4).reshape(n_groups, 4))
    acc_bucket.add_(_counts(b * 4 + c, weights, 5 * 4).reshape(5, 4))
    acc_region.add_(_counts(r * 4 + c, weights, 2 * 4).reshape(2, 4))


def _category_dict(counts: np.ndarray) -> dict:
    pixels = int(counts.sum())
    both_correct = int(counts[0])
    fix = int(counts[1])
    hurt = int(counts[2])
    both_wrong = int(counts[3])
    return {
        "pixels": pixels,
        "both_correct": both_correct,
        "base_wrong_external_correct": fix,
        "base_correct_external_wrong": hurt,
        "both_wrong": both_wrong,
        "replaceable_fraction": round(fix / pixels, 6) if pixels else None,
        "fix_rate_among_base_wrong": round(fix / (fix + both_wrong), 6)
        if fix + both_wrong
        else None,
        "risk_rate_among_base_correct": round(hurt / (both_correct + hurt), 6)
        if both_correct + hurt
        else None,
    }


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_RUNS_ROOT", "/geodata/rs-eval/runs")),
    )
    ap.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    ap.add_argument(
        "--scene-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")),
    )
    ap.add_argument("--aef-root", type=Path, default=Path(DEFAULT_AEF_ROOT))
    ap.add_argument("--oe-root", type=Path, default=Path(DEFAULT_OE_ROOT))
    ap.add_argument("--oe-head", type=Path, default=Path(DEFAULT_OE_HEAD))
    ap.add_argument("--oe-json", type=Path, default=Path(DEFAULT_OE_JSON))
    ap.add_argument("--aef-head", type=Path, default=Path(DEFAULT_AEF_HEAD))
    ap.add_argument("--aef-json", type=Path, default=Path(DEFAULT_AEF_JSON))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    manifest = args.manifest.expanduser().resolve()
    scene_root = args.scene_root.expanduser().resolve()
    aef_root = args.aef_root.expanduser().resolve()
    oe_root = args.oe_root.expanduser().resolve()
    oe_json = json.loads(args.oe_json.read_text())
    aef_json = json.loads(args.aef_json.read_text())
    if aef_json.get("head_sha256") != _sha256(args.aef_head):
        raise RuntimeError("AEF head file SHA mismatch")
    device = args.device
    bundle = load_t8_run(
        "lim_mit_huge-T8-lim_t8_finetune_cos-17-v3",
        args.runs_root,
        manifest,
        REPO / "configs",
        device=device,
    )
    if bundle["arm"] != "B0" or bundle["record"].get("seed") != 17:
        raise RuntimeError("base bundle is not FT-B0 seed 17")
    if oe_json.get("base_run") != bundle["run_id"]:
        raise RuntimeError("OE head summary base run mismatch")
    if oe_json.get("base_checkpoint_sha256") != bundle["checkpoint_sha256"]:
        raise RuntimeError("OE head summary base checkpoint mismatch")
    if Path(oe_json.get("embedding_root", "")).resolve() != oe_root:
        raise RuntimeError("OE embedding root mismatch")
    aef_audit = json.loads((args.out.parent / "aef_asset_audit.json").read_text())
    if aef_json.get("manifest_sha256") != aef_audit.get("manifest_sha256"):
        raise RuntimeError("AEF probe manifest hash mismatch")
    if int(aef_json.get("embedding_dims", 0)) != 64 or aef_json.get("embedding_source") != "aef":
        raise RuntimeError("AEF probe metadata mismatch")
    oe_head, _ = load_head(args.oe_head, 128, device)
    aef_head, _ = load_head(args.aef_head, 64, device)

    rows = load_split(manifest, "validation")
    aef_ds = T8AefChips(
        scene_root,
        rows,
        bands=4,
        aef_root=aef_root,
        mode="real",
        aef_year=2017,
        aef_size=16,
        chip=224,
        source="aef",
        dims=64,
    )
    oe_ds = T8AefChips(
        scene_root,
        rows,
        bands=4,
        aef_root=oe_root,
        mode="real",
        aef_year=2017,
        aef_size=16,
        chip=224,
        source="olmoearth",
        dims=128,
    )
    full = aef_ds.full_grid()
    aef_ds.set_chips(full)
    oe_ds.set_chips(full)
    dataset = DualEmbeddingChips(aef_ds, oe_ds)
    keys = chip_keys(aef_ds)
    group_names = sorted(set(keys["group_id"].tolist()))
    group_lookup = {name: i for i, name in enumerate(group_names)}
    chip_group = np.asarray([group_lookup[str(g)] for g in keys["group_id"]], dtype=np.int64)
    n_groups = len(group_names)
    print(
        f"chips={len(dataset)} groups={n_groups} aef_root={aef_root} oe_root={oe_root}",
        flush=True,
    )

    device = args.device

    def zero(shape):
        return torch.zeros(shape, dtype=torch.int64, device=device)

    # Confusions.
    common_total = zero((3, 25, 25))  # B0, AEF, OE
    common_group = zero((3, n_groups, 25, 25))
    full_fallback = zero((3, 25, 25))  # B0, AEF-fallback, OE-fallback
    # Category counts per external [AEF, OE]: overall/group/class/bucket/region.
    cat_class = zero((2, 25, 4))
    cat_group = zero((2, n_groups, 4))
    cat_bucket = zero((2, 5, 4))
    cat_region = zero((2, 2, 4))
    labelled_total = torch.zeros((), dtype=torch.int64, device=device)
    common_total_px = torch.zeros((), dtype=torch.int64, device=device)
    valid_aef_px = torch.zeros((), dtype=torch.int64, device=device)
    valid_oe_px = torch.zeros((), dtype=torch.int64, device=device)

    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.workers, shuffle=False
    )
    started = time.time()
    offset = 0
    for batch_index, batch in enumerate(loader, 1):
        image = batch["image"].to(device)
        target = batch["label"].to(device).long()
        bsz = int(image.shape[0])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            base_logits = forward_bundle(
                bundle, image, bundle["mean"], bundle["std"], None, None
            ).float()
        aef_features, aef_valid = decode_aef(batch["aef"].to(device))
        oe_features, oe_valid = decode_aef(batch["oe_codes"].to(device))
        aef_logits = F.interpolate(
            aef_head(aef_features).float(),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        oe_logits = F.interpolate(
            oe_head(oe_features).float(),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        aef_valid_up = F.interpolate(aef_valid.float(), size=(224, 224), mode="nearest")[:, 0] > 0.5
        oe_valid_up = F.interpolate(oe_valid.float(), size=(224, 224), mode="nearest")[:, 0] > 0.5
        label_mask = target >= 1
        common = label_mask & aef_valid_up & oe_valid_up
        labelled_total += label_mask.sum()
        common_total_px += common.sum()
        valid_aef_px += (label_mask & aef_valid_up).sum()
        valid_oe_px += (label_mask & oe_valid_up).sum()
        base_pred = base_logits.argmax(dim=1)
        aef_pred = aef_logits.argmax(dim=1)
        oe_pred = oe_logits.argmax(dim=1)
        preds = (base_pred, aef_pred, oe_pred)

        # Common-mask confusions and fallback full-grid confusions.
        for i, pred in enumerate(preds):
            common_total[i] += _confusion(target, pred, common)
        full_fallback[0] += _confusion(target, base_pred, label_mask)
        # Fallback for external heads: use external where valid_up else B0.
        aef_fb = torch.where(aef_valid_up, aef_pred, base_pred)
        oe_fb = torch.where(oe_valid_up, oe_pred, base_pred)
        full_fallback[1] += _confusion(target, aef_fb, label_mask)
        full_fallback[2] += _confusion(target, oe_fb, label_mask)

        base_probs = torch.softmax(base_logits, dim=1)
        parent = torch.stack(
            [base_probs[:, list(classes)].sum(dim=1) for classes in FIVE_GROUPS], dim=1
        )
        top2 = torch.topk(parent, k=2, dim=1).values
        bucket = bucketize_margin(top2[:, 0] - top2[:, 1])
        boundary, _ = boundary_band_mask(target)
        group_pixel = (
            torch.as_tensor(chip_group[offset : offset + bsz], dtype=torch.long, device=device)
            .view(bsz, 1, 1)
            .expand_as(target)
        )
        base_correct = base_pred == target
        for ext_i, ext_pred in enumerate((aef_pred, oe_pred)):
            ext_correct = ext_pred == target
            _add_category_counts(
                cat_class[ext_i],
                cat_group[ext_i],
                cat_bucket[ext_i],
                cat_region[ext_i],
                target,
                base_correct,
                ext_correct,
                common,
                group_pixel=group_pixel,
                bucket=bucket,
                boundary=boundary,
                n_groups=n_groups,
            )
        for j in range(bsz):
            gid = int(chip_group[offset + j])
            for i, pred in enumerate(preds):
                common_group[i, gid] += _confusion(
                    target[j : j + 1], pred[j : j + 1], common[j : j + 1]
                )
        offset += bsz
        if batch_index % 500 == 0:
            print(
                f"batch {batch_index}/{len(loader)} chips={offset} "
                f"elapsed={time.time() - started:.0f}s",
                flush=True,
            )
    if offset != len(dataset):
        raise RuntimeError(f"processed {offset} chips, expected {len(dataset)}")
    common_list = [common_total[i].cpu().numpy() for i in range(3)]
    common_metrics = [_metrics(mat) for mat in common_list]
    fallback_metrics = [_metrics(full_fallback[i].cpu().numpy()) for i in range(3)]
    group_np = common_group.cpu().numpy()
    cat_cls = cat_class.cpu().numpy()
    cat_over = cat_cls.sum(axis=1)
    cat_grp = cat_group.cpu().numpy()
    cat_bkt = cat_bucket.cpu().numpy()
    cat_reg = cat_region.cpu().numpy()
    names = ("B0", "AEF64_only", "OE128_only")
    report = {
        "format": "t8-aef-oe-common-complementarity-v1",
        "manifest": str(manifest),
        "manifest_sha256": bundle["manifest_sha256"],
        "base_run": bundle["run_id"],
        "base_checkpoint_sha256": bundle["checkpoint_sha256"],
        "git_commit": bundle["git_commit"],
        "aef_root": str(aef_root),
        "aef_head": str(args.aef_head),
        "aef_head_sha256": _sha256(args.aef_head),
        "oe_root": str(oe_root),
        "oe_head": str(args.oe_head),
        "oe_head_sha256": _sha256(args.oe_head),
        "chips": int(len(dataset)),
        "groups": group_names,
        "labelled_pixels": int(labelled_total.item()),
        "common_valid_labelled_pixels": int(common_total_px.item()),
        "common_valid_fraction": round(
            float(common_total_px.item() / max(labelled_total.item(), 1)), 6
        ),
        "aef_valid_labelled_pixels": int(valid_aef_px.item()),
        "oe_valid_labelled_pixels": int(valid_oe_px.item()),
        "common_valid_metrics": {name: m for name, m in zip(names, common_metrics, strict=True)},
        "common_valid_per_group_miou": {
            name: {
                group_names[g]: round(float(mean_iou(torch.from_numpy(group_np[i, g]), 0)), 6)
                for g in range(n_groups)
            }
            for i, name in enumerate(names)
        },
        "fallback_full_metrics": {name: m for name, m in zip(names, fallback_metrics, strict=True)},
        "complementarity": {
            "external_names": ["AEF64_only", "OE128_only"],
            "overall": {name: _category_dict(cat_over[i]) for i, name in enumerate(names[1:])},
            "by_parent_margin_bucket": {
                name: {BUCKET_NAMES[b]: _category_dict(cat_bkt[i, b]) for b in range(5)}
                for i, name in enumerate(names[1:])
            },
            "low_parent_margin_lt_0.10": {
                name: _category_dict(cat_bkt[i, :2].sum(axis=0)) for i, name in enumerate(names[1:])
            },
            "by_class": {
                name: {
                    str(cls): _category_dict(cat_cls[i, cls])
                    for cls in range(1, 25)
                    if cat_cls[i, cls].sum() > 0
                }
                for i, name in enumerate(names[1:])
            },
            "by_group": {
                name: {group_names[g]: _category_dict(cat_grp[i, g]) for g in range(n_groups)}
                for i, name in enumerate(names[1:])
            },
            "by_region_boundary_vs_interior": {
                name: {
                    "interior": _category_dict(cat_reg[i, 0]),
                    "boundary": _category_dict(cat_reg[i, 1]),
                }
                for i, name in enumerate(names[1:])
            },
        },
        "seconds": round(time.time() - started, 1),
        "notes": (
            "Common valid mask = labelled & AEF16 valid & OE16 valid. "
            "Fallback full metrics use external where its 16x16 valid mask is valid "
            "and B0 otherwise. Parent margin buckets use FT-B0 five-parent probs."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"common pixels={report['common_valid_labelled_pixels']} "
        f"({report['common_valid_fraction']:.6f}) "
        f"B0={common_metrics[0]['miou']:.6f} "
        f"AEF={common_metrics[1]['miou']:.6f} "
        f"OE={common_metrics[2]['miou']:.6f}"
    )
    for i, name in enumerate(names[1:]):
        print(name, "overall", _category_dict(cat_over[i]))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

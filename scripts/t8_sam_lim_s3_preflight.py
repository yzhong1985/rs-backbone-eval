#!/usr/bin/env python3
"""S3-B contour-constraint preflight on the fixed 12 T8 windows."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def apply_s3b(
    probs: np.ndarray,
    pred: np.ndarray,
    masks_path: Path,
    *,
    min_area: int = 16,
    major_fraction: float = 0.80,
    margin: float = 0.20,
    blend: float = 0.50,
) -> tuple[np.ndarray, dict]:
    data = np.load(masks_path)
    classes = data["classes"].tolist()
    masks = data["masks"]
    record = {
        "candidates": int(len(classes)),
        "kept_area": 0,
        "kept_majority": 0,
        "modified_pixels": 0,
        "changed_correct_to_correct": 0,
        "changed_wrong_to_correct": 0,
        "changed_correct_to_wrong": 0,
        "changed_wrong_to_wrong": 0,
        "instances_used": 0,
    }
    # Ensure top classes over foreground 1..24.
    fg = probs[1:25].astype(np.float32)
    # Normalise rows for margin; order of top two unchanged by renormalisation.
    top2 = np.partition(fg, -2, axis=0)[-2:]
    ordered = np.sort(top2, axis=0)
    margin_mask = (ordered[1] - ordered[0]) < margin
    # Build candidate metadata first.
    valid_masks = []
    for idx in range(len(classes)):
        m = masks[idx].astype(bool)
        area = int(m.sum())
        if area == 0:
            continue
        if area < min_area:
            continue
        record["kept_area"] += 1
        vals = pred[m]
        vals = vals[vals >= 1]
        if vals.size == 0:
            continue
        counts = np.bincount(vals, minlength=25)
        majority = int(counts.argmax())
        major_frac = float(counts[majority] / vals.size)
        if major_frac < major_fraction:
            continue
        record["kept_majority"] += 1
        valid_masks.append((idx, m, majority, major_frac, area))
    # Deterministic priority: higher majority, smaller area, lower instance id.
    valid_masks.sort(key=lambda x: (-x[3], x[4], x[0]))
    out = pred.copy()
    touched = np.zeros(pred.shape, dtype=bool)
    for _idx, m, _majority, _frac, _area in valid_masks:
        region = m & ~touched
        if not region.any():
            continue
        # Mask class majority is computed over all pixels; blend only for
        # pixels satisfying the probability margin.
        count_region = region.sum()
        if count_region == 0:
            continue
        # Average probability per foreground class inside mask.
        mean_p = fg[:, m].mean(axis=1)  # 24
        base = fg[:, region]
        uniform = np.repeat(mean_p[:, None], count_region, axis=1)
        mixed = (1.0 - blend) * base + blend * uniform
        new_cls = mixed.argmax(axis=0) + 1
        old_cls = out[region]
        eligible = margin_mask[region]
        change = eligible & (new_cls != old_cls)
        if change.any():
            ys, xs = np.where(region)
            out[ys[change], xs[change]] = new_cls[change]
            touched[region] |= change
            record["instances_used"] += 1
    record["modified_pixels"] = int((out != pred).sum())
    return out, record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s0", type=Path, required=True)
    parser.add_argument("--preds-dir", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-area", type=int, default=16)
    args = parser.parse_args()

    with args.windows.open(encoding="utf-8", newline="") as handle:
        windows = list(csv.DictReader(handle))
    z = np.load(args.s0)
    rows = []
    for win in windows:
        wid = win["window_id"]
        probs = z[f"{wid}__probs"].astype(np.float32)
        label = z[f"{wid}__label"].astype(np.int64)
        valid = label != 0
        # Exclude ignore channel 0 from S0 foreground prediction.
        pred = probs[1:25].argmax(axis=0) + 1
        masks_path = args.preds_dir / f"{wid}_s2_24_masks.npz"
        out, rec = apply_s3b(probs, pred, masks_path, min_area=args.min_area)
        right_before = int(((pred == label) & valid).sum())
        right_after = int(((out == label) & valid).sum())
        changed = (out != pred) & valid
        rec.update(
            {
                "window_id": wid,
                "valid_pixels": int(valid.sum()),
                "s0_accuracy": right_before / max(int(valid.sum()), 1),
                "s3b_accuracy": right_after / max(int(valid.sum()), 1),
                "changed_pixels": int(changed.sum()),
                "delta_correct": right_after - right_before,
            }
        )
        rows.append(rec)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fields})
    total = {
        "windows": len(rows),
        "candidates": sum(r["candidates"] for r in rows),
        "kept_area": sum(r["kept_area"] for r in rows),
        "kept_majority": sum(r["kept_majority"] for r in rows),
        "modified_pixels": sum(r["modified_pixels"] for r in rows),
        "changed_correct_to_correct": sum(
            1 for r in rows if r["delta_correct"] == 0 and r["changed_pixels"] > 0
        ),
        "delta_correct_total": sum(r["delta_correct"] for r in rows),
        "s0_accuracy_micro": sum(r["s0_accuracy"] * r["valid_pixels"] for r in rows)
        / max(sum(r["valid_pixels"] for r in rows), 1),
        "s3b_accuracy_micro": sum(r["s3b_accuracy"] * r["valid_pixels"] for r in rows)
        / max(sum(r["valid_pixels"] for r in rows), 1),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(total, indent=2), encoding="utf-8")
    print(json.dumps(total, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

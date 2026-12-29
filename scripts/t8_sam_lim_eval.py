#!/usr/bin/env python3
"""Score fixed T8 windows for SAM/LIM experiments.

Reads predictions saved by ``t8_sam_lim_preflight.py --window-filter all`` and
optional S0 probability caches, and reports 24-class, 5D and 5M mIoU plus
2-pixel inward Boundary IoU and per-footprint summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GID5_LUT = np.array(
    [
        0,
        1,
        2,
        2,
        2,
        2,
        3,
        3,
        4,
        4,
        4,
        5,
        1,
        5,
        5,
        5,
        0,
        0,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
    ],
    dtype=np.int64,
)
GID5_NAMES = {1: "built-up", 2: "farmland", 3: "forest", 4: "meadow", 5: "water"}
FBP_NAMES = {
    1: "industrial",
    2: "paddy",
    3: "irrigated",
    4: "dry cropland",
    5: "garden",
    6: "arbor forest",
    7: "shrub forest",
    8: "park",
    9: "natural meadow",
    10: "artificial meadow",
    11: "river",
    12: "urban residential",
    13: "lake",
    14: "pond",
    15: "fish pond",
    16: "snow",
    17: "bareland",
    18: "rural residential",
    19: "stadium",
    20: "square",
    21: "road",
    22: "overpass",
    23: "railway station",
    24: "airport",
}


def erode(mask: np.ndarray, iterations: int = 2) -> np.ndarray:
    out = mask.astype(bool)
    for _ in range(iterations):
        p = np.pad(out, 1, constant_values=False)
        out = (
            p[1:-1, 1:-1]
            & p[:-2, 1:-1]
            & p[2:, 1:-1]
            & p[1:-1, :-2]
            & p[1:-1, 2:]
            & p[:-2, :-2]
            & p[:-2, 2:]
            & p[2:, :-2]
            & p[2:, 2:]
        )
    return out


def boundary_bands(label_map: np.ndarray, num_classes: int, ignore: int = 0):
    """Return per-class inward 2px boundary masks and safe-pixel mask."""
    valid = label_map != ignore
    safe = erode(valid, 2)
    safe[:2, :] = False
    safe[-2:, :] = False
    safe[:, :2] = False
    safe[:, -2:] = False
    bands = {}
    for c in range(1, num_classes + 1):
        m = label_map == c
        if not m.any():
            continue
        bands[c] = m & ~erode(m, 2) & safe
    return bands, safe


class Accumulator:
    def __init__(self) -> None:
        self.matrix24 = np.zeros((25, 25), dtype=np.int64)
        self.matrix5d = np.zeros((6, 6), dtype=np.int64)
        self.matrix5m = np.zeros((6, 6), dtype=np.int64)
        self.b_tp = {k: defaultdict(int) for k in ("24", "5d", "5m")}
        self.b_union = {k: defaultdict(int) for k in ("24", "5d", "5m")}
        self.support = {k: defaultdict(int) for k in ("24", "5d", "5m")}

    def add(self, gt24: np.ndarray, pred5d=None, pred24=None) -> None:
        # 24-class confusion (foreground 1..24 only, excluding ignore gt=0).
        if pred24 is not None:
            v = gt24 > 0
            t = gt24[v].astype(np.int64)
            p = pred24[v].astype(np.int64)
            m = (t >= 1) & (t <= 24) & (p >= 1) & (p <= 24)
            self.matrix24 += np.bincount(t[m] * 25 + p[m], minlength=625).reshape(25, 25)
            for k in range(1, 25):
                self.support["24"][k] += int((gt24 == k).sum())
        gt_for_lut = np.where(gt24 > 0, gt24, 0)
        # 5M from 24-class y.
        if pred24 is not None:
            t5 = GID5_LUT[gt_for_lut]
            p5 = GID5_LUT[np.clip(pred24, 0, 24)]
            v = t5 > 0
            self.matrix5m += np.bincount(t5[v] * 6 + p5[v], minlength=36).reshape(6, 6)
            for k in range(1, 6):
                self.support["5m"][k] += int((t5 == k).sum())
        if pred5d is not None:
            t5 = GID5_LUT[gt_for_lut]
            v = t5 > 0
            self.matrix5d += np.bincount(
                t5[v] * 6 + pred5d[v].astype(np.int64), minlength=36
            ).reshape(6, 6)
            for k in range(1, 6):
                self.support["5d"][k] += int((t5 == k).sum())

    def add_boundary(self, gt24, pred5d=None, pred24=None) -> None:
        def record(key, gt_map, pred_map, num_classes, ignore=0):
            bands_t, safe = boundary_bands(gt_map, num_classes, ignore=ignore)
            bands_p, _ = boundary_bands(pred_map, num_classes, ignore=0)
            zero = np.zeros_like(safe)
            for c in range(1, num_classes + 1):
                bt = bands_t.get(c, zero)
                # Only score predicted boundaries inside the same valid,
                # ignore-excluded, border-excluded evaluation region as GT.
                bp = bands_p.get(c, zero) & safe
                union = int((bt | bp).sum())
                if union == 0:
                    continue
                self.b_tp[key][c] += int((bt & bp).sum())
                self.b_union[key][c] += union

        gt_for_lut = np.where(gt24 > 0, gt24, 0)
        if pred24 is not None:
            record("24", gt24, pred24, 24, ignore=-1)
            # 5M boundaries are recomputed on merged maps, not averaged from 24.
            record("5m", GID5_LUT[gt_for_lut], GID5_LUT[np.clip(pred24, 0, 24)], 5)
        if pred5d is not None:
            record("5d", GID5_LUT[gt_for_lut], pred5d.astype(np.int64), 5)


def matrix_metrics(matrix: np.ndarray, names: dict[int, str], start: int = 1) -> dict:
    n = matrix.shape[0]
    per = {}
    ious = []
    for c in range(start, n):
        tp = int(matrix[c, c])
        gt = int(matrix[c, :].sum())
        pred = int(matrix[:, c].sum())
        union = gt + pred - tp
        iou = float(tp / union) if union else None
        per[str(c)] = {"name": names.get(c, str(c)), "iou": iou, "support": gt, "predicted": pred}
        if union:
            ious.append(iou)
    return {
        "miou": float(np.mean(ious)) if ious else None,
        "per_class": per,
        "confusion": matrix.tolist(),
    }


def boundary_metrics(acc: Accumulator, key: str, names: dict[int, str], start: int = 1) -> dict:
    per = {}
    ious = []
    present = acc.support[key]
    for c in sorted(acc.b_union[key]):
        if present.get(c, 0) <= 0:
            continue
        union = acc.b_union[key][c]
        tp = acc.b_tp[key][c]
        iou = float(tp / union) if union else None
        per[str(c)] = {"name": names.get(c, str(c)), "iou": iou, "boundary_union": int(union)}
        if iou is not None:
            ious.append(iou)
    return {"miou": float(np.mean(ious)) if ious else None, "per_class": per}


def load_s0(path: Path, windows: list[dict], acc: Accumulator, name: str) -> None:
    del name
    z = np.load(path)
    for win in windows:
        wid = win["window_id"]
        probs = z[f"{wid}__probs"]  # [25, H, W]
        label = z[f"{wid}__label"].astype(np.int64)
        pred24 = probs[1:25].argmax(axis=0).astype(np.int64) + 1
        acc.add(label, pred24=pred24)
        acc.add_boundary(label, pred24=pred24)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--preds-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--s0-npz", action="append", default=[], help="NAME=PATH union")
    args = parser.parse_args()

    with args.windows.open(encoding="utf-8", newline="") as handle:
        windows = list(csv.DictReader(handle))
    report = {"n_windows": len(windows), "methods": {}}

    # SAM prediction methods.
    sam_methods = {
        "S1-5D": ("5", "s1", "5d"),
        "S2F-5D": ("5", "s2f", "5d"),
        "S2-5D": ("5", "s2", "5d"),
        "S1-24": ("24", "s1", "24"),
        "S2F-24": ("24", "s2f", "24"),
        "S2-24": ("24", "s2", "24"),
    }
    accumulators = {name: Accumulator() for name in sam_methods}
    # group-level accumulations for mIoU (24 and 5D/5M)
    group_acc = {name: defaultdict(Accumulator) for name in sam_methods}
    boundaries_loaded = {name: False for name in sam_methods}
    for win in windows:
        wid = win["window_id"]
        group = win.get("group_id") or "unknown"
        for name, (pset, key, kind) in sam_methods.items():
            path = args.preds_dir / f"{wid}_prompts{pset}.npz"
            data = np.load(path)
            gt = data["label"].astype(np.int64)
            pred = data[key].astype(np.int64)
            if kind == "5d":
                accumulators[name].add(gt, pred5d=pred)
                if not boundaries_loaded[name]:
                    pass
            else:
                accumulators[name].add(gt, pred24=pred)
            group_acc[name][group].add(
                gt, pred5d=pred if kind == "5d" else None, pred24=pred if kind == "24" else None
            )
    # Second pass for boundary (keeps code simple; predictions are small).
    for name, (pset, key, kind) in sam_methods.items():
        for win in windows:
            wid = win["window_id"]
            data = np.load(args.preds_dir / f"{wid}_prompts{pset}.npz")
            gt = data["label"].astype(np.int64)
            pred = data[key].astype(np.int64)
            if kind == "5d":
                accumulators[name].add_boundary(gt, pred5d=pred)
            else:
                accumulators[name].add_boundary(gt, pred24=pred)
            # copy support already set by add; boundary uses support only for 24 present check

    for name, acc in accumulators.items():
        kind = sam_methods[name][2]
        entry = {"kind": kind}
        if kind == "5d":
            entry["5d"] = matrix_metrics(acc.matrix5d, GID5_NAMES, 1)
            entry["boundary_5d"] = boundary_metrics(acc, "5d", GID5_NAMES, 1)
        else:
            entry["24"] = matrix_metrics(acc.matrix24, FBP_NAMES, 1)
            entry["5m"] = matrix_metrics(acc.matrix5m, GID5_NAMES, 1)
            entry["boundary_24"] = boundary_metrics(acc, "24", FBP_NAMES, 1)
            entry["boundary_5m"] = boundary_metrics(acc, "5m", GID5_NAMES, 1)
        entry["per_footprint"] = {
            g: {
                "24_miou": matrix_metrics(a.matrix24, FBP_NAMES, 1)["miou"]
                if name.endswith("24")
                else None,
                "5m_miou": matrix_metrics(a.matrix5m, GID5_NAMES, 1)["miou"]
                if name.endswith("24")
                else None,
                "5d_miou": matrix_metrics(a.matrix5d, GID5_NAMES, 1)["miou"]
                if name.endswith("5D")
                else None,
            }
            for g, a in group_acc[name].items()
        }
        report["methods"][name] = entry

    for spec in args.s0_npz:
        if "=" not in spec:
            raise SystemExit(f"--s0-npz expects NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        acc = Accumulator()
        load_s0(Path(path), windows, acc, name)
        report["methods"][name] = {
            "kind": "24",
            "24": matrix_metrics(acc.matrix24, FBP_NAMES, 1),
            "5m": matrix_metrics(acc.matrix5m, GID5_NAMES, 1),
            "boundary_24": boundary_metrics(acc, "24", FBP_NAMES, 1),
            "boundary_5m": boundary_metrics(acc, "5m", GID5_NAMES, 1),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def fmt(value) -> str:
        return "None" if value is None else f"{value:.4f}"

    for name, entry in report["methods"].items():
        if "5d" in entry:
            print(
                f"{name}: 5D mIoU={fmt(entry['5d']['miou'])} "
                f"bIoU={fmt(entry['boundary_5d']['miou'])}"
            )
        else:
            print(
                f"{name}: 24 mIoU={fmt(entry['24']['miou'])} "
                f"b24={fmt(entry['boundary_24']['miou'])} "
                f"5M mIoU={fmt(entry['5m']['miou'])} "
                f"b5m={fmt(entry['boundary_5m']['miou'])}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

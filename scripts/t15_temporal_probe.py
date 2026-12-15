#!/usr/bin/env python3
"""Temporal-mismatch probe for T15 (read-only, CPU).

If the b3 pre/post pair really matches t1=2017 / t2=2025, then inside
*changed* cells the post image should correlate better with the 2025 AEF
than with the 2017 AEF, and the pre image vice versa. Flat or reversed
differentials indicate the year proxy is wrong (temporal mismatch).

Both years are evaluated on the **same geographic sample points and the same
common-valid changed cells** (review 2026-12-15 P2: subtracting correlations
computed on each year's own valid mask fabricated large differences).

    PYTHONPATH=src:workers/lim/src:scripts workers/prithvi/.venv/bin/python \
        scripts/t15_temporal_probe.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/home/yzhong/projects/rs-backbone-eval")
for extra in (ROOT / "src", ROOT / "scripts", ROOT / "workers/lim/src"):
    sys.path.insert(0, str(extra))

from rasterio.warp import transform as warp_transform  # noqa: E402
from t15_align_audit import (  # noqa: E402
    MAN,
    SCENES,
    sample_cells,
    sample_window,
)
from t15_baseline import _AEF_GRIDS, AefGeometry, rows_by_split  # noqa: E402

DATA = Path("/geodata/cd_dataset")
A17 = Path("/home/yzhong/rs-eval-cache/t15-aef2017")
A25 = Path("/home/yzhong/rs-eval-cache/t15-aef2025-10m")
MAX_TILES = 40
HALF = 5  # px around a cell centre for the change fraction (10 m ~ 10 px)


def change_fraction(label: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    h, w = label.shape
    shape = px.shape
    px = np.asarray(px, dtype=np.float64).ravel()
    py = np.asarray(py, dtype=np.float64).ravel()
    out = np.full(px.shape, np.nan, dtype=np.float32)
    x0 = np.clip(np.round(px).astype(int) - HALF, 0, w)
    x1 = np.clip(np.round(px).astype(int) + HALF, 0, w)
    y0 = np.clip(np.round(py).astype(int) - HALF, 0, h)
    y1 = np.clip(np.round(py).astype(int) + HALF, 0, h)
    for i in range(px.size):
        if x1[i] > x0[i] and y1[i] > y0[i]:
            out[i] = label[y0[i] : y1[i], x0[i] : x1[i]].mean()
    return out.reshape(shape)


def max_pc_corr(feats: np.ndarray, grey: np.ndarray, mask: np.ndarray) -> float | None:
    """Max |corr| between AEF PCs and grey over one shared cell mask."""
    if mask.sum() < 15:
        return None
    flat = feats[:, mask].T.astype(np.float32)
    flat = flat - flat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    g = grey[mask].astype(np.float64)
    best = 0.0
    for k in range(3):
        pc = flat @ vt[k].T
        if pc.std() == 0 or g.std() == 0:
            continue
        r = abs(float(np.corrcoef(pc, g)[0, 1]))
        if np.isfinite(r):
            best = max(best, r)
    return best


def common_cell_features(
    feats17: np.ndarray,
    meta17: dict,
    rows17: np.ndarray,
    cols17: np.ndarray,
    grid25: np.ndarray,
    meta25: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Features for both years at the same geographic cell centres.

    Uses the 2017 grid cell centres as the common points and indexes the 2025
    grid at those coordinates, returning ``(feats17, feats25)`` plus a
    ``same`` validity mask propagated by the caller (see ``valid`` return).
    Returns ``(feats17_flat, feats25_flat, in_bounds)`` as three arrays.
    """
    east = meta17["east0"] + (cols17 + 0.5) * meta17["cell_x"]
    north = meta17["north0"] + (rows17 + 0.5) * meta17["cell_y"]
    col25 = np.floor((east - meta25["east0"]) / meta25["cell_x"]).astype(int)
    row25 = np.floor((north - meta25["north0"]) / meta25["cell_y"]).astype(int)
    h25, w25 = grid25.shape[1:]
    in_bounds = (row25 >= 0) & (row25 < h25) & (col25 >= 0) & (col25 < w25)
    feats25 = np.zeros((64, east.size), dtype=np.float32)
    sel = in_bounds.ravel()
    feats25[:, sel] = grid25[:, row25.ravel()[sel], col25.ravel()[sel]]
    return feats17, feats25, in_bounds


def main() -> int:
    rows = rows_by_split(MAN)["test"]
    picked: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        label = np.asarray(Image.open(DATA / row["label_path"]).convert("L"))
        frac = float((label > 0).mean())
        scene = row["group_id"]
        if scene in seen or frac < 0.02:
            continue
        seen.add(scene)
        row = dict(row)
        row["change_frac"] = frac
        picked.append(row)
        if len(picked) >= MAX_TILES:
            break
    g17 = AefGeometry(picked, A17, SCENES)
    g25 = AefGeometry(picked, A25, SCENES)

    stats: list[dict] = []
    for row in picked:
        sid = row["sample_id"]
        scene = row["group_id"]
        y, x = (int(v) for v in sid.rsplit("__", 1)[1][1:].split("_x"))
        pre, transform, crs = sample_window(SCENES.parent / _raw_path(scene, "A"), y, x)
        post, post_transform, post_crs = sample_window(SCENES.parent / _raw_path(scene, "B"), y, x)
        label = np.asarray(Image.open(DATA / row["label_path"]).convert("L"))
        meta17 = g17.meta[scene]
        meta25 = g25.meta[scene]
        box17 = g17.boxes[sid]
        grid17 = _AEF_GRIDS[(g17.aef_root, scene)]
        grid25 = _AEF_GRIDS[(g25.aef_root, scene)]
        r0, r1, c0, c1 = box17
        rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        pre_cells = sample_cells(pre, transform, crs, meta17, rr, cc)
        post_cells = sample_cells(post, post_transform, post_crs, meta17, rr, cc)
        feats17 = grid17[:, r0:r1, c0:c1].astype(np.float32)
        feats17_flat = feats17.reshape(64, -1)
        _, feats25_flat, in_bounds = common_cell_features(
            feats17_flat, meta17, rr, cc, grid25, meta25
        )
        in_bounds_flat = np.asarray(in_bounds).ravel()
        # Common mask: same geographic points, both AEF years valid, both images.
        valid17 = ~(feats17_flat == 0).all(axis=0)
        valid25 = ~(feats25_flat == 0).all(axis=0)
        common = (
            np.isfinite(pre_cells.ravel())
            & np.isfinite(post_cells.ravel())
            & valid17
            & valid25
            & in_bounds_flat
        )
        out = {
            "sample": sid,
            "tile_change_frac": round(row["change_frac"], 3),
            "common_valid": int(common.sum()),
        }
        if common.sum() < 50:
            out["skipped"] = "too few common cells"
            stats.append(out)
            print(out, flush=True)
            continue
        east = meta17["east0"] + (cc.ravel() + 0.5) * meta17["cell_x"]
        north = meta17["north0"] + (rr.ravel() + 0.5) * meta17["cell_y"]
        lx, ly = warp_transform(meta17["crs"], crs, east, north)
        px, py = (~transform) * (np.asarray(lx), np.asarray(ly))
        frac = change_fraction(label, px, py).ravel()
        changed = common & (frac > 0.3)
        stable = common & (frac == 0.0)
        pre_flat = pre_cells.ravel()
        post_flat = post_cells.ravel()
        out.update(
            {
                "n_changed": int(changed.sum()),
                "a17": {
                    "pre_changed": max_pc_corr(feats17_flat, pre_flat, changed),
                    "post_changed": max_pc_corr(feats17_flat, post_flat, changed),
                    "pre_stable": max_pc_corr(feats17_flat, pre_flat, stable),
                    "post_stable": max_pc_corr(feats17_flat, post_flat, stable),
                },
                "a25": {
                    "pre_changed": max_pc_corr(feats25_flat, pre_flat, changed),
                    "post_changed": max_pc_corr(feats25_flat, post_flat, changed),
                    "pre_stable": max_pc_corr(feats25_flat, pre_flat, stable),
                    "post_stable": max_pc_corr(feats25_flat, post_flat, stable),
                },
            }
        )
        stats.append(out)
        print(out, flush=True)

    Path("/tmp/opencode/t15_temporal_probe.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    ok = [
        s
        for s in stats
        if isinstance(s.get("a17"), dict)
        and s["a17"].get("pre_changed") is not None
        and s["a25"].get("post_changed") is not None
    ]
    d_post = [s["a25"]["post_changed"] - s["a17"]["post_changed"] for s in ok]
    d_pre = [s["a17"]["pre_changed"] - s["a25"]["pre_changed"] for s in ok]
    for name, values in (("D_post(post: a25-a17)", d_post), ("D_pre(pre: a17-a25)", d_pre)):
        if values:
            print(
                f"{name}: median {float(np.median(values)):+.3f}, "
                f"positive on {sum(1 for v in values if v > 0)}/{len(values)}"
            )
    print("wrote /tmp/opencode/t15_temporal_probe.json")
    return 0


def _raw_path(scene: str, key: str) -> str:
    for s in json.loads(SCENES.read_text()):
        if s.get("batch") == "b3" and s["scene"] == scene:
            return s[key]
    raise KeyError(scene)


if __name__ == "__main__":
    raise SystemExit(main())

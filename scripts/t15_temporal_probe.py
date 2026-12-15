#!/usr/bin/env python3
"""Temporal-mismatch probe for T15 (read-only, CPU).

If the b3 pre/post pair really matches t1=2017 / t2=2025, then inside
*changed* cells the post image should correlate better with the 2025 AEF
than with the 2017 AEF, and the pre image vice versa. Flat or reversed
differentials indicate the year proxy is wrong (temporal mismatch).

    PYTHONPATH=src:workers/lim/src:scripts workers/prithvi/.venv/bin/python \
        scripts/t15_temporal_probe.py
"""

from __future__ import annotations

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
    """Max |corr| between AEF PCs and grey over masked cells ([64,h,w], [h,w])."""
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
        post, _, _ = sample_window(SCENES.parent / _raw_path(scene, "B"), y, x)
        label = np.asarray(Image.open(DATA / row["label_path"]).convert("L"))
        out = {"sample": sid, "tile_change_frac": round(row["change_frac"], 3)}
        for tag, geom in (("a17", g17), ("a25", g25)):
            meta = geom.meta[scene]
            box = geom.boxes[sid]
            grid = _AEF_GRIDS[(geom.aef_root, scene)]
            r0, r1, c0, c1 = box
            feats = grid[:, r0:r1, c0:c1].astype(np.float32)
            rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
            pre_cells = sample_cells(pre, transform, crs, meta, rr, cc)
            post_cells = sample_cells(post, transform, crs, meta, rr, cc)
            ok = np.isfinite(pre_cells) & np.isfinite(post_cells) & ~(feats == 0).all(axis=0)
            if ok.sum() < 50:
                out[tag] = {"valid": int(ok.sum())}
                continue
            # cell-centre pixel coordinates for the change fraction
            east = meta["east0"] + (cc + 0.5) * meta["cell_x"]
            north = meta["north0"] + (rr + 0.5) * meta["cell_y"]
            lx, ly = warp_transform(meta["crs"], crs, east.ravel(), north.ravel())
            px, py = (~transform) * (
                np.asarray(lx).reshape(east.shape),
                np.asarray(ly).reshape(north.shape),
            )
            frac = change_fraction(label, px, py)
            changed = ok & (frac > 0.3)
            stable = ok & (frac == 0.0)
            out[tag] = {
                "valid": int(ok.sum()),
                "n_changed": int(changed.sum()),
                "pre_all": max_pc_corr(feats, pre_cells, ok),
                "post_all": max_pc_corr(feats, post_cells, ok),
                "pre_changed": max_pc_corr(feats, pre_cells, changed),
                "post_changed": max_pc_corr(feats, post_cells, changed),
                "pre_stable": max_pc_corr(feats, pre_cells, stable),
                "post_stable": max_pc_corr(feats, post_cells, stable),
            }
        stats.append(out)
        print(out, flush=True)

    import json

    Path("/tmp/opencode/t15_temporal_probe.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    # aggregate: the differentials that should be positive if t1=2017/t2=2025
    d_post = [
        s["a25"]["post_changed"] - s["a17"]["post_changed"]
        for s in stats
        if isinstance(s.get("a17"), dict)
        and s["a17"].get("pre_changed") is not None
        and isinstance(s.get("a25"), dict)
        and s["a25"].get("post_changed") is not None
    ]
    d_pre = [
        s["a17"]["pre_changed"] - s["a25"]["pre_changed"]
        for s in stats
        if isinstance(s.get("a17"), dict)
        and s["a17"].get("pre_changed") is not None
        and isinstance(s.get("a25"), dict)
        and s["a25"].get("pre_changed") is not None
    ]
    for name, values in (("D_post(post: a25-a17)", d_post), ("D_pre(pre: a17-a25)", d_pre)):
        if values:
            med = float(np.median(values))
            pos = sum(1 for v in values if v > 0)
            print(f"{name}: median {med:+.3f}, positive on {pos}/{len(values)}")
    print("wrote /tmp/opencode/t15_temporal_probe.json")
    return 0


def _raw_path(scene: str, key: str) -> str:
    import json

    for s in json.loads(SCENES.read_text()):
        if s.get("batch") == "b3" and s["scene"] == scene:
            return s[key]
    raise KeyError(scene)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Year-scan dating probe for T15 (read-only, CPU).

For the pilot scenes, extract the AEF grid for every available year at the
same 20 m cell size (identical geometry across years), then per tile:

  * r_pre(Y) / r_post(Y): max |PC corr| between the pre/post image grey and
    AEF_Y over *changed* cells - the peak year is the best AEF match;
  * d_vs_2017(Y): mean ||AEF_Y - AEF_2017|| on changed cells minus the same
    on stable cells - the year this jumps is when the change entered the
    annual embeddings (approximately the construction year).

Run in a worker env with rasterio after the year extraction finished::

    PYTHONPATH=src:workers/lim/src:scripts workers/prithvi/.venv/bin/python \
        scripts/t15_yearscan.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rasterio.warp import transform as warp_transform

ROOT = Path("/home/yzhong/projects/rs-backbone-eval")
for extra in (ROOT / "src", ROOT / "scripts", ROOT / "workers/lim/src"):
    sys.path.insert(0, str(extra))

from t15_align_audit import (  # noqa: E402
    MAN,
    SCENES,
    sample_cells,
    sample_window,
)
from t15_baseline import _AEF_GRIDS, AefGeometry, rows_by_split  # noqa: E402

DATA = Path("/geodata/cd_dataset")
YEARS_ROOT = Path("/home/yzhong/rs-eval-cache/t15-aefyears")
YEARS = list(range(2017, 2026))
TILES = {
    "1080_城市_云南省": "1080_城市_云南省__y01536_x01152",
    "1613_城市_四川省": "1613_城市_四川省__y02304_x02688",
    "1724_城市_山西省": "1724_城市_山西省__y01152_x00000",
    "3147_城市_天津市": "3147_城市_天津市__y00768_x01920",
    "3352_城市_河北省": "3352_城市_河北省__y01920_x00768",
    "4002_城市_云南省": "4002_城市_云南省__y02688_x03072",
}
HALF = 10  # 20 m cells ~ 20 px at ~1 m


def raw_path(scene: str, key: str) -> str:
    for s in json.loads(SCENES.read_text()):
        if s.get("batch") == "b3" and s["scene"] == scene:
            return s[key]
    raise KeyError(scene)


def pc_corr(feats: np.ndarray, grey: np.ndarray, mask: np.ndarray) -> float | None:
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
    rows = [r for r in rows_by_split(MAN)["test"] if r["group_id"] in TILES]
    by_scene = {r["group_id"]: r for r in rows}
    scenes = [s for s in TILES if s in by_scene]
    geoms = {}
    for y in YEARS:
        available = [s for s in scenes if (YEARS_ROOT / str(y) / f"{s}.npz").exists()]
        if available:
            geoms[y] = AefGeometry([by_scene[s] for s in available], YEARS_ROOT / str(y), SCENES)
    out = {}
    for scene in scenes:
        row = by_scene[scene]
        sid = row["sample_id"]
        y, x = (int(v) for v in sid.rsplit("__", 1)[1][1:].split("_x"))
        pre, transform, crs = sample_window(SCENES.parent / raw_path(scene, "A"), y, x)
        post, post_transform, post_crs = sample_window(SCENES.parent / raw_path(scene, "B"), y, x)
        label = np.asarray(Image.open(DATA / row["label_path"]).convert("L"))
        box = geoms[YEARS[0]].boxes[sid]
        meta = geoms[YEARS[0]].meta[scene]
        r0, r1, c0, c1 = box
        rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        pre_cells = sample_cells(pre, transform, crs, meta, rr, cc)
        post_cells = sample_cells(post, post_transform, post_crs, meta, rr, cc)
        east = meta["east0"] + (cc + 0.5) * meta["cell_x"]
        north = meta["north0"] + (rr + 0.5) * meta["cell_y"]
        lx, ly = warp_transform(meta["crs"], crs, east.ravel(), north.ravel())
        px, py = (~transform) * (
            np.asarray(lx).reshape(east.shape),
            np.asarray(ly).reshape(north.shape),
        )
        shape = px.shape
        h, w = label.shape
        frac = np.full(px.size, np.nan, dtype=np.float32)
        x0 = np.clip(np.round(px.ravel()).astype(int) - HALF, 0, w)
        x1 = np.clip(np.round(px.ravel()).astype(int) + HALF, 0, w)
        y0 = np.clip(np.round(py.ravel()).astype(int) - HALF, 0, h)
        y1 = np.clip(np.round(py.ravel()).astype(int) + HALF, 0, h)
        for i in range(px.size):
            if x1[i] > x0[i] and y1[i] > y0[i]:
                frac[i] = label[y0[i] : y1[i], x0[i] : x1[i]].mean()
        frac = frac.reshape(shape)
        base = geoms[YEARS[0]]
        feats_2017 = _AEF_GRIDS[(base.aef_root, scene)][:, r0:r1, c0:c1].astype(np.float32)
        valid = np.isfinite(pre_cells) & np.isfinite(post_cells) & ~(feats_2017 == 0).all(axis=0)
        changed = valid & (frac > 0.3)
        stable = valid & (frac == 0.0)
        table = {"n_changed": int(changed.sum()), "n_stable": int(stable.sum()), "years": {}}
        prev = None
        for year in YEARS:
            g = geoms.get(year)
            if g is None or scene not in g.meta:
                table["years"][year] = None
                prev = None
                continue
            feats = _AEF_GRIDS[(g.aef_root, scene)][:, r0:r1, c0:c1].astype(np.float32)
            d_vs_2017 = float(
                np.linalg.norm(feats[:, changed] - feats_2017[:, changed], axis=0).mean()
                - np.linalg.norm(feats[:, stable] - feats_2017[:, stable], axis=0).mean()
            )
            d_step = (
                float(
                    np.linalg.norm(feats[:, changed] - prev[:, changed], axis=0).mean()
                    - np.linalg.norm(feats[:, stable] - prev[:, stable], axis=0).mean()
                )
                if prev is not None
                else 0.0
            )
            table["years"][year] = {
                "r_pre": pc_corr(feats, pre_cells, changed),
                "r_post": pc_corr(feats, post_cells, changed),
                "d_vs_2017": round(d_vs_2017, 4),
                "d_step": round(d_step, 4),
            }
            prev = feats
        out[scene] = table
        scored = [y_ for y_ in YEARS if table["years"].get(y_)]
        best_pre = max(scored, key=lambda y_: table["years"][y_]["r_pre"] or 0)
        best_post = max(scored, key=lambda y_: table["years"][y_]["r_post"] or 0)
        print(
            json.dumps(
                {"scene": scene, **table, "best_pre_year": best_pre, "best_post_year": best_post},
                ensure_ascii=False,
            ),
            flush=True,
        )
    Path("/tmp/opencode/t15_yearscan.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("wrote /tmp/opencode/t15_yearscan.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

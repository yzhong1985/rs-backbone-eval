#!/usr/bin/env python3
"""Full-scene year dating for T15 from the 2017-2025 AEF stacks (read-only, CPU).

For every b3 scene, takes the top-3 most-changed tiles (any split), uses the
same geographic cell centres for all 9 years, and computes for each year:

  * r_pre(Y) / r_post(Y): max |PC corr| between the pre/post image grey and
    the year's AEF features on the **common-valid changed cells**;
  * d_vs_2017(Y): mean L2 drift of the year's embedding vs 2017, changed cells
    minus stable cells; d_step is the year-over-year jump.

Output: /tmp/opencode/t15_yearscan_all.json + a printed table.

Run after the 9 year extractions (scripts/t15_aef_extract.py --year Y
--cell-size 20) completed::

    PYTHONPATH=src:scripts:workers/lim/src workers/prithvi/.venv/bin/python \
        scripts/t15_yearscan_all.py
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
from t15_baseline import rows_by_split  # noqa: E402

DATA = Path("/geodata/cd_dataset")
YEARS_ROOT = Path("/home/yzhong/rs-eval-cache/t15-aefyears")
YEARS = list(range(2017, 2026))
TOP_TILES = 3
HALF = 10  # 20 m cells ~ 20 px at ~1 m


def raw_path(scene: str, key: str) -> str:
    for s in json.loads(SCENES.read_text()):
        if s.get("batch") == "b3" and s["scene"] == scene:
            return s[key]
    raise KeyError(scene)


def scene_meta(year: int, scene: str) -> dict:
    p = YEARS_ROOT / str(year) / f"{scene}.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    return {
        "crs": "EPSG:" + str(32600 + int(meta["zone"].rstrip("N"))),
        "east0": float(meta["east0"]),
        "north0": float(meta["north0"]),
        "cell_x": float(meta.get("cell") or 20.0),
        "cell_y": float(meta.get("cell") or 20.0),
        "grid": tuple(meta["grid"]),
    }


def available_years(scene: str) -> list[int]:
    return [
        y
        for y in YEARS
        if (YEARS_ROOT / str(y) / f"{scene}.npz").is_file()
        and (YEARS_ROOT / str(y) / f"{scene}.json").is_file()
    ]


def load_year_features(year: int, scene: str) -> np.ndarray:
    with np.load(YEARS_ROOT / str(year) / f"{scene}.npz") as payload:
        return payload["features"].astype(np.float16)


def pc_corr(feats: np.ndarray, grey: np.ndarray) -> float | None:
    if grey.size < 15:
        return None
    flat = feats.T.astype(np.float32)
    flat = flat - flat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    g = grey.astype(np.float64)
    best = 0.0
    for k in range(3):
        pc = flat @ vt[k].T
        if pc.std() == 0 or g.std() == 0:
            continue
        r = abs(float(np.corrcoef(pc, g)[0, 1]))
        if np.isfinite(r):
            best = max(best, r)
    return best


def pick_tiles(rows: list[dict]) -> list[dict]:
    scored = []
    for row in rows:
        label = np.asarray(Image.open(DATA / row["label_path"]).convert("L"))
        frac = float((label > 0).mean())
        if frac > 0.005:
            scored.append((frac, row))
    if not scored:
        return rows[:TOP_TILES]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in scored[:TOP_TILES]]


def tile_bounds_cells(pre_transform, pre_crs, meta: dict) -> tuple[int, int, int, int]:
    """AEF cell bounds of the 512 px tile, from the window-local transform.

    ``sample_window`` returns an affine already translated to the tile's own
    window, so the corners must be in local pixel coordinates (0..512). Adding
    the scene tile offset again shifted the requested footprint by the tile
    origin (review 2026-12-15 P1: x=768 tiles became empty).
    """
    cx = np.array([0.0, 512.0, 0.0, 512.0], dtype=np.float64)
    cy = np.array([0.0, 0.0, 512.0, 512.0], dtype=np.float64)
    ex, ny = pre_transform * (cx, cy)
    ex, ny = warp_transform(pre_crs, meta["crs"], ex, ny)
    col0 = int(np.floor((float(min(ex)) - meta["east0"]) / meta["cell_x"]))
    col1 = int(np.ceil((float(max(ex)) - meta["east0"]) / meta["cell_x"])) + 1
    row0 = int(np.floor((float(min(ny)) - meta["north0"]) / meta["cell_y"]))
    row1 = int(np.ceil((float(max(ny)) - meta["north0"]) / meta["cell_y"])) + 1
    h, w = meta["grid"]
    return max(0, row0), min(h, row1), max(0, col0), min(w, col1)


def year_metrics(
    scene: str,
    tiles: list[dict],
    years: list[int],
    metas: dict[int, dict],
    grids: dict[int, np.ndarray],
) -> dict:
    changed_feats: dict[int, list[np.ndarray]] = {y: [] for y in years}
    stable_feats: dict[int, list[np.ndarray]] = {y: [] for y in years}
    pre_grey: list[np.ndarray] = []
    post_grey: list[np.ndarray] = []
    tile_change: list[float] = []
    for row in tiles:
        sid = row["sample_id"]
        y, x = (int(v) for v in sid.rsplit("__", 1)[1][1:].split("_x"))
        pre, transform, crs = sample_window(SCENES.parent / raw_path(scene, "A"), y, x)
        post, post_transform, post_crs = sample_window(SCENES.parent / raw_path(scene, "B"), y, x)
        label = np.asarray(Image.open(DATA / row["label_path"]).convert("L"))
        meta = metas[years[0]]
        row0, row1, col0, col1 = tile_bounds_cells(transform, crs, meta)
        if row1 <= row0 or col1 <= col0:
            continue
        rr, cc = np.meshgrid(np.arange(row0, row1), np.arange(col0, col1), indexing="ij")
        pre_c = sample_cells(pre, transform, crs, meta, rr, cc)
        post_c = sample_cells(post, post_transform, post_crs, meta, rr, cc)
        feats = {y_: grids[y_][:, row0:row1, col0:col1].astype(np.float32) for y_ in years}
        valid_all = np.ones(rr.shape, dtype=bool)
        for y_ in years:
            valid_all &= ~(feats[y_] == 0).all(axis=0)
        common = np.isfinite(pre_c) & np.isfinite(post_c) & valid_all
        east = meta["east0"] + (cc + 0.5) * meta["cell_x"]
        north = meta["north0"] + (rr + 0.5) * meta["cell_y"]
        lx, ly = warp_transform(meta["crs"], crs, east.ravel(), north.ravel())
        px, py = (~transform) * (
            np.asarray(lx).reshape(east.shape),
            np.asarray(ly).reshape(north.shape),
        )
        hh, ww = label.shape
        x0 = np.clip(np.round(px) - HALF, 0, ww).astype(int)
        x1 = np.clip(np.round(px) + HALF, 0, ww).astype(int)
        y0 = np.clip(np.round(py) - HALF, 0, hh).astype(int)
        y1 = np.clip(np.round(py) + HALF, 0, hh).astype(int)
        frac = np.full(px.shape, np.nan, dtype=np.float32)
        for i in range(px.shape[0]):
            for j in range(px.shape[1]):
                if x1[i, j] > x0[i, j] and y1[i, j] > y0[i, j]:
                    frac[i, j] = label[y0[i, j] : y1[i, j], x0[i, j] : x1[i, j]].mean()
        changed = common & (frac > 0.3)
        stable = common & (frac == 0.0)
        if changed.sum() >= 3:
            for y_ in years:
                changed_feats[y_].append(feats[y_][:, changed])
                if stable.sum() >= 3:
                    stable_feats[y_].append(feats[y_][:, stable])
            pre_grey.append(pre_c[changed])
            post_grey.append(post_c[changed])
            tile_change.append(round(float(changed.sum()), 1))
    n_changed = sum(arr.shape[1] for arr in changed_feats[years[0]])
    n_stable = sum(arr.shape[1] for arr in stable_feats[years[0]])
    result: dict = {
        "n_changed": int(n_changed),
        "n_stable": int(n_stable),
        "tiles": len(tile_change),
        "years": {},
    }
    if n_changed < 15:
        result["skipped"] = "too few changed cells"
        return result
    pre_pool = np.concatenate(pre_grey)
    post_pool = np.concatenate(post_grey)
    changed_pool = {y_: np.concatenate(changed_feats[y_], axis=1) for y_ in years}
    stable_pool = (
        {y_: np.concatenate(stable_feats[y_], axis=1) for y_ in years} if n_stable >= 15 else None
    )
    base = years[0]
    prev = None
    for y_ in years:
        r_pre = pc_corr(changed_pool[y_], pre_pool)
        r_post = pc_corr(changed_pool[y_], post_pool)
        d_vs = None
        d_step = None
        if stable_pool is not None:
            d_changed = np.linalg.norm(changed_pool[y_] - changed_pool[base], axis=0).mean()
            d_stab = np.linalg.norm(stable_pool[y_] - stable_pool[base], axis=0).mean()
            d_vs = round(float(d_changed - d_stab), 4)
        if prev is not None and stable_pool is not None:
            d_step = round(
                float(
                    np.linalg.norm(changed_pool[y_] - prev[0], axis=0).mean()
                    - np.linalg.norm(stable_pool[y_] - prev[1], axis=0).mean()
                ),
                4,
            )
        result["years"][str(y_)] = {
            "r_pre": None if r_pre is None else round(r_pre, 4),
            "r_post": None if r_post is None else round(r_post, 4),
            "d_vs_2017": d_vs,
            "d_step": d_step,
        }
        prev = (changed_pool[y_], stable_pool[y_]) if stable_pool is not None else None
    scored_pre = [y_ for y_ in years if result["years"][str(y_)]["r_pre"] is not None]
    scored_post = [y_ for y_ in years if result["years"][str(y_)]["r_post"] is not None]
    if scored_pre:
        ranked = sorted(scored_pre, key=lambda y_: result["years"][str(y_)]["r_pre"], reverse=True)
        result["best_pre_year"] = ranked[0]
        result["pre_margin"] = round(
            result["years"][str(ranked[0])]["r_pre"] - result["years"][str(ranked[1])]["r_pre"],
            4,
        )
    if scored_post:
        ranked = sorted(
            scored_post, key=lambda y_: result["years"][str(y_)]["r_post"], reverse=True
        )
        result["best_post_year"] = ranked[0]
        result["post_margin"] = round(
            result["years"][str(ranked[0])]["r_post"] - result["years"][str(ranked[1])]["r_post"],
            4,
        )
    steps = [
        (y_, result["years"][str(y_)]["d_step"])
        for y_ in years
        if result["years"][str(y_)]["d_step"] is not None
    ]
    if steps:
        result["jump_year"] = max(steps, key=lambda item: item[1])[0]
    return result


def main() -> int:
    splits = rows_by_split(MAN)
    all_rows = splits["train"] + splits["validation"] + splits["test"]
    by_scene: dict[str, list[dict]] = {}
    for row in all_rows:
        by_scene.setdefault(row["group_id"], []).append(row)
    scenes = sorted(by_scene)

    out: dict[str, dict] = {}
    for scene in scenes:
        tiles = pick_tiles(by_scene[scene])
        years = available_years(scene)
        if not years:
            out[scene] = {"skipped": "no year grids"}
            continue
        metas = {y: scene_meta(y, scene) for y in years}
        grids = {y: load_year_features(y, scene) for y in years}
        result = year_metrics(scene, tiles, years, metas, grids)
        out[scene] = result
        print(
            json.dumps(
                {
                    "scene": scene,
                    "n_changed": result.get("n_changed"),
                    "best_pre_year": result.get("best_pre_year"),
                    "pre_margin": result.get("pre_margin"),
                    "best_post_year": result.get("best_post_year"),
                    "post_margin": result.get("post_margin"),
                    "jump_year": result.get("jump_year"),
                    "skipped": result.get("skipped"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    Path("/tmp/opencode/t15_yearscan_all.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("wrote /tmp/opencode/t15_yearscan_all.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

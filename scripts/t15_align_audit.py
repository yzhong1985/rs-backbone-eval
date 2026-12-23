#!/usr/bin/env python3
"""Pointwise AEF/image alignment audit for T15 (read-only, CPU only).

For one tile per scene (18 scenes spread over the test split):
  * take AEF cells in south-up storage order (same order as ``codes``),
  * project each cell centre to the raw image CRS and bilinear-sample the
    image grey value at that exact location,
  * correlate image grey with AEF PC1-3 under identity / vertical and
    horizontal flips / integer shifts of +/-2 cells.

If identity + (0, 0) wins, the grid geometry is aligned at cell resolution;
gross misregistration would show up as a flip or a systematic shift winning.

Run in a worker env with rasterio::

    PYTHONPATH=src:workers/lim/src workers/prithvi/.venv/bin/python \
        scripts/t15_align_audit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

ROOT = Path("/home/yzhong/projects/rs-backbone-eval")
for extra in (ROOT / "src", ROOT / "scripts", ROOT / "workers/lim/src"):
    sys.path.insert(0, str(extra))

from t15_baseline import _AEF_GRIDS, AEF_SIZE, AefGeometry, rows_by_split  # noqa: E402

MAN = Path(
    "/geodata/rs-eval/data/manifests/T15/"
    "30b31d8c251cda0c304a299ddda3a803e28a53d59fc63091881b2c9ee38b93ec.jsonl"
)
SCENES = Path("/geodata/cd_dataset/raw/scenes.json")
A17 = Path("/home/yzhong/rs-eval-cache/t15-aef2017")
A25 = Path("/home/yzhong/rs-eval-cache/t15-aef2025")
DATA = Path("/geodata/cd_dataset")


def pcs(features: np.ndarray, k: int = 3) -> np.ndarray:
    """[64,h,w] or [64,N] -> [k,h,w] / [k,N] PCs, computed over spatial cells."""
    c = features.shape[0]
    flat = features.reshape(c, -1).T.astype(np.float32)
    flat = flat - flat.mean(axis=0, keepdims=True)
    # economy SVD on [N,64]
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    proj = (flat @ vt[:k].T).T  # [k, N]
    return proj if features.ndim == 2 else proj.reshape(k, *features.shape[1:])


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if a.size < 10 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def max_abs_pc_corr(features: np.ndarray, image: np.ndarray) -> float:
    best = 0.0
    for pc in pcs(features):
        r = corr(pc, image)
        if np.isfinite(r):
            best = max(best, abs(r))
    return best


def score_grid(
    feats: np.ndarray, image: np.ndarray, valid: np.ndarray | None = None
) -> float | None:
    """Max |corr| between AEF PCs and a 2-D image grid (NaN outside coverage).

    ``valid`` masks AEF NoData cells (all 64 channels zero): without it a
    NoData boundary that coincides with an image boundary manufactures a
    near-perfect correlation (review 2026-12-15 P2).
    """
    ok = np.isfinite(image)
    if valid is not None:
        ok = ok & valid
    if ok.sum() < 20:
        return None
    return max_abs_pc_corr(feats[:, ok], image[ok])


def sample_window(scene_path: Path, row: int, col: int) -> tuple[np.ndarray, object, object]:
    with rasterio.open(scene_path) as ds:
        window = Window(col, row, 512, 512)
        rgb = ds.read(window=window)
        transform = ds.window_transform(window)
        crs = ds.crs
    grey = rgb.astype(np.float32).mean(axis=0)
    return grey, transform, crs


def sample_cells(
    grey: np.ndarray,
    transform,
    crs,
    meta: dict,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    east = meta["east0"] + (cols + 0.5) * meta["cell_x"]
    north = meta["north0"] + (rows + 0.5) * meta["cell_y"]
    x, y = warp_transform(meta["crs"], crs, east.ravel(), north.ravel())
    x = np.asarray(x).reshape(east.shape)
    y = np.asarray(y).reshape(north.shape)
    px, py = (~transform) * (x, y)
    # bilinear
    h, w = grey.shape
    x0 = np.floor(px).astype(int)
    y0 = np.floor(py).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    ok = (x0 >= 0) & (y0 >= 0) & (x1 < w) & (y1 < h)
    out = np.full(px.shape, np.nan, dtype=np.float32)
    dx, dy = px - x0, py - y0
    out[ok] = (
        grey[y0[ok], x0[ok]] * (1 - dx[ok]) * (1 - dy[ok])
        + grey[y0[ok], x1[ok]] * dx[ok] * (1 - dy[ok])
        + grey[y1[ok], x0[ok]] * (1 - dx[ok]) * dy[ok]
        + grey[y1[ok], x1[ok]] * dx[ok] * dy[ok]
    )
    return out


def codes_offsets(
    meta: dict,
    sample_rows: np.ndarray,
    sample_cols: np.ndarray,
    transform,
    raw_crs,
    tile_row: int,
    tile_col: int,
    grid_shape: tuple[int, int],
    size: int,
) -> dict:
    """Independent check of the 16x16 model input sampling offsets (in cells).

    Re-projects every model sample position from image pixel space through the
    real image transform and the CRS warp, rather than sharing any bounding-box
    shortcut with the sampler. On rotated imagery the old bbox audit missed a
    ~12.9-cell error (review 2026-12-15 P1).
    """
    meta_crs = meta["crs"]
    step = 512.0 / size
    centres = (np.arange(size) + 0.5) * step
    cols_px, rows_px = np.meshgrid(tile_col + centres, tile_row + centres)
    east_raw, north_raw = transform * (cols_px.ravel(), rows_px.ravel())
    east, north = warp_transform(raw_crs, meta_crs, east_raw, north_raw)
    east = np.asarray(east).reshape(size, size)
    north = np.asarray(north).reshape(size, size)
    ideal_col = (east - meta["east0"]) / meta["cell_x"] - 0.5
    ideal_row = (north - meta["north0"]) / meta["cell_y"] - 0.5
    de = sample_cols.astype(np.float64) - ideal_col
    dn = sample_rows.astype(np.float64) - ideal_row
    return {
        "east_mean": round(float(np.abs(de).mean()), 3),
        "east_max": round(float(np.abs(de).max()), 3),
        "north_mean": round(float(np.abs(dn).mean()), 3),
        "north_max": round(float(np.abs(dn).max()), 3),
    }


def audit_one(row: dict, g17: AefGeometry, g25: AefGeometry, raw: dict[str, Path]) -> dict:
    sid = row["sample_id"]
    scene = row["group_id"]
    y, x = (int(v) for v in sid.rsplit("__", 1)[1][1:].split("_x"))
    grey, transform, crs = sample_window(raw[scene], y, x)
    out = {"sample": sid, "scene": scene}
    for tag, geom in (("2017", g17), ("2025", g25)):
        meta = geom.meta[scene]
        box = geom.boxes[sid]
        grid = _AEF_GRIDS[(geom.aef_root, scene)]
        r0, r1, c0, c1 = box
        feats = grid[:, r0:r1, c0:c1].astype(np.float32)
        h, w = feats.shape[1:]
        # AEF NoData cells are zero-filled in every channel; exclude them from
        # the correlation (review 2026-12-15 P2).
        aef_valid = ~(feats == 0).all(axis=0)
        # Global grid indices: cell centres are east0 + (col + 0.5) * cell.
        rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        image = sample_cells(grey, transform, crs, meta, rr, cc)
        valid = np.isfinite(image)
        if (valid & aef_valid).sum() < 20:
            out[tag] = {"valid": int((valid & aef_valid).sum()), "identity": None}
            continue

        def as_rounded(value: float | None) -> float | None:
            return None if value is None else round(float(value), 3)

        ident = score_grid(feats, image, aef_valid)
        flipud = score_grid(feats[:, ::-1, :], image, aef_valid[::-1, :])
        fliplr = score_grid(feats[:, :, ::-1], image, aef_valid[:, ::-1])
        # shifts: move the image sample relative to the AEF cell
        shifts = {}
        for dr in (-2, -1, 0, 1, 2):
            for dc in (-2, -1, 0, 1, 2):
                sub = sample_cells(grey, transform, crs, meta, rr + dr, cc + dc)
                value = score_grid(feats, sub, aef_valid)
                if value is not None:
                    shifts[(dr, dc)] = value
        # Partial coverage can leave a flipped view (or even every shift) with
        # <20 overlapping valid cells -> score_grid returns None; keep the
        # audit going with JSON nulls instead of calling round(None) and
        # aborting the whole run (review P2 2026-12-23).
        best = max(shifts, key=lambda k: shifts[k]) if shifts else None
        grid_height, grid_width = grid.shape[1:]
        out[tag] = {
            "valid": int((valid & aef_valid).sum()),
            "nodata_cells": int((~aef_valid).sum()),
            "identity": as_rounded(ident),
            "flipud": as_rounded(flipud),
            "fliplr": as_rounded(fliplr),
            "best_shift": list(best) if best is not None else None,
            "best_r": round(shifts[best], 3) if best is not None else None,
            "shift0_r": round(shifts[(0, 0)], 3) if (0, 0) in shifts else None,
            "codes_offset_cells": codes_offsets(
                meta,
                geom.sample_rows[sid],
                geom.sample_cols[sid],
                transform,
                crs,
                0,
                0,
                (grid_height, grid_width),
                AEF_SIZE,
            ),
        }
    return out


def main() -> int:
    rows = rows_by_split(MAN)["test"]
    # one tile per scene, spread over the list
    seen: dict[str, dict] = {}
    for r in rows:
        seen.setdefault(r["group_id"], r)
    picks = list(seen.values())
    if len(picks) > 18:
        idx = np.linspace(0, len(picks) - 1, 18).round().astype(int)
        picks = [picks[i] for i in idx]
    scenes = json.loads(SCENES.read_text())
    raw = {s["scene"]: SCENES.parent / s["A"] for s in scenes if s.get("batch") == "b3"}
    g17 = AefGeometry(picks, A17, SCENES)
    g25 = AefGeometry(picks, A25, SCENES)
    results = []
    for row in picks:
        try:
            res = audit_one(row, g17, g25, raw)
        except Exception as exc:  # keep going
            res = {"sample": row["sample_id"], "error": repr(exc)}
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    out = Path("/tmp/opencode/t15_align_audit.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

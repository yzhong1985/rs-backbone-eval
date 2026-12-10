#!/usr/bin/env python3
"""T8 (FBP) x AEF production extraction: per-scene 10 m grids + chip windows + offsets.

R1 deliverable of ``docs/design/T8_LIM_AEF2017注入实验方案_2026-12-07.md`` (v1.4).
For one scene this script produces, under ``<out>/<scene>/``:

* ``aef10.tif``     - the AEF annual embedding on the scene's 10 m grid (int8, deflate);
* ``label10.tif``   - the 24-class label resampled by the M0 policy (uint8, 0 = ignore);
* ``coverage.tif``  - the fraction of each 10 m cell covered by valid 4 m data;
* ``chips.npz``     - per-chip windows into the 10 m grids, one row per 224 px chip
  (raw and offset-corrected), plus the chip origins on the raw image;
* ``summary.json``  - the per-scene R1 record (measured fields, offsets, SHAs).

Pipeline per scene (GDAL CLI + numpy; rasterio/sklearn imported lazily):

1. grid: the raw GF-2 image is warped with RPC + Copernicus GLO-30 DEM onto a
   ``-tap`` 10 m grid - the AEF source COGs are 10 m aligned, so the label, the
   AEF and the chips all share one grid (the old probe grids and the val sample
   used scene-bbox origins; production standardises on ``-tap``);
2. label: per-class one-hot masks warped with ``-r average`` -> coverage and
   ``combine`` (the reviewed ``fbp_label_resample`` policy);
3. AEF: the local 2017 tiles covering the scene are mosaicked (VRT) and cropped
   onto the grid with ``-r nearest`` - both grids are 10 m aligned, so this is a
   pure crop and the int8 values pass through unchanged;
4. chips: every 224 px chip of the raw-image grid is mapped through the RPC
   transformer (with DEM) to its UTM footprint and to an axis-aligned window on
   the 10 m grid (the rotated footprint's bbox, ~90x90 cells);
5. offset: train/val scenes estimate a per-scene RPC geolocation bias with the
   validated fixed-model probe (one logistic fit at nominal + prediction over a
   +/-300 m grid, ~1 min/scene; margin < 0.01 -> no correction). Test scenes are
   never corrected with their labels - the offset stays (0, 0) and is recorded.

Sign convention: an offset ``(dc, dr)`` means the AEF for a cell is read from
``(row + dr, col + dc)``; a corrected chip window is the raw window shifted by
``(dr, dc)``. Offsets are integer grid cells (10 m).

Run with the runtime extras (root env has numpy only)::

    uv run --with rasterio --with scikit-learn python scripts/t8_aef_extract.py \
        --scene GF2_PMS1__L1A0000564539-MSS1 \
        --manifest /geodata/rs-eval/data/manifests/T8/<sha>.jsonl \
        --fbp-root /geodata/Five-Billion-Pixels \
        --tiles ~/rs-eval-cache/t8-aef2017/tiles \
        --dem-dir ~/rs-eval/data-dem/copernicus-glo30 \
        --out ~/rs-eval-cache/t8-aef2017/extract

``--all`` walks the manifest in order, skips scenes whose summary matches the
input checksums (resumable) and refreshes ``<out>/extract_rollup.json`` with the
rolling per-scene ``disk_bytes`` totals (R1 acceptance: extrapolate by sum, never
a single scene x 150).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fbp_label_resample import combine  # noqa: E402
from fbp_rpc_vrt import build_vrt, parse_rpb, rpc_metadata  # noqa: E402

CHIP = 224
CLASSES = 24
OFFSET_RADIUS_CELLS = 30  # +/-300 m at 10 m
OFFSET_STEP_CELLS = 10  # probe grid step (100 m)
OFFSET_MARGIN_GATE = 0.01
ESTIMATE_STRIDE = 4
MIN_ESTIMATE_POINTS = 20000
DEM_MARGIN_DEG = 0.3
EXTRACT_VERSION = "t8-aef-extract-2026-12-10c"


def utm_zone(lon: float) -> int:
    """The WGS84 UTM zone of a longitude (3-degree tongue exceptions ignored)."""
    return int(math.floor((lon + 180.0) / 6.0) + 1)


def select_tiles(
    bounds: tuple[float, float, float, float], tile_bounds: dict[str, tuple]
) -> list[str]:
    """Tile names intersecting ``bounds`` (west, south, east, north)."""
    west, south, east, north = bounds
    hits = [
        name
        for name, tb in tile_bounds.items()
        if tb[0] < east and tb[2] > west and tb[1] < north and tb[3] > south
    ]
    if not hits:
        raise RuntimeError(f"no local AEF tiles cover bounds {bounds}")
    return sorted(hits)


def offset_grid(
    radius: int = OFFSET_RADIUS_CELLS, step: int = OFFSET_STEP_CELLS
) -> list[tuple[int, int]]:
    """Candidate sampling offsets (dc, dr) in grid cells, nominal first."""
    cells = list(range(-radius, radius + 1, step))
    grid = [(dc, dr) for dr in cells for dc in cells]
    grid.remove((0, 0))
    return [(0, 0)] + grid


def windows_from_corners(
    corners: np.ndarray,
    transform: tuple[float, float, float, float, float, float],
    width: int,
    height: int,
) -> np.ndarray:
    """Axis-aligned grid windows (r0, c0, r1, c1) of per-chip corner coordinates.

    ``corners`` is (n_chips, 4, 2) UTM easting/northing; ``transform`` is the
    north-up 10 m affine (a, b, x0, d, e, y0) with a=e=10 by construction.
    ``width``/``height`` are the grid extents in the rasterio order, so the
    caller can pass ``(ds.width, ds.height)`` without transposing (review
    2026-12-08 P1: the earlier (rows, cols) tuple was passed (width, height)
    and silently swapped every window on non-square grids). Windows are
    clamped to the grid; a fully outside chip yields a clamped window whose
    validity flag the caller must check.
    """
    a, _, x0, _, _, y0 = transform
    # cell indices of the corner span; the MAX side uses ceil so a corner that
    # lands exactly on a cell edge does not claim a zero-width column/row
    # (review round-5 P2: a chip merely touching the grid from outside used
    # to get one fake column)
    cols = np.floor((corners[:, :, 0] - x0) / a).astype(int)
    rows = np.floor((y0 - corners[:, :, 1]) / a).astype(int)
    c_max = np.ceil((corners[:, :, 0].max(axis=1) - x0) / a).astype(int)
    r_max = np.ceil((y0 - corners[:, :, 1].min(axis=1)) / a).astype(int)
    # intersection of the chip's cell span with the grid; a chip whose span
    # misses the grid entirely gets an EMPTY window [0, 0, 0, 0] and the caller
    # treats it as invalid (review 2026-12-08 round 4 P2: clamping used to
    # manufacture a wrong edge pixel for out-of-grid chips)
    r0 = np.maximum(rows.min(axis=1), 0)
    r1 = np.minimum(r_max, height)
    c0 = np.maximum(cols.min(axis=1), 0)
    c1 = np.minimum(c_max, width)
    empty = (r1 <= r0) | (c1 <= c0)
    r0, r1 = np.where(empty, 0, r0), np.where(empty, 0, r1)
    c0, c1 = np.where(empty, 0, c0), np.where(empty, 0, c1)
    windows = np.stack([r0, c0, r1, c1], axis=1)
    return windows


def apply_offset(windows: np.ndarray, dc: int, dr: int, width: int, height: int) -> np.ndarray:
    """Chip windows shifted by ``(dr, dc)`` cells and clamped back onto the grid.

    ``width``/``height`` are grid extents in rasterio order, matching
    :func:`windows_from_corners` (review 2026-12-08 P1). The shifted span is
    intersected with the grid: an empty intersection yields an EMPTY window
    (review round-5 P2: a window pushed fully off the grid used to be repaired
    into a fake 1-cell edge window); a non-empty intersection is never
    degenerate, so no repair is needed.
    """
    shifted = windows.astype(int).copy()
    r0 = np.clip(shifted[:, 0] + dr, 0, height)
    r1 = np.clip(shifted[:, 2] + dr, 0, height)
    c0 = np.clip(shifted[:, 1] + dc, 0, width)
    c1 = np.clip(shifted[:, 3] + dc, 0, width)
    gone = (r1 <= r0) | (c1 <= c0)  # empty after shift, or empty to begin with
    shifted[:, 0] = np.where(gone, 0, r0)
    shifted[:, 1] = np.where(gone, 0, c0)
    shifted[:, 2] = np.where(gone, 0, r1)
    shifted[:, 3] = np.where(gone, 0, c1)
    return shifted


def dem_vrt_for(
    te: tuple[float, float, float, float], *, zone: int, dem_dir: Path, work: Path
) -> tuple[Path, list[Path]]:
    """A VRT over the Copernicus GLO-30 tiles covering a UTM extent, with the
    ``DEM_MARGIN_DEG`` apron. Module level so the re-chip tool reuses the same
    tile-selection math instead of copying it."""
    from rasterio.warp import transform_bounds

    bounds4326 = transform_bounds(f"EPSG:326{zone:02d}", "EPSG:4326", *te, densify_pts=21)
    names, files = set(), []
    for la in range(
        math.floor(bounds4326[1] - DEM_MARGIN_DEG),
        math.floor(bounds4326[3] + DEM_MARGIN_DEG) + 1,
    ):
        for lo in range(
            math.floor(bounds4326[0] - DEM_MARGIN_DEG),
            math.floor(bounds4326[2] + DEM_MARGIN_DEG) + 1,
        ):
            names.add(
                f"N{abs(la):02d}_00_E{abs(lo):03d}_00"
                if la >= 0
                else f"S{abs(la):02d}_00_W{abs(lo):03d}_00"
            )
    for n in sorted(names):
        f = dem_dir / f"Copernicus_DSM_COG_10_{n}_DEM.tif"
        if not f.exists():
            raise RuntimeError(f"missing DEM tile {n} ({f})")
        files.append(f)
    vrt = work / "dem.vrt"
    _run(["gdalbuildvrt", "-q", str(vrt), *[str(f) for f in files]])
    return vrt, files


def chip_corner_lines(chips: list[tuple[int, int]], chip: int) -> list[str]:
    """gdaltransform stdin lines: the four pixel corners of every chip.

    Module level so the re-chip tool (a different chip size) enumerates corners
    exactly like the original extraction instead of copying the loop."""
    lines: list[str] = []
    for c0, r0 in chips:
        for dc, dr in ((0, 0), (chip, 0), (0, chip), (chip, chip)):
            lines.append(f"{c0 + dc} {r0 + dr}")
    return lines


def estimate_offset(
    features: np.ndarray,
    labels: np.ndarray,
    valid: np.ndarray,
    fit_fn,
    eval_fn,
    feature_invalid: np.ndarray | None = None,
    offsets: list[tuple[int, int]] | None = None,
    stride: int = ESTIMATE_STRIDE,
    min_points: int = MIN_ESTIMATE_POINTS,
) -> dict:
    """The validated fixed-model offset probe on in-memory grids.

    ``features`` is (C, H, W), ``labels`` (H, W) int with 0 = ignore, ``valid``
    (H, W) bool (label-side validity, e.g. the coverage mask).
    ``feature_invalid`` (H, W) bool marks AEF NoData cells; it is re-applied at
    every candidate offset (review 2026-12-08 P2: without this, a shift that
    moves sampling into valid AEF coverage raises the score for coverage
    reasons and reads as a registration gain).

    ``fit_fn(train_X, train_y) -> model`` is called **once** with features
    sampled at the nominal position on the western half; ``eval_fn(model,
    X, y) -> float`` scores the same model on the eastern half with features
    sampled at each candidate offset (higher = better aligned).

    Returns the peak offset ``(dc, dr)`` in cells, its score, the nominal
    score, ``margin`` (peak minus nominal, the correction gate) and
    ``margin_vs_runnerup`` (peak minus the best non-peak offset, the
    stability of the estimate).
    """
    h, w = labels.shape
    rr, cc = np.meshgrid(np.arange(0, h, stride), np.arange(0, w, stride), indexing="ij")
    rr, cc = rr.ravel(), cc.ravel()
    keep = valid[rr, cc] & (labels[rr, cc] > 0)
    none = {
        "dc": 0,
        "dr": 0,
        "f_peak": None,
        "f_nominal": None,
        "margin": 0.0,
        "margin_vs_runnerup": None,
        # review round-7 P3: an unestimated probe fitted and scored NOTHING;
        # every early return must report n = n_fit + n_eval (0), never the
        # pre-filter sample count.
        "n": 0,
        "n_fit": 0,
        "n_eval": 0,
    }
    if feature_invalid is None:
        feature_invalid = np.zeros((h, w), dtype=bool)
    keep = keep & ~feature_invalid[rr, cc]
    if keep.sum() < min_points:
        return none
    y = labels[rr[keep], cc[keep]]
    west = cc[keep] < w // 2
    if west.sum() < min_points // 4 or (~west).sum() < min_points // 4:
        return none

    candidates = offsets or offset_grid()

    # review 2026-12-08 round 4 P2: every candidate must be scored on the SAME
    # point set. Scoring each offset on its own survivors lets a shift that
    # drops hard points (NoData) look like a registration gain (macro-F1 0.43
    # -> 1.0 on nothing but sample loss). Restrict to points that stay
    # in-bounds and AEF-valid at EVERY candidate offset.
    r_base, c_base = rr[keep], cc[keep]
    scores_ok = np.ones(r_base.size, dtype=bool)
    for dc, dr in candidates:
        r2, c2 = r_base + dr, c_base + dc
        inb = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        ok = np.zeros(r_base.size, dtype=bool)
        ok[inb] = ~feature_invalid[r2[inb], c2[inb]]
        scores_ok &= ok
    if scores_ok.sum() < min_points:
        return none
    r_base, c_base = r_base[scores_ok], c_base[scores_ok]
    y = y[scores_ok]
    west = west[scores_ok]
    # review 2026-12-08 round 5 P1: the intersection can empty out one half
    # (striped NoData) even though both halves passed the pre-checks; fitting
    # on an empty or single-class west would crash the whole extraction.
    # Record "not estimated" instead and let the caller continue.
    if west.sum() < min_points // 4 or (~west).sum() < min_points // 4:
        return none
    if np.unique(y[west]).size < 2:
        return none
    none["n_fit"] = int(west.sum())
    none["n_eval"] = int((~west).sum())
    none["n"] = none["n_fit"] + none["n_eval"]

    def sampled_at(dc: int, dr: int):
        return features[:, r_base + dr, c_base + dc].T.astype(np.float32)

    x_base = sampled_at(0, 0)
    model = fit_fn(x_base[west], y[west])

    scores: dict[tuple[int, int], float] = {}
    for dc, dr in candidates:
        x_off = sampled_at(dc, dr)
        scores[(dc, dr)] = eval_fn(model, x_off[~west], y[~west])
    if (0, 0) not in scores:
        return none
    f_nominal = scores[(0, 0)]
    (dc_p, dr_p), f_peak = max(scores.items(), key=lambda kv: kv[1])
    runnerup = max((v for k, v in scores.items() if k != (dc_p, dr_p)), default=None)
    return {
        "dc": int(dc_p),
        "dr": int(dr_p),
        "f_peak": float(f_peak),
        "f_nominal": float(f_nominal),
        "margin": float(f_peak - f_nominal),
        "margin_vs_runnerup": None if runnerup is None else float(f_peak - runnerup),
        # review round-6 P3: report the points actually used, not the
        # pre-intersection count (the guards above already restrict the set)
        "n": int(west.sum() + (~west).sum()),
        "n_fit": int(west.sum()),
        "n_eval": int((~west).sum()),
    }


def _hash_file(digest, path: Path, chunk_size: int = 1 << 20) -> None:
    # review round-7 P2: never read a whole (multi-GB) AEF tile into memory;
    # stream it in fixed-size chunks instead.
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    _hash_file(digest, path)
    return digest.hexdigest()


# review round-6 P2: the extraction fingerprint must cover the dependency
# modules, not just the entry script - a fix to the label aggregation, the RPC
# VRT builder or the chip grid has to invalidate old products too.
EXTRACT_DEPS = (
    Path(__file__).resolve().parent / "fbp_label_resample.py",
    Path(__file__).resolve().parent / "fbp_rpc_vrt.py",
    Path(__file__).resolve().parents[1] / "src" / "rs_backbone_eval" / "gf2_chips.py",
)


def _extract_fingerprint(entry: Path = Path(__file__), deps: tuple = EXTRACT_DEPS) -> str:
    digest = hashlib.sha256()
    for f in (entry, *deps):
        digest.update(str(f.name).encode())
        digest.update(b"\0")
        _hash_file(digest, f)
    return digest.hexdigest()[:16]


def _sha_cached(path: Path, cache: dict) -> str:
    """sha256 with an in-run cache keyed by (path, size, mtime) - the AEF
    tiles are GB-sized and shared across scenes, so re-hashing them per scene
    would dominate the resume scan."""
    key = (str(path), path.stat().st_size, path.stat().st_mtime_ns)
    if key not in cache:
        cache[key] = _sha(path)
    return cache[key]


def _run(cmd: list[str], stdin: str | None = None) -> str:
    proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=True)
    return proc.stdout


def _lr_fit(max_iter: int = 1000):
    """The validated probe's fit/eval pair (sklearn, lazy import)."""
    from sklearn.linear_model import LogisticRegression

    def fit(train_x, train_y):
        clf = LogisticRegression(max_iter=max_iter, class_weight="balanced")
        clf.fit(train_x, train_y)
        return clf

    return fit


def _lr_eval(model, x, y):
    """Macro-F1 of a fitted model on shifted features (sklearn, lazy import)."""
    from sklearn.metrics import f1_score

    return float(f1_score(y, model.predict(x), average="macro", zero_division=0))


def extract_scene(
    scene: str,
    *,
    manifest_row: dict,
    fbp_root: Path,
    tiles: Path,
    dem_dir: Path,
    out: Path,
    year: int,
    work_root: Path,
    force: bool = False,
    keep_work: bool = False,
    hash_cache: dict | None = None,
) -> dict:
    """Extract one scene; returns the summary record (also written to disk)."""
    import rasterio

    cache = {} if hash_cache is None else hash_cache
    scene_dir = out / scene
    scene_dir.mkdir(parents=True, exist_ok=True)
    # review round-6 P2: a unique scratch dir per invocation - two processes
    # sharing a work root (even with different --out) used to collide on the
    # same .work-<scene> and delete each other's intermediates. The name can
    # never match a product dir; crash leftovers are inert and swept by hand.
    work = work_root / f".work-{scene}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    if str(work.resolve()).startswith(str(scene_dir.resolve()) + "/") or work.resolve() == (
        scene_dir.resolve()
    ):
        raise RuntimeError(f"work dir {work} overlaps the product dir {scene_dir}")
    work.mkdir(parents=True, exist_ok=True)

    image = fbp_root / manifest_row["image_paths"][0]
    label_png = fbp_root / manifest_row["label_path"]
    rpb = fbp_root / "Coordinate_files" / f"{scene}.rpb"
    values = parse_rpb(rpb.read_text(encoding="utf-8", errors="ignore"))
    meta = rpc_metadata(values)
    lon = values["longOffset"][0]
    zone = utm_zone(lon)
    srs = f"EPSG:326{zone:02d}"

    # ---- 1) the scene's own -tap 10 m grid (RPC + DEM) --------------------
    with rasterio.open(image) as ds:
        img_w, img_h, img_bands = ds.width, ds.height, ds.count
        img_dtype = ds.dtypes[0]
    scene_vrt = work / "scene.vrt"
    scene_vrt.write_text(
        build_vrt(meta, image.resolve(), img_w, img_h, img_bands, img_dtype), encoding="utf-8"
    )

    # first pass: a coarse grid warp just to learn the scene's UTM extent
    probe = work / "probe_utm.tif"
    _run(
        [
            "gdalwarp",
            "-q",
            "-overwrite",
            "-rpc",
            "-t_srs",
            srs,
            "-tr",
            "10",
            "10",
            "-tap",
            "-r",
            "average",
            str(scene_vrt),
            str(probe),
        ]
    )
    with rasterio.open(probe) as ds:
        te_probe = (ds.bounds.left, ds.bounds.bottom, ds.bounds.right, ds.bounds.top)
    # the DEM warp itself needs a DEM, so bootstrap with the probe extent and
    # rebuild from the final extent afterwards: the recorded grid (and the
    # resume re-derivation) is the FINAL extent, and the probe extent differs
    # by edge tiles (caught by the round-6 resume re-derivation).
    dem_vrt_probe, dem_files_probe = dem_vrt_for(te_probe, zone=zone, dem_dir=dem_dir, work=work)
    scene_utm = work / "scene_utm.tif"
    _run(
        [
            "gdalwarp",
            "-q",
            "-overwrite",
            "-rpc",
            "-t_srs",
            srs,
            "-tr",
            "10",
            "10",
            "-tap",
            "-r",
            "average",
            "-to",
            f"RPC_DEM={dem_vrt_probe}",
            str(scene_vrt),
            str(scene_utm),
        ]
    )
    with rasterio.open(scene_utm) as ds:
        te = (ds.bounds.left, ds.bounds.bottom, ds.bounds.right, ds.bounds.top)
        ts = (ds.width, ds.height)
        transform = tuple(ds.transform)[:6]
        crs = ds.crs
    dem_vrt, dem_files = dem_vrt_for(te, zone=zone, dem_dir=dem_dir, work=work)
    # review round-7 P2: the bootstrap warp needs DEM tiles too, and they can
    # differ from the final-extent selection by edge tiles. A summary that
    # only records the final set passes resume after a bootstrap-only tile is
    # removed, while a fresh extraction fails. Record BOTH selections (and the
    # probe extent, so resume can re-derive the bootstrap set) and verify the
    # union of their files.
    dem_used = {f.name: f for f in (*dem_files_probe, *dem_files)}
    te_args = [f"{v:.3f}" for v in te]
    te_probe_args = [f"{v:.3f}" for v in te_probe]
    ts_args = [str(v) for v in ts]

    # ---- 2) label by the M0 policy, on the same grid ---------------------
    with rasterio.open(label_png) as ds:
        label = ds.read(1)
        pw, ph = ds.width, ds.height
    mask_profile = dict(driver="GTiff", width=pw, height=ph, count=1, dtype="uint8", nodata=255)

    def warp_mask(arr: np.ndarray, name: str) -> np.ndarray:
        m = work / f"{name}.tif"
        with rasterio.open(m, "w", **mask_profile) as ds:
            ds.write(arr.astype("uint8"), 1)
        v = work / f"{name}.vrt"
        v.write_text(build_vrt(meta, m.resolve(), pw, ph, 1, "Byte"), encoding="utf-8")
        o = work / f"{name}_w.tif"
        _run(
            [
                "gdalwarp",
                "-q",
                "-overwrite",
                "-rpc",
                "-t_srs",
                srs,
                "-te",
                *te_args,
                "-ts",
                *ts_args,
                "-r",
                "average",
                "-of",
                "GTiff",
                "-ot",
                "Float32",
                "-to",
                f"RPC_DEM={dem_vrt}",
                str(v),
                str(o),
            ]
        )
        with rasterio.open(o) as ds:
            return ds.read(1)

    fractions = [warp_mask((label == c).astype("uint8"), f"c{c}") for c in range(1, CLASSES + 1)]
    coverage = warp_mask((label >= 0).astype("uint8"), "cov")
    labels10, unlabeled = combine(np.stack(fractions), coverage)

    # ---- 3) AEF onto the grid (10 m aligned on both sides -> pure crop) ---
    tile_bounds: dict[str, tuple[float, float, float, float]] = {}
    for f in sorted(tiles.glob(f"{zone:02d}N_*.tiff")):
        with rasterio.open(f) as ds:
            b = ds.bounds
            # AEF COGs are stored south-up (transform.e = +10): rasterio's
            # bottom/top come out swapped, so normalise them here.
            tile_bounds[f.name] = (b.left, min(b.bottom, b.top), b.right, max(b.bottom, b.top))
    aef_tiles = select_tiles(te, tile_bounds)
    aef_tif = scene_dir / "aef10.tif"
    # gdalbuildvrt refuses south-up sources (positive NS), so each selected
    # tile is warped onto the grid on its own and merged in numpy; tile and
    # grid are both 10 m aligned, so each warp is a pure crop.
    aef_nodata = -128
    merged: np.ndarray | None = None
    for i, name in enumerate(aef_tiles):
        warped = work / f"aef_tile{i}.tif"
        _run(
            [
                "gdalwarp",
                "-q",
                "-overwrite",
                "-t_srs",
                srs,
                "-te",
                *te_args,
                "-ts",
                *ts_args,
                "-r",
                "nearest",
                "-ot",
                "Int8",
                "-dstnodata",
                str(aef_nodata),
                str(tiles / name),
                str(warped),
            ]
        )
        with rasterio.open(warped) as ds:
            block = ds.read()
        if merged is None:
            merged = np.full_like(block, aef_nodata, dtype=np.int8)
        empty = (merged == aef_nodata).all(axis=0) & ~(block == aef_nodata).all(axis=0)
        merged[:, empty] = block[:, empty]
    assert merged is not None
    aef = merged
    with rasterio.open(
        aef_tif,
        "w",
        driver="GTiff",
        width=ts[0],
        height=ts[1],
        count=aef.shape[0],
        dtype="int8",
        crs=crs,
        transform=rasterio.Affine(*transform),
        nodata=aef_nodata,
        compress="deflate",
    ) as ds:
        ds.write(aef)

    # ---- 4) chip windows on the 10 m grid --------------------------------
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from rs_backbone_eval.gf2_chips import grid  # noqa: E402

    chips = grid(img_w, img_h)
    corner_lines = chip_corner_lines(chips, CHIP)
    # forward -rpc is pixel -> georef; -t_srs converts to the scene's UTM
    out_xy = _run(
        ["gdaltransform", "-rpc", "-to", f"RPC_DEM={dem_vrt}", "-t_srs", srs, str(scene_vrt)],
        stdin="\n".join(corner_lines),
    )
    corners = np.array(
        [[float(v) for v in line.split()[:2]] for line in out_xy.strip().splitlines()]
    )
    corners = corners.reshape(len(chips), 4, 2)
    windows = windows_from_corners(corners, transform, ts[0], ts[1])

    # ---- 5) per-scene offset (train/val only; test stays uncorrected) -----
    anynd = (aef == (aef_nodata if aef_nodata is not None else -128)).any(axis=0)
    # label-side validity only; the AEF NoData mask is passed separately so the
    # probe can re-filter at every candidate offset (review 2026-12-08 P2)
    valid = coverage > 0.99
    split = manifest_row["split"]
    if split in ("train", "validation"):
        est = estimate_offset(aef, labels10, valid, _lr_fit(), _lr_eval, feature_invalid=anynd)
        corrected = est["f_peak"] is not None and (
            (est["dc"] == 0 and est["dr"] == 0) or est["margin"] >= OFFSET_MARGIN_GATE
        )
    else:
        est = {"dc": 0, "dr": 0, "f_peak": None, "f_nominal": None, "margin": 0.0, "n": 0}
        corrected = False
    if corrected:
        windows_corr = apply_offset(windows, est["dc"], est["dr"], ts[0], ts[1])
    else:
        est = {**est, "dc": 0, "dr": 0}
        windows_corr = windows.copy()

    # ---- write products ----------------------------------------------------
    with rasterio.open(
        scene_dir / "label10.tif",
        "w",
        driver="GTiff",
        width=ts[0],
        height=ts[1],
        count=1,
        dtype="uint8",
        crs=crs,
        transform=rasterio.Affine(*transform),
        nodata=0,
        compress="deflate",
    ) as ds:
        ds.write(labels10, 1)
    with rasterio.open(
        scene_dir / "coverage.tif",
        "w",
        driver="GTiff",
        width=ts[0],
        height=ts[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=rasterio.Affine(*transform),
        compress="deflate",
    ) as ds:
        ds.write(coverage.astype(np.float32), 1)
    np.savez_compressed(
        scene_dir / "chips.npz",
        origins=np.array(chips, dtype=np.int32),
        windows_raw=windows.astype(np.int32),
        windows_corr=windows_corr.astype(np.int32),
        corners=corners.astype(np.float64),
    )
    products_bytes = {
        "aef10.tif": aef_tif.stat().st_size,
        "label10.tif": (scene_dir / "label10.tif").stat().st_size,
        "coverage.tif": (scene_dir / "coverage.tif").stat().st_size,
        "chips.npz": (scene_dir / "chips.npz").stat().st_size,
    }
    inside = coverage > 0.99
    empty_windows = int(((windows[:, 2] <= windows[:, 0]) | (windows[:, 3] <= windows[:, 1])).sum())
    summary = {
        "scene": scene,
        "split": split,
        "extract_version": EXTRACT_VERSION,
        "manifest_checksum": manifest_row["checksum"],
        "aef_year": year,
        "grid": {
            "width": int(ts[0]),
            "height": int(ts[1]),
            "res_m": 10.0,
            "srs": srs,
            "origin": [float(transform[2]), float(transform[5])],
            "convention": "-tap (aligned to the AEF source grid edges)",
        },
        "bands": int(aef.shape[0]),
        "raw_bytes": int(aef.nbytes),
        "disk_bytes": int(sum(products_bytes.values())),
        "products_bytes": products_bytes,
        "windows": len(chips),
        "empty_windows": empty_windows,
        "coverage": round(float(inside.mean()), 4),
        "unlabeled_inside": round(float(unlabeled[inside].mean()), 4),
        "aef_nodata_frac": round(float(anynd.mean()), 4),
        "source_tiles": aef_tiles,
        "dem": "copernicus-glo30",
        "rpc_height_offset": round(values["heightOffset"][0], 3),
        "offset": {
            "dc": int(est["dc"]),
            "dr": int(est["dr"]),
            "margin": None if est["margin"] is None else round(float(est["margin"]), 4),
            "f_peak": None if est["f_peak"] is None else round(float(est["f_peak"]), 4),
            "f_nominal": None if est["f_nominal"] is None else round(float(est["f_nominal"]), 4),
            "margin_vs_runnerup": (
                None
                if est.get("margin_vs_runnerup") is None
                else round(float(est["margin_vs_runnerup"]), 4)
            ),
            "estimated": bool(est["f_peak"] is not None),
            "corrected": bool(corrected and (est["dc"] or est["dr"])),
            "gate": OFFSET_MARGIN_GATE,
            "n": int(est.get("n", 0)),
            # review round-6 P3: the points the probe actually fitted and
            # scored, not the pre-intersection count
            "n_fit": int(est.get("n_fit", 0)),
            "n_eval": int(est.get("n_eval", 0)),
            # review 2026-12-07 round 2, P1: label-driven windows_corr is for
            # diagnostic arms only; the main arms (and epoch selection) read
            # windows_raw so every split shares one preprocessing.
            "usage": "diagnostic-only; main arms read windows_raw",
        },
        "extract_params_sha": _extract_fingerprint(),
        # review round-5 P1: fingerprints of every input the products depend
        # on, so swapping the label, the RPC, the DEM/tile directories or the
        # tile set can never reuse stale products.
        "inputs": {
            "image_checksum": manifest_row["checksum"],
            "label_sha256": _sha(label_png),
            "rpb_sha256": _sha(rpb),
            "tiles_dir": str(tiles.resolve()),
            "dem_dir": str(dem_dir.resolve()),
            "source_tiles": sorted(aef_tiles),
            "source_tile_bytes": {n: (tiles / n).stat().st_size for n in aef_tiles},
            # review round-6 P1: content hashes of the selected source tiles,
            # so an in-place same-length swap of an AEF or DEM file can never
            # pass as the original.
            "source_tile_sha256": {n: _sha_cached(tiles / n, cache) for n in aef_tiles},
            "probe_extent": te_probe_args,
            "dem_tiles_probe": sorted(f.name for f in dem_files_probe),
            "dem_tiles": sorted(f.name for f in dem_files),
            "dem_tile_bytes": {n: dem_used[n].stat().st_size for n in sorted(dem_used)},
            "dem_tile_sha256": {n: _sha_cached(dem_used[n], cache) for n in sorted(dem_used)},
        },
        # review round-5 P2: byte sizes alone let a same-length swap through;
        # the resume check verifies content hashes.
        "products_sha256": {p: _sha(scene_dir / p) for p in products_bytes},
    }
    # review round-5 P2: publish the completion record atomically, only after
    # every product is on disk.
    tmp = scene_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    os.replace(tmp, scene_dir / "summary.json")
    if not keep_work:
        # review 2026-12-08 P2: one scene leaves ~0.9 GB of Float32 label
        # intermediates plus per-tile AEF warps in the work dir; keep them only
        # on failure (for debugging) or when --keep-work is given.
        shutil.rmtree(work, ignore_errors=True)
    return summary


def _resume_state(
    summary_path: Path,
    scene_dir: Path,
    row: dict,
    *,
    year: int,
    script_sha: str,
    fbp_root: Path,
    tiles_dir: Path,
    dem_dir: Path,
    tile_bounds_fn=None,
    dem_names_fn=None,
    hash_cache: dict | None = None,
) -> tuple[bool, str]:
    """(fresh, reason) describing whether a finished scene can be skipped.

    review round-8 P3: summary.json is untrusted on-disk state. A malformed
    field (e.g. ``dem_tiles_probe: null``) used to raise TypeError out of
    --all and stop every later scene. Any structural/type error now marks
    only this scene stale so the batch re-extracts it and continues.

    The detailed checks live in _resume_checked; see its docstring.
    """
    try:
        return _resume_checked(
            summary_path,
            scene_dir,
            row,
            year=year,
            script_sha=script_sha,
            fbp_root=fbp_root,
            tiles_dir=tiles_dir,
            dem_dir=dem_dir,
            tile_bounds_fn=tile_bounds_fn,
            dem_names_fn=dem_names_fn,
            hash_cache=hash_cache,
        )
    except (OSError, TypeError, ValueError, KeyError, AttributeError, OverflowError) as exc:
        return False, f"summary malformed ({type(exc).__name__}: {exc})"


def _recorded_disk_bytes(summary: dict) -> int:
    """Disk total recorded by a summary; older summaries may omit the field.

    Reading ``summary["disk_bytes"]`` aborted ``--all`` with a KeyError whenever a
    pre-existing summary had been written by an older extractor (2026-12-08 P3).
    """
    return int(summary.get("disk_bytes") or 0)


def _resume_checked(
    summary_path: Path,
    scene_dir: Path,
    row: dict,
    *,
    year: int,
    script_sha: str,
    fbp_root: Path,
    tiles_dir: Path,
    dem_dir: Path,
    tile_bounds_fn=None,
    dem_names_fn=None,
    hash_cache: dict | None = None,
) -> tuple[bool, str]:
    """The detailed resume checks; may raise on a malformed summary.

    review round-5 P1/P2: the check covers per-product byte sizes AND content
    hashes, the image/label/RPC fingerprints, the DEM and AEF directories,
    the split, the year, the extract version and the script fingerprint.
    review round-6 P1: the tile sets are RE-DERIVED for the scene's recorded
    grid - filling in a neighbouring tile after the fact changes what a fresh
    extraction would select, and the old cache must not survive that.
    review round-7 P2: the bootstrap DEM selection is re-derived from the
    recorded probe extent as well, and the union of both selections is
    verified - a tile needed only by the first ortho must not go missing
    silently.
    ``tile_bounds_fn(tiles_dir, zone) -> {name: (w, s, e, n)}`` and
    ``dem_names_fn(srs, te) -> [names]`` are injected so this function stays
    GDAL-free and testable; when either is None that half of the re-derivation
    is skipped. A corrupt summary.json is a stale scene, not a crash.
    """
    try:
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return False, "summary unreadable"
    cache = {} if hash_cache is None else hash_cache
    products = ("aef10.tif", "label10.tif", "coverage.tif", "chips.npz")
    recorded = existing.get("products_bytes", {})
    hashes = existing.get("products_sha256", {})
    for p in products:
        if p not in recorded or p not in hashes:
            return False, f"summary lacks product record {p}"
        f = scene_dir / p
        if not f.is_file() or f.stat().st_size != recorded[p]:
            return False, f"product size mismatch {p}"
        if _sha(f) != hashes[p]:
            return False, f"product content mismatch {p}"
    inputs = existing.get("inputs", {})
    if existing.get("split") != row["split"]:
        return False, "split changed"
    if existing.get("aef_year") != year:
        return False, "year changed"
    if existing.get("extract_version") != EXTRACT_VERSION:
        return False, "extract version changed"
    if existing.get("extract_params_sha") != script_sha:
        return False, "script changed"
    if inputs.get("image_checksum") != row["checksum"]:
        return False, "image checksum changed"
    if inputs.get("tiles_dir") != str(tiles_dir.resolve()):
        return False, "tiles directory changed"
    if inputs.get("dem_dir") != str(dem_dir.resolve()):
        return False, "dem directory changed"
    label = fbp_root / row["label_path"]
    if not label.is_file() or inputs.get("label_sha256") != _sha(label):
        return False, "label changed"
    rpb = fbp_root / "Coordinate_files" / f"{row['sample_id']}.rpb"
    if not rpb.is_file() or inputs.get("rpb_sha256") != _sha(rpb):
        return False, "rpc changed"

    # ---- AEF tiles: re-derive the selection for the recorded grid ---------
    grid = existing.get("grid", {})
    srs = grid.get("srs", "")
    origin = list(grid.get("origin") or [])
    if len(origin) < 2:
        # ``origin: []`` passed the old check and then raised IndexError here.
        return False, "summary grid origin is incomplete"
    te = (
        float(origin[0]),
        float(origin[1]) - 10.0 * int(grid.get("height", 0)),
        float(origin[0]) + 10.0 * int(grid.get("width", 0)),
        float(origin[1]),
    )
    if tile_bounds_fn is not None:
        zone = int(str(srs)[-2:])
        try:
            derived = set(select_tiles(te, tile_bounds_fn(tiles_dir, zone)))
        except RuntimeError:
            return False, "aef tile selection no longer covers the grid"
        if derived != set(inputs.get("source_tiles", [])):
            return False, "aef tile selection changed (tiles added or removed)"
    tile_sha = inputs.get("source_tile_sha256", {})
    for name in inputs.get("source_tiles", []):
        f = tiles_dir / name
        if not f.is_file():
            return False, f"aef tile missing {name}"
        if f.stat().st_size != inputs.get("source_tile_bytes", {}).get(name):
            return False, f"aef tile changed {name}"
        if name not in tile_sha or _sha_cached(f, cache) != tile_sha[name]:
            return False, f"aef tile content mismatch {name}"

    # ---- DEM tiles: re-derive BOTH selections, verify their union ----------
    recorded_final = set(inputs.get("dem_tiles", []))
    if "dem_tiles_probe" not in inputs:
        return False, "summary lacks probe DEM selection"
    recorded_probe = set(inputs["dem_tiles_probe"])
    if dem_names_fn is not None:
        try:
            derived_final = set(dem_names_fn(srs, te))
            probe_te = tuple(float(v) for v in inputs["probe_extent"])
            derived_probe = set(dem_names_fn(srs, probe_te))
        except (KeyError, TypeError, ValueError):
            return False, "probe extent missing or invalid"
        except Exception:  # noqa: BLE001 - a failing derivation is staleness
            return False, "dem tile selection no longer derivable"
        if derived_final != recorded_final:
            return False, "dem tile selection changed (tiles added or removed)"
        if derived_probe != recorded_probe:
            return False, "probe dem tile selection changed (tiles added or removed)"
    dem_sha = inputs.get("dem_tile_sha256", {})
    for name in sorted(recorded_final | recorded_probe):
        f = dem_dir / name
        if not f.is_file():
            return False, f"dem tile missing {name}"
        if f.stat().st_size != inputs.get("dem_tile_bytes", {}).get(name):
            return False, f"dem tile changed {name}"
        if name not in dem_sha or _sha_cached(f, cache) != dem_sha[name]:
            return False, f"dem tile content mismatch {name}"
    return True, "verified"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", help="one scene id (sample_id)")
    ap.add_argument("--all", action="store_true", help="every scene in the manifest, in order")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--fbp-root", type=Path, default=Path("/geodata/Five-Billion-Pixels"))
    ap.add_argument("--tiles", type=Path, required=True, help="local AEF 2017 tile dir")
    ap.add_argument("--dem-dir", type=Path, required=True, help="local Copernicus GLO-30 dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--work", type=Path, default=Path("/tmp/opencode/t8-extract-work"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--keep-work", action="store_true", help="keep per-scene intermediate rasters (debugging)"
    )
    args = ap.parse_args()
    if not args.scene and not args.all:
        ap.error("give --scene or --all")
    # review 2026-12-08 round 4 P1: a work root equal to the output root makes
    # the per-scene work dir BE the product dir; the success cleanup would
    # then delete the freshly written products.
    if args.work.resolve() == args.out.resolve():
        ap.error("--work must be a different directory from --out")

    rows = {}
    with args.manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[row["sample_id"]] = row
    scenes = [args.scene] if args.scene else sorted(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)

    def tile_bounds_fn(tiles_dir: Path, zone: int) -> dict:
        """Bounds of the zone's local AEF tiles (south-up normalised)."""
        import rasterio

        bounds = {}
        for f in sorted(Path(tiles_dir).glob(f"{zone:02d}N_*.tiff")):
            with rasterio.open(f) as ds:
                b = ds.bounds
                bounds[f.name] = (
                    b.left,
                    min(b.bottom, b.top),
                    b.right,
                    max(b.bottom, b.top),
                )
        return bounds

    def dem_names_fn(srs: str, te) -> list[str]:
        """The DEM tile names covering the scene extent (+margin), mirroring
        the selection in extract_scene."""
        from rasterio.warp import transform_bounds

        b = transform_bounds(srs, "EPSG:4326", *te, densify_pts=21)
        names = set()
        lat_lo = math.floor(b[1] - DEM_MARGIN_DEG)
        lat_hi = math.floor(b[3] + DEM_MARGIN_DEG) + 1
        lon_lo = math.floor(b[0] - DEM_MARGIN_DEG)
        lon_hi = math.floor(b[2] + DEM_MARGIN_DEG) + 1
        for la in range(lat_lo, lat_hi):
            for lo in range(lon_lo, lon_hi):
                code = (
                    f"N{abs(la):02d}_00_E{abs(lo):03d}_00"
                    if la >= 0
                    else f"S{abs(la):02d}_00_W{abs(lo):03d}_00"
                )
                # full file names, matching what extract_scene records
                names.add(f"Copernicus_DSM_COG_10_{code}_DEM.tif")
        return sorted(names)

    run_hash_cache: dict = {}
    fingerprint = _extract_fingerprint()

    done = skipped = 0
    total_disk = 0
    records = []
    for scene in scenes:
        summary_path = args.out / scene / "summary.json"
        if summary_path.exists() and not args.force:
            fresh, why = _resume_state(
                summary_path,
                args.out / scene,
                rows[scene],
                year=args.year,
                script_sha=fingerprint,
                fbp_root=args.fbp_root,
                tiles_dir=args.tiles,
                dem_dir=args.dem_dir,
                tile_bounds_fn=tile_bounds_fn,
                dem_names_fn=dem_names_fn,
                hash_cache=run_hash_cache,
            )
            if fresh:
                existing = json.loads(summary_path.read_text(encoding="utf-8"))
                print(f"skip {scene} (summary matches, {why})")
                # An older summary could miss ``disk_bytes``; that used to raise
                # KeyError here and abort ``--all`` after the expensive extraction.
                total_disk += _recorded_disk_bytes(existing)
                records.append(existing)
                skipped += 1
                continue
            print(f"stale {scene}: re-extracting ({why})", flush=True)
        print(f"extract {scene} ({rows[scene]['split']}) ...", flush=True)
        summary = extract_scene(
            scene,
            manifest_row=rows[scene],
            fbp_root=args.fbp_root,
            tiles=args.tiles,
            dem_dir=args.dem_dir,
            out=args.out,
            year=args.year,
            work_root=args.work,
            force=args.force,
            keep_work=args.keep_work,
            hash_cache=run_hash_cache,
        )
        total_disk += summary["disk_bytes"]
        records.append(summary)
        done += 1
        off = summary["offset"]
        print(
            f"  grid {summary['grid']['width']}x{summary['grid']['height']}, "
            f"aef {summary['raw_bytes'] / 1e9:.2f} GB raw, "
            f"disk {summary['disk_bytes'] / 1e9:.2f} GB, "
            f"offset ({off['dc']},{off['dr']}) margin {off['margin']} "
            f"corrected={off['corrected']}"
        )
    rollup = {
        "scenes": len(records),
        "done": done,
        "skipped": skipped,
        "total_disk_bytes": total_disk,
        "total_disk_gb": round(total_disk / 1e9, 1),
        "corrected": sum(1 for r in records if (r.get("offset") or {}).get("corrected")),
    }
    (args.out / "extract_rollup.json").write_text(json.dumps(rollup, indent=1), encoding="utf-8")
    print(f"rollup: {rollup}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

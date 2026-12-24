#!/usr/bin/env python3
"""Extract annual AEF grids for the T15 b3 scenes.

The T8 AEF tile store only covers UTM 44-46N, while b3 is 47-52N. This samples
the official AEF COGs (via /vsicurl) onto a UTM grid covering each raw b3
scene, and writes ``<out>/<scene>.npz`` with the decoded float features, the
grid origin and the CRS. It is resumable: an existing scene with the same year
is skipped. ``--cell-size 10`` reads full resolution; larger cells read the COG
overviews, which is the practical route for the requester-pays 2025 COGs.

Run in a worker environment with pyarrow + rasterio:

    PYTHONPATH=src GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR VSI_CACHE=TRUE \
        workers/prithvi/.venv/bin/python scripts/t15_aef_extract.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
from rasterio.warp import transform as warp_transform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rs_backbone_eval.data.aef_index import official_slice  # noqa: E402

PARQUET = Path("/geodata/rs-eval/data/derived/aef/aef_index.parquet")
NODATA = -128


def zone_of(lon: float) -> int:
    return int((lon + 180.0) // 6.0) + 1


def open_location(path: str) -> str:
    """Local paths open directly; http(s)/gs goes through the curl VSI handler."""
    url = path.replace("gs://", "https://storage.googleapis.com/")
    return f"/vsicurl/{url}" if url.startswith(("http://", "https://")) else url


def intersecting_entries(
    index: dict, west: float, south: float, east: float, north: float
) -> list[dict]:
    """Every COG whose UTM bounds intersect the requested bbox (mosaic set)."""
    out = []
    for entry in index.get("entries", []):
        left, bottom, right, top = entry["bounds"]
        if left < east and right > west and bottom < north and top > south:
            out.append(entry)
    return out


# Bump when the pixel pipeline changes (overview serving, coverage reporting,
# mosaic/NoData rules, version 3: multi-COG mosaic + no clamping; version 4:
# 10 m samples CELL CENTRES (review P1 2026-12-23), not grid corners, so a
# north-up COG no longer puts NoData in the south row and shifts every
# following row by one cell).
# A sidecar without a matching version/cell is recomputed, so an old cache can
# never be reused silently after a sampling change.
EXTRACTION_VERSION = 4


def sidecar_is_reusable(meta_path: Path, year: int, cell: float) -> bool:
    """True only when the cached grid matches year, resolution and version."""
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(meta, dict):
        return False
    try:
        cached_cell = float(meta.get("cell"))
    except (TypeError, ValueError):
        return False
    return (
        meta.get("version") == EXTRACTION_VERSION
        and meta.get("year") == year
        and cached_cell == float(cell)
    )


def read_aef_overview(
    cog_path: str | list[str],
    e0: float,
    n0: float,
    e1: float,
    n1: float,
    cell: float,
) -> tuple[np.ndarray, float, float, float]:
    """Read a coarse AEF mosaic through the COG overviews.

    ``cog_path`` may be a list of COGs: every COG intersecting the requested
    bbox is read and mosaicked into one destination grid, with NoData outside
    the union (review 2026-12-15 P1: a single COG left adjacent coverage blank
    or was filled from the wrong side). Returns ``[64, h, w]`` south-up
    features, effective cell sizes and coverage over the requested bbox.
    """
    paths = [cog_path] if isinstance(cog_path, str) else list(cog_path)
    width = max(1, round((e1 - e0) / cell))
    height = max(1, round((n1 - n0) / cell))
    # Destination is the full requested bbox, south-up. Anything outside every
    # COG stays NoData instead of being stretched from edge pixels.
    destination = np.full((64, height, width), NODATA, dtype=np.int8)
    dst_transform = Affine(cell, 0.0, e0, 0.0, cell, n0)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", VSI_CACHE="TRUE"):
        for path in paths:
            with rasterio.open(open_location(path)) as dataset:
                rows, cols = rasterio.transform.rowcol(
                    dataset.transform, [e0, e1, e0, e1], [n0, n0, n1, n1]
                )
                row0 = max(0, int(min(rows)))
                row1 = min(dataset.height, int(max(rows)) + 1)
                col0 = max(0, int(min(cols)))
                col1 = min(dataset.width, int(max(cols)) + 1)
                if row1 <= row0 or col1 <= col0:
                    continue
                window = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
                # Serve the request from the COG overviews instead of the
                # full-resolution window (review 2026-12-15 P2): reading with
                # an out_shape decimated by the overview factor makes GDAL pick
                # the overview level, so a 20 m request does not pay for 10 m.
                native = abs(dataset.transform.a) or cell
                factor = max(1.0, cell / float(native))
                out_h = max(1, int(round((row1 - row0) / factor)))
                out_w = max(1, int(round((col1 - col0) / factor)))
                block = dataset.read(
                    window=window,
                    out_shape=(64, out_h, out_w),
                    resampling=Resampling.nearest,
                )
                src = dataset.window_transform(window)
                src_transform = Affine(
                    src.a * ((col1 - col0) / out_w),
                    src.b,
                    src.c,
                    src.d,
                    src.e * ((row1 - row0) / out_h),
                    src.f,
                )
                tile = np.full((64, height, width), NODATA, dtype=np.int8)
                reproject(
                    source=block,
                    destination=tile,
                    src_transform=src_transform,
                    src_crs=dataset.crs,
                    dst_transform=dst_transform,
                    dst_crs=dataset.crs,
                    src_nodata=NODATA,
                    dst_nodata=NODATA,
                    resampling=Resampling.nearest,
                    init_dest_nodata=True,
                )
                valid = tile != NODATA
                # Keep already-mosaicked cells where the new COG has NoData.
                destination[valid] = tile[valid]
    # Decode exactly like read_aef_window: -128 means no-data, then
    # sign(q)*(|q|/127.5)^2. Destination row 0 is south, matching storage.
    codes = destination.astype(np.float32)
    valid = (destination != NODATA).all(axis=0)
    # Coverage over the *requested* bbox, not the covered window: a
    # cross-boundary scene must report < 1.0 (review 2026-12-15 P2).
    coverage = float(valid.mean())
    features = np.sign(codes) * (np.abs(codes) / 127.5) ** 2
    features *= valid[None]
    return (
        features.astype(np.float16),
        (e1 - e0) / width,
        (n1 - n0) / height,
        coverage,
    )


def read_aef_points(
    cog_paths: str | list[str], xs: np.ndarray, ys: np.ndarray
) -> tuple[np.ndarray, float]:
    """Nearest AEF cell for every point, mosaicking COGs and keeping NoData.

    Points outside every COG (or on a -128 cell) get zero features and are
    excluded from the returned coverage. The old ``read_aef_window`` clipped
    out-of-COG rows/cols to the edge, silently painting edge features outside
    the COG and reporting 100% coverage (review 2026-12-15 P1).
    """
    paths = [cog_paths] if isinstance(cog_paths, str) else list(cog_paths)
    xs = np.asarray(xs, dtype=np.float64).ravel()
    ys = np.asarray(ys, dtype=np.float64).ravel()
    out = np.zeros((64, xs.size), dtype=np.float16)
    covered = np.zeros(xs.size, dtype=bool)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", VSI_CACHE="TRUE"):
        for path in paths:
            with rasterio.open(open_location(path)) as dataset:
                rows, cols = rasterio.transform.rowcol(dataset.transform, xs, ys)
                rows = np.asarray(rows)
                cols = np.asarray(cols)
                inside = (
                    (rows >= 0) & (rows < dataset.height) & (cols >= 0) & (cols < dataset.width)
                )
                if not inside.any():
                    continue
                r_in = rows[inside]
                c_in = cols[inside]
                row0, row1 = int(r_in.min()), int(r_in.max()) + 1
                col0, col1 = int(c_in.min()), int(c_in.max()) + 1
                window = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
                block = dataset.read(window=window).astype(np.int16)
                flipped = bool(dataset.transform.e > 0)
                if flipped:
                    block = block[:, ::-1, :]
                    r_in = block.shape[1] - 1 - (r_in - row0)
                else:
                    r_in = r_in - row0
                c_in = c_in - col0
                sampled = block[:, r_in, c_in]
                ok = (sampled != NODATA).all(axis=0)
                if not ok.any():
                    continue
                values = sampled[:, ok].astype(np.float32)
                values = np.sign(values) * (np.abs(values) / 127.5) ** 2
                idx = np.flatnonzero(inside)[ok]
                out[:, idx] = values.astype(np.float16)
                covered[idx] = True
    return out, float(covered.mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=Path, default=Path("/geodata/cd_dataset/raw/scenes.json"))
    ap.add_argument("--raw", type=Path, default=Path("/geodata/cd_dataset/raw"))
    ap.add_argument("--out", type=Path, default=Path("/home/yzhong/rs-eval-cache/t15-aef2017"))
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument(
        "--cell-size",
        type=float,
        default=10.0,
        help="10 m uses full resolution; >10 m reads COG overviews (2025)",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = [r for r in json.loads(args.scenes.read_text(encoding="utf-8")) if r["batch"] == "b3"]
    if args.limit:
        scenes = scenes[: args.limit]

    cache: dict[str, dict] = {}
    lock = threading.Lock()

    def process(scene: dict) -> dict:
        name = scene["scene"]
        target = args.out / f"{name}.npz"
        meta_path = args.out / f"{name}.json"
        cell = float(args.cell_size)
        if target.exists() and sidecar_is_reusable(meta_path, args.year, cell):
            return {"scene": name, "skipped": "exists"}
        started = time.time()
        image_path = args.raw / scene["A"]
        with rasterio.open(image_path) as image:
            if image.crs is None:
                return {"scene": name, "skipped": "no CRS"}
            b = image.bounds
            xs = np.array([b.left, b.right, b.left, b.right, (b.left + b.right) / 2])
            ys = np.array([b.top, b.top, b.bottom, b.bottom, (b.top + b.bottom) / 2])
            lon, lat = warp_transform(image.crs, "EPSG:4326", xs, ys)
        zone = zone_of(float(np.mean(lon)))
        epsg = f"EPSG:{32600 + zone}"
        east, north = warp_transform("EPSG:4326", epsg, lon, lat)
        e0 = float(np.floor(np.min(east) / cell) * cell)
        n0 = float(np.floor(np.min(north) / cell) * cell)
        e1 = float(np.ceil(np.max(east) / cell) * cell)
        n1 = float(np.ceil(np.max(north) / cell) * cell)
        zone_name = f"{zone}N"
        with lock:
            index = cache.get(zone_name)
        if index is None:
            index = official_slice(PARQUET, args.year, zone_name)
            with lock:
                cache[zone_name] = index
        entries = intersecting_entries(index, e0, n0, e1, n1)
        if not entries:
            return {"scene": name, "skipped": "no AEF tile"}
        paths = [entry["path"] for entry in entries]
        t = time.time()
        if cell <= 10:
            # Sample CELL CENTRES (east0+(i+0.5)*cell) and produce exactly
            # round((e1-e0)/cell) x round((n1-n0)/cell) cells, south-up rows.
            # The old corner grid (arange(e0, e1+cell)) sampled cell corners
            # and added an extra row/col; with a north-up COG the south row
            # landed one pixel outside and every later row was off by one
            # (review P1 2026-12-23).
            grid_w = max(1, round((e1 - e0) / cell))
            grid_h = max(1, round((n1 - n0) / cell))
            xs = e0 + (np.arange(grid_w, dtype=np.float64) + 0.5) * cell
            ys = n0 + (np.arange(grid_h, dtype=np.float64) + 0.5) * cell
            grid_x, grid_y = np.meshgrid(xs, ys)
            features, coverage = read_aef_points(paths, grid_x.ravel(), grid_y.ravel())
            h, w = grid_h, grid_w
            codes = features.reshape(64, h, w)
            cell_x, cell_y = cell, cell
            aef_meta = {"valid_share": coverage}
        else:
            codes, cell_x, cell_y, coverage = read_aef_overview(paths, e0, n0, e1, n1, cell)
            h, w = codes.shape[1:]
            aef_meta = {"valid_share": coverage}
        np.savez_compressed(
            target,
            features=codes,
            east0=e0,
            north0=n0,
            cell=cell,
            cell_x=cell_x,
            cell_y=cell_y,
            crs=epsg,
            scene=name,
        )
        report = {
            "scene": name,
            "year": args.year,
            "version": EXTRACTION_VERSION,
            "cell": cell,
            "zone": zone_name,
            "grid": [h, w],
            "east0": e0,
            "north0": n0,
            "cog": paths[0],
            "cogs": paths,
            "valid_share": aef_meta.get("valid_share"),
            "seconds": round(time.time() - started, 1),
            "read_seconds": round(time.time() - t, 1),
            "bytes": target.stat().st_size,
        }
        meta_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        return report

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, scene): scene for scene in scenes}
        for future in as_completed(futures):
            report = future.result()
            results.append(report)
            print(
                json.dumps(
                    {
                        k: report.get(k)
                        for k in ("scene", "grid", "valid_share", "seconds", "skipped")
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    (args.out / "rollup.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"done {len(results)} scenes -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

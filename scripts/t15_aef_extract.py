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
from aef_extract import read_aef_window  # noqa: E402

from rs_backbone_eval.data.aef_index import find_cog, official_slice  # noqa: E402

PARQUET = Path("/geodata/rs-eval/data/derived/aef/aef_index.parquet")


def zone_of(lon: float) -> int:
    return int((lon + 180.0) // 6.0) + 1


# Bump when the pixel pipeline changes (overview serving, coverage reporting).
# A sidecar without a matching version/cell is recomputed, so a 20 m -> 40 m
# rerun in the same directory can never reuse the old grid silently.
EXTRACTION_VERSION = 2


def sidecar_is_reusable(meta_path: Path, year: int, cell: float) -> bool:
    """True only when the cached grid matches year, resolution and version."""
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(meta, dict):
        return False
    return (
        meta.get("version") == EXTRACTION_VERSION
        and meta.get("year") == year
        and float(meta.get("cell") or -1.0) == float(cell)
    )


def read_aef_overview(
    cog_path: str, e0: float, n0: float, e1: float, n1: float, cell: float
) -> tuple[np.ndarray, float, float]:
    """Read a coarse AEF grid through the COG overviews.

    The 2025 COGs are requester-pays and full-resolution range reads are far
    too slow for a scene; a 40 m overview read is a few seconds. Returns
    ``[64, h, w]`` south-up features plus the effective cell sizes.
    """
    url = cog_path.replace("gs://", "https://storage.googleapis.com/")
    # Local paths (tests, offline copies) open directly; only http(s) goes
    # through the curl VSI handler.
    location = f"/vsicurl/{url}" if url.startswith(("http://", "https://")) else url
    width = max(1, round((e1 - e0) / cell))
    height = max(1, round((n1 - n0) / cell))
    # Destination is the full requested bbox, south-up. Anything outside the
    # COG (or its clipped window) stays NoData instead of being stretched from
    # the edge pixels (review 2026-12-14 P1).
    destination = np.full((64, height, width), -128, dtype=np.int8)
    dst_transform = Affine(cell, 0.0, e0, 0.0, cell, n0)
    with (
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", VSI_CACHE="TRUE"),
        rasterio.open(location) as dataset,
    ):
        rows, cols = rasterio.transform.rowcol(
            dataset.transform, [e0, e1, e0, e1], [n0, n0, n1, n1]
        )
        row0 = max(0, int(min(rows)))
        row1 = min(dataset.height, int(max(rows)) + 1)
        col0 = max(0, int(min(cols)))
        col1 = min(dataset.width, int(max(cols)) + 1)
        if row1 > row0 and col1 > col0:
            window = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
            # Serve the request from the COG overviews instead of the
            # full-resolution window (review 2026-12-15 P2): reading with an
            # out_shape decimated by the overview factor makes GDAL pick the
            # overview level, so a 20 m request does not pay for 10 m bytes.
            native = abs(dataset.transform.a) or cell
            factor = max(1.0, cell / float(native))
            out_h = max(1, int(round((row1 - row0) / factor)))
            out_w = max(1, int(round((col1 - col0) / factor)))
            block = dataset.read(
                window=window,
                out_shape=(64, out_h, out_w),
                resampling=Resampling.nearest,
            )
            # The buffer still covers exactly the window extent; only the
            # pixel size is scaled, so no stretching is introduced.
            src = dataset.window_transform(window)
            src_transform = Affine(
                src.a * ((col1 - col0) / out_w),
                src.b,
                src.c,
                src.d,
                src.e * ((row1 - row0) / out_h),
                src.f,
            )
            reproject(
                source=block,
                destination=destination,
                src_transform=src_transform,
                src_crs=dataset.crs,
                dst_transform=dst_transform,
                dst_crs=dataset.crs,
                src_nodata=-128,
                dst_nodata=-128,
                resampling=Resampling.nearest,
            )
    # Decode exactly like read_aef_window: -128 means no-data, then
    # sign(q)*(|q|/127.5)^2. Destination row 0 is south, matching storage.
    codes = destination.astype(np.float32)
    valid = (destination != -128).all(axis=0)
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
        if target.exists() and sidecar_is_reusable(meta_path, args.year, args.cell):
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
        cell = float(args.cell_size)
        e0 = float(np.floor(np.min(east) / cell) * cell)
        n0 = float(np.floor(np.min(north) / cell) * cell)
        e1 = float(np.ceil(np.max(east) / cell) * cell)
        n1 = float(np.ceil(np.max(north) / cell) * cell)
        xs = np.arange(e0, e1 + cell, cell, dtype=np.float64)
        ys = np.arange(n0, n1 + cell, cell, dtype=np.float64)
        grid_x, grid_y = np.meshgrid(xs, ys)
        zone_name = f"{zone}N"
        with lock:
            index = cache.get(zone_name)
        if index is None:
            index = official_slice(PARQUET, args.year, zone_name)
            with lock:
                cache[zone_name] = index
        entry = find_cog(index, float(np.mean(xs)), float(np.mean(ys)))
        if entry is None:
            return {"scene": name, "skipped": "no AEF tile"}
        t = time.time()
        if cell <= 10:
            features, aef_meta = read_aef_window(entry["path"], grid_x.ravel(), grid_y.ravel())
            h, w = len(ys), len(xs)
            # read_aef_window already returns decoded float features (not int8 codes).
            codes = features.reshape(64, h, w).astype(np.float16)
            cell_x, cell_y = cell, cell
        else:
            codes, cell_x, cell_y, coverage = read_aef_overview(entry["path"], e0, n0, e1, n1, cell)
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
            "cog": entry["path"],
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

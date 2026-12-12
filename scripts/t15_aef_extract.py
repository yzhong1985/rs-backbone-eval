#!/usr/bin/env python3
"""Extract 2017 AEF 10 m grids for the T15 b3 scenes.

The T8 AEF tile store only covers UTM 44-46N, while b3 is 47-52N. This samples
the official 2017 AEF COGs (via /vsicurl) onto a 10 m UTM grid covering each
raw b3 scene, and writes ``<out>/<scene>.npz`` with the decoded float features,
the grid origin and the CRS. It is resumable: an existing scene with the same
year is skipped.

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
from rasterio.warp import transform as warp_transform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aef_extract import read_aef_window  # noqa: E402

from rs_backbone_eval.data.aef_index import find_cog, official_slice  # noqa: E402

PARQUET = Path("/geodata/rs-eval/data/derived/aef/aef_index.parquet")


def zone_of(lon: float) -> int:
    return int((lon + 180.0) // 6.0) + 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=Path, default=Path("/geodata/cd_dataset/raw/scenes.json"))
    ap.add_argument("--raw", type=Path, default=Path("/geodata/cd_dataset/raw"))
    ap.add_argument("--out", type=Path, default=Path("/home/yzhong/rs-eval-cache/t15-aef2017"))
    ap.add_argument("--year", type=int, default=2017)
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
        if target.exists() and meta_path.exists():
            try:
                if json.loads(meta_path.read_text())["year"] == args.year:
                    return {"scene": name, "skipped": "exists"}
            except Exception:
                pass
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
        e0 = float(np.floor(np.min(east) / 10) * 10)
        n0 = float(np.floor(np.min(north) / 10) * 10)
        e1 = float(np.ceil(np.max(east) / 10) * 10)
        n1 = float(np.ceil(np.max(north) / 10) * 10)
        xs = np.arange(e0, e1 + 10, 10, dtype=np.float64)
        ys = np.arange(n0, n1 + 10, 10, dtype=np.float64)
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
        features, aef_meta = read_aef_window(entry["path"], grid_x.ravel(), grid_y.ravel())
        h, w = len(ys), len(xs)
        # read_aef_window already returns decoded float features (not int8 codes).
        codes = features.reshape(64, h, w).astype(np.float16)
        np.savez_compressed(
            target,
            features=codes,
            east0=e0,
            north0=n0,
            cell=10.0,
            crs=epsg,
            scene=name,
        )
        report = {
            "scene": name,
            "year": args.year,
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

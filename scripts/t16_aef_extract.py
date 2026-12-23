#!/usr/bin/env python3
"""Extract AEF 2017 embeddings onto the T16 (Hebei forestry) tile grids.

Every T16 tile is 1024x1024 in EPSG:4326; we sample the 64 AEF channels on a
fixed ``64 x 64`` grid of cell centres covering the tile and write one compact
``<sample_id>.npz`` per tile under ``data_root/derived/t16-aef<year>/``:

    codes        int8 [64, 64, 64]   raw AEF codes (-128 = NoData), north-up
    valid_share  float32             share of cells with all 64 bands valid
    year         int16
    aef_size     int16

AEF is stored in 10 m UTM zone 50N COGs (south-up); the local COGs are read
with nearest sampling at the projected cell centres.  AEF 2017 is the T8
teacher year; T16 has no acquisition dates, so the temporal mismatch caveat is
the same as T8/T15.

Run in a worker environment with rasterio (the LIM or Prithvi venv)::

    workers/prithvi/.venv/bin/python scripts/t16_aef_extract.py \\
        --tiles /home/yzhong/rs-eval-cache/t16-aef2017/tiles
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

AEF_DIM = 64
AEF_SIZE = 64
AEF_CRS = "EPSG:32650"
NODATA = -128
DEFAULT_DATA_ROOT = Path("/geodata/rs-eval/data")
DEFAULT_MANIFEST = Path(
    "/geodata/rs-eval/data/manifests/T16/"
    "4f57240654542020051eb4254a6fe4e426e9e45f6f15b55c2fe69bda46fc51ed.jsonl"
)

_WORKER: dict = {}
_DS: dict[str, rasterio.DatasetReader] = {}


def _dataset(path: str) -> rasterio.DatasetReader:
    ds = _DS.get(path)
    if ds is None:
        ds = rasterio.open(path)
        _DS[path] = ds
    return ds


def _init_worker(cogs: list[dict], out_dir: str, year: int, aef_size: int, force: bool) -> None:
    _WORKER.update(
        {"cogs": cogs, "out_dir": out_dir, "year": year, "aef_size": aef_size, "force": force}
    )


def _cog_info(path: Path) -> dict:
    with rasterio.open(path) as ds:
        if str(ds.crs) != AEF_CRS:
            raise ValueError(f"{path}: expected {AEF_CRS}, got {ds.crs}")
        if ds.count != AEF_DIM:
            raise ValueError(f"{path}: expected {AEF_DIM} bands, got {ds.count}")
        t = ds.transform
        xs = [t.c, t.c + t.a * ds.width]
        ys = [t.f, t.f + t.e * ds.height]
        return {
            "path": str(path),
            "width": ds.width,
            "height": ds.height,
            "x0": t.c,
            "y0": t.f,
            "dx": t.a,
            "dy": t.e,
            "left": min(xs),
            "right": max(xs),
            "bottom": min(ys),
            "top": max(ys),
        }


def _extract_one(row: dict) -> dict:
    cogs = _WORKER["cogs"]
    out_dir = Path(_WORKER["out_dir"])
    year = int(_WORKER["year"])
    aef_size = int(_WORKER["aef_size"])
    sample_id = row["sample_id"]
    out_path = out_dir / f"{sample_id}.npz"
    if out_path.is_file() and not _WORKER.get("force"):
        return {"sample_id": sample_id, "skipped": True, "bytes": out_path.stat().st_size}

    a, b, c, d, e, f = (float(v) for v in row["transform"])
    width = int(row["window"][2])
    height = int(row["window"][3])
    cols = (np.arange(aef_size) + 0.5) * (width / aef_size)
    rows = (np.arange(aef_size) + 0.5) * (height / aef_size)
    col_grid, row_grid = np.meshgrid(cols, rows)
    lon = c + a * col_grid + b * row_grid
    lat = f + d * col_grid + e * row_grid
    east, north = warp_transform("EPSG:4326", AEF_CRS, lon.ravel().tolist(), lat.ravel().tolist())
    east = np.asarray(east, dtype=np.float64)
    north = np.asarray(north, dtype=np.float64)

    codes = np.full((AEF_DIM, aef_size * aef_size), NODATA, dtype=np.int8)
    assigned = np.zeros(east.size, dtype=bool)
    for cog in cogs:
        inside = (
            (~assigned)
            & (east >= cog["left"])
            & (east < cog["right"])
            & (north >= cog["bottom"])
            & (north < cog["top"])
        )
        if not inside.any():
            continue
        idx = np.flatnonzero(inside)
        ex, ny = east[idx], north[idx]
        col = np.floor((ex - cog["x0"]) / cog["dx"]).astype(np.int64)
        row_px = np.floor((ny - cog["y0"]) / cog["dy"]).astype(np.int64)
        keep = (col >= 0) & (col < cog["width"]) & (row_px >= 0) & (row_px < cog["height"])
        if not keep.any():
            continue
        idx, col, row_px = idx[keep], col[keep], row_px[keep]
        c0, c1 = int(col.min()), int(col.max()) + 1
        r0, r1 = int(row_px.min()), int(row_px.max()) + 1
        ds = _dataset(cog["path"])
        block = ds.read(window=Window(c0, r0, c1 - c0, r1 - r0))
        if block.shape[0] != AEF_DIM:
            raise ValueError(f"{cog['path']}: expected {AEF_DIM} bands, got {block.shape}")
        codes[:, idx] = block[:, row_px - r0, col - c0]
        assigned[idx] = True

    codes = codes.reshape(AEF_DIM, aef_size, aef_size)
    valid_share = float((codes != NODATA).all(axis=0).mean())
    np.savez_compressed(
        out_path,
        codes=codes,
        valid_share=np.float32(valid_share),
        year=np.int16(year),
        aef_size=np.int16(aef_size),
    )
    return {"sample_id": sample_id, "valid_share": valid_share, "bytes": out_path.stat().st_size}


def _load_manifest(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("task_id") == "T16":
                rows.append(row)
    if not rows:
        raise SystemExit(f"no T16 rows in {path}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--tiles", type=Path, default=Path("/home/yzhong/rs-eval-cache/t16-aef2017/tiles")
    )
    parser.add_argument("--year", type=int, default=2017)
    parser.add_argument("--aef-size", type=int, default=AEF_SIZE)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cogs = [_cog_info(p) for p in sorted(args.tiles.glob("*.tiff"))]
    if not cogs:
        raise SystemExit(f"no AEF COGs under {args.tiles}")
    out_dir = args.data_root / "derived" / f"t16-aef{args.year}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_manifest(args.manifest)
    if args.limit:
        rows = rows[: args.limit]
    started = time.time()
    results: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(cogs, str(out_dir), args.year, args.aef_size, args.force),
    ) as pool:
        for i, result in enumerate(pool.map(_extract_one, rows, chunksize=16), 1):
            results.append(result)
            if i % 500 == 0 or i == len(rows):
                done = sum(1 for r in results if not r.get("skipped"))
                print(
                    f"{i}/{len(rows)} tiles ({done} new) {time.time() - started:.1f}s", flush=True
                )
    shares = [r["valid_share"] for r in results if "valid_share" in r]
    summary = {
        "task_id": "T16",
        "year": args.year,
        "aef_size": args.aef_size,
        "aef_crs": AEF_CRS,
        "manifest": str(args.manifest),
        "tiles": len(results),
        "new_tiles": sum(1 for r in results if not r.get("skipped")),
        "source_cogs": [c["path"] for c in cogs],
        "valid_share_min": min(shares) if shares else None,
        "valid_share_mean": float(np.mean(shares)) if shares else None,
        "valid_share_p10": float(np.percentile(shares, 10)) if shares else None,
        "total_bytes": sum(r["bytes"] for r in results),
        "seconds": round(time.time() - started, 1),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

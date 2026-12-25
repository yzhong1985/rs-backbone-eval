#!/usr/bin/env python3
"""Extract AEF annual embeddings onto the T16 (Hebei forestry) tile grids.

Every T16 tile is 1024x1024 in EPSG:4326; we sample the 64 AEF channels on a
fixed ``64 x 64`` grid of cell centres covering the tile and write one compact
``<sample_id>.npz`` per tile under ``data_root/derived/t16-aef<year>/``:

    codes        int8 [64, 64, 64]   raw AEF codes (-128 = NoData), north-up
    valid_share  float32             share of cells with all 64 bands valid
    year         int16
    aef_size     int16
    cog_ids      str                  source COG path:size:mtime identities
    transform    float64[6]           tile affine the grid was sampled on
    window       int64[4]             tile pixel window the grid covers

AEF is stored in 10 m UTM COGs (south-up, per-zone CRS in the path, e.g.
``49N`` / ``50N``); the local COGs are read with nearest sampling at the
projected cell centres, each COG in its own CRS.  NoData read from one COG
does not claim a cell: a later overlapping COG can still fill it (review P2
2026-12-23).  An existing ``.npz`` is only reused when its recorded source
COG set, year, size and tile transform match the current request (review P2
2026-12-23: stale caches must not shadow a changed source).

T16 imagery is from 2024 (confirmed by the data provider), so the default
teacher year here is 2024 — temporally matched, not a mismatch diagnostic.

Run in a worker environment with rasterio (the LIM or Prithvi venv)::

    workers/prithvi/.venv/bin/python scripts/t16_aef_extract.py \\
        --tiles /home/yzhong/rs-eval-cache/t16-aef2024/tiles
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rs_backbone_eval.t16_aef import (  # noqa: E402
    AEF_DIM,
    AEF_GRID_FIXED64,
    AEF_GRIDS,
    AEF_SIZE,
    NODATA,
    grid_identity_matches,
    native10m_grid_shape,
    source_path_years,
)

DEFAULT_DATA_ROOT = Path("/geodata/rs-eval/data")
DEFAULT_MANIFEST = Path(
    "/geodata/rs-eval/data/manifests/T16/"
    "4f57240654542020051eb4254a6fe4e426e9e45f6f15b55c2fe69bda46fc51ed.jsonl"
)
DEFAULT_TILES = Path("/home/yzhong/rs-eval-cache/t16-aef2024/tiles")
DEFAULT_YEAR = 2024
DEFAULT_GRID = AEF_GRID_FIXED64


def aef_dir_name(year: int, grid_mode: str = DEFAULT_GRID) -> str:
    if grid_mode == AEF_GRID_FIXED64:
        return f"t16-aef{year}"
    return f"t16-aef{year}-{grid_mode}"


def _validate_source_year(tiles: Path, year: int, source_year: int | None) -> None:
    """Refuse to label a source tile set with a year it cannot attest to.

    The downloaded COGs carry no year header; their local cache directory
    (``.../t16-aef<year>/tiles``) does.  Review 2026-12-24: ``--year`` used to
    overwrite the metadata year regardless of the source provenance.
    """
    y = int(year)
    if not 2017 <= y <= 2025:
        raise SystemExit(f"AEF year {y} outside the 2017..2025 product range")
    if source_year is not None and int(source_year) != y:
        raise SystemExit(f"--source-year {source_year} disagrees with --year {y}")
    markers: set[int] = set()
    for part in Path(tiles).parts:
        match = re.fullmatch(r"t16-aef(20\d{2})", part)
        if match:
            markers.add(int(match.group(1)))
    if markers and y not in markers:
        raise SystemExit(
            f"tiles {tiles} belong to AEF year(s) {sorted(markers)}, not requested year {y}"
        )
    if not markers and source_year is None:
        raise SystemExit(
            f"cannot verify AEF source year for tiles {tiles}: use a t16-aef<year>/tiles "
            "path or pass --source-year <year>"
        )
    # A logical t16-aef2024 directory may still contain symlinks to 2017
    # COGs.  The resolved identity (which the extractor records in
    # ``source_cog_ids`` / tile ``cog_ids``) is part of provenance too, so
    # reject a conflict instead of attesting the logical path alone
    # (review 2026-12-25 P2).
    for path in sorted(Path(tiles).glob("*.tiff")):
        resolved_years = source_path_years(str(path.resolve()))
        if resolved_years and resolved_years != {y}:
            raise SystemExit(
                f"source COG {path} resolves to AEF year(s) {sorted(resolved_years)}, "
                f"not requested year {y}"
            )


_WORKER: dict = {}
_DS: dict[str, rasterio.DatasetReader] = {}


def _dataset(path: str) -> rasterio.DatasetReader:
    ds = _DS.get(path)
    if ds is None:
        ds = rasterio.open(path)
        _DS[path] = ds
    return ds


def _init_worker(
    cogs: list[dict],
    out_dir: str,
    year: int,
    aef_size: int,
    force: bool,
    grid_mode: str = DEFAULT_GRID,
) -> None:
    _WORKER.update(
        {
            "cogs": cogs,
            "out_dir": out_dir,
            "year": year,
            "aef_size": aef_size,
            "force": force,
            "grid_mode": grid_mode,
        }
    )


def _cog_info(path: Path) -> dict:
    stat = path.stat()
    with rasterio.open(path) as ds:
        if ds.crs is None:
            raise ValueError(f"{path}: COG has no CRS; UTM zone must be in the path")
        if ds.count != AEF_DIM:
            raise ValueError(f"{path}: expected {AEF_DIM} bands, got {ds.count}")
        t = ds.transform
        xs = [t.c, t.c + t.a * ds.width]
        ys = [t.f, t.f + t.e * ds.height]
        return {
            "path": str(path),
            "name": path.name,
            # A replaced/re-written COG invalidates cached features even when
            # it keeps the same filename (review P2 2026-12-23).
            "id": f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}",
            "crs": str(ds.crs),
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


def _npz_is_current(
    out_path: Path,
    row: dict,
    cogs: list[dict],
    year: int,
    aef_size: int,
    grid_mode: str = DEFAULT_GRID,
) -> tuple[bool, float]:
    """True when an existing ``.npz`` was extracted from this exact setup.

    Review P2 2026-12-23: a same-name cache file must not shadow a changed
    source.  Identity = source COG set + year + grid mode/size + tile
    affine/window.
    """
    try:
        with np.load(out_path) as payload:
            if not grid_identity_matches(
                payload,
                row,
                year,
                aef_size,
                source_ids=[c["id"] for c in cogs],
                grid_mode=grid_mode,
            ):
                return False, 0.0
            return True, float(payload["valid_share"])
    except (OSError, ValueError, KeyError):
        return False, 0.0


def _extract_one(row: dict) -> dict:
    cogs = _WORKER["cogs"]
    out_dir = Path(_WORKER["out_dir"])
    year = int(_WORKER["year"])
    aef_size = int(_WORKER["aef_size"])
    grid_mode = str(_WORKER.get("grid_mode") or DEFAULT_GRID)
    sample_id = row["sample_id"]
    out_path = out_dir / f"{sample_id}.npz"
    if out_path.is_file() and not _WORKER.get("force"):
        current, valid_share = _npz_is_current(out_path, row, cogs, year, aef_size, grid_mode)
        if current:
            return {"sample_id": sample_id, "skipped": True, "bytes": out_path.stat().st_size}
        # Stale identity (changed COG set, year or grid): re-extract in place.

    a, b, c, d, e, f = (float(v) for v in row["transform"])
    width = int(row["window"][2])
    height = int(row["window"][3])
    if grid_mode == AEF_GRID_FIXED64:
        grid_h, grid_w = aef_size, aef_size
    else:
        grid_h, grid_w = native10m_grid_shape(row)
    cols = (np.arange(grid_w) + 0.5) * (width / grid_w)
    rows = (np.arange(grid_h) + 0.5) * (height / grid_h)
    col_grid, row_grid = np.meshgrid(cols, rows)
    lon = c + a * col_grid + b * row_grid
    lat = f + d * col_grid + e * row_grid
    lon_flat = lon.ravel().tolist()
    lat_flat = lat.ravel().tolist()

    codes = np.full((AEF_DIM, grid_h * grid_w), NODATA, dtype=np.int8)
    assigned = np.zeros(grid_h * grid_w, dtype=bool)
    for cog in cogs:
        # Each COG lives in its own UTM zone CRS (49N/50N): warp the cell
        # centres per COG instead of assuming one zone for the whole region.
        east, north = warp_transform("EPSG:4326", cog["crs"], lon_flat, lat_flat)
        east = np.asarray(east, dtype=np.float64)
        north = np.asarray(north, dtype=np.float64)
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
        values = block[:, row_px - r0, col - c0]
        # NoData does not claim a cell: only cells whose all 64 bands are
        # valid are marked assigned, so a later overlapping COG can still
        # fill cells that this one could not (review P2 2026-12-23).
        filled = (values != NODATA).all(axis=0)
        codes[:, idx] = values
        assigned[idx[filled]] = True

    codes = codes.reshape(AEF_DIM, grid_h, grid_w)
    valid_share = float((codes != NODATA).all(axis=0).mean())
    payload = {
        "codes": codes,
        "valid_share": np.float32(valid_share),
        "year": np.int16(year),
        "cog_ids": np.asarray(sorted(cog["id"] for cog in cogs)),
        "transform": np.asarray([float(v) for v in row["transform"]], dtype=np.float64),
        "window": np.asarray([int(v) for v in row["window"]], dtype=np.int64),
    }
    if grid_mode == AEF_GRID_FIXED64:
        payload["aef_size"] = np.int16(aef_size)
    else:
        payload["grid_mode"] = np.asarray(grid_mode)
        payload["grid_h"] = np.int16(grid_h)
        payload["grid_w"] = np.int16(grid_w)
    np.savez_compressed(out_path, **payload)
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
    parser.add_argument("--tiles", type=Path, default=DEFAULT_TILES)
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument(
        "--source-year",
        type=int,
        default=None,
        help="explicit provenance year when the tiles directory has no t16-aef<year> marker",
    )
    parser.add_argument("--aef-size", type=int, default=AEF_SIZE)
    parser.add_argument(
        "--grid",
        choices=list(AEF_GRIDS),
        default=DEFAULT_GRID,
        help="fixed64 (original 64x64 grid) or native10m (variable ~10m grid)",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    _validate_source_year(args.tiles, args.year, args.source_year)

    cogs = [_cog_info(p) for p in sorted(args.tiles.glob("*.tiff"))]
    if not cogs:
        raise SystemExit(f"no AEF COGs under {args.tiles}")
    out_dir = args.data_root / "derived" / aef_dir_name(args.year, args.grid)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_manifest(args.manifest)
    if args.limit:
        rows = rows[: args.limit]
    started = time.time()
    results: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(
            cogs,
            str(out_dir),
            args.year,
            args.aef_size,
            args.force,
            args.grid,
        ),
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
        "source_year_verified": int(args.source_year or args.year),
        "grid_mode": args.grid,
        "aef_size": args.aef_size if args.grid == AEF_GRID_FIXED64 else None,
        "aef_crs": sorted({c["crs"] for c in cogs}),
        "manifest": str(args.manifest),
        "tiles_dir": str(args.tiles),
        "tiles": len(results),
        "new_tiles": sum(1 for r in results if not r.get("skipped")),
        "source_cogs": [c["path"] for c in cogs],
        "source_cog_ids": sorted(c["id"] for c in cogs),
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

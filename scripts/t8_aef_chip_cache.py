"""Precompute the per-chip AEF windows for the T8 R arms.

The R1 extractor stores one 64-band ``aef10.tif`` per scene. Reading a 16x16
window from that striped file for every chip is I/O-heavy and made the first
formal R run spend 15 min/epoch. This script writes one compact
``aef_chips.npy`` per scene: ``[chips, 64, 16, 16]`` int8, nearest-resized
from ``chips.npz``'s ``windows_raw``. The worker memory-maps it, so a chip is
one array index instead of a raster open.

``windows_raw`` stores half-open corner windows ``[row0, col0, row1, col1]``;
rasterio takes ``(col_off, row_off, width, height)``. The conversion lives in
``rs_backbone_eval.gf2_chips.aef_window_bounds`` and is shared with the worker
(review 2026-12-08 P1: reading the corners as x/y/w/h transposed the axes).

The sidecar pins the convention, the array layout and both R1 sources
(``chips.npz`` sha256; ``aef10.tif`` size, mtime and sha256) so a cache built
from other windows is never reused silently (review 2026-12-08 P2).

Usage:
    uv run --with rasterio python scripts/t8_aef_chip_cache.py \
        --extract-root ~/rs-eval-cache/t8-aef2017/extract --workers 8
    uv run --with rasterio python scripts/t8_aef_chip_cache.py \
        --extract-root ~/rs-eval-cache/t8-aef2017/extract --verify --samples 16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rs_backbone_eval.gf2_chips import (
    AEF_CHIP_CACHE_VERSION,
    AEF_WINDOW_CONVENTION,
    aef_cache_names,
    aef_window_bounds,
    sample_oriented,
)

AEF_SIZE = 16
AEF_FILL = -128


def _sample(
    codes: np.ndarray,
    corners: np.ndarray,
    transform,
    col_off: int,
    row_off: int,
    aef_size: int = AEF_SIZE,
) -> np.ndarray:
    return sample_oriented(
        codes.astype(np.int8, copy=False),
        corners,
        transform,
        col_off,
        row_off,
        aef_size,
        AEF_FILL,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_meta(chips_path: Path, aef_path: Path) -> dict:
    stat = aef_path.stat()
    return {
        "chips": {"name": chips_path.name, "sha256": _sha256(chips_path)},
        "aef10": {
            "name": aef_path.name,
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": _sha256(aef_path),
        },
    }


def _cache_is_current(
    scene_dir: Path, chips_path: Path, aef_path: Path, count: int, aef_size: int = AEF_SIZE
) -> bool:
    """Cheap freshness check: convention, layout, chips hash, aef size/mtime."""
    cache_name, sidecar_name = aef_cache_names(aef_size)
    cache_path = scene_dir / cache_name
    sidecar_path = scene_dir / sidecar_name
    if not cache_path.is_file() or not sidecar_path.is_file():
        return False
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if sidecar.get("cache_version") != AEF_CHIP_CACHE_VERSION:
        return False
    if sidecar.get("convention") != AEF_WINDOW_CONVENTION:
        return False
    if sidecar.get("aef_size") != aef_size:
        return False
    if sidecar.get("shape") != [count, sidecar.get("aef_dim", 0), aef_size, aef_size]:
        return False
    source = sidecar.get("source") or {}
    stat = aef_path.stat()
    if (source.get("chips") or {}).get("sha256") != _sha256(chips_path):
        return False
    aef_meta = source.get("aef10") or {}
    if aef_meta.get("bytes") != stat.st_size or aef_meta.get("mtime_ns") != stat.st_mtime_ns:
        return False
    stat = cache_path.stat()
    if sidecar.get("cache_bytes") != stat.st_size:
        return False
    if sidecar.get("cache_mtime_ns") != stat.st_mtime_ns:
        return False
    if sidecar.get("cache_sha256") != _sha256(cache_path):
        return False
    try:
        existing = np.load(cache_path, mmap_mode="r")
    except (OSError, ValueError):
        return False
    return existing.shape == (count, int(sidecar["aef_dim"]), aef_size, aef_size)


def build_scene(scene_dir: Path, force: bool, aef_size: int = AEF_SIZE) -> tuple[str, int, str]:
    """Return (scene, chips, action) where action is written/cached/verified/failed."""
    import rasterio
    from rasterio.windows import Window

    chips_path = scene_dir / "chips.npz"
    aef_path = scene_dir / "aef10.tif"
    if not chips_path.is_file() or not aef_path.is_file():
        return scene_dir.name, 0, "missing"
    with np.load(chips_path) as payload:
        windows = payload["windows_raw"].astype(np.int64)
        if "corners" not in payload:
            return scene_dir.name, len(windows), "missing-corners"
        corners = payload["corners"].astype(np.float64)
    cache_name, sidecar_name = aef_cache_names(aef_size)
    cache_path = scene_dir / cache_name
    if (
        cache_path.is_file()
        and not force
        and _cache_is_current(scene_dir, chips_path, aef_path, len(windows), aef_size)
    ):
        return scene_dir.name, len(windows), "cached"

    with rasterio.open(aef_path) as source:
        bands = source.count
        out = np.full((len(windows), bands, aef_size, aef_size), AEF_FILL, dtype=np.int8)
        for index, window in enumerate(windows):
            col_off, row_off, width, height = aef_window_bounds(window)
            if width <= 0 or height <= 0:
                continue
            codes = source.read(window=Window(col_off, row_off, width, height))
            out[index] = _sample(
                codes, corners[index], source.transform, col_off, row_off, aef_size
            )
        crs = None if source.crs is None else str(source.crs)

    tmp = scene_dir / (cache_name + ".tmp.npy")
    np.save(tmp, out, allow_pickle=False)
    os.replace(tmp, cache_path)

    stat = cache_path.stat()
    sidecar = scene_dir / sidecar_name
    sidecar.write_text(
        json.dumps(
            {
                "cache_version": AEF_CHIP_CACHE_VERSION,
                "convention": AEF_WINDOW_CONVENTION,
                "shape": list(out.shape),
                "dtype": str(out.dtype),
                "aef_dim": int(bands),
                "aef_size": aef_size,
                "cache_bytes": stat.st_size,
                "cache_mtime_ns": stat.st_mtime_ns,
                "cache_sha256": _sha256(cache_path),
                "crs": crs,
                "source": _source_meta(chips_path, aef_path),
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    return scene_dir.name, len(windows), "written"


def verify_scene(
    scene_dir: Path, samples: int, seed: int = 20261208, aef_size: int = AEF_SIZE
) -> tuple[str, int, int]:
    """Compare sampled cache rows against a direct read of ``aef10.tif``.

    Returns ``(scene, windows_checked, mismatches)``; a missing cache, a stale
    sidecar or a zero-window check returns ``windows_checked == 0`` so the caller
    can fail the whole verification (review 2026-12-08 P2).
    """
    import rasterio
    from rasterio.windows import Window

    cache_name, sidecar_name = aef_cache_names(aef_size)
    cache_path = scene_dir / cache_name
    sidecar_path = scene_dir / sidecar_name
    chips_path = scene_dir / "chips.npz"
    aef_path = scene_dir / "aef10.tif"
    if (
        not cache_path.is_file()
        or not sidecar_path.is_file()
        or not chips_path.is_file()
        or not aef_path.is_file()
    ):
        return scene_dir.name, 0, 0
    with np.load(chips_path) as payload:
        windows = payload["windows_raw"].astype(np.int64)
        if "corners" not in payload:
            return scene_dir.name, 0, 0
        corners = payload["corners"].astype(np.float64)
    cache = np.load(cache_path, mmap_mode="r")
    if cache.shape[0] != len(windows):
        return scene_dir.name, 0, 0
    if not _cache_is_current(scene_dir, chips_path, aef_path, len(windows), aef_size):
        return scene_dir.name, 0, 0
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(windows), size=min(samples, len(windows)), replace=False)
    bad = 0
    with rasterio.open(aef_path) as source:
        for index in picks:
            col_off, row_off, width, height = aef_window_bounds(windows[int(index)])
            if width <= 0 or height <= 0:
                expected = np.full((source.count, aef_size, aef_size), AEF_FILL, dtype=np.int8)
            else:
                codes = source.read(window=Window(col_off, row_off, width, height))
                expected = _sample(
                    codes, corners[int(index)], source.transform, col_off, row_off, aef_size
                )
            if not np.array_equal(np.asarray(cache[int(index)]), expected):
                bad += 1
    return scene_dir.name, len(picks), bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--extract-root",
        type=Path,
        default=Path("/home/yzhong/rs-eval-cache/t8-aef2017/extract"),
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="acceptance list: verify every scene this manifest expects, not only "
        "the directories that happen to hold a chips.npz",
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--verify",
        action="store_true",
        help="only compare the existing cache against aef10.tif on sampled windows",
    )
    ap.add_argument("--samples", type=int, default=16, help="windows per scene for --verify")
    ap.add_argument(
        "--aef-size",
        type=int,
        default=16,
        choices=(16, 28, 56),
        help="AEF input side per chip; 16 keeps the historical cache file names",
    )
    args = ap.parse_args()
    if args.manifest is not None:
        ids = []
        with args.manifest.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    ids.append(json.loads(line)["sample_id"])
        scenes = [args.extract_root / sample_id for sample_id in ids]
    else:
        scenes = sorted(p for p in args.extract_root.iterdir() if p.is_dir())
    if not args.verify:
        scenes = [p for p in scenes if (p / "chips.npz").is_file()]
    print(f"{len(scenes)} scenes under {args.extract_root}", flush=True)

    if args.verify:
        bad_scenes = 0
        missing = 0
        checked = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(verify_scene, p, args.samples, aef_size=args.aef_size) for p in scenes
            ]
            for i, future in enumerate(futures, 1):
                scene, picked, bad = future.result()
                if picked == 0:
                    missing += 1
                    print(f"[{i}/{len(scenes)}] {scene}: cache missing or stale", flush=True)
                    continue
                checked += picked
                if bad:
                    bad_scenes += 1
                    print(f"[{i}/{len(scenes)}] {scene}: {bad}/{picked} MISMATCH", flush=True)
        print(
            f"verify: {checked} windows checked, {bad_scenes} mismatched, "
            f"{missing} missing/stale, {len(scenes)} scenes",
            flush=True,
        )
        return 0 if (bad_scenes == 0 and missing == 0 and checked > 0) else 1

    written = cached = missing = chips = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(build_scene, p, args.force, args.aef_size) for p in scenes]
        for i, future in enumerate(futures, 1):
            scene, count, action = future.result()
            chips += count
            written += int(action == "written")
            cached += int(action == "cached")
            missing += int(action == "missing")
            if action != "cached":
                print(f"[{i}/{len(scenes)}] {scene}: {count} chips {action}", flush=True)
    print(
        f"done: {written} written, {cached} cached, {missing} missing, "
        f"{chips} chips, {len(scenes)} scenes",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

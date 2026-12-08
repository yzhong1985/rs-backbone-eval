"""Precompute the per-chip AEF windows for the T8 R arms.

The R1 extractor stores one 64-band ``aef10.tif`` per scene. Reading a 16x16
window from that striped file for every chip is I/O-heavy and made the first
formal R run spend 15 min/epoch. This script writes one compact
``aef_chips.npy`` per scene: ``[chips, 64, 16, 16]`` int8, nearest-resized
from ``chips.npz``'s ``windows_raw``. The worker memory-maps it, so a chip is
one array index instead of a raster open.

Usage:
    uv run --with rasterio python scripts/t8_aef_chip_cache.py \
        --extract-root ~/rs-eval-cache/t8-aef2017/extract --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

AEF_DIM = 64
AEF_SIZE = 16
CACHE = "aef_chips.npy"
SIDECAR = "aef_chips.json"


def _resize(codes: np.ndarray) -> np.ndarray:
    h, w = codes.shape[-2:]
    if h == 0 or w == 0:
        return np.full((AEF_DIM, AEF_SIZE, AEF_SIZE), -128, dtype=np.int8)
    if (h, w) == (AEF_SIZE, AEF_SIZE):
        return codes.astype(np.int8, copy=False)
    yi = (np.arange(AEF_SIZE) * h // AEF_SIZE).clip(0, h - 1)
    xi = (np.arange(AEF_SIZE) * w // AEF_SIZE).clip(0, w - 1)
    return codes[:, yi[:, None], xi[None, :]].astype(np.int8, copy=False)


def build_scene(scene_dir: Path, force: bool) -> tuple[str, int, bool]:
    """Return (scene, chips, written); existing valid caches are skipped."""
    import rasterio
    from rasterio.windows import Window

    chips_path = scene_dir / "chips.npz"
    aef_path = scene_dir / "aef10.tif"
    if not chips_path.is_file() or not aef_path.is_file():
        return scene_dir.name, 0, False
    with np.load(chips_path) as payload:
        windows = payload["windows_raw"].astype(np.int64)
    cache_path = scene_dir / CACHE
    if cache_path.is_file() and not force:
        try:
            existing = np.load(cache_path, mmap_mode="r")
            if existing.shape == (len(windows), AEF_DIM, AEF_SIZE, AEF_SIZE):
                return scene_dir.name, len(windows), False
        except (OSError, ValueError):
            pass

    out = np.full((len(windows), AEF_DIM, AEF_SIZE, AEF_SIZE), -128, dtype=np.int8)
    with rasterio.open(aef_path) as source:
        if source.count != AEF_DIM:
            raise ValueError(f"{aef_path}: expected {AEF_DIM} bands, got {source.count}")
        for index, (x, y, w, h) in enumerate(windows):
            if w <= 0 or h <= 0:
                continue
            out[index] = _resize(source.read(window=Window(int(x), int(y), int(w), int(h))))

    tmp = scene_dir / (CACHE + ".tmp")
    np.save(tmp, out, allow_pickle=False)
    os.replace(tmp, cache_path)
    sidecar = scene_dir / SIDECAR
    sidecar.write_text(
        json.dumps(
            {
                "shape": list(out.shape),
                "dtype": str(out.dtype),
                "aef_size": AEF_SIZE,
                "source_aef10": aef_path.name,
                "source_chips": chips_path.name,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    return scene_dir.name, len(windows), True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--extract-root",
        type=Path,
        default=Path("/home/yzhong/rs-eval-cache/t8-aef2017/extract"),
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    scenes = sorted(p for p in args.extract_root.iterdir() if p.is_dir())
    scenes = [p for p in scenes if (p / "chips.npz").is_file()]
    print(f"{len(scenes)} scenes under {args.extract_root}", flush=True)
    written = chips = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(build_scene, p, args.force) for p in scenes]
        for i, future in enumerate(futures, 1):
            scene, n, did = future.result()
            chips += n
            written += int(did)
            print(
                f"[{i}/{len(scenes)}] {scene}: {n} chips {'written' if did else 'cached'}",
                flush=True,
            )
    print(f"done: {written} written, {chips} chips, {len(scenes)} scenes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

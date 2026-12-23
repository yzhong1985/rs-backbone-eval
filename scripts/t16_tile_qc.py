#!/usr/bin/env python3
"""Per-tile QC for T16 (Hebei forestry): fill / white / black / label fractions.

Run with the LIM worker environment (needs Pillow + rasterio, like the T8/T15
diagnostic scripts):

    workers/lim/.venv/bin/python scripts/t16_tile_qc.py

Writes ``data_root/derived/hebei-forestry/tile_qc.json``. The control-plane
manifest builder reads this file to drop tiles that sit outside the source
mosaic footprint (large pure-black / pure-white fill areas).

Every tile entry also records ``mask_sha256`` / ``image_sha256``: the builder
refuses to trust QC numbers (fill, label classes) whose recorded hash no
longer matches the file on disk (review P2 2026-12-23: a swapped mask must
not sail through on stale QC).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

RAW_DIR = "hebei-forestry"
REGIONS = ("neiqiu", "zhangbei")
WHITE_THRESHOLD = 235
BLACK_THRESHOLD = 5


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def tile_qc(args: tuple[str, int, str]) -> tuple[str, dict]:
    data_root, tid, region = args
    root = Path(data_root) / "raw" / RAW_DIR / region
    imgp = root / "Images" / f"{tid:08d}.tif"
    mskp = root / "Masks" / f"{tid:08d}.png"
    img = np.asarray(Image.open(imgp).convert("RGB"))
    mask = np.asarray(Image.open(mskp))
    white = float((img.min(axis=2) >= WHITE_THRESHOLD).mean())
    black = float((img.max(axis=2) <= BLACK_THRESHOLD).mean())
    # White (>=235) and black (<=5) pixels are disjoint, so the invalid fill
    # share is their sum; taking max() under-counts tiles that have both.
    fill = min(1.0, white + black)
    total = float(mask.size)
    c0 = float((mask == 0).sum())
    c1 = float((mask == 1).sum())
    c2 = float((mask == 2).sum())
    label_classes = sorted(int(value) for value in np.unique(mask))
    return f"{region}/{tid:08d}", {
        "white_fraction": round(white, 6),
        "black_fraction": round(black, 6),
        "fill_fraction": round(fill, 6),
        "label_classes": label_classes,
        "c0_fraction": round(c0 / total, 6),
        "c1_fraction": round(c1 / total, 6),
        "c2_fraction": round(c2 / total, 6),
        "fg_fraction": round((c1 + c2) / total, 6),
        "mask_sha256": _file_sha256(mskp),
        "image_sha256": _file_sha256(imgp),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/geodata/rs-eval/data"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    raw = args.data_root / "raw" / RAW_DIR
    jobs = []
    for region in REGIONS:
        for p in sorted((raw / region / "Images").glob("*.tif")):
            jobs.append((str(args.data_root), int(p.stem), region))
    if not jobs:
        raise SystemExit(f"no tiles under {raw}")
    out_path = args.out or args.data_root / "derived" / RAW_DIR / "tile_qc.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tiles: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key, value in pool.map(tile_qc, jobs, chunksize=64):
            tiles[key] = value
    payload = {
        "generated_by": "scripts/t16_tile_qc.py",
        "tile_size": [1024, 1024],
        "white_threshold": WHITE_THRESHOLD,
        "black_threshold": BLACK_THRESHOLD,
        "tiles": dict(sorted(tiles.items())),
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out_path} ({len(tiles)} tiles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

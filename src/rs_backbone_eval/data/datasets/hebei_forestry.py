"""Hebei forestry multi-class (T16): 乔木 / 灌木 / background, high-resolution RGB.

Layout under ``data_root/raw/hebei-forestry`` (the extracted ``河北林草/林地多分类``
archives; the original tars and ``.sda`` metadata live in ``archives/``)::

    <region>/Images/<id:08d>.tif   1024x1024, 3-band uint8 RGB, EPSG:4326
    <region>/Masks/<id:08d>.png    1024x1024, palette PNG, values 0/1/2
    region in {neiqiu, zhangbei}

Both regions are regular non-overlapping 1024-px grids: neiqiu is ~0.45 m
ground sampling (0.50 m N-S, 0.40 m E-W), zhangbei ~0.81 m (0.93 m N-S,
0.70 m E-W).  Tiles are adjacent, so a random tile split leaks; ``group_id``
is a 6x6-tile spatial block and blocks are split per region with a fixed seed.

A per-tile QC file (``data_root/derived/hebei-forestry/tile_qc.json``, written
by ``scripts/t16_tile_qc.py``) records pure-white/pure-black fill fractions.
Tiles with >10 % fill are outside the source mosaic footprint and are dropped
here; the remaining rows record ``valid_fraction = 1 - fill_fraction``.
"""

from __future__ import annotations

import random
from pathlib import Path

from ...registry import TaskSpec
from ..image_header import png_size, tiff_geo_reference, tiff_size
from ..sequence import GeoSequenceSample
from .fair1m import pixel_size_m
from .sen1floods11 import ManifestBuildError, file_sha256

RAW_DIR = "hebei-forestry"
REGIONS = ("neiqiu", "zhangbei")
TILE_SIZE = 1024
BLOCK_TILES = 6
SPLIT_SEED = 17
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15
MAX_FILL_FRACTION = 0.10
# Declared nominal ground sampling distance per region; gsd_measured_m records
# the exact geographic-CRS conversion at each tile centre.
GSD_M = {"neiqiu": 0.45, "zhangbei": 0.81}
QC_RELPATH = Path("derived") / RAW_DIR / "tile_qc.json"


def _load_qc(data_root: Path) -> dict[str, dict]:
    path = data_root / QC_RELPATH
    if not path.is_file():
        raise ManifestBuildError(
            f"missing tile QC {path}; run scripts/t16_tile_qc.py with the LIM worker venv"
        )
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    tiles = payload.get("tiles")
    if not isinstance(tiles, dict) or not tiles:
        raise ManifestBuildError(f"{path}: missing non-empty 'tiles' mapping")
    return tiles


def _grid_indices(
    centers: list[tuple[float, float]], step_x: float, step_y: float
) -> list[tuple[int, int]]:
    """Lattice ``(ix, iy)`` of tile centres in a regular north-up grid.

    ``step_x`` / ``step_y`` are the tile extents in degrees (one tile per grid
    cell; adjacent tiles share edges).  Sparse grids keep their true indices
    instead of collapsing gaps to consecutive integers.
    """
    if not centers:
        return []
    if step_x <= 0 or step_y <= 0:
        raise ManifestBuildError("cannot infer tile grid spacing from the affine")
    lon0 = min(round(lon, 8) for lon, _ in centers)
    lat0 = min(round(lat, 8) for _, lat in centers)
    return [
        (int(round((lon - lon0) / step_x)), int(round((lat - lat0) / step_y)))
        for lon, lat in centers
    ]


def split_blocks(block_ids: list[str]) -> dict[str, str]:
    """Deterministic train/validation/test assignment of spatial blocks."""
    keys = sorted(block_ids)
    if len(keys) < 5:
        raise ManifestBuildError(f"only {len(keys)} spatial blocks; need at least 5 for a split")
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(keys)
    n_val = max(2, round(len(keys) * VALIDATION_FRACTION))
    n_test = max(2, round(len(keys) * TEST_FRACTION))
    if n_val + n_test >= len(keys):
        raise ManifestBuildError("not enough spatial blocks for train/validation/test")
    out: dict[str, str] = {}
    for index, key in enumerate(keys):
        if index < n_val:
            out[key] = "validation"
        elif index < n_val + n_test:
            out[key] = "test"
        else:
            out[key] = "train"
    return out


def build_hebei_forestry_manifest(data_root: Path, task_spec: TaskSpec) -> list[GeoSequenceSample]:
    raw = data_root / "raw" / RAW_DIR
    if not raw.is_dir():
        raise ManifestBuildError(f"missing {raw}")
    qc = _load_qc(data_root)
    samples: list[GeoSequenceSample] = []
    for region in REGIONS:
        image_dir = raw / region / "Images"
        mask_dir = raw / region / "Masks"
        if not image_dir.is_dir() or not mask_dir.is_dir():
            raise ManifestBuildError(f"missing Images/Masks under {raw / region}")
        images = sorted(image_dir.glob("*.tif"))
        masks = sorted(mask_dir.glob("*.png"))
        if not images:
            raise ManifestBuildError(f"no images under {image_dir}")
        if {p.stem for p in images} != {p.stem for p in masks}:
            raise ManifestBuildError(f"{region}: image and mask file stems do not match")

        records: list[dict] = []
        centers: list[tuple[float, float]] = []
        for image in images:
            tid = int(image.stem)
            key = f"{region}/{tid:08d}"
            tile_qc = qc.get(key)
            if tile_qc is None:
                raise ManifestBuildError(f"{key}: missing from tile QC")
            mask = mask_dir / f"{tid:08d}.png"
            size = tiff_size(image)
            if size != (TILE_SIZE, TILE_SIZE) or png_size(mask) != size:
                raise ManifestBuildError(
                    f"{key}: expected {TILE_SIZE}x{TILE_SIZE} image and mask, got {size}"
                )
            crs, affine = tiff_geo_reference(image)
            if crs is None or affine is None:
                raise ManifestBuildError(f"{key}: missing GeoTIFF CRS/transform")
            width, height = size
            center_lon = affine[2] + affine[0] * (width / 2) + affine[1] * (height / 2)
            center_lat = affine[5] + affine[3] * (width / 2) + affine[4] * (height / 2)
            centers.append((center_lon, center_lat))
            records.append(
                {
                    "region": region,
                    "tid": tid,
                    "key": key,
                    "image": image,
                    "mask": mask,
                    "crs": crs,
                    "affine": affine,
                    "size": size,
                    "center": (center_lon, center_lat),
                    "fill": float(tile_qc["fill_fraction"]),
                }
            )

        first = records[0]
        step_x = abs(first["affine"][0]) * first["size"][0]
        step_y = abs(first["affine"][4]) * first["size"][1]
        grid = _grid_indices(centers, step_x, step_y)
        blocks: dict[str, list[dict]] = {}
        for record, (ix, iy) in zip(records, grid, strict=True):
            record["block"] = f"{region}_b{iy // BLOCK_TILES:02d}_{ix // BLOCK_TILES:02d}"
            if record["fill"] > MAX_FILL_FRACTION:
                continue
            blocks.setdefault(record["block"], []).append(record)
        split_of = split_blocks(list(blocks))

        for block_id, rows in blocks.items():
            split = split_of[block_id]
            for record in rows:
                image_rel = record["image"].relative_to(data_root).as_posix()
                mask_rel = record["mask"].relative_to(data_root).as_posix()
                width, height = record["size"]
                samples.append(
                    GeoSequenceSample(
                        task_id=task_spec.task_id,
                        sample_id=record["key"].replace("/", "_"),
                        group_id=block_id,
                        split=split,
                        image_paths=[image_rel],
                        label_path=mask_rel,
                        sensor=task_spec.sensor,
                        bands=list(task_spec.bands),
                        timestamps=[0],
                        temporal_mask=[True],
                        crs=record["crs"],
                        transform=list(record["affine"]),
                        gsd_m=GSD_M[record["region"]],
                        gsd_measured_m=pixel_size_m(record["crs"], list(record["affine"]), height),
                        checksum=file_sha256(record["mask"]),
                        window=[0, 0, width, height],
                        valid_fraction=max(1e-6, round(1.0 - record["fill"], 6)),
                    )
                )
    if not samples:
        raise ManifestBuildError("no T16 tiles selected after QC filtering")
    return samples

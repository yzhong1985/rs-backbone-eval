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

import json
import random
import struct
import zlib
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
ALLOWED_LABEL_VALUES = frozenset({0, 1, 2})
# Tile centres must sit on the region's 1024-px lattice within this fraction of
# a tile; anything else means overlapping or misaligned tiles (review P2).
GRID_TOLERANCE = 1e-3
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
    payload = json.loads(path.read_text(encoding="utf-8"))
    tiles = payload.get("tiles")
    if not isinstance(tiles, dict) or not tiles:
        raise ManifestBuildError(f"{path}: missing non-empty 'tiles' mapping")
    return tiles


def _png_unique_values(path: Path) -> set[int] | None:
    """Unique pixel values of a palette/grayscale PNG (``None`` for a header stub).

    Control-plane fallback for tile QC files that predate the ``label_classes``
    field. Real masks are validated from the QC field; this decoder only runs
    for synthetic fixtures or older QC files and keeps the builder free of
    Pillow/rasterio. Supports non-interlaced PNG colour types 0 (grayscale) and
    3 (palette), bit depths 1/2/4/8/16 for grayscale and 1/2/4/8 for palette.
    """
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ManifestBuildError(f"{path}: not a PNG")
    pos = 8
    ihdr: tuple[int, ...] | None = None
    idat: list[bytes] = []
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        if len(payload) < length:
            raise ManifestBuildError(f"{path}: truncated PNG chunk {kind!r}")
        if kind == b"IHDR":
            if len(payload) < 13:
                raise ManifestBuildError(f"{path}: truncated IHDR")
            ihdr = struct.unpack(">IIBBBBB", payload[:13])
        elif kind == b"IDAT":
            idat.append(payload)
        elif kind == b"IEND":
            break
        pos += 12 + length
    if not idat:
        return None
    if ihdr is None:
        raise ManifestBuildError(f"{path}: PNG has no IHDR")
    width, height, bit_depth, color_type, _compression, _filter, interlace = ihdr
    if interlace != 0:
        raise ManifestBuildError(f"{path}: interlaced PNG mask is not supported")
    if color_type == 3:
        if bit_depth not in (1, 2, 4, 8):
            raise ManifestBuildError(f"{path}: unsupported palette bit depth {bit_depth}")
    elif color_type == 0:
        if bit_depth not in (1, 2, 4, 8, 16):
            raise ManifestBuildError(f"{path}: unsupported grayscale bit depth {bit_depth}")
    else:
        raise ManifestBuildError(
            f"{path}: T16 mask PNG must be palette or grayscale, got color type {color_type}"
        )
    try:
        raw = zlib.decompress(b"".join(idat))
    except zlib.error as exc:
        raise ManifestBuildError(f"{path}: cannot decompress PNG mask: {exc}") from exc
    row_bytes = (width * bit_depth + 7) // 8
    if len(raw) != height * (1 + row_bytes):
        raise ManifestBuildError(
            f"{path}: PNG payload size {len(raw)} != {height * (1 + row_bytes)}"
        )
    # PNG byte-filters reference the left neighbour at ``bpp`` bytes per pixel,
    # not at 1 byte: for 16-bit grayscale ``bpp`` is 2, and using 1 mixes the
    # high/low bytes of every pixel (a legal class 1 is reconstructed as 257;
    # review P3 2026-12-23).
    bpp = 2 if (color_type == 0 and bit_depth == 16) else 1
    values: set[int] = set()
    previous = bytearray(row_bytes)
    for row in range(height):
        offset = row * (1 + row_bytes)
        filter_type = raw[offset]
        line = bytearray(raw[offset + 1 : offset + 1 + row_bytes])
        if filter_type == 0:
            pass
        elif filter_type == 1:
            for i in range(bpp, row_bytes):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif filter_type == 2:
            for i in range(row_bytes):
                line[i] = (line[i] + previous[i]) & 0xFF
        elif filter_type == 3:
            for i in range(row_bytes):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + previous[i]) >> 1)) & 0xFF
        elif filter_type == 4:
            for i in range(row_bytes):
                left = line[i - bpp] if i >= bpp else 0
                up = previous[i]
                upper_left = previous[i - 1] if i else 0
                estimate = left + up - upper_left
                da = abs(estimate - left)
                db = abs(estimate - up)
                dc = abs(estimate - upper_left)
                predictor = left if da <= db and da <= dc else (up if db <= dc else upper_left)
                line[i] = (line[i] + predictor) & 0xFF
        else:
            raise ManifestBuildError(f"{path}: unknown PNG filter {filter_type}")
        previous = line
        if bit_depth == 8:
            values.update(line)
        elif bit_depth == 16:
            for i in range(0, row_bytes, 2):
                values.add((line[i] << 8) | line[i + 1])
        else:
            mask = (1 << bit_depth) - 1
            for byte in line:
                for shift in range(8 - bit_depth, -1, -bit_depth):
                    values.add((byte >> shift) & mask)
    return values


def _validate_label_classes(key: str, mask: Path, tile_qc: dict) -> None:
    """Reject masks with values outside 0/1/2.

    ``label_classes`` from tile QC is only trusted when the QC entry also
    records ``mask_sha256`` and it matches the mask on disk: a swapped mask
    must not sail through on stale QC (review P2 2026-12-23). QC entries
    without the hash fall back to decoding the PNG here.
    """
    recorded = tile_qc.get("mask_sha256")
    classes = tile_qc.get("label_classes")
    if recorded is not None:
        if not isinstance(recorded, str):
            raise ManifestBuildError(f"{key}: tile QC mask_sha256 must be a hex string")
        if file_sha256(mask) != recorded:
            raise ManifestBuildError(
                f"{key}: mask no longer matches tile QC (sha256 {recorded[:12]}...); "
                "rerun scripts/t16_tile_qc.py before building the manifest"
            )
    if classes is not None:
        if recorded is None:
            # Legacy QC with label_classes but no binding hash: the field may
            # describe a different mask file, so decode the actual PNG instead.
            values = _png_unique_values(mask)
            if values is None:
                return
            illegal = sorted(values - ALLOWED_LABEL_VALUES)
        else:
            if not isinstance(classes, list) or not all(isinstance(v, int) for v in classes):
                raise ManifestBuildError(f"{key}: tile QC label_classes must be a list of integers")
            illegal = sorted(set(classes) - ALLOWED_LABEL_VALUES)
    else:
        values = _png_unique_values(mask)
        if values is None:
            return
        illegal = sorted(values - ALLOWED_LABEL_VALUES)
    if illegal:
        raise ManifestBuildError(
            f"{key}: illegal mask class values {illegal}; T16 allows only 0/1/2"
        )


def _grid_indices(records: list[dict], step_x: float, step_y: float) -> list[tuple[int, int]]:
    """Lattice ``(ix, iy)`` of tile centres in a regular north-up grid.

    ``step_x`` / ``step_y`` are the tile extents in degrees (one tile per grid
    cell; adjacent tiles share edges).  Sparse grids keep their true indices
    instead of collapsing gaps to consecutive integers.  Centres that do not
    land on the lattice (overlapping/misaligned tiles) are rejected instead of
    being rounded into an arbitrary block, because rounding could put two
    overlapping tiles into different train/test splits (review P2).
    """
    if not records:
        return []
    if step_x <= 0 or step_y <= 0:
        raise ManifestBuildError("cannot infer tile grid spacing from the affine")
    lon0 = min(round(record["center"][0], 8) for record in records)
    lat0 = min(round(record["center"][1], 8) for record in records)
    indices: list[tuple[int, int]] = []
    seen: dict[tuple[int, int], str] = {}
    for record in records:
        lon, lat = record["center"]
        fx = (lon - lon0) / step_x
        fy = (lat - lat0) / step_y
        ix, iy = int(round(fx)), int(round(fy))
        if abs(fx - ix) > GRID_TOLERANCE or abs(fy - iy) > GRID_TOLERANCE:
            raise ManifestBuildError(
                f"{record['key']}: tile is not on the region's regular 1024-px grid "
                f"(residual {fx - ix:+.4f}, {fy - iy:+.4f} cells); overlapping or "
                "misaligned tiles cannot be split across spatial blocks"
            )
        if (ix, iy) in seen:
            raise ManifestBuildError(
                f"{record['key']}: duplicate/overlapping tile footprint at grid cell "
                f"({ix}, {iy}) already occupied by {seen[(ix, iy)]}"
            )
        seen[(ix, iy)] = record["key"]
        indices.append((ix, iy))
    return indices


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
            fill = float(tile_qc.get("fill_fraction", float("nan")))
            if not (0.0 <= fill <= 1.0):
                raise ManifestBuildError(f"{key}: invalid tile QC fill_fraction {fill!r}")
            # Bind fill/class stats to the current image bytes as well: a
            # replaced image invalidates the fill measurements (review P2).
            recorded_image = tile_qc.get("image_sha256")
            if recorded_image is not None:
                if not isinstance(recorded_image, str):
                    raise ManifestBuildError(f"{key}: tile QC image_sha256 must be a hex string")
                if file_sha256(image) != recorded_image:
                    raise ManifestBuildError(
                        f"{key}: image no longer matches tile QC (sha256 "
                        f"{recorded_image[:12]}...); rerun scripts/t16_tile_qc.py "
                        "before building the manifest"
                    )
            white = tile_qc.get("white_fraction")
            black = tile_qc.get("black_fraction")
            if white is not None and black is not None:
                expected_fill = min(1.0, float(white) + float(black))
                if abs(fill - expected_fill) > 1e-5:
                    raise ManifestBuildError(
                        f"{key}: tile QC fill_fraction {fill:.6f} != white+black "
                        f"{expected_fill:.6f}; rerun scripts/t16_tile_qc.py"
                    )
            _validate_label_classes(key, mask, tile_qc)
            width, height = size
            center_lon = affine[2] + affine[0] * (width / 2) + affine[1] * (height / 2)
            center_lat = affine[5] + affine[3] * (width / 2) + affine[4] * (height / 2)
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
                    "fill": fill,
                }
            )

        first = records[0]
        px_x = abs(first["affine"][0])
        px_y = abs(first["affine"][4])
        if px_x <= 0 or px_y <= 0:
            raise ManifestBuildError(f"{region}: invalid pixel size in the first tile transform")
        for record in records:
            a, b, _c, d, e, _f = record["affine"]
            if record["crs"] != first["crs"]:
                raise ManifestBuildError(
                    f"{record['key']}: CRS {record['crs']} != {first['crs']} in one region"
                )
            if abs(b) > 1e-12 or abs(d) > 1e-12:
                raise ManifestBuildError(f"{record['key']}: rotated transforms are not supported")
            if abs(abs(a) - px_x) > 1e-6 * px_x or abs(abs(e) - px_y) > 1e-6 * px_y:
                raise ManifestBuildError(
                    f"{record['key']}: pixel size ({abs(a)}, {abs(e)}) differs from "
                    f"the region grid ({px_x}, {px_y}); mixed-resolution tiles cannot be "
                    "block-split safely"
                )
        step_x = px_x * first["size"][0]
        step_y = px_y * first["size"][1]
        grid = _grid_indices(records, step_x, step_y)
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

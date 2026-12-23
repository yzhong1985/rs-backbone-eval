"""CPU-only tests for the T16 (Hebei forestry) task and manifest builder."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import pytest

from rs_backbone_eval.data.datasets import builder_for
from rs_backbone_eval.data.datasets.hebei_forestry import MAX_FILL_FRACTION, _png_unique_values
from rs_backbone_eval.data.datasets.sen1floods11 import ManifestBuildError, file_sha256
from rs_backbone_eval.data.sequence import validate_sample
from rs_backbone_eval.registry import Registry

ROOT = Path(__file__).resolve().parents[1]
RES_DEG = 4.492e-6
LON0, LAT0 = 114.0, 37.0


def _task():
    return next(t for t in Registry(ROOT / "configs").tasks() if t.task_id == "T16")


def write_geo_tif(
    path: Path, lon: float, lat: float, width: int = 1024, height: int = 1024
) -> None:
    """Minimal little-endian GeoTIFF header with the tags the builder reads."""
    entries = [
        (256, 3, 1, struct.pack("<H", width).ljust(4, b"\0")),
        (257, 3, 1, struct.pack("<H", height).ljust(4, b"\0")),
        (33550, 12, 3, struct.pack("<3d", RES_DEG, RES_DEG, 0.0)),
        (33922, 12, 6, struct.pack("<6d", 0.0, 0.0, 0.0, lon, lat, 0.0)),
        (34735, 3, 8, struct.pack("<8H", 1, 1, 0, 1, 2048, 0, 1, 4326)),
    ]
    count_bytes = 2 + 12 * len(entries) + 4
    data_at = 8 + count_bytes
    ifd = struct.pack("<H", len(entries))
    blob = b""
    for tag, kind, count, value in entries:
        if len(value) <= 4:
            field = value.ljust(4, b"\0")
        else:
            field = struct.pack("<I", data_at + len(blob))
            blob += value
        ifd += struct.pack("<HHI", tag, kind, count) + field
    ifd += struct.pack("<I", 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"II*\0" + struct.pack("<I", 8) + ifd + blob)


def write_png_header(path: Path, width: int = 1024, height: int = 1024) -> None:
    """PNG signature + IHDR header (enough for png_size; no pixel payload)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0)
    )


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def write_png_gray(
    path: Path, width: int = 1024, height: int = 1024, bad_value: int | None = None
) -> None:
    """Valid 8-bit grayscale PNG mask with values 0/1/2 (and optional illegal value)."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type None
        row = bytearray([1]) * width if y < height // 2 else bytearray([2]) * width
        rows.extend(row)
    if bad_value is not None:
        rows[1] = bad_value
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(bytes(rows)))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def write_png_gray16_sub(path: Path, width: int = 64, height: int = 8) -> None:
    """16-bit grayscale PNG (filter type 1 / Sub) with values 1 (top) and 2 (bottom).

    With ``bpp = 2`` the Sub filter reconstructs the 16-bit samples; decoding
    with the RGB/8-bit ``bpp = 1`` would read 0x0101 = 257 instead (review P3
    2026-12-23).
    """
    row_bytes = width * 2
    raw = bytearray()
    for y in range(height):
        value = 1 if y < height // 2 else 2
        row = bytearray(struct.pack(">H", value)) * width
        filtered = bytearray(row_bytes)
        for i in range(row_bytes):
            left = row[i - 2] if i >= 2 else 0
            filtered[i] = (row[i] - left) & 0xFF
        raw.append(1)  # filter type Sub
        raw.extend(filtered)
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 0, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw)))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def make_tile(root: Path, region: str, tid: int, ix: int, iy: int, fill: float = 0.0) -> None:
    lon = LON0 + ix * RES_DEG * 1024
    lat = LAT0 + iy * RES_DEG * 1024 + RES_DEG * 1024  # north-up origin
    write_geo_tif(root / "raw" / "hebei-forestry" / region / "Images" / f"{tid:08d}.tif", lon, lat)
    write_png_header(root / "raw" / "hebei-forestry" / region / "Masks" / f"{tid:08d}.png")
    return fill


def fake_dataset(root: Path, fill_overrides: dict[str, float] | None = None) -> Path:
    """12 spatial blocks per region (4 x 3, 6-tile spacing), one tile each."""
    fill_overrides = fill_overrides or {}
    tiles: dict[str, dict] = {}
    tid = 0
    for region in ("neiqiu", "zhangbei"):
        for by in range(3):
            for bx in range(4):
                key = f"{region}/{tid:08d}"
                fill = fill_overrides.get(key, 0.0)
                make_tile(root, region, tid, ix=bx * 6, iy=by * 6, fill=fill)
                tiles[key] = {
                    "fill_fraction": fill,
                    "white_fraction": fill,
                    "black_fraction": 0.0,
                    "label_classes": [0, 1, 2],
                    "fg_fraction": 0.5,
                }
                tid += 1
    qc = root / "derived" / "hebei-forestry" / "tile_qc.json"
    qc.parent.mkdir(parents=True, exist_ok=True)
    qc.write_text(json.dumps({"tiles": tiles}), encoding="utf-8")
    return root


def test_task_registered_with_three_rgb_classes() -> None:
    task = _task()
    assert task.dataset_id == "Hebei-Forestry"
    assert task.num_outputs == 3
    assert task.ignore_index is None
    assert task.background_class == 0
    assert task.bands == ["RED", "GREEN", "BLUE"]
    assert task.primary_metric.name == "mean_iou"


def test_builder_assigns_spatial_blocks_and_filters_fill(tmp_path: Path) -> None:
    task = _task()
    root = fake_dataset(tmp_path, fill_overrides={"neiqiu/00000000": 0.5, "zhangbei/00000012": 0.9})
    samples = builder_for("Hebei-Forestry")(root, task)
    assert len(samples) == 24 - 2

    by_id = {s.sample_id: s for s in samples}
    assert "neiqiu_00000000" not in by_id
    assert "zhangbei_00000012" not in by_id
    kept = by_id["neiqiu_00000001"]
    assert kept.split in {"train", "validation", "test"}
    assert kept.group_id == "neiqiu_b00_01"
    assert kept.image_paths == ["raw/hebei-forestry/neiqiu/Images/00000001.tif"]
    assert kept.label_path == "raw/hebei-forestry/neiqiu/Masks/00000001.png"
    assert kept.crs == "EPSG:4326"
    assert kept.window == [0, 0, 1024, 1024]
    assert kept.gsd_m == pytest.approx(0.45)
    assert kept.gsd_measured_m is not None
    assert kept.valid_fraction == pytest.approx(1.0)
    assert validate_sample(kept, task) == []

    # no block spans more than one split
    splits: dict[str, set[str]] = {}
    for sample in samples:
        splits.setdefault(sample.group_id, set()).add(sample.split)
    assert all(len(v) == 1 for v in splits.values())
    assert {s for s in ("train", "validation", "test") if any(x.split == s for x in samples)} == {
        "train",
        "validation",
        "test",
    }
    assert kept.valid_fraction <= 1.0 and kept.valid_fraction > 1.0 - MAX_FILL_FRACTION


def test_builder_reports_missing_qc(tmp_path: Path) -> None:
    root = fake_dataset(tmp_path)
    (root / "derived" / "hebei-forestry" / "tile_qc.json").unlink()
    with pytest.raises(ManifestBuildError, match="tile QC"):
        builder_for("Hebei-Forestry")(root, _task())


def test_builder_rejects_overlapping_tiles(tmp_path: Path) -> None:
    root = fake_dataset(tmp_path)
    # Shift one tile by 2% of a tile: it overlaps its neighbour by ~98% and is
    # no longer on the regular 1024-px lattice.
    write_geo_tif(
        root / "raw" / "hebei-forestry" / "neiqiu" / "Images" / "00000001.tif",
        LON0 + 6 * RES_DEG * 1024 + 0.02 * RES_DEG * 1024,
        LAT0 + RES_DEG * 1024,
    )
    with pytest.raises(ManifestBuildError, match="regular 1024-px grid"):
        builder_for("Hebei-Forestry")(root, _task())


def test_builder_rejects_illegal_mask_class_from_qc_and_png(tmp_path: Path) -> None:
    root = fake_dataset(tmp_path)
    qc_path = root / "derived" / "hebei-forestry" / "tile_qc.json"
    payload = json.loads(qc_path.read_text(encoding="utf-8"))
    mask = root / "raw" / "hebei-forestry" / "neiqiu" / "Masks" / "00000000.png"
    payload["tiles"]["neiqiu/00000000"].update(
        {"label_classes": [0, 1, 2, 3], "mask_sha256": file_sha256(mask)}
    )
    qc_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ManifestBuildError, match="illegal mask class"):
        builder_for("Hebei-Forestry")(root, _task())

    # Without label_classes in QC the builder must still inspect a real PNG.
    root2 = fake_dataset(tmp_path / "png")
    qc_path2 = root2 / "derived" / "hebei-forestry" / "tile_qc.json"
    payload2 = json.loads(qc_path2.read_text(encoding="utf-8"))
    for entry in payload2["tiles"].values():
        entry.pop("label_classes", None)
    qc_path2.write_text(json.dumps(payload2), encoding="utf-8")
    write_png_gray(
        root2 / "raw" / "hebei-forestry" / "neiqiu" / "Masks" / "00000000.png",
        bad_value=3,
    )
    with pytest.raises(ManifestBuildError, match="illegal mask class"):
        builder_for("Hebei-Forestry")(root2, _task())


def test_builder_rejects_inconsistent_fill_and_filters_both_fills(tmp_path: Path) -> None:
    root = fake_dataset(tmp_path)
    qc_path = root / "derived" / "hebei-forestry" / "tile_qc.json"
    payload = json.loads(qc_path.read_text(encoding="utf-8"))
    entry = payload["tiles"]["neiqiu/00000000"]
    entry.update({"white_fraction": 0.0625, "black_fraction": 0.0625, "fill_fraction": 0.0625})
    qc_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ManifestBuildError, match="white\\+black"):
        builder_for("Hebei-Forestry")(root, _task())

    entry["fill_fraction"] = 0.125
    qc_path.write_text(json.dumps(payload), encoding="utf-8")
    samples = builder_for("Hebei-Forestry")(root, _task())
    assert "neiqiu_00000000" not in {sample.sample_id for sample in samples}
    assert len(samples) == 24 - 1


def test_builder_binds_qc_stats_to_current_mask_and_image(tmp_path: Path) -> None:
    root = fake_dataset(tmp_path)
    mask = root / "raw" / "hebei-forestry" / "neiqiu" / "Masks" / "00000000.png"
    image = root / "raw" / "hebei-forestry" / "neiqiu" / "Images" / "00000000.tif"
    write_png_gray(mask)
    qc_path = root / "derived" / "hebei-forestry" / "tile_qc.json"
    payload = json.loads(qc_path.read_text(encoding="utf-8"))
    entry = payload["tiles"]["neiqiu/00000000"]
    entry.update({"mask_sha256": file_sha256(mask), "image_sha256": file_sha256(image)})
    qc_path.write_text(json.dumps(payload), encoding="utf-8")
    # Bound QC matching the files on disk builds fine.
    assert len(builder_for("Hebei-Forestry")(root, _task())) == 24

    # Swap the mask for an illegal-class PNG; the stale QC must not pass it.
    write_png_gray(mask, bad_value=3)
    with pytest.raises(ManifestBuildError, match="mask no longer matches tile QC"):
        builder_for("Hebei-Forestry")(root, _task())

    # Restore a valid mask and hash, then replace the image bytes: stale fill
    # stats must be rejected as well.
    write_png_gray(mask)
    entry["mask_sha256"] = file_sha256(mask)
    qc_path.write_text(json.dumps(payload), encoding="utf-8")
    image.write_bytes(image.read_bytes() + b"\0")
    with pytest.raises(ManifestBuildError, match="image no longer matches tile QC"):
        builder_for("Hebei-Forestry")(root, _task())


def test_builder_ignores_unbound_legacy_label_classes_and_decodes_png(tmp_path: Path) -> None:
    root = fake_dataset(tmp_path)
    qc_path = root / "derived" / "hebei-forestry" / "tile_qc.json"
    payload = json.loads(qc_path.read_text(encoding="utf-8"))
    entry = payload["tiles"]["neiqiu/00000000"]
    entry["label_classes"] = [0, 1, 2]  # stale QC class list, no mask_sha256 binding
    entry.pop("mask_sha256", None)
    qc_path.write_text(json.dumps(payload), encoding="utf-8")
    write_png_gray(
        root / "raw" / "hebei-forestry" / "neiqiu" / "Masks" / "00000000.png",
        bad_value=3,
    )
    with pytest.raises(ManifestBuildError, match="illegal mask class"):
        builder_for("Hebei-Forestry")(root, _task())


def test_png16_sub_filter_decodes_with_two_byte_pixels(tmp_path: Path) -> None:
    png = tmp_path / "mask16.png"
    write_png_gray16_sub(png)
    assert _png_unique_values(png) == {1, 2}

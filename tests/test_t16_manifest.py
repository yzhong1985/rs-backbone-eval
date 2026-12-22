"""CPU-only tests for the T16 (Hebei forestry) task and manifest builder."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from rs_backbone_eval.data.datasets import builder_for
from rs_backbone_eval.data.datasets.hebei_forestry import MAX_FILL_FRACTION
from rs_backbone_eval.data.datasets.sen1floods11 import ManifestBuildError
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

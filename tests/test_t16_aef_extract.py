"""Synthetic checks for the T16 AEF 2024 extractor (review P2 fixes 2026-12-23).

Skipped where rasterio is absent (root env); raster IO lives in worker envs.
Covers:

* cache identity: an existing ``.npz`` is reused only while the source COG
  identity (path/size/mtime), year, grid and tile transform match; replacing
  the COG content forces a re-extract instead of returning stale codes;
* NoData join: a cell read as NoData from an earlier overlapping COG does not
  claim the cell, so a later COG can still fill it.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
import rasterio  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "t16_aef_extract.py"
WEST, NORTH = 114.0, 37.0
COG_RES = 1e-4  # degrees; one COG pixel per 16 px of the 1024 tile
TILE_PX = 6.25e-6  # 1024 px * 6.25e-6 = 64 cells * 1e-4 deg


def load_module():
    spec = importlib.util.spec_from_file_location("t16_aef_extract", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_cog(path: Path, value: int) -> None:
    data = np.full((64, 64, 64), value, dtype=np.int8)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=64,
        height=64,
        count=64,
        dtype="int8",
        crs="EPSG:4326",
        transform=from_origin(WEST, NORTH, COG_RES, COG_RES),
    ) as dst:
        dst.write(data)


def tile_row(sample_id: str = "neiqiu_00000001") -> dict:
    return {
        "task_id": "T16",
        "sample_id": sample_id,
        "transform": [TILE_PX, 0.0, WEST, 0.0, -TILE_PX, NORTH],
        "window": [0, 0, 1024, 1024],
    }


def extract(module, cogs: list[Path], out_dir: Path, row: dict, *, force: bool = False) -> dict:
    module._DS.clear()
    infos = [module._cog_info(path) for path in cogs]
    module._init_worker(infos, str(out_dir), 2024, 64, force)
    return module._extract_one(row)


def test_cache_is_bound_to_source_cog_identity(tmp_path: Path) -> None:
    module = load_module()
    cog = tmp_path / "zone.tiff"
    write_cog(cog, 19)
    out = tmp_path / "out"
    out.mkdir()
    row = tile_row()

    first = extract(module, [cog], out, row)
    assert not first.get("skipped")
    with np.load(out / f"{row['sample_id']}.npz") as payload:
        assert payload["year"] == 2024
        assert int(np.unique(payload["codes"])[0]) == 19
        assert payload["transform"].tolist() == row["transform"]

    second = extract(module, [cog], out, row)
    assert second.get("skipped") is True

    # Replace the COG bytes in place (same filename): the cached grid must be
    # treated as stale and re-extracted, not returned as the old value 19.
    write_cog(cog, 44)
    stat = cog.stat()
    os.utime(cog, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    third = extract(module, [cog], out, row)
    assert not third.get("skipped")
    with np.load(out / f"{row['sample_id']}.npz") as payload:
        assert int(np.unique(payload["codes"])[0]) == 44

    # Changing the tile transform invalidates the grid as well.
    row2 = dict(row, transform=[TILE_PX, 0.0, WEST + 0.01, 0.0, -TILE_PX, NORTH])
    infos = [module._cog_info(cog)]
    module._init_worker(infos, str(out), 2024, 64, False)
    current, _ = module._npz_is_current(out / f"{row['sample_id']}.npz", row2, infos, 2024, 64)
    assert current is False


def test_nodata_from_earlier_cog_does_not_block_later_valid_cog(tmp_path: Path) -> None:
    module = load_module()
    empty = tmp_path / "empty.tiff"
    valid = tmp_path / "valid.tiff"
    write_cog(empty, -128)
    write_cog(valid, 44)
    row = tile_row()

    out = tmp_path / "out_a"
    out.mkdir()
    result = extract(module, [empty, valid], out, row)
    assert not result.get("skipped")
    assert result["valid_share"] == pytest.approx(1.0)
    with np.load(out / f"{row['sample_id']}.npz") as payload:
        assert payload["valid_share"] == pytest.approx(1.0)
        assert int(np.unique(payload["codes"])[0]) == 44

    # When the valid COG comes first, later NoData must not overwrite it.
    out_b = tmp_path / "out_b"
    out_b.mkdir()
    result_b = extract(module, [valid, empty], out_b, row)
    assert result_b["valid_share"] == pytest.approx(1.0)
    with np.load(out_b / f"{row['sample_id']}.npz") as payload:
        assert int(np.unique(payload["codes"])[0]) == 44


def test_metadata_only_cache_without_codes_is_not_reused(tmp_path: Path) -> None:
    """Review 2026-12-24: cache reuse and preflight must reject an NPZ without codes."""
    module = load_module()
    cog = tmp_path / "zone.tiff"
    write_cog(cog, 19)
    out = tmp_path / "out"
    out.mkdir()
    row = tile_row()
    extract(module, [cog], out, row)
    path = out / f"{row['sample_id']}.npz"
    with np.load(path) as payload:
        data = {key: payload[key] for key in payload.files if key != "codes"}
    np.savez_compressed(path, **data)

    infos = [module._cog_info(cog)]
    current, _ = module._npz_is_current(path, row, infos, 2024, 64)
    assert current is False

    module._DS.clear()
    module._init_worker(infos, str(out), 2024, 64, False)
    result = module._extract_one(row)
    assert not result.get("skipped")
    with np.load(path) as payload:
        assert payload["codes"].shape == (64, 64, 64)
        assert int(np.unique(payload["codes"])[0]) == 19


def test_cli_summary_source_ids_capture_limit_reextract_mixing(tmp_path: Path, monkeypatch) -> None:
    """Review 2026-12-24 P1: --limit after source change leaves stale peer tile.

    Extraction with source A over two tiles, then source B with --limit 1,
    rewrites the summary's source_cog_ids and tile 1 but leaves tile 2 from A;
    the training preflight test verifies this mismatch is rejected.
    """
    import sys

    module = load_module()
    tiles = tmp_path / "t16-aef2024" / "tiles"
    tiles.mkdir(parents=True)
    cog = tiles / "zone.tiff"
    write_cog(cog, 44)
    manifest = tmp_path / "manifest.jsonl"
    rows = [tile_row("neiqiu_00000001"), tile_row("neiqiu_00000002")]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    data = tmp_path / "data"

    class InlinePool:
        def __init__(self, max_workers=None, initializer=None, initargs=()):
            if initializer is not None:
                initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def map(self, func, items, chunksize=1):
            return [func(item) for item in items]

    monkeypatch.setattr(module, "ProcessPoolExecutor", InlinePool)

    def run(limit: int) -> None:
        module._DS.clear()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "t16_aef_extract.py",
                "--data-root",
                str(data),
                "--manifest",
                str(manifest),
                "--tiles",
                str(tiles),
                "--year",
                "2024",
                "--workers",
                "1",
                "--limit",
                str(limit),
            ],
        )
        assert module.main() == 0

    run(0)
    summary_a = json.loads((data / "derived" / "t16-aef2024" / "summary.json").read_text())
    assert summary_a["source_cog_ids"] == [module._cog_info(cog)["id"]]
    with np.load(data / "derived" / "t16-aef2024" / "neiqiu_00000002.npz") as payload:
        assert int(np.unique(payload["codes"])[0]) == 44

    write_cog(cog, 15)
    stat = cog.stat()
    os.utime(cog, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    run(1)
    summary_b = json.loads((data / "derived" / "t16-aef2024" / "summary.json").read_text())
    ids_b = summary_b["source_cog_ids"]
    assert ids_b != summary_a["source_cog_ids"]
    with np.load(data / "derived" / "t16-aef2024" / "neiqiu_00000001.npz") as payload:
        assert int(np.unique(payload["codes"])[0]) == 15
        tile1_ids = sorted(str(x) for x in payload["cog_ids"].tolist())
    with np.load(data / "derived" / "t16-aef2024" / "neiqiu_00000002.npz") as payload:
        tile2_ids = sorted(str(x) for x in payload["cog_ids"].tolist())
    assert tile1_ids == ids_b
    assert tile2_ids != ids_b
    assert module._validate_source_year(tiles, 2024, None) is None


def test_source_year_must_match_tiles_provenance(tmp_path: Path) -> None:
    module = load_module()
    good = tmp_path / "t16-aef2024" / "tiles"
    bad = tmp_path / "t16-aef2017" / "tiles"
    no_marker = tmp_path / "mystery" / "tiles"
    module._validate_source_year(good, 2024, None)
    module._validate_source_year(good, 2024, 2024)
    module._validate_source_year(no_marker, 2024, 2024)
    with pytest.raises(SystemExit, match="belong to AEF year"):
        module._validate_source_year(bad, 2024, None)
    with pytest.raises(SystemExit, match="disagrees"):
        module._validate_source_year(good, 2024, 2017)
    with pytest.raises(SystemExit, match="cannot verify"):
        module._validate_source_year(no_marker, 2024, None)


def test_source_year_must_match_resolved_symlink_provenance(tmp_path: Path, monkeypatch) -> None:
    """Review 2026-12-25 P2: a 2024 directory symlinking 2017 COGs must be rejected."""
    import sys

    module = load_module()
    real_2017 = tmp_path / "t16-aef2017" / "tiles"
    real_2017.mkdir(parents=True)
    source = real_2017 / "zone.tiff"
    write_cog(source, 7)
    tiles_2024 = tmp_path / "t16-aef2024" / "tiles"
    tiles_2024.mkdir(parents=True)
    link = tiles_2024 / "zone.tiff"
    link.symlink_to(source)

    with pytest.raises(SystemExit, match="resolves to AEF year"):
        module._validate_source_year(tiles_2024, 2024, None)
    with pytest.raises(SystemExit, match="resolves to AEF year"):
        module._validate_source_year(tiles_2024, 2024, 2024)

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(tile_row()) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "t16_aef_extract.py",
            "--data-root",
            str(tmp_path / "data"),
            "--manifest",
            str(manifest),
            "--tiles",
            str(tiles_2024),
            "--year",
            "2024",
            "--workers",
            "1",
        ],
    )
    with pytest.raises(SystemExit, match="resolves to AEF year"):
        module.main()
    assert not (tmp_path / "data" / "derived" / "t16-aef2024" / "summary.json").exists()


def test_cli_native10m_grid_extraction_shape_and_metadata(tmp_path: Path, monkeypatch) -> None:
    """Native ~10m grid mode writes variable HxW codes and new cache directory."""
    import sys

    module = load_module()
    tiles = tmp_path / "t16-aef2024" / "tiles"
    tiles.mkdir(parents=True)
    cog = tiles / "zone.tiff"
    write_cog(cog, 33)
    row = tile_row("neiqiu_00000001")
    height, width = module.native10m_grid_shape(row)
    assert (height, width) != (64, 64)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    data = tmp_path / "data"

    class InlinePool:
        def __init__(self, max_workers=None, initializer=None, initargs=()):
            if initializer is not None:
                initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def map(self, func, items, chunksize=1):
            return [func(item) for item in items]

    monkeypatch.setattr(module, "ProcessPoolExecutor", InlinePool)

    def run() -> None:
        module._DS.clear()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "t16_aef_extract.py",
                "--data-root",
                str(data),
                "--manifest",
                str(manifest),
                "--tiles",
                str(tiles),
                "--year",
                "2024",
                "--grid",
                "native10m",
                "--workers",
                "1",
                "--limit",
                "1",
            ],
        )
        assert module.main() == 0

    run()
    out_dir = data / "derived" / "t16-aef2024-native10m"
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["grid_mode"] == "native10m"
    assert summary["aef_size"] is None
    assert summary["source_cog_ids"] == [module._cog_info(cog)["id"]]
    with np.load(out_dir / f"{row['sample_id']}.npz") as payload:
        assert str(payload["grid_mode"]) == "native10m"
        assert (int(payload["grid_h"]), int(payload["grid_w"])) == (height, width)
        assert payload["codes"].shape == (64, height, width)
        assert payload["codes"].dtype == np.int8
        assert int(np.unique(payload["codes"])[0]) == 33
    run()
    assert json.loads((out_dir / "summary.json").read_text())["new_tiles"] == 0

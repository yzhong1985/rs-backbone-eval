"""Synthetic checks for the T15 AEF extraction and QC fixes (review 2026-12-15).

Skipped where rasterio is absent (root environment): raster IO lives in the
worker environments, consistent with tests/test_aef_extract.py. CPU only, no
external data - every input is a small synthetic GeoTIFF in ``tmp_path``.

Covers (review 2026-12-15 P2 follow-ups):

* a 20 m overview request is served from the COG overview level: every 2x2
  native block is ``[[50, 50], [50, 54]]`` so the averaged overview is exactly
  51 everywhere, a value no native cell ever holds;
* cross-boundary coverage is reported from the destination valid mask, so a
  partial overlap reports ``valid_share < 1.0`` and out-of-bounds cells stay
  zero;
* the sidecar cache is only reused when year, resolution AND extraction
  version all match - a 20 m -> 40 m rerun must not reuse the old grid;
* the PCA context rectangle is scaled from crop cells to the resized image.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
import rasterio  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXTRACT_PATH = ROOT / "scripts" / "t15_aef_extract.py"
VISUALIZE_PATH = ROOT / "scripts" / "t15_visualize.py"
AUDIT_PATH = ROOT / "scripts" / "t15_align_audit.py"

WEST, NORTH, NATIVE = 500000.0, 5200000.0, 10.0


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_aef_tif(path: Path, size: int) -> None:
    """64-band 10 m raster whose 2x overview (average) is the constant 20.

    Every 2x2 native block holds ``[[10, 10], [10, 50]]``: the overview
    average is exactly 20, while no native cell is 20. A 20 m read that
    returns 20 everywhere was served from the overview level; a full
    resolution nearest read would return 10 or 50. The quadratic decode
    separates 20 from both native codes by > 0.01.
    """
    block = np.array([[10, 10], [10, 50]], dtype="int8")
    data = np.tile(block, (64, size // 2, size // 2))
    profile = dict(
        driver="GTiff",
        height=size,
        width=size,
        count=64,
        dtype="int8",
        nodata=-128,
        transform=from_origin(WEST, NORTH, NATIVE, NATIVE),
        crs="EPSG:32651",
    )
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(data)
    with rasterio.open(path, "r+") as dataset:
        dataset.build_overviews([2], resampling=Resampling.average)


def decode(codes: np.ndarray) -> np.ndarray:
    return (np.sign(codes) * (np.abs(codes) / 127.5) ** 2).astype(np.float32)


def test_overview_request_is_served_from_the_overview_level(tmp_path: Path) -> None:
    module = load_module(EXTRACT_PATH, "t15_aef_extract_test")
    write_aef_tif(tmp_path / "aef.tif", size=32)
    # 4x4 cells at 20 m, fully inside the 320 m scene.
    e0, n0 = WEST + 40.0, NORTH - 300.0
    e1, n1 = e0 + 80.0, n0 + 80.0
    features, cell_x, cell_y, coverage = module.read_aef_overview(
        str(tmp_path / "aef.tif"), e0, n0, e1, n1, 20.0
    )
    assert (cell_x, cell_y) == (20.0, 20.0)
    assert coverage == 1.0
    assert features.shape == (64, 4, 4)
    got = features.astype(np.float32)
    assert np.allclose(got, decode(np.full_like(got, 20.0)), atol=1e-3)
    # Native nearest subsampling could only produce 10 or 50.
    assert abs(got - decode(np.full_like(got, 10.0))).max() > 0.01
    assert abs(got - decode(np.full_like(got, 50.0))).max() > 0.01


def test_partial_coverage_is_reported_from_the_valid_mask(tmp_path: Path) -> None:
    module = load_module(EXTRACT_PATH, "t15_aef_extract_test")
    # 16 px wide scene: the request runs 80 m past the eastern edge.
    write_aef_tif(tmp_path / "aef.tif", size=16)
    e0, n0 = WEST + 40.0, NORTH - 160.0
    e1, n1 = e0 + 160.0, n0 + 80.0
    features, cell_x, cell_y, coverage = module.read_aef_overview(
        str(tmp_path / "aef.tif"), e0, n0, e1, n1, 20.0
    )
    assert (cell_x, cell_y) == (20.0, 20.0)
    # 8 requested columns, 6 with their centre inside the scene -> 0.75.
    assert coverage == pytest.approx(0.75)
    assert (features[:, :, :6] != 0).any()
    assert (features[:, :, 6:] == 0).all()


def test_sidecar_cache_requires_version_year_and_cell(tmp_path: Path) -> None:
    module = load_module(EXTRACT_PATH, "t15_aef_extract_test")
    sidecar = tmp_path / "scene.json"
    sidecar.write_text(
        json.dumps({"version": module.EXTRACTION_VERSION, "year": 2025, "cell": 20.0}),
        encoding="utf-8",
    )
    assert module.sidecar_is_reusable(sidecar, 2025, 20.0)
    assert not module.sidecar_is_reusable(sidecar, 2025, 40.0)  # resolution change
    assert not module.sidecar_is_reusable(sidecar, 2017, 20.0)  # year change
    stale = json.loads(sidecar.read_text())
    del stale["version"]  # pre-version grid: must be recomputed
    sidecar.write_text(json.dumps(stale), encoding="utf-8")
    assert not module.sidecar_is_reusable(sidecar, 2025, 20.0)
    sidecar.write_text("{not json", encoding="utf-8")
    assert not module.sidecar_is_reusable(sidecar, 2025, 20.0)
    assert not module.sidecar_is_reusable(tmp_path / "missing.json", 2025, 20.0)


def test_context_box_pixels_scales_crop_cells_to_the_image() -> None:
    pytest.importorskip("matplotlib")
    module = load_module(VISUALIZE_PATH, "t15_visualize_test")
    crop = np.zeros((64, 10, 20), dtype=np.float32)
    # (top, bottom, left, right) in crop cells; the PCA image is 512 px.
    x, y, w, h = module.context_box_pixels(crop, (2, 8, 4, 12), image_size=512)
    assert x == pytest.approx(4 * 512 / 20)
    assert y == pytest.approx(2 * 512 / 10)
    assert w == pytest.approx(8 * 512 / 20)
    assert h == pytest.approx(6 * 512 / 10)


def test_cli_rerun_with_existing_grid_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache branch must use the parsed --cell-size argument.

    Regression (review 2026-12-15 P1): the reuse check read ``args.cell``
    while argparse only defines ``--cell-size`` (``args.cell_size``), so any
    rerun with an existing grid crashed with AttributeError before this
    drove the real CLI entry point end to end.
    """
    module = load_module(EXTRACT_PATH, "t15_aef_extract_cli_test")
    scenes_dir = tmp_path / "raw"
    scenes_dir.mkdir()
    write_aef_tif(scenes_dir / "scene.tiff", size=16)
    scenes_dir.joinpath("scenes.json").write_text(
        json.dumps([{"scene": "scene", "batch": "b3", "A": "scene.tiff"}]),
        encoding="utf-8",
    )
    out = tmp_path / "grids"
    out.mkdir()
    np.savez(out / "scene.npz", features=np.zeros((64, 2, 2), dtype=np.float16))
    sidecar = {
        "version": module.EXTRACTION_VERSION,
        "year": 2025,
        "cell": 20.0,
    }
    out.joinpath("scene.json").write_text(json.dumps(sidecar), encoding="utf-8")

    def run_cli(cell_size: str) -> list[dict]:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "t15_aef_extract.py",
                "--scenes",
                str(scenes_dir / "scenes.json"),
                "--raw",
                str(scenes_dir),
                "--out",
                str(out),
                "--year",
                "2025",
                "--cell-size",
                cell_size,
            ],
        )
        assert module.main() == 0
        return json.loads((out / "rollup.json").read_text(encoding="utf-8"))

    # Same request again: the cache hit must return without touching args.
    assert run_cli("20")[0]["skipped"] == "exists"

    # Resolution change: must attempt a recompute (offline stub), not crash.
    monkeypatch.setattr(module, "PARQUET", tmp_path / "no-such.parquet")
    monkeypatch.setattr(module, "official_slice", lambda *a, **k: [])
    monkeypatch.setattr(module, "find_cog", lambda *a, **k: None)
    assert run_cli("40")[0]["skipped"] == "no AEF tile"


def test_score_grid_excludes_nodata_cells_from_the_correlation() -> None:
    """A NoData boundary coinciding with an image boundary must not score 1.

    Regression (review 2026-12-15 P2): with all-zero NoData cells included, the
    shared left/right block structure manufactures a near-perfect correlation;
    the valid mask must reduce it to noise.
    """
    module = load_module(AUDIT_PATH, "t15_align_audit_test")
    rng = np.random.default_rng(3)
    feats = np.zeros((64, 8, 16), dtype=np.float32)
    feats[:, :, 8:] = (rng.normal(size=(64, 8, 8)) + 5.0).astype(np.float32)
    image = np.zeros((8, 16), dtype=np.float32)
    image[:, 8:] = (rng.normal(size=(8, 8)) + 5.0).astype(np.float32)
    valid = np.zeros((8, 16), dtype=bool)
    valid[:, 8:] = True
    unmasked = module.score_grid(feats, image)
    masked = module.score_grid(feats, image, valid)
    assert unmasked is not None and unmasked > 0.8
    assert masked is not None and masked < 0.5


def test_codes_offsets_measures_the_model_input_discrepancy() -> None:
    """Tile-exact sampling: the 16x16 codes sit on the tile-subdivision centres."""
    module = load_module(AUDIT_PATH, "t15_align_audit_codes_test")
    meta = {"east0": 1000.0, "north0": 5000.0, "cell_x": 10.0, "cell_y": 10.0}
    # Tile covering the whole 16-cell grid: offsets are pure rounding (0 here).
    offsets = module.codes_offsets(meta, (0.0, 16.0, 0.0, 16.0), (16, 16), 16)
    assert offsets["east_max"] == pytest.approx(0.0, abs=1e-6)
    assert offsets["north_max"] == pytest.approx(0.0, abs=1e-6)
    # A 4-cell tile inside the grid: nearest-cell rounding, bounded by 0.5.
    inner = module.codes_offsets(meta, (2.0, 6.0, 2.0, 6.0), (16, 16), 16)
    assert inner["east_max"] <= 0.5 + 1e-6
    assert inner["north_max"] <= 0.5 + 1e-6
    # A tile running past the grid edge: clamping bounds the walk-off instead
    # of letting the offset grow unbounded.
    clipped = module.codes_offsets(meta, (-2.0, 18.0, -2.0, 18.0), (16, 16), 16)
    assert 0.5 < clipped["north_max"] <= 2.5

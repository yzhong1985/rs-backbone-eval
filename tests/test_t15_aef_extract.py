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
    # Malformed cached values must invalidate the cache, not abort the rerun
    # with TypeError/ValueError (review 2026-12-24 P3).
    for bad_cell in ("not-a-number", [], {}, True):
        sidecar.write_text(
            json.dumps({"version": module.EXTRACTION_VERSION, "year": 2025, "cell": bad_cell}),
            encoding="utf-8",
        )
        assert not module.sidecar_is_reusable(sidecar, 2025, 20.0)
    sidecar.write_text(
        json.dumps({"version": module.EXTRACTION_VERSION, "year": 2025, "cell": None}),
        encoding="utf-8",
    )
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
    monkeypatch.setattr(module, "intersecting_entries", lambda *a, **k: [])
    assert run_cli("40")[0]["skipped"] == "no AEF tile"


def write_code_tif(path: Path, west: float, north: float, size: int, code: int) -> None:
    profile = dict(
        driver="GTiff",
        height=size,
        width=size,
        count=64,
        dtype="int8",
        nodata=-128,
        transform=from_origin(west, north, NATIVE, NATIVE),
        crs="EPSG:32651",
    )
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(np.full((64, size, size), code, dtype="int8"))


def test_10m_points_outside_the_cog_are_nodata_not_clamped(tmp_path: Path) -> None:
    """A point 15 m east of the COG edge must be zero, not the edge feature.

    Regression (review 2026-12-15 P1): read_aef_window clipped rows/cols, so
    out-of-COG points received edge features and coverage stayed 100%.
    """
    module = load_module(EXTRACT_PATH, "t15_aef_extract_points_test")
    write_code_tif(tmp_path / "aef.tif", WEST, NORTH, 16, 60)
    xs = np.array([WEST + 80.0, WEST + 160.0 + 15.0])
    ys = np.array([NORTH - 80.0, NORTH - 80.0])
    features, coverage = module.read_aef_points(str(tmp_path / "aef.tif"), xs, ys)
    assert coverage == pytest.approx(0.5)
    assert (features[:, 0] != 0).all()
    assert (features[:, 1] == 0).all()


def test_multi_cog_mosaic_fills_the_union_for_both_resolutions(tmp_path: Path) -> None:
    """Both pythons mosaic the intersecting COGs and share NoData rules."""
    module = load_module(EXTRACT_PATH, "t15_aef_extract_mosaic_test")
    left = tmp_path / "left.tif"
    right = tmp_path / "right.tif"
    write_code_tif(left, WEST, NORTH, 16, 60)
    write_code_tif(right, WEST + 160.0, NORTH, 16, 90)
    # 32 x 10 m wide union, request 320 m at 20 m -> 16 cells spanning both.
    e0, n0 = WEST, NORTH - 160.0
    feats10, cov10 = module.read_aef_points(
        [str(left), str(right)], [e0 + 80.0, e0 + 240.0], [n0 + 80.0, n0 + 80.0]
    )
    assert cov10 == pytest.approx(1.0)
    assert feats10[:, 0].max() > 0 and feats10[:, 1].max() > 0
    feats20, cell_x, cell_y, cov20 = module.read_aef_overview(
        [str(left), str(right)], e0, n0, e0 + 320.0, n0 + 80.0, 20.0
    )
    assert cov20 == pytest.approx(1.0)
    assert feats20.shape[1:] == (4, 16)
    assert (feats20 != 0).any(axis=0).all()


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


def test_yearscan_tile_bounds_use_window_local_coordinates() -> None:
    """The window transform already includes the tile offset (review P1)."""
    import rasterio.transform

    module = load_module(ROOT / "scripts" / "t15_yearscan_all.py", "t15_yearscan_all_bounds")
    meta = {
        "crs": "EPSG:32651",
        "east0": 0.0,
        "north0": 0.0,
        "cell_x": 10.0,
        "cell_y": 10.0,
        "grid": (1000, 1000),
    }
    # Tile at scene pixel x=768, y=500 with 4 m pixels; window-local origin.
    west = 768 * 4.0
    north = 5000.0
    transform = rasterio.transform.Affine(4.0, 0.0, west, 0.0, -4.0, north)
    row0, row1, col0, col1 = module.tile_bounds_cells(transform, "EPSG:32651", meta)
    assert col0 == int(np.floor(west / 10.0))
    assert col1 == int(np.ceil((west + 512 * 4.0) / 10.0)) + 1
    assert row0 == int(np.floor((north - 512 * 4.0) / 10.0))
    assert row1 == int(np.ceil(north / 10.0)) + 1


def test_temporal_probe_uses_common_geographic_cells() -> None:
    """Both AEF years are indexed at the same geographic points (review P2)."""
    module = load_module(ROOT / "scripts" / "t15_temporal_probe.py", "t15_temporal_probe_test")
    meta17 = {"east0": 0.0, "north0": 0.0, "cell_x": 10.0, "cell_y": 10.0}
    meta25 = {"east0": 0.0, "north0": 0.0, "cell_x": 10.0, "cell_y": 10.0}
    grid25 = np.zeros((64, 4, 4), dtype=np.float32)
    grid25[0, 1, 1] = 7.0
    rows = np.array([[1, 1], [0, 0]])
    cols = np.array([[1, 2], [0, 1]])
    feats17 = np.zeros((64, 4), dtype=np.float32)
    _, feats25, in_bounds = module.common_cell_features(feats17, meta17, rows, cols, grid25, meta25)
    assert np.asarray(in_bounds).ravel().tolist() == [True] * 4
    assert feats25[0, 0] == 7.0
    assert feats25[0, 1] == 0.0


def test_codes_offsets_uses_point_projection_on_rotated_imagery() -> None:
    """Independent audit: project the 16x16 centres through a rotated transform."""
    import rasterio.transform

    module = load_module(AUDIT_PATH, "t15_align_audit_codes_test")
    meta = {
        "crs": "EPSG:32651",
        "east0": 0.0,
        "north0": 0.0,
        "cell_x": 10.0,
        "cell_y": 10.0,
    }
    transform = (
        rasterio.transform.Affine.translation(500.0, 1500.0)
        * rasterio.transform.Affine.rotation(15.0)
        * rasterio.transform.Affine.scale(1.0, -1.0)
    )
    size = 16
    step = 512.0 / size
    centres = (np.arange(size) + 0.5) * step
    col_px, row_px = np.meshgrid(centres, centres)
    east, north = transform * (col_px.ravel(), row_px.ravel())
    east = np.asarray(east).reshape(size, size)
    north = np.asarray(north).reshape(size, size)
    rows = np.floor(north / meta["cell_y"]).astype(int)
    cols = np.floor(east / meta["cell_x"]).astype(int)
    offsets = module.codes_offsets(
        meta, rows, cols, transform, "EPSG:32651", 0, 0, (400, 400), size
    )
    assert offsets["east_max"] <= 0.5 + 1e-6
    assert offsets["north_max"] <= 0.5 + 1e-6


def test_10m_extraction_samples_cell_centres_on_north_up_cog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """North-up COG: south row must be the southern cell, not NoData + shift.

    Regression (review P1 2026-12-23): the extractor built a grid of cell
    corners ``e0 + k*cell`` (with an extra boundary row/col); for a north-up
    raster the south row landed one pixel outside the COG (NoData) and every
    following row was shifted by one cell.  The fixed entry samples centres
    ``e0 + (k+0.5)*cell`` and emits exactly the snapped cell grid.
    """
    module = load_module(EXTRACT_PATH, "t15_aef_extract_north_up_test")
    raw = tmp_path / "raw"
    raw.mkdir()
    raw.joinpath("scenes.json").write_text(
        json.dumps([{"scene": "scene", "batch": "b3", "A": "scene.tiff"}]),
        encoding="utf-8",
    )
    # EPSG:32651 raw scene whose UTM bounds (500002..500638, 5199362..5199998)
    # snap to e0=500000, e1=500640 (64 cells), n0=5199360, n1=5200000.
    with rasterio.open(
        raw / "scene.tiff",
        "w",
        driver="GTiff",
        width=64,
        height=64,
        count=1,
        dtype="uint8",
        crs="EPSG:32651",
        transform=from_origin(500002.0, 5199998.0, 9.9375, 9.9375),
    ) as dst:
        dst.write(np.zeros((1, 64, 64), dtype="uint8"))
    cog = tmp_path / "north_up.tiff"
    with rasterio.open(
        cog,
        "w",
        driver="GTiff",
        width=64,
        height=64,
        count=64,
        dtype="int8",
        nodata=-128,
        crs="EPSG:32651",
        transform=from_origin(500000.0, 5200000.0, 10.0, 10.0),
    ) as dst:
        data = np.zeros((64, 64, 64), dtype="int8")
        # North-up raster row r (from north) gets code 64-r: south raster row
        # 63 has code 1, so the south-up output grid row j must hold code j+1.
        data[0] = (64 - np.arange(64, dtype=np.int16))[:, None].astype("int8")
        dst.write(data)

    def fake_slice(parquet: object, year: int, zone: str) -> dict:
        return {
            "entries": [
                {
                    "path": str(cog),
                    "bounds": [500000.0, 5199360.0, 500640.0, 5200000.0],
                }
            ]
        }

    monkeypatch.setattr(module, "official_slice", fake_slice)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "t15_aef_extract.py",
            "--scenes",
            str(raw / "scenes.json"),
            "--raw",
            str(raw),
            "--out",
            str(out),
            "--year",
            "2024",
            "--cell-size",
            "10",
            "--workers",
            "1",
        ],
    )
    assert module.main() == 0
    report = json.loads((out / "rollup.json").read_text(encoding="utf-8"))[0]
    assert report["grid"] == [64, 64]
    assert report["version"] == module.EXTRACTION_VERSION == 4
    with np.load(out / "scene.npz") as payload:
        features = payload["features"]
        assert features.shape == (64, 64, 64)
        assert float(payload["east0"]) == 500000.0
        assert float(payload["north0"]) == 5199360.0
        # band 0 codes decoded from the quadratic AEF encoding; grid row j
        # (south-up) must equal the source raster row 63-j -> code j+1.
        codes = np.sqrt(np.maximum(features[0].astype(np.float64), 0.0)) * 127.5
        np.testing.assert_allclose(
            codes, np.broadcast_to(np.arange(1, 65)[:, None], (64, 64)), atol=0.02
        )


def test_align_audit_handles_none_flip_scores_under_partial_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flip view with no overlapping valid cells must yield null, not crash.

    Regression (review P2 2026-12-23): 30 valid cells in the identity view
    passed the >=20 gate, but the flipped mask overlapped zero image cells;
    ``score_grid`` returned None and ``round(None)`` aborted the whole audit.
    """
    module = load_module(AUDIT_PATH, "t15_align_audit_none_test")
    sid = "scene__y00000_x00000"
    grid = np.zeros((64, 8, 10), dtype=np.float16)
    grid[:, :3, :] = 1.0  # 30 valid cells (top three rows)
    aef_root = Path("/tmp/nonexistent-aef-root")

    class FakeGeom:
        def __init__(self) -> None:
            self.aef_root = aef_root
            self.meta = {
                "scene": {
                    "crs": "EPSG:32651",
                    "east0": 0.0,
                    "north0": 0.0,
                    "cell_x": 10.0,
                    "cell_y": 10.0,
                }
            }
            self.boxes = {sid: (0, 8, 0, 10)}
            self.sample_rows = {sid: np.zeros((16, 16), dtype=np.int32)}
            self.sample_cols = {sid: np.zeros((16, 16), dtype=np.int32)}

    geom = FakeGeom()
    monkeypatch.setitem(module._AEF_GRIDS, (aef_root, "scene"), grid)
    monkeypatch.setattr(
        module,
        "sample_window",
        lambda scene_path, row, col: (
            np.zeros((512, 512), dtype=np.float32),
            rasterio.transform.Affine.identity(),
            "EPSG:32651",
        ),
    )
    monkeypatch.setattr(
        module,
        "sample_cells",
        lambda grey, transform, crs, meta, rows, cols: np.where(rows < 3, 1.0, np.nan),
    )
    result = module.audit_one(
        {"sample_id": sid, "group_id": "scene"}, geom, geom, {"scene": Path("unused")}
    )
    assert result["2017"]["flipud"] is None
    assert result["2017"]["identity"] is not None
    assert result["2025"]["flipud"] is None

"""Unit tests for the T8 AEF extraction (numpy-only; GDAL/scikit-learn not needed)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "t8_aef_extract.py"


def load_module():
    spec = importlib.util.spec_from_file_location("t8_aef_extract", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def nearest_centroid():
    """A pure-numpy fit/eval pair for the offset probe tests."""

    def fit(train_x, train_y):
        classes = np.unique(train_y)
        cents = np.array([train_x[train_y == c].mean(axis=0) for c in classes])
        return classes, cents

    def eval_(model, x, y):
        classes, cents = model
        pred = classes[np.argmin(((x[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2), axis=1)]
        return float((pred == y).mean())

    return fit, eval_


def test_utm_zone() -> None:
    module = load_module()
    assert module.utm_zone(-179.9) == 1
    assert module.utm_zone(102.6) == 48
    assert module.utm_zone(115.85) == 50
    assert module.utm_zone(126.9) == 52


def test_offset_grid_has_nominal_first_and_is_dense() -> None:
    module = load_module()
    grid = module.offset_grid()
    assert grid[0] == (0, 0)
    assert len(grid) == 49  # 7x7 including nominal
    assert all(abs(dc) <= 30 and abs(dr) <= 30 for dc, dr in grid)


def test_select_tiles_requires_intersection_and_sorts() -> None:
    module = load_module()
    tiles = {
        "a.tiff": (0.0, 0.0, 100.0, 100.0),
        "b.tiff": (95.0, 0.0, 200.0, 100.0),
        "c.tiff": (500.0, 500.0, 600.0, 600.0),
    }
    assert module.select_tiles((90.0, 10.0, 110.0, 20.0), tiles) == ["a.tiff", "b.tiff"]
    try:
        module.select_tiles((300.0, 300.0, 400.0, 400.0), tiles)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass


def test_windows_from_corners_matches_affine_math() -> None:
    module = load_module()
    # north-up 10 m grid with origin (1000.0, 5000.0); extents are given in
    # rasterio order (width=100, height=87) and are non-square on purpose
    transform = (10.0, 0.0, 1000.0, 0.0, -10.0, 5000.0)
    corners = np.array(
        [
            # exact 9x9-cell square
            [[1000.0, 5000.0], [1090.0, 5000.0], [1000.0, 4910.0], [1090.0, 4910.0]],
            # rotated chip: spans rows 0..7 and cols 0..9 -> [0, 0, 8, 10)
            [[1005.0, 4995.0], [1080.0, 4980.0], [1010.0, 4930.0], [1090.0, 4950.0]],
            # review 2026-12-08 P1 repro: a 92-column span that collapses if
            # width/height are ever swapped again (clipped to height 87)
            [[1000.0, 5000.0], [1910.0, 5000.0], [1000.0, 4920.0], [1910.0, 4920.0]],
            # review round-4 P2: chips fully outside the grid get an EMPTY
            # window, not a manufactured edge pixel (east overflow)
            [[2200.0, 5000.0], [2290.0, 5000.0], [2200.0, 4910.0], [2290.0, 4910.0]],
            # ... and the north-west overflow case
            [[900.0, 5100.0], [950.0, 5100.0], [900.0, 5050.0], [950.0, 5050.0]],
            # review round-5 P2: a chip merely TOUCHING the grid edge from
            # outside (east corner exactly on x0) has zero overlap -> empty
            [[930.0, 5000.0], [1000.0, 5000.0], [930.0, 4910.0], [1000.0, 4910.0]],
        ]
    )
    windows = module.windows_from_corners(corners, transform, 100, 87)
    # a 90 m chip covers nine full 10 m cells: the corner that lands exactly
    # on a cell edge claims no zero-width sliver (round-5 semantics)
    assert windows[0].tolist() == [0, 0, 9, 9]
    assert windows[1].tolist() == [0, 0, 7, 9]
    assert windows[2].tolist() == [0, 0, 8, 91]
    assert windows[3].tolist() == [0, 0, 0, 0]
    assert windows[4].tolist() == [0, 0, 0, 0]
    assert windows[5].tolist() == [0, 0, 0, 0]
    # in-grid windows stay inside the grid and are non-degenerate
    assert (windows[:, 0] >= 0).all() and (windows[:, 2] <= 87).all()
    assert (windows[:, 1] >= 0).all() and (windows[:, 3] <= 100).all()
    valid = (windows[:, 2] > windows[:, 0]) & (windows[:, 3] > windows[:, 1])
    assert valid.tolist() == [True, True, True, False, False, False]


def test_apply_offset_shifts_and_clamps() -> None:
    module = load_module()
    windows = np.array([[10, 20, 30, 40], [0, 0, 5, 5], [0, 0, 0, 0], [10, 2, 15, 7]])
    shifted = module.apply_offset(windows, -10, 7, 100, 87)
    assert shifted[0].tolist() == [17, 10, 37, 30]
    # review round-5 P2: a window pushed fully off the grid is empty, not a
    # repaired 1-cell edge window (the old repair returned [7, 0, 12, 1] and
    # [10, 0, 15, 1] for these two)
    assert shifted[1].tolist() == [0, 0, 0, 0]
    assert shifted[2].tolist() == [0, 0, 0, 0]
    assert shifted[3].tolist() == [0, 0, 0, 0]


def test_estimate_offset_recovers_a_planted_shift() -> None:
    """Synthetic scene: the AEF at p holds the label of p - (drow, dcol).

    ``np.roll`` semantics: ``planted[r, c] = labels[r - drow, c - dcol]``, so
    reading the label of p means sampling the AEF at ``p + (drow, dcol)`` --
    the probe must peak at ``(dc, dr) == (dcol, drow)``. The planted shift is a
    multiple of the probe grid step (10 cells).
    """
    module = load_module()
    rng = np.random.default_rng(7)
    h, w = 400, 400
    # random 20 px class patches: only the exact compensating sampling offset
    # can line the features up with the labels, every other offset is ~ chance
    patch = 20
    codes = rng.integers(1, 4, size=(h // patch, w // patch))
    labels = np.kron(codes, np.ones((patch, patch), dtype=int))
    drow, dcol = -10, 10
    planted = np.roll(np.roll(labels, drow, axis=0), dcol, axis=1)
    features = np.stack(
        [planted.astype(np.float32) * (k + 1) + rng.normal(0, 0.05, (h, w)) for k in range(4)]
    )
    valid = np.ones((h, w), dtype=bool)
    fit, eval_ = nearest_centroid()

    est = module.estimate_offset(features, labels, valid, fit, eval_, stride=8, min_points=200)
    assert est["f_peak"] is not None
    assert (est["dc"], est["dr"]) == (dcol, drow)
    assert est["f_peak"] > est["f_nominal"]


def test_estimate_offset_peaks_at_zero_when_aligned() -> None:
    module = load_module()
    rng = np.random.default_rng(3)
    h, w = 300, 300
    labels = np.zeros((h, w), dtype=np.int32)
    labels[40:120, 40:120] = 1
    labels[40:120, 180:240] = 2
    labels[160:240, 60:230] = 3
    features = np.stack(
        [labels.astype(np.float32) * (k + 1) + rng.normal(0, 0.05, (h, w)) for k in range(3)]
    )
    valid = np.ones((h, w), dtype=bool)
    fit, eval_ = nearest_centroid()

    est = module.estimate_offset(features, labels, valid, fit, eval_, stride=8, min_points=200)
    assert est["f_peak"] is not None
    assert (est["dc"], est["dr"]) == (0, 0)
    assert est["f_peak"] >= est["f_nominal"]


def test_estimate_offset_returns_unestimated_below_min_points() -> None:
    module = load_module()
    labels = np.ones((60, 60), dtype=np.int32)
    features = np.zeros((2, 60, 60), dtype=np.float32)
    fit, eval_ = nearest_centroid()
    est = module.estimate_offset(
        features, labels, np.ones((60, 60), bool), fit, eval_, stride=4, min_points=10_000
    )
    assert est["f_peak"] is None and est["margin"] == 0.0
    assert est["n"] == est["n_fit"] == est["n_eval"] == 0


def test_estimate_offset_refilters_aef_nodata_at_every_offset() -> None:
    """review 2026-12-08 P2: without per-offset NoData filtering, a shift that
    moves sampling out of a NoData region reads as a registration gain."""
    module = load_module()
    rng = np.random.default_rng(11)
    h, w = 320, 320
    patch = 16
    codes = rng.integers(1, 4, size=(h // patch, w // patch))
    labels = np.kron(codes, np.ones((patch, patch), dtype=int))
    features = np.stack(
        [labels.astype(np.float32) * (k + 1) + rng.normal(0, 0.02, (h, w)) for k in range(3)]
    )
    # a NoData blob covering the eastern third; a probe that ignores it would
    # prefer offsets pushing east sampling into valid cells
    feature_invalid = np.zeros((h, w), dtype=bool)
    feature_invalid[:, 2 * w // 3 :] = True
    valid = np.ones((h, w), dtype=bool)
    fit, eval_ = nearest_centroid()

    est = module.estimate_offset(
        features,
        labels,
        valid,
        fit,
        eval_,
        feature_invalid=feature_invalid,
        stride=8,
        min_points=200,
    )
    assert est["f_peak"] is not None
    assert (est["dc"], est["dr"]) == (0, 0)


def test_estimate_offset_records_margin_vs_runnerup() -> None:
    module = load_module()
    rng = np.random.default_rng(5)
    h, w = 320, 320
    patch = 16
    codes = rng.integers(1, 4, size=(h // patch, w // patch))
    labels = np.kron(codes, np.ones((patch, patch), dtype=int))
    drow, dcol = -10, 10
    planted = np.roll(np.roll(labels, drow, axis=0), dcol, axis=1)
    features = np.stack(
        [planted.astype(np.float32) * (k + 1) + rng.normal(0, 0.02, (h, w)) for k in range(3)]
    )
    fit, eval_ = nearest_centroid()

    est = module.estimate_offset(
        features, labels, np.ones((h, w), dtype=bool), fit, eval_, stride=8, min_points=200
    )
    assert est["f_peak"] is not None
    assert est["margin"] > 0
    # the planted scene has one sharp peak: the runner-up margin is positive too
    assert est["margin_vs_runnerup"] is not None
    assert est["margin_vs_runnerup"] > 0
    assert est["margin_vs_runnerup"] < est["margin"]


def test_estimate_offset_scores_all_offsets_on_one_point_set() -> None:
    """review round-4 P2: a shift that drops hard points into NoData used to
    read as a registration gain (macro-F1 0.43 -> 1.0 from sample loss alone).

    The scene is aligned at the nominal position; a "hard" strip carries
    label-independent features, and a NoData strip sits right after it. The
    +10-column offset pushes the hard strip's sampling into the NoData, so
    per-offset survivor scoring would lose exactly those points. With every
    candidate scored on one fixed point set, no offset gains anything and the
    probe must peak at (0, 0).
    """
    module = load_module()
    rng = np.random.default_rng(23)
    h, w = 320, 320
    patch = 16
    codes = rng.integers(1, 4, size=(h // patch, w // patch))
    labels = np.kron(codes, np.ones((patch, patch), dtype=int))
    features = np.stack(
        [labels.astype(np.float32) * (k + 1) + rng.normal(0, 0.02, (h, w)) for k in range(3)]
    )
    # hard strip: label-independent features, east half only
    features[:, 40:280, 160:210] = rng.normal(0, 1.0, (3, 240, 50)).astype(np.float32)
    # NoData strip right after it: the +10-col offset of the hard strip
    feature_invalid = np.zeros((h, w), dtype=bool)
    feature_invalid[:, 170:250] = True
    fit, eval_ = nearest_centroid()

    est = module.estimate_offset(
        features,
        labels,
        np.ones((h, w), dtype=bool),
        fit,
        eval_,
        feature_invalid=feature_invalid,
        stride=8,
        min_points=200,
    )
    assert est["f_peak"] is not None
    assert (est["dc"], est["dr"]) == (0, 0)
    assert est["margin"] < 0.05


def test_estimate_offset_survives_a_half_emptied_by_the_intersection() -> None:
    """review round-5 P1: striped NoData can empty out the west half at the
    candidate intersection while the pre-checks still passed. The probe must
    report "not estimated" instead of crashing the whole extraction."""
    module = load_module()
    rng = np.random.default_rng(31)
    h, w = 320, 320
    patch = 16
    codes = rng.integers(1, 4, size=(h // patch, w // patch))
    labels = np.kron(codes, np.ones((patch, patch), dtype=int))
    features = np.stack(
        [labels.astype(np.float32) * (k + 1) + rng.normal(0, 0.02, (h, w)) for k in range(3)]
    )
    # 10-column NoData stripes every 25 cells over the WEST half only: the
    # candidate grid has step 10, so a stripe as wide as the step catches at
    # least one candidate of every west point, and the intersection empties
    # the west half; the east half stays clean.
    feature_invalid = np.zeros((h, w), dtype=bool)
    for c in range(0, w // 2, 25):
        feature_invalid[:, c : c + 10] = True
    fit, eval_ = nearest_centroid()

    est = module.estimate_offset(
        features,
        labels,
        np.ones((h, w), dtype=bool),
        fit,
        eval_,
        feature_invalid=feature_invalid,
        stride=8,
        min_points=200,
    )
    assert est["f_peak"] is None
    assert est["margin"] == 0.0
    assert est["n"] == est["n_fit"] == est["n_eval"] == 0


def test_estimate_offset_survives_a_single_class_train_half() -> None:
    module = load_module()
    rng = np.random.default_rng(17)
    h, w = 320, 320
    patch = 16
    codes = rng.integers(1, 4, size=(h // patch, w // patch))
    labels = np.kron(codes, np.ones((patch, patch), dtype=int))
    labels[:, : w // 2] = 1  # the west half trains on a single class
    features = np.stack(
        [labels.astype(np.float32) * (k + 1) + rng.normal(0, 0.02, (h, w)) for k in range(3)]
    )
    fit, eval_ = nearest_centroid()

    est = module.estimate_offset(
        features, labels, np.ones((h, w), dtype=bool), fit, eval_, stride=8, min_points=200
    )
    assert est["f_peak"] is None
    assert est["n"] == est["n_fit"] == est["n_eval"] == 0


def _fake_finished_scene(module, root, *, split="train"):
    """Build a minimal finished scene for _resume_state tests."""
    import hashlib as _hashlib

    scene = "SCENE_A"
    scene_dir = root / "out" / scene
    scene_dir.mkdir(parents=True)
    products = ("aef10.tif", "label10.tif", "coverage.tif", "chips.npz")
    sizes, hashes = {}, {}
    for p in products:
        data = f"payload-{p}".encode() * 10
        (scene_dir / p).write_bytes(data)
        sizes[p] = len(data)
        hashes[p] = _hashlib.sha256(data).hexdigest()
    fbp = root / "fbp"
    (fbp / "Annotation__index").mkdir(parents=True)
    (fbp / "Coordinate_files").mkdir(parents=True)
    label = fbp / "Annotation__index" / f"{scene}_24label.png"
    label.write_bytes(b"label-bytes")
    rpb = fbp / "Coordinate_files" / f"{scene}.rpb"
    rpb.write_bytes(b"rpb-bytes")
    tiles = root / "tiles"
    tiles.mkdir()
    (tiles / "48N_a.tif").write_bytes(b"tile-a")
    dem = root / "dem"
    dem.mkdir()
    (dem / "N24_DEM.tif").write_bytes(b"dem-a")
    row = {
        "sample_id": scene,
        "split": split,
        "checksum": "img-sha",
        "label_path": f"Annotation__index/{scene}_24label.png",
    }
    entry = Path(__file__).resolve().parents[1] / "scripts" / "t8_aef_extract.py"
    summary = {
        "split": split,
        "aef_year": 2017,
        "extract_version": module.EXTRACT_VERSION,
        "extract_params_sha": module._extract_fingerprint(entry),
        "grid": {
            "width": 10,
            "height": 10,
            "srs": "EPSG:32648",
            "origin": [0.0, 100.0],
            "res_m": 10.0,
            "convention": "-tap",
        },
        "disk_bytes": sum(sizes.values()),
        "products_bytes": sizes,
        "products_sha256": hashes,
        "inputs": {
            "image_checksum": "img-sha",
            "label_sha256": _hashlib.sha256(b"label-bytes").hexdigest(),
            "rpb_sha256": _hashlib.sha256(b"rpb-bytes").hexdigest(),
            "tiles_dir": str(tiles.resolve()),
            "dem_dir": str(dem.resolve()),
            "source_tiles": ["48N_a.tif"],
            "source_tile_bytes": {"48N_a.tif": 6},
            "source_tile_sha256": {"48N_a.tif": _hashlib.sha256(b"tile-a").hexdigest()},
            "probe_extent": [0.0, 0.0, 100.0, 100.0],
            "dem_tiles_probe": ["N24_DEM.tif"],
            "dem_tiles": ["N24_DEM.tif"],
            "dem_tile_bytes": {"N24_DEM.tif": 5},
            "dem_tile_sha256": {"N24_DEM.tif": _hashlib.sha256(b"dem-a").hexdigest()},
        },
    }
    (scene_dir / "summary.json").write_text(
        __import__("json").dumps(summary, indent=1), encoding="utf-8"
    )
    return scene_dir, row, fbp, tiles, dem, summary


def test_resume_state_accepts_a_fresh_scene(tmp_path) -> None:
    module = load_module()
    scene_dir, row, fbp, tiles, dem, _ = _fake_finished_scene(module, tmp_path)
    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
    )
    assert fresh, why


def test_resume_state_rejects_a_same_length_swap(tmp_path) -> None:
    module = load_module()
    scene_dir, row, fbp, tiles, dem, _ = _fake_finished_scene(module, tmp_path)
    # same length, different content -> the size check alone would pass
    (scene_dir / "chips.npz").write_bytes("payload-chips.npz"[::-1].encode() * 10)
    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
    )
    assert not fresh and "content mismatch" in why


def test_resume_state_rejects_a_truncated_summary(tmp_path) -> None:
    module = load_module()
    scene_dir, row, fbp, tiles, dem, _ = _fake_finished_scene(module, tmp_path)
    raw = (scene_dir / "summary.json").read_text(encoding="utf-8")
    (scene_dir / "summary.json").write_text(raw[: len(raw) // 2], encoding="utf-8")
    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
    )
    assert not fresh and "unreadable" in why


def test_resume_state_rejects_swapped_source_dirs(tmp_path) -> None:
    module = load_module()
    scene_dir, row, fbp, tiles, dem, _ = _fake_finished_scene(module, tmp_path)
    other_dem = tmp_path / "dem2"
    other_dem.mkdir()
    (other_dem / "N24_DEM.tif").write_bytes(b"dem-a")
    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=other_dem,
    )
    assert not fresh and "dem directory changed" in why


def test_resume_state_rejects_a_changed_label(tmp_path) -> None:
    module = load_module()
    scene_dir, row, fbp, tiles, dem, _ = _fake_finished_scene(module, tmp_path)
    (fbp / "Annotation__index" / "SCENE_A_24label.png").write_bytes(b"label-bytes-v2")
    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
    )
    assert not fresh and "label changed" in why


def test_resume_state_rejects_a_newly_intersecting_tile(tmp_path) -> None:
    """review round-6 P1: tile B is added after the cache was built with A
    only. A fresh extraction would now select A+B, so the old cache whose
    B-region stays NoData must not pass as verified."""
    module = load_module()
    scene_dir, row, fbp, tiles, dem, _ = _fake_finished_scene(module, tmp_path)
    (tiles / "48N_b.tif").write_bytes(b"tile-b")

    def bounds_fn(tiles_dir, zone):
        return {"48N_a.tif": (0.0, 0.0, 100.0, 100.0), "48N_b.tif": (50.0, 50.0, 150.0, 150.0)}

    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
        tile_bounds_fn=bounds_fn,
    )
    assert not fresh and "aef tile selection changed" in why


def test_resume_state_accepts_a_fresh_scene_with_rederivation(tmp_path) -> None:
    module = load_module()
    scene_dir, row, fbp, tiles, dem, _ = _fake_finished_scene(module, tmp_path)

    def bounds_fn(tiles_dir, zone):
        return {"48N_a.tif": (0.0, 0.0, 100.0, 100.0)}

    def dem_fn(srs, te):
        return ["N24_DEM.tif"]

    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
        tile_bounds_fn=bounds_fn,
        dem_names_fn=dem_fn,
    )
    assert fresh, why


def test_resume_state_rejects_a_same_length_tile_swap(tmp_path) -> None:
    module = load_module()
    scene_dir, row, fbp, tiles, dem, _ = _fake_finished_scene(module, tmp_path)
    (tiles / "48N_a.tif").write_bytes(b"tile-X")  # same length, other pixels
    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
    )
    assert not fresh and "aef tile content mismatch" in why


def test_resume_state_rejects_a_same_length_dem_swap(tmp_path) -> None:
    module = load_module()
    scene_dir, row, fbp, tiles, dem, _ = _fake_finished_scene(module, tmp_path)
    (dem / "N24_DEM.tif").write_bytes(b"dem-X")
    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
    )
    assert not fresh and "dem tile content mismatch" in why


def test_extract_fingerprint_covers_dependency_modules(tmp_path) -> None:
    """review round-6 P2: editing fbp_label_resample / fbp_rpc_vrt / gf2_chips
    must change the fingerprint, not just edits to the entry script."""
    module = load_module()
    entry = tmp_path / "entry.py"
    entry.write_text("print('entry')\n")
    dep = tmp_path / "dep.py"
    dep.write_text("VALUE = 1\n")
    before = module._extract_fingerprint(entry, (dep,))
    dep.write_text("VALUE = 2\n")
    after = module._extract_fingerprint(entry, (dep,))
    assert before != after
    # the production fingerprint includes the three dependency modules
    for d in module.EXTRACT_DEPS:
        assert d.is_file(), d


def test_estimate_offset_reports_the_points_it_actually_used() -> None:
    """review round-6 P3: n / n_fit / n_eval must describe the intersection
    subset that was fitted and scored, not the pre-intersection sample."""
    module = load_module()
    rng = np.random.default_rng(41)
    h, w = 320, 320
    patch = 16
    codes = rng.integers(1, 4, size=(h // patch, w // patch))
    labels = np.kron(codes, np.ones((patch, patch), dtype=int))
    features = np.stack(
        [labels.astype(np.float32) * (k + 1) + rng.normal(0, 0.02, (h, w)) for k in range(3)]
    )
    feature_invalid = np.zeros((h, w), dtype=bool)
    feature_invalid[:, -40:] = True  # the far-east strip falls off candidates
    fit, eval_ = nearest_centroid()

    est = module.estimate_offset(
        features,
        labels,
        np.ones((h, w), dtype=bool),
        fit,
        eval_,
        feature_invalid=feature_invalid,
        stride=8,
        min_points=200,
    )
    assert est["f_peak"] is not None
    assert est["n_fit"] > 0 and est["n_eval"] > 0
    assert est["n"] == est["n_fit"] + est["n_eval"]
    # every point kept at nominal is inside the valid west+east area, and the
    # score-time points are fewer than the nominal grid samples (1600)
    assert est["n"] < (h // 8) * (w // 8)


def test_estimate_offset_reports_zero_when_every_feature_is_nodata() -> None:
    """review round-7 P3: labels are valid but AEF has no valid cells at all.
    Nothing is fitted or scored, so n must be 0 - not the 10,000 pre-filter
    grid samples."""
    module = load_module()
    labels = np.ones((100, 100), dtype=np.int32)
    features = np.zeros((3, 100, 100), dtype=np.float32)
    feature_invalid = np.ones((100, 100), dtype=bool)
    fit, eval_ = nearest_centroid()

    est = module.estimate_offset(
        features,
        labels,
        np.ones((100, 100), dtype=bool),
        fit,
        eval_,
        feature_invalid=feature_invalid,
        stride=4,
        min_points=100,
    )
    assert est["f_peak"] is None
    assert est["n"] == 0
    assert est["n_fit"] == 0
    assert est["n_eval"] == 0


def test_resume_state_rejects_a_missing_probe_only_dem_tile(tmp_path) -> None:
    """review round-7 P2: the bootstrap ortho can need a DEM tile that the
    final extent does not. A summary that records only the final set passes
    resume after that file is removed, but a fresh extraction fails."""
    module = load_module()
    import hashlib as _hashlib
    import json

    scene_dir, row, fbp, tiles, dem, summary = _fake_finished_scene(module, tmp_path)
    inputs = summary["inputs"]
    inputs["dem_tiles_probe"] = ["N24_DEM.tif", "N25_DEM.tif"]
    inputs["dem_tile_bytes"]["N25_DEM.tif"] = 5
    inputs["dem_tile_sha256"]["N25_DEM.tif"] = _hashlib.sha256(b"dem-b").hexdigest()
    (scene_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    # N25 is part of the probe selection but was never written to dem_dir
    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
    )
    assert not fresh and "dem tile missing N25_DEM.tif" in why


def test_resume_state_rejects_a_changed_probe_dem_selection(tmp_path) -> None:
    """review round-7 P2: adding a DEM tile that only the probe extent
    intersects changes the bootstrap warp, so the cache must be stale."""
    module = load_module()
    import json

    scene_dir, row, fbp, tiles, dem, summary = _fake_finished_scene(module, tmp_path)
    summary["inputs"]["probe_extent"] = [-100.0, -100.0, 100.0, 100.0]
    (scene_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    def dem_names_fn(srs, te):
        return ["N24_DEM.tif", "N25_DEM.tif"] if te[0] < 0 else ["N24_DEM.tif"]

    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
        dem_names_fn=dem_names_fn,
    )
    assert not fresh and "probe dem tile selection changed" in why


def test_sha_streams_instead_of_reading_the_whole_file(tmp_path, monkeypatch) -> None:
    """review round-7 P2: hashing a 32 MiB tile must not allocate 32 MiB."""
    import hashlib
    import tracemalloc

    module = load_module()
    payload = b"x" * (32 << 20)
    f = tmp_path / "big.tif"
    f.write_bytes(payload)

    def forbidden(self):
        raise AssertionError("read_bytes must not be used for large tiles")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    tracemalloc.start()
    digest = module._sha(f)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert digest == hashlib.sha256(payload).hexdigest()
    assert peak < 8 << 20, peak


def test_resume_state_treats_a_null_probe_dem_list_as_stale(tmp_path) -> None:
    """review round-8 P3: summary.json is untrusted. A null dem_tiles_probe
    used to raise TypeError out of --all and stop every later scene; it must
    mark only this scene stale."""
    module = load_module()
    import json

    scene_dir, row, fbp, tiles, dem, summary = _fake_finished_scene(module, tmp_path)
    summary["inputs"]["dem_tiles_probe"] = None
    (scene_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
    )
    assert not fresh
    assert "summary malformed" in why


def test_resume_state_marks_an_empty_grid_origin_stale(tmp_path) -> None:
    """review 2026-12-08 P3: ``grid.origin: []`` passed the old default and then
    raised IndexError, which _resume_state does not catch, aborting --all."""
    module = load_module()
    import json

    scene_dir, row, fbp, tiles, dem, summary = _fake_finished_scene(module, tmp_path)
    summary["grid"]["origin"] = []
    (scene_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    fresh, why = module._resume_state(
        scene_dir / "summary.json",
        scene_dir,
        row,
        year=2017,
        script_sha=module._extract_fingerprint(),
        fbp_root=fbp,
        tiles_dir=tiles,
        dem_dir=dem,
    )
    assert not fresh
    assert "origin is incomplete" in why


def test_rollup_disk_bytes_tolerates_summaries_without_the_field() -> None:
    """review 2026-12-08 P3: old summaries without ``disk_bytes`` used to raise
    KeyError in the --all rollup."""
    module = load_module()
    assert module._recorded_disk_bytes({}) == 0
    assert module._recorded_disk_bytes({"disk_bytes": 123}) == 123

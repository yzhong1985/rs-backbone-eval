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
    # north-up 10 m grid with origin (1000.0, 5000.0), 100 rows x 80 cols
    transform = (10.0, 0.0, 1000.0, 0.0, -10.0, 5000.0)
    shape = (100, 80)
    corners = np.array(
        [
            # exact 9x9-cell square
            [[1000.0, 5000.0], [1090.0, 5000.0], [1000.0, 4910.0], [1090.0, 4910.0]],
            # fully outside to the south-west -> clamped, repaired, non-empty
            [[900.0, 5100.0], [950.0, 5100.0], [900.0, 5050.0], [950.0, 5050.0]],
            # rotated chip: spans rows 0..7 and cols 0..9 -> [0, 0, 8, 10)
            [[1005.0, 4995.0], [1080.0, 4980.0], [1010.0, 4930.0], [1090.0, 4950.0]],
        ]
    )
    windows = module.windows_from_corners(corners, transform, shape)
    assert windows[0].tolist() == [0, 0, 10, 10]
    assert windows[1].tolist() == [0, 0, 1, 1]
    assert windows[2].tolist() == [0, 0, 8, 10]
    # windows are always non-degenerate
    assert (windows[:, 2] > windows[:, 0]).all() and (windows[:, 3] > windows[:, 1]).all()


def test_apply_offset_shifts_and_clamps() -> None:
    module = load_module()
    windows = np.array([[10, 20, 30, 40], [0, 0, 5, 5]])
    shape = (100, 80)
    shifted = module.apply_offset(windows, -5, 7, shape)
    assert shifted[0].tolist() == [17, 15, 37, 35]
    # the collapsed column pair is repaired to one cell wide
    assert shifted[1].tolist() == [7, 0, 12, 1]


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

"""CPU checks for the T8 OlmoEarth extraction sampler (no network, no Zarr needed)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "t8_olmoearth_extract.py"


def load_module():
    spec = importlib.util.spec_from_file_location("t8_olmoearth_extract", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_sample_points_matches_sample_oriented_on_rotated_corners():
    """The direct Zarr coordinate sampler must produce the same 16x16 grid as cache sampling."""
    from rs_backbone_eval.gf2_chips import sample_oriented

    module = load_module()
    transform = (10.0, 0.0, 0.0, 0.0, -10.0, 1000.0)
    corners = np.array(
        [[[100.0, 900.0], [280.0, 880.0], [120.0, 740.0], [300.0, 720.0]]],
        dtype=np.float64,
    )
    h, w = 40, 40
    codes = ((np.arange(h)[:, None] * 37 + np.arange(w)[None, :]) % 120 - 60).astype(np.int8)
    expected = sample_oriented(codes[None], corners[0], transform, 0, 0, 16, -128)[0]
    xs, ys = module.sample_points(corners, 16)
    cols = np.floor((xs - 0.0) / 10.0).astype(int)
    rows = np.floor((ys - 1000.0) / (-10.0)).astype(int)
    assert rows.min() >= 0 and rows.max() < h
    assert cols.min() >= 0 and cols.max() < w
    assert np.array_equal(expected, codes[rows[0], cols[0]])


def test_sample_points_rejects_wrong_shape():
    module = load_module()
    with pytest.raises(ValueError, match="corners must be"):
        module.sample_points(np.zeros((2, 3, 2)))

"""CPU checks for the T16 alignment QC visual helper (review P2 2026-12-23)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("PIL")

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "t16_aef_align_qc.py"


def load_module():
    spec = importlib.util.spec_from_file_location("t16_aef_align_qc_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_seam_mosaic_fits_one_pca_and_one_stretch(monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_module()
    rng = np.random.default_rng(5)
    left = rng.integers(0, 120, size=(64, 4, 8), dtype=np.int8)
    right = rng.integers(-60, 20, size=(64, 4, 8), dtype=np.int8)
    # Identical 64-d vector on both sides of the seam: with one shared PCA
    # basis and one shared 2/98 stretch the two columns must get one colour.
    seam = rng.integers(10, 30, size=(64, 4), dtype=np.int8)
    left[:, :, -1] = seam
    right[:, :, 0] = seam
    codes = np.concatenate([left, right], axis=2)
    rgb = module.pca_rgb_codes(codes)
    assert rgb.shape == (4, 16, 3)
    assert np.array_equal(rgb[:, 7], rgb[:, 8])

    calls: list[tuple[int, ...]] = []
    original = module.pca_rgb_codes

    def spy(array: np.ndarray) -> np.ndarray:
        calls.append(tuple(array.shape))
        return original(array)

    monkeypatch.setattr(module, "pca_rgb_codes", spy)
    monkeypatch.setattr(module, "read_image", lambda root, row: np.zeros((3, 1024, 1024), np.uint8))
    monkeypatch.setattr(module, "read_label", lambda root, row: np.zeros((1024, 1024), np.int64))
    monkeypatch.setattr(
        module, "read_aef", lambda root, row, year: left if row["sample_id"] == "L" else right
    )
    rows = (
        {"sample_id": "L", "transform": [1.0, 0.0, 0.0, 0.0, -1.0, 0.0]},
        {"sample_id": "R", "transform": [1.0, 0.0, 16.0, 0.0, -1.0, 0.0]},
    )
    sheet, info = module.mosaic_panel(rows, Path("."), 2024)
    assert calls == [(64, 4, 16)]
    assert sheet.size[0] == 2048
    assert info["left"] == "L" and info["right"] == "R"

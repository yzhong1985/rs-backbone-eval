"""CPU tests for the M2Caps data readers. Uses tiny GeoTIFFs written under tmp_path only."""

import json

import numpy as np
import pytest
import rasterio
import torch
from m2caps_worker.data import (
    CE_IGNORE,
    SAR_SHIFT,
    _sar_window,
    read_sar,
    to_target,
)
from m2caps_worker.sar_index import (
    SarIndexError,
    canonical_entries_digest,
    index_path,
    load_sar_index,
)

GROUP = "G1"
SAR_PATH = f"raw/whu-opt-sar/sar/{GROUP}.tif"


def test_target_maps_background_to_ignore_and_classes_to_zero_based():
    label = np.array([[0, 1, 7], [3, 0, 6]], dtype=np.int64)
    target = to_target(label)
    assert target.dtype == torch.int64
    assert target.tolist() == [[CE_IGNORE, 0, 6], [2, CE_IGNORE, 5]]


def test_sar_window_is_the_optical_window_shifted_by_sar_shift():
    row = {"sample_id": "s", "window": [10, 20, 512, 512]}
    window = _sar_window(row)
    assert (window.col_off, window.row_off) == (10 + SAR_SHIFT[1], 20 + SAR_SHIFT[0])
    assert (window.width, window.height) == (512, 512)


def _write_sheet(path, size=8):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Column j holds the value j + 1, so the value shows which column was read.
    pattern = np.tile(np.arange(1, size + 1, dtype=np.uint8), (size, 1))
    with rasterio.open(
        path, "w", driver="GTiff", height=size, width=size, count=1, dtype="uint8"
    ) as dst:
        dst.write(pattern, 1)


def _entry(width=8, height=8):
    return {
        "group_id": GROUP,
        "path": SAR_PATH,
        "sha256": "",
        "width": width,
        "height": height,
        "bands": 1,
        "dtype": "uint8",
        "nodata": None,
    }


def _write_index(data_root, entries):
    digest = canonical_entries_digest(entries)
    path = index_path(data_root, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"index_sha256": digest, "entries": entries}), encoding="utf-8")
    return digest


def test_index_loads_pinned_sheet_and_refuses_a_missing_group(tmp_path):
    _write_sheet(tmp_path / SAR_PATH)
    digest = _write_index(tmp_path, [_entry()])
    entries = load_sar_index(tmp_path, digest, {GROUP})
    assert entries[GROUP].path == SAR_PATH
    with pytest.raises(SarIndexError):
        load_sar_index(tmp_path, digest, {GROUP, "G2"})


def test_read_sar_uses_the_shifted_window_and_fills_outside_with_zero(tmp_path):
    _write_sheet(tmp_path / SAR_PATH)
    digest = _write_index(tmp_path, [_entry()])
    entry = load_sar_index(tmp_path, digest, {GROUP})[GROUP]
    row = {"sample_id": "s", "group_id": GROUP, "window": [0, 0, 4, 4]}
    sar = read_sar(tmp_path, row, entry)
    assert sar.shape == (1, 4, 4)
    # Optical column 0 maps to SAR column -1, which lies outside the sheet: zeros.
    assert (sar[0, :, 0] == 0).all()
    # Sheet column 0 holds the value 1 and sits at window column 1.
    assert (sar[0, :, 1] == 1).all()

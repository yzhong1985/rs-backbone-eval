"""CPU check that the T13 AEF grid directory follows the protocol's year. No data is read."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("rasterio")
from lim_worker.t13_data import AEF_DIR, aef_dir_name, aef_path  # noqa: E402


def test_default_aef_dir_is_the_2019_grid():
    assert AEF_DIR == aef_dir_name(2019) == "whu-aef2019"


def test_aef_path_follows_the_year():
    row = {"group_id": "NH49E001013"}
    root = Path("/data")
    assert aef_path(root, row, aef_dir_name(2025)) == (
        root / "derived" / "whu-aef2025" / "NH49E001013.tif"
    )
    assert aef_path(root, row) == root / "derived" / "whu-aef2019" / "NH49E001013.tif"

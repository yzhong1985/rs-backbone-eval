"""CPU checks for the T8 OlmoEarth extraction sampler (no network, no Zarr needed)."""

from __future__ import annotations

import importlib.util
import os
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


def _write_olmo_cache_scene(scene_dir: Path, value: int = 3) -> tuple[str, dict]:
    import hashlib
    import json

    scene_dir.mkdir(parents=True, exist_ok=True)
    chips_path = scene_dir / "chips.npz"
    np.savez(
        chips_path,
        origins=np.array([[0, 0]], dtype=np.int32),
        windows_raw=np.array([[0, 0, 8, 8]], dtype=np.int32),
        corners=np.array([[[0, 8], [8, 8], [0, 0], [8, 0]]], dtype=np.float64),
    )
    chips_sha = hashlib.sha256(chips_path.read_bytes()).hexdigest()
    (scene_dir / "chips.npz").write_bytes(chips_path.read_bytes())
    cache_path = scene_dir / "olmoearth_chips.npy"
    cache = np.full((1, 128, 16, 16), value, dtype=np.int8)
    np.save(cache_path, cache)
    stat = cache_path.stat()
    zarr_uri = "s3://olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr"
    sidecar = {
        "cache_version": 5,
        "convention": "row0,col0,row1,col1",
        "aef_size": 16,
        "embedding_source": "olmoearth",
        "embedding_dim": 128,
        "shape": list(cache.shape),
        "dtype": "int8",
        "cache_bytes": stat.st_size,
        "cache_mtime_ns": stat.st_mtime_ns,
        "cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        "source": {
            "chips": {"name": "chips.npz", "sha256": chips_sha},
            "olmoearth": {"zarr_uri": zarr_uri, "year": 2017},
        },
    }
    (scene_dir / "olmoearth_chips.json").write_text(json.dumps(sidecar), encoding="utf-8")
    (scene_dir / "summary.json").write_text(
        json.dumps(
            {
                "embedding_source": "olmoearth",
                "embedding_dim": 128,
                "aef_year": 2017,
                "extract_version": "t8-olmoearth-extract-2026-12-16a",
                "source_chips_sha256": chips_sha,
                "zarr_uri": zarr_uri,
            }
        ),
        encoding="utf-8",
    )
    return chips_sha, {"zarr_uri": zarr_uri}


def test_cache_validation_detects_in_place_byte_corruption(tmp_path):
    module = load_module()
    scene_dir = tmp_path / "SCENE"
    chips_sha, source = _write_olmo_cache_scene(scene_dir)
    assert module._cache_is_current(scene_dir, chips_sha, 2017, 16, source)
    cache_path = scene_dir / "olmoearth_chips.npy"
    stat = cache_path.stat()
    raw = bytearray(cache_path.read_bytes())
    raw[-1] ^= 0x01
    cache_path.write_bytes(raw)
    os.utime(cache_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert cache_path.stat().st_size == stat.st_size
    assert not module._cache_is_current(scene_dir, chips_sha, 2017, 16, source)


def test_cache_validation_detects_corrupt_output_chips(tmp_path):
    module = load_module()
    scene_dir = tmp_path / "SCENE"
    chips_sha, source = _write_olmo_cache_scene(scene_dir)
    # rewrite chips.npz with a different payload but keep sidecar source hash stale
    np.savez(scene_dir / "chips.npz", origins=np.array([[1, 1]], dtype=np.int32))
    assert not module._cache_is_current(scene_dir, chips_sha, 2017, 16, source)

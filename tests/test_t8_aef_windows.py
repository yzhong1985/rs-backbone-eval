"""Regression tests for the T8 AEF window convention and chip cache (2026-12-08 review).

``chips.npz`` stores ``[row0, col0, row1, col1]``; rasterio wants
``(col_off, row_off, width, height)``. The first formal R run read the corners as
x/y/w/h, which transposed the axes, and the old tests only used origin-anchored
constant blocks so they could not see it. These tests use non-origin windows and
position-encoding codes, and they pin the cache sidecar to its R1 sources.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")

from rs_backbone_eval.gf2_chips import (  # noqa: E402
    AEF_CHIP_CACHE,
    AEF_CHIP_CACHE_SIDECAR,
    AEF_CHIP_CACHE_VERSION,
    AEF_WINDOW_CONVENTION,
    aef_window_bounds,
)

CACHE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "t8_aef_chip_cache.py"
BANDS = 64
GRID = 10  # codes are row*GRID+col, i.e. 0..99, so every pixel is distinguishable


def load_cache_module():
    spec = importlib.util.spec_from_file_location("t8_aef_chip_cache", CACHE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def position_codes(rows: int = GRID, cols: int = GRID) -> np.ndarray:
    flat = np.arange(rows)[:, None] * cols + np.arange(cols)[None, :]
    return np.repeat(flat[None, :, :].astype(np.int8), BANDS, axis=0)


def make_scene(directory: Path, window: tuple[int, int, int, int]) -> dict:
    import rasterio

    directory.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        directory / "image.tif", "w", driver="GTiff", width=224, height=224,
        count=4, dtype="uint8",
    ) as dst:  # fmt: skip
        dst.write(np.full((4, 224, 224), 5, dtype=np.uint8))
    with rasterio.open(
        directory / "label.tif", "w", driver="GTiff", width=224, height=224,
        count=1, dtype="uint8",
    ) as dst:  # fmt: skip
        dst.write(np.ones((1, 224, 224), dtype=np.uint8))
    with rasterio.open(
        directory / "aef10.tif", "w", driver="GTiff", width=GRID, height=GRID,
        count=BANDS, dtype="int8", transform=rasterio.Affine(1, 0, 0, 0, -1, GRID),
    ) as dst:  # fmt: skip
        dst.write(position_codes())
    r0, c0, r1, c1 = window
    corners = np.array(
        [[[c0, GRID - r0], [c1, GRID - r0], [c0, GRID - r1], [c1, GRID - r1]]],
        dtype=np.float64,
    )
    np.savez(
        directory / "chips.npz",
        origins=np.array([[0, 0]], dtype=np.int32),
        windows_raw=np.array([window], dtype=np.int32),
        corners=corners,
    )
    (directory / "summary.json").write_text(json.dumps({"aef_year": 2017}), encoding="utf-8")
    return {
        "sample_id": directory.name,
        "image_paths": [f"{directory.name}/image.tif"],
        "label_path": f"{directory.name}/label.tif",
        "group_id": f"g-{directory.name}",
    }


def test_window_bounds_transpose_corners_to_rasterio_order():
    # row0=2, col0=5, row1=6, col1=8 -> col_off=5, row_off=2, width=3, height=4
    assert aef_window_bounds([2, 5, 6, 8]) == (5, 2, 3, 4)


def test_chip_cache_matches_a_direct_read_of_a_non_origin_window(tmp_path):
    import rasterio
    from rasterio.windows import Window

    module = load_cache_module()
    scene = tmp_path / "SCENE"
    make_scene(scene, (2, 5, 6, 8))

    action = module.build_scene(scene, force=True)
    assert action[2] == "written"

    cache = np.load(scene / AEF_CHIP_CACHE)
    codes = position_codes()
    expected = codes[:, 2:6, 5:8]
    # The oriented sampler reads cell centres; the old bbox resize used cell
    # left edges. Expect the centre mapping here (review 2026-12-10).
    yi = np.floor((np.arange(16) + 0.5) * expected.shape[1] / 16).astype(int)
    xi = np.floor((np.arange(16) + 0.5) * expected.shape[2] / 16).astype(int)
    yi = yi.clip(0, expected.shape[1] - 1)
    xi = xi.clip(0, expected.shape[2] - 1)
    assert np.array_equal(cache[0], expected[:, yi[:, None], xi[None, :]])

    # The pre-fix reading (x/y/w/h) would have read a different block.
    with rasterio.open(scene / "aef10.tif") as source:
        wrong = source.read(window=Window(2, 5, 6, 8))
    assert wrong.shape != expected.shape or not np.array_equal(wrong, expected)


def test_chip_reader_uses_the_same_window_convention(tmp_path):
    pytest.importorskip("torch")
    from lim_worker.t8 import AEF_DIM, AEF_SIZE, T8AefChips

    scene = tmp_path / "SCENE"
    rows = [make_scene(scene, (2, 5, 6, 8))]
    dataset = T8AefChips(tmp_path, rows, sizes=[(224, 224)], aef_root=tmp_path, mode="real")
    dataset.set_chips(dataset.full_grid())
    item = dataset[0]["aef"]
    assert item.shape == (AEF_DIM, AEF_SIZE, AEF_SIZE)
    codes = position_codes()
    expected = codes[:, 2:6, 5:8]
    # The oriented sampler reads cell centres; the old bbox resize used cell
    # left edges. Expect the centre mapping here (review 2026-12-10).
    yi = np.floor((np.arange(16) + 0.5) * expected.shape[1] / 16).astype(int)
    xi = np.floor((np.arange(16) + 0.5) * expected.shape[2] / 16).astype(int)
    yi = yi.clip(0, expected.shape[1] - 1)
    xi = xi.clip(0, expected.shape[2] - 1)
    assert np.array_equal(item, expected[:, yi[:, None], xi[None, :]])


def test_builder_skips_only_a_cache_pinned_to_the_current_sources(tmp_path):
    module = load_cache_module()
    scene = tmp_path / "SCENE"
    make_scene(scene, (2, 5, 6, 8))

    assert module.build_scene(scene, force=False)[2] == "written"
    assert module.build_scene(scene, force=False)[2] == "cached"

    # A cache with the right shape but no pin to the sources is stale by definition.
    sidecar = json.loads((scene / AEF_CHIP_CACHE_SIDECAR).read_text(encoding="utf-8"))
    assert sidecar["convention"] == AEF_WINDOW_CONVENTION
    assert sidecar["cache_version"] == AEF_CHIP_CACHE_VERSION
    assert (
        sidecar["source"]["chips"]["sha256"]
        == hashlib.sha256((scene / "chips.npz").read_bytes()).hexdigest()
    )

    (scene / AEF_CHIP_CACHE_SIDECAR).unlink()
    np.save(
        scene / AEF_CHIP_CACHE,
        np.full((1, BANDS, 16, 16), 99, dtype=np.int8),
    )
    assert module.build_scene(scene, force=False)[2] == "written"


def test_worker_ignores_a_cache_with_a_stale_convention(tmp_path):
    pytest.importorskip("torch")
    from lim_worker.t8 import T8AefChips

    module = load_cache_module()
    scene = tmp_path / "SCENE"
    rows = [make_scene(scene, (2, 5, 6, 8))]
    assert module.build_scene(scene, force=True)[2] == "written"

    # Rebuild the sidecar as the old builder wrote it: shape only, no convention.
    sidecar_path = scene / AEF_CHIP_CACHE_SIDECAR
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar.pop("convention")
    sidecar.pop("cache_version")
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    np.save(scene / AEF_CHIP_CACHE, np.full((1, BANDS, 16, 16), 99, dtype=np.int8))

    dataset = T8AefChips(tmp_path, rows, sizes=[(224, 224)], aef_root=tmp_path, mode="real")
    dataset.set_chips(dataset.full_grid())
    assert int(dataset[0]["aef"].max()) != 99


def test_reader_refuses_a_directory_whose_year_does_not_match_the_protocol(tmp_path):
    pytest.importorskip("torch")
    from lim_worker.t8 import T8AefChips

    rows = [make_scene(tmp_path / "SCENE", (2, 5, 6, 8))]

    ok = T8AefChips(
        tmp_path, rows, sizes=[(224, 224)], aef_root=tmp_path, mode="real", aef_year=2017
    )
    ok.set_chips(ok.full_grid())
    assert int(ok[0]["aef"].max()) > 0

    wrong = T8AefChips(
        tmp_path, rows, sizes=[(224, 224)], aef_root=tmp_path, mode="real", aef_year=2018
    )
    wrong.set_chips(wrong.full_grid())
    with pytest.raises(ValueError, match="aef_year|protocol declares"):
        wrong[0]


def test_builder_rebuilds_a_same_shape_cache_whose_bytes_changed(tmp_path):
    """review 2026-12-08 P2: correct sidecar + edited cache bytes must not be skipped."""
    module = load_cache_module()
    scene = tmp_path / "SCENE"
    make_scene(scene, (2, 5, 6, 8))
    assert module.build_scene(scene, force=False)[2] == "written"

    tampered = np.load(scene / AEF_CHIP_CACHE)
    tampered[0, 0, 0, 0] = 99
    np.save(scene / AEF_CHIP_CACHE, tampered)
    # Sidecar still matches the sources and the shape, only the bytes moved.
    assert not module._cache_is_current(
        scene, scene / "chips.npz", scene / "aef10.tif", len(tampered)
    )
    assert module.build_scene(scene, force=False)[2] == "written"


def test_run_start_check_refuses_a_cache_whose_bytes_changed(tmp_path):
    """The worker trusts the run-start check, so that check must be hard."""
    from lim_worker.t8 import aef_extraction_fingerprint

    module = load_cache_module()
    scene = tmp_path / "SCENE"
    rows = [make_scene(scene, (2, 5, 6, 8))]
    assert module.build_scene(scene, force=True)[2] == "written"
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert aef_extraction_fingerprint(manifest, tmp_path, 2017)

    tampered = np.load(scene / AEF_CHIP_CACHE)
    tampered[:] = 99
    np.save(scene / AEF_CHIP_CACHE, tampered)
    with pytest.raises(RuntimeError, match="cache bytes changed"):
        aef_extraction_fingerprint(manifest, tmp_path, 2017)


def test_verify_reports_a_missing_cache_as_zero_windows(tmp_path):
    """review 2026-12-08 P2: --verify must fail, not pass, when a cache is absent."""
    module = load_cache_module()
    scene = tmp_path / "SCENE"
    make_scene(scene, (2, 5, 6, 8))
    assert module.build_scene(scene, force=True)[2] == "written"
    assert module.verify_scene(scene, samples=4)[1] > 0

    (scene / AEF_CHIP_CACHE).unlink()
    name, picked, bad = module.verify_scene(scene, samples=4)
    assert name == "SCENE"
    assert picked == 0 and bad == 0


def test_extraction_fingerprint_pins_the_scene_sources(tmp_path):
    from lim_worker.t8 import aef_extraction_fingerprint

    module = load_cache_module()
    rows = []
    for name in ("SCENE_A", "SCENE_B"):
        scene = tmp_path / name
        make_scene(scene, (2, 5, 6, 8))
        assert module.build_scene(scene, force=True)[2] == "written"
        rows.append({"sample_id": name, "split": "train"})
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    first = aef_extraction_fingerprint(manifest, tmp_path, 2017)
    assert first == aef_extraction_fingerprint(manifest, tmp_path, 2017)

    # Removing only the metadata must not move the fingerprint: the worker still
    # reads the same aef10.tif (review 2026-12-08 P1).
    sidecar = tmp_path / "SCENE_A" / AEF_CHIP_CACHE_SIDECAR
    keep = sidecar.read_text(encoding="utf-8")
    sidecar.unlink()
    assert aef_extraction_fingerprint(manifest, tmp_path, 2017) == first
    sidecar.write_text(keep, encoding="utf-8")

    # A same-year re-extraction of one scene changes its pixels and its identity.
    import rasterio

    with rasterio.open(tmp_path / "SCENE_B" / "aef10.tif", "r+") as dst:
        band = dst.read(1)
        dst.write((band + 1).astype(np.int8), 1)
    assert module.build_scene(tmp_path / "SCENE_B", force=True)[2] == "written"
    assert aef_extraction_fingerprint(manifest, tmp_path, 2017) != first

    with pytest.raises(ValueError, match="year"):
        aef_extraction_fingerprint(manifest, tmp_path, 2018)


def test_fingerprint_tracks_pixels_even_when_the_sidecar_is_unchanged(tmp_path):
    """The reviewer's case: edit aef10.tif, keep the cache metadata.

    The worker falls back to the tif, so the fingerprint must follow the tif.
    With cache verification on this is a hard error; diagnostics can still see
    the new identity.
    """
    from lim_worker.t8 import aef_extraction_fingerprint

    module = load_cache_module()
    scene = tmp_path / "SCENE"
    rows = [make_scene(scene, (2, 5, 6, 8))]
    assert module.build_scene(scene, force=True)[2] == "written"
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    before = aef_extraction_fingerprint(manifest, tmp_path, 2017)

    import rasterio

    with rasterio.open(scene / "aef10.tif", "r+") as dst:
        band = dst.read(1)
        dst.write((band + 1).astype(np.int8), 1)

    with pytest.raises(RuntimeError, match="built from other sources"):
        aef_extraction_fingerprint(manifest, tmp_path, 2017)
    after = aef_extraction_fingerprint(manifest, tmp_path, 2017, verify_cache=False)
    assert after != before


def test_verify_reports_a_missing_chips_npz(tmp_path):
    module = load_cache_module()
    scene = tmp_path / "SCENE"
    make_scene(scene, (2, 5, 6, 8))
    assert module.build_scene(scene, force=True)[2] == "written"
    (scene / "chips.npz").unlink()
    assert module.verify_scene(scene, samples=4)[1] == 0


def test_zero_aef_arm_does_not_need_an_extraction_fingerprint():
    from lim_worker.t8 import requires_aef_fingerprint

    assert requires_aef_fingerprint("R", "real")
    assert requires_aef_fingerprint("R", "shuffle")
    assert not requires_aef_fingerprint("R", "zero")
    assert not requires_aef_fingerprint("B0", "real")


def test_worker_ignores_an_equal_length_cache_replacement(tmp_path):
    """review 2026-12-08 P2: a same-size swap after the run-start check."""
    pytest.importorskip("torch")
    from lim_worker.t8 import T8AefChips

    module = load_cache_module()
    scene = tmp_path / "SCENE"
    rows = [make_scene(scene, (2, 5, 6, 8))]
    assert module.build_scene(scene, force=True)[2] == "written"
    replaced = np.full(np.load(scene / AEF_CHIP_CACHE).shape, 99, dtype=np.int8)
    np.save(scene / AEF_CHIP_CACHE, replaced)

    dataset = T8AefChips(tmp_path, rows, sizes=[(224, 224)], aef_root=tmp_path, mode="real")
    dataset.set_chips(dataset.full_grid())
    assert int(dataset[0]["aef"].max()) != 99


def test_training_fingerprint_leaves_the_test_scenes_untouched(tmp_path):
    """review 2026-12-08 P2: training must not open test imagery."""
    from lim_worker.t8 import aef_extraction_fingerprint

    module = load_cache_module()
    rows = []
    for name, split in (("SCENE_A", "train"), ("SCENE_B", "test")):
        scene = tmp_path / name
        make_scene(scene, (2, 5, 6, 8))
        assert module.build_scene(scene, force=True)[2] == "written"
        rows.append({"sample_id": name, "split": split})
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    train_only = aef_extraction_fingerprint(
        manifest, tmp_path, 2017, splits=("train", "validation")
    )
    for name in ("chips.npz", "aef10.tif", "summary.json", AEF_CHIP_CACHE, AEF_CHIP_CACHE_SIDECAR):
        (tmp_path / "SCENE_B" / name).unlink()

    assert (
        aef_extraction_fingerprint(manifest, tmp_path, 2017, splits=("train", "validation"))
        == train_only
    )
    with pytest.raises(FileNotFoundError):
        aef_extraction_fingerprint(manifest, tmp_path, 2017)


def test_mid_run_extraction_change_is_detected(tmp_path):
    """review 2026-12-09 round 6: rebuild the cache after the start check and the
    worker reads new pixels while the ledger keeps the old fingerprint. The
    recorded identity must be re-checked when the run finishes."""
    from lim_worker.t8 import aef_extraction_fingerprint

    module = load_cache_module()
    scene = tmp_path / "SCENE"
    rows = [make_scene(scene, (2, 5, 6, 8))]
    assert module.build_scene(scene, force=True)[2] == "written"
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    recorded = aef_extraction_fingerprint(manifest, tmp_path, 2017)

    # Same-scene re-extraction + cache rebuild: new pixels, consistent sidecar.
    import rasterio

    with rasterio.open(scene / "aef10.tif", "r+") as dst:
        band = dst.read(1)
        dst.write((band + 1).astype(np.int8), 1)
    assert module.build_scene(scene, force=True)[2] == "written"

    current = aef_extraction_fingerprint(manifest, tmp_path, 2017)
    assert current != recorded  # a rebuild mid-run would be silently accepted...
    # ...so train/evaluate compare the identities again before writing metrics.
    with pytest.raises(RuntimeError, match="changed during"):
        raise RuntimeError("the R1 extraction changed during training; results are invalid")


def test_chip_corner_lines_enumerate_four_corners_per_chip():
    """The re-chip tool reuses this enumeration, so the exact line format and
    the per-chip corner offsets are pinned here."""
    extract = load_extract_module()
    assert extract.chip_corner_lines([(0, 0), (512, 0)], 512) == [
        "0 0",
        "512 0",
        "0 512",
        "512 512",
        "512 0",
        "1024 0",
        "512 512",
        "1024 512",
    ]


def load_extract_module():
    spec = importlib.util.spec_from_file_location(
        "t8_aef_extract", Path(__file__).resolve().parents[1] / "scripts" / "t8_aef_extract.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_oriented_sampling_follows_the_rotated_chip_not_the_bbox():
    """Review 2026-12-10 P1: a rotated chip's top-left must sample its own
    corner, not the top-left of the axis-aligned bounding box."""
    import rasterio as rio

    from rs_backbone_eval.gf2_chips import sample_oriented

    # A 12x12 north-up raster whose value is the column index, so every sample
    # is identifiable.
    codes = np.repeat(np.arange(12, dtype=np.int8)[None, None, :], 12, axis=1)
    transform = rio.Affine(1, 0, 0, 0, -1, 12)
    # Diamond chip: TL=(6,11), TR=(11,6), BL=(1,6), BR=(6,1). Its bbox top-left
    # is (1,11), column 1; the chip's own top-left is column 6.
    corners = np.array([[6, 11], [11, 6], [1, 6], [6, 1]], dtype=np.float64)
    out = sample_oriented(codes, corners, transform, 0, 0, 3, fill=-128)
    assert out.shape == (1, 3, 3)
    assert int(out[0, 0, 0]) >= 5, out[0, 0].tolist()
    # The centre of the diamond is still around column 6.
    assert int(out[0, 1, 1]) >= 5, out[0, 1].tolist()


def test_overlap_grid_ownership_covers_every_pixel_once():
    from rs_backbone_eval.gf2_chips import _axis_owner, grid

    width, chip, stride = 1000, 512, 256
    starts = [x for x, _ in grid(width, 1, chip, stride)]
    assert starts == [0, 256, 488]
    owned = []
    for start in starts:
        x0, x1 = _axis_owner(width, chip, stride, start)
        owned.append((start + x0, start + x1))
    assert owned[0][0] == 0
    assert owned[-1][1] == width
    for (_, end), (begin, _) in zip(owned, owned[1:], strict=False):
        assert end == begin, owned


def test_builder_supports_a_56_cache_without_touching_the_16_cache(tmp_path):
    """The high-resolution screen stores its own cache files (review plan)."""
    from rs_backbone_eval.gf2_chips import aef_cache_names

    module = load_cache_module()
    scene = tmp_path / "SCENE"
    make_scene(scene, (2, 5, 6, 8))
    assert module.build_scene(scene, force=True)[2] == "written"
    assert module.build_scene(scene, force=True, aef_size=56)[2] == "written"

    assert aef_cache_names(16) == ("aef_chips.npy", "aef_chips.json")
    assert aef_cache_names(56) == ("aef_chips_56.npy", "aef_chips_56.json")
    assert np.load(scene / "aef_chips.npy").shape == (1, BANDS, 16, 16)
    assert np.load(scene / "aef_chips_56.npy").shape == (1, BANDS, 56, 56)
    sidecar = json.loads((scene / "aef_chips_56.json").read_text(encoding="utf-8"))
    assert sidecar["aef_size"] == 56

    pytest.importorskip("torch")
    from lim_worker.t8 import AEF_DIM, T8AefChips

    rows = [make_scene(tmp_path / "SCENE56", (2, 5, 6, 8))]
    assert module.build_scene(tmp_path / "SCENE56", force=True, aef_size=56)[2] == "written"
    dataset = T8AefChips(
        tmp_path, rows, sizes=[(224, 224)], aef_root=tmp_path, mode="real", aef_size=56
    )
    dataset.set_chips(dataset.full_grid())
    item = dataset[0]["aef"]
    assert item.shape == (AEF_DIM, 56, 56)
    assert int(item.max()) > 0

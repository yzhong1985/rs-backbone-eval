"""CPU regression tests for the T15 standalone baseline scoring path."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_t15_baseline():
    spec = importlib.util.spec_from_file_location(
        "t15_baseline", ROOT / "scripts" / "t15_baseline.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _Encoder(torch.nn.Module):
    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        return [image]


class _DropoutHead(torch.nn.Module):
    """Records the mode it was called in; the output itself is irrelevant."""

    def __init__(self) -> None:
        super().__init__()
        self.drop = torch.nn.Dropout(0.5)
        self.modes: list[bool] = []

    def forward(self, feats1, feats2, output_size=None):
        self.modes.append(self.training)
        self.drop(feats1[0][:, :1])
        return torch.zeros(feats1[0].shape[0], 2, *output_size)


def test_aef_crop_flips_the_south_up_storage_to_north_up() -> None:
    module = load_t15_baseline()
    root = Path("/tmp/t15-orientation-test")
    scene = "scene"
    grid = np.arange(64 * 4 * 4, dtype=np.float16).reshape(64, 4, 4)
    module._AEF_GRIDS[(root, scene)] = grid
    geometry = module.AefGeometry.__new__(module.AefGeometry)
    geometry.aef_root = root
    geometry.boxes = {f"{scene}__y00000_x00000": (0, 4, 0, 4)}
    crop = geometry.full_crop(f"{scene}__y00000_x00000")
    # storage row 0 is south; full_crop row 0 must be the old north row.
    assert np.array_equal(crop[:, 0, :], grid[:, -1, :])
    module._AEF_GRIDS.pop((root, scene))


def test_codes_uses_the_precomputed_tile_sample_indices() -> None:
    module = load_t15_baseline()
    root = Path("/tmp/t15-codes-test")
    scene = "scene"
    sid = f"{scene}__y00000_x00000"
    grid = np.arange(64 * 16 * 16, dtype=np.float16).reshape(64, 16, 16)
    module._AEF_GRIDS[(root, scene)] = grid
    geometry = module.AefGeometry.__new__(module.AefGeometry)
    geometry.aef_root = root
    try:
        rows = np.arange(15, -1, -1, dtype=np.int32)[:, None].repeat(16, axis=1)
        cols = np.arange(16, dtype=np.int32)[None, :].repeat(16, axis=0)
        geometry.sample_rows = {sid: rows}
        geometry.sample_cols = {sid: cols}
        assert np.array_equal(geometry.codes(sid, "real"), grid[:, ::-1, :])
        assert (geometry.codes(sid, "zero") == 0).all()
    finally:
        module._AEF_GRIDS.pop((root, scene))


def test_code_indices_project_points_through_a_rotated_transform() -> None:
    """Rotated 15 deg tile: point projection keeps offsets <= 0.5 cells."""
    import rasterio.transform

    module = load_t15_baseline()
    root = Path("/tmp/t15-codes-rot-test")
    scene = "scene"
    sid = f"{scene}__y00000_x00000"
    grid = np.zeros((64, 400, 400), dtype=np.float16)
    # encode south-up row/col in bands 0/1
    rr, cc = np.meshgrid(np.arange(400), np.arange(400), indexing="ij")
    grid[0] = rr.astype(np.float16)
    grid[1] = cc.astype(np.float16)
    module._AEF_GRIDS[(root, scene)] = grid
    geometry = module.AefGeometry.__new__(module.AefGeometry)
    geometry.aef_root = root
    geometry.meta = {
        scene: {
            "crs": "EPSG:32651",
            "east0": 0.0,
            "north0": 0.0,
            "cell_x": 10.0,
            "cell_y": 10.0,
        }
    }
    transform = (
        rasterio.transform.Affine.translation(500.0, 1500.0)
        * rasterio.transform.Affine.rotation(15.0)
        * rasterio.transform.Affine.scale(1.0, -1.0)
    )
    try:
        rows, cols = geometry._code_indices(sid, scene, transform, "EPSG:32651")
        step = 512.0 / module.AEF_SIZE
        centres = (np.arange(module.AEF_SIZE) + 0.5) * step
        col_px, row_px = np.meshgrid(centres, centres)
        east, north = transform * (col_px.ravel(), row_px.ravel())
        east = np.asarray(east).reshape(module.AEF_SIZE, module.AEF_SIZE)
        north = np.asarray(north).reshape(module.AEF_SIZE, module.AEF_SIZE)
        ideal_row = (north - 0.0) / 10.0 - 0.5
        ideal_col = (east - 0.0) / 10.0 - 0.5
        assert np.abs(rows - ideal_row).max() <= 0.5 + 1e-6
        assert np.abs(cols - ideal_col).max() <= 0.5 + 1e-6
        # The old bbox-interior interpolation would be far off on this tile.
        bbox_rows = np.linspace(rows.max(), rows.min(), module.AEF_SIZE)
        assert np.abs(bbox_rows[:, None] - ideal_row).max() > 2.0
        geometry.sample_rows = {sid: rows}
        geometry.sample_cols = {sid: cols}
        codes = geometry.codes(sid, "real")
        assert np.array_equal(codes[0], rows.astype(np.float16))
        assert np.array_equal(codes[1], cols.astype(np.float16))
    finally:
        module._AEF_GRIDS.pop((root, scene))


def test_focal_dice_is_invariant_to_a_shared_logit_shift() -> None:
    module = load_t15_baseline()
    torch.manual_seed(0)
    logits = torch.randn(2, 2, 8, 8)
    target = (torch.rand(2, 8, 8) > 0.7).long()
    first = module.focal_dice_loss(logits, target)
    shifted = module.focal_dice_loss(logits + 10.0, target)
    assert torch.allclose(first, shifted, atol=1e-6)


def test_auxiliary_aef_loss_reaches_the_change_head() -> None:
    module = load_t15_baseline()
    head = module.ChangeHeadAux()
    feats1 = [
        torch.randn(1, channel, size, size)
        for channel, size in ((256, 16), (512, 8), (1024, 4), (2048, 2))
    ]
    feats2 = [torch.randn_like(level) for level in feats1]
    _, aux = head(feats1, feats2, output_size=(16, 16), return_aux=True)
    aux.mean().backward()
    grads = [p.grad for name, p in head.head.named_parameters() if p.requires_grad]
    assert any(grad is not None and grad.abs().sum() > 0 for grad in grads)


def test_focal_background_pixel_pushes_down_a_wrong_foreground_logit() -> None:
    module = load_t15_baseline()
    logits = torch.tensor([0.0, 2.0]).view(1, 2, 1, 1).requires_grad_(True)
    target = torch.zeros(1, 1, 1, dtype=torch.long)
    module.focal_dice_loss(logits, target).backward()
    # Loss must increase with the (wrong) foreground logit, so the gradient is
    # positive and the optimiser lowers it.
    assert logits.grad is not None
    assert logits.grad[0, 1, 0, 0] > 0


def test_score_runs_the_head_in_eval_mode(tmp_path: Path) -> None:
    module = load_t15_baseline()
    rng = np.random.default_rng(0)
    for name in ("pre.png", "post.png"):
        Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)).save(tmp_path / name)
    Image.fromarray(np.zeros((512, 512), dtype=np.uint8)).save(tmp_path / "label.png")
    rows = [
        {
            "image_paths": ["pre.png", "post.png"],
            "label_path": "label.png",
        }
    ]
    head = _DropoutHead()
    norm = module.Normalisation("cpu", torch.float32)
    metrics = module.score(_Encoder(), head, norm, rows, tmp_path, batch=1, workers=0)
    assert metrics["change_f1"] == 0.0  # constant no-change prediction
    assert head.modes == [False]

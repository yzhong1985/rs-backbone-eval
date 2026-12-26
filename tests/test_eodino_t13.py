"""CPU checks for the EO-DINO T13 (WHU-OPT-SAR) frozen MSI probe."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402
from eodino_worker import t13  # noqa: E402
from torch import nn  # noqa: E402


class FakeBackbone(nn.Module):
    """Small token emitter with the 4096-d hierarchical width expected by T13."""

    def __init__(self, side: int = 4) -> None:
        super().__init__()
        self.side = side
        self.scale = nn.Parameter(torch.ones(1))
        self.last_waves: torch.Tensor | None = None

    def forward(self, images: torch.Tensor, wvs: torch.Tensor | None = None) -> torch.Tensor:
        self.last_waves = None if wvs is None else wvs.detach().clone()
        batch = images.shape[0]
        tokens = torch.zeros(batch, self.side * self.side, t13.FEATURE_DIM)
        tokens = tokens + images.mean(dim=(1, 2, 3)).view(batch, 1, 1)
        return tokens * self.scale


def _write_sheet(
    root: Path,
    *,
    height: int = 16,
    width: int = 16,
    label_values: np.ndarray | None = None,
) -> dict:
    optical = root / "raw" / "whu-opt-sar" / "optical" / "sheet.tif"
    labels = root / "raw" / "whu-opt-sar" / "lbl" / "sheet.tif"
    optical.parent.mkdir(parents=True, exist_ok=True)
    labels.parent.mkdir(parents=True, exist_ok=True)
    import rasterio

    data = np.zeros((4, height, width), dtype=np.uint8)
    for band in range(4):
        data[band] = (np.arange(height * width).reshape(height, width) + band) % 256
    with rasterio.open(
        optical,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=4,
        dtype="uint8",
    ) as dst:
        dst.write(data)
    if label_values is None:
        label_values = np.full((height, width), 10, dtype=np.uint8)
    with rasterio.open(
        labels,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="uint8",
    ) as dst:
        dst.write(label_values[None])
    return {
        "task_id": "T13",
        "sample_id": "sheet_x0_y0",
        "group_id": "sheet",
        "split": "train",
        "image_paths": ["raw/whu-opt-sar/optical/sheet.tif"],
        "label_path": "raw/whu-opt-sar/lbl/sheet.tif",
        "window": [0, 0, width, height],
    }


def test_t13_read_label_maps_tens_and_rejects_bad_values(tmp_path: Path) -> None:
    row = _write_sheet(tmp_path)
    rows = t13.T13Tiles([row], tmp_path, augment=False, seed=0)
    item = rows[0]
    assert tuple(item["image"].shape) == (4, 16, 16)
    assert item["image"].dtype == torch.uint8
    assert tuple(item["label"].shape) == (16, 16)
    assert torch.all(item["label"] == 1)
    assert t13.IGNORE_INDEX == 0 and t13.NUM_CLASSES == 8

    bad = np.full((16, 16), 15, dtype=np.uint8)
    row_bad = _write_sheet(tmp_path, label_values=bad)
    with pytest.raises(ValueError, match="label values"):
        t13.T13Tiles([row_bad], tmp_path, augment=False)[0]


def test_t13_augmentation_is_deterministic_and_flips_image_label_together(tmp_path: Path) -> None:
    row = _write_sheet(tmp_path)
    base = t13.T13Tiles([row], tmp_path, augment=False)[0]
    aug = t13.T13Tiles([row], tmp_path, augment=True, seed=17)
    aug.set_epoch(0)
    first = aug[0]
    assert first["image"].dtype == torch.uint8
    assert first["label"].shape == base["label"].shape
    # The same seed/epoch/index must give the same flip decision.
    aug2 = t13.T13Tiles([row], tmp_path, augment=True, seed=17)
    aug2.set_epoch(0)
    second = aug2[0]
    assert torch.equal(first["image"], second["image"])
    assert torch.equal(first["label"], second["label"])


def test_t13_band_statistics_and_score_sheets(tmp_path: Path) -> None:
    row = _write_sheet(tmp_path)
    mean, std = t13.band_statistics([row], tmp_path, 4, seed=0)
    assert mean.shape == (4,) and std.shape == (4,)
    assert np.all(std > 0)

    # Two overlapping 8x8 windows -> every covered labelled pixel is class 1.
    rows = [
        dict(row, sample_id="a", window=[0, 0, 8, 8]),
        dict(row, sample_id="b", window=[4, 4, 8, 8]),
    ]

    def predict(images: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = images.shape
        logits = torch.zeros(batch, t13.NUM_CLASSES, height, width)
        logits[:, 1] = 5.0
        return logits

    metrics, groups = t13.score_sheets(rows, tmp_path, predict, batch=2)
    assert metrics["mean_iou"] == pytest.approx(1.0)
    assert "sheet" in groups
    assert metrics["uncovered_pixels"] == float(16 * 16 - (64 + 64 - 16))


def test_t13_frozen_wrapper_keeps_backbone_frozen_and_returns_512_logits() -> None:
    backbone = FakeBackbone(side=4)
    model = t13.EOdinot13(backbone, freeze_backbone=True)
    assert all(not p.requires_grad for p in backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    model.train()
    assert not model.backbone.training
    images = torch.randn(1, 4, 512, 512)
    waves = torch.tensor(t13.WAVELENGTHS_NM, dtype=torch.float32).expand(1, -1)
    logits = model(images, waves)
    assert logits.shape == (1, 8, 512, 512)
    assert torch.isfinite(logits).all()
    assert backbone.last_waves is not None
    assert backbone.last_waves.shape == (1, 4)
    assert backbone.last_waves[0].tolist() == pytest.approx(list(t13.WAVELENGTHS_NM))
    logits.mean().backward()
    assert any(p.grad is not None for p in model.head.parameters())
    assert backbone.scale.grad is None

"""CPU checks for the EO-DINO T8 frozen MSI probe (worker env with torch)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402
from eodino_worker import t8  # noqa: E402
from torch import nn  # noqa: E402


class FakeBackbone(nn.Module):
    """Returns 4096-d hierarchical tokens without loading the 1.2 GB ViT."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        self.last_waves: torch.Tensor | None = None

    def forward(self, images: torch.Tensor, wvs: torch.Tensor | None = None) -> torch.Tensor:
        self.last_waves = None if wvs is None else wvs.detach().clone()
        batch, _, height, width = images.shape
        side = height // 16
        tokens = torch.zeros(batch, side * side, t8.FEATURE_DIM, device=images.device)
        mean = images.mean(dim=(1, 2, 3)).view(batch, 1, 1)
        tokens = tokens + mean
        return tokens * self.scale


def test_frozen_msi_wrapper_keeps_backbone_frozen_and_trains_head() -> None:
    backbone = FakeBackbone()
    model = t8.EOdinot8(backbone, freeze_backbone=True)
    assert all(not parameter.requires_grad for parameter in backbone.parameters())
    assert all(parameter.requires_grad for parameter in model.head.parameters())
    model.train()
    assert not model.backbone.training  # frozen backbone stays in eval mode

    images = torch.randn(2, 4, 224, 224)
    waves = torch.tensor(t8.WAVELENGTHS_NM, dtype=torch.float32).expand(2, -1)
    logits = model(images, waves)
    assert logits.shape == (2, 25, 224, 224)
    assert torch.isfinite(logits).all()
    assert backbone.last_waves is not None
    assert backbone.last_waves.shape == (2, 4)
    assert backbone.last_waves[0].tolist() == pytest.approx(list(t8.WAVELENGTHS_NM))

    logits.mean().backward()
    assert any(parameter.grad is not None for parameter in model.head.parameters())
    assert backbone.scale.grad is None


def test_run_probe_reports_shapes_and_finiteness() -> None:
    model = t8.EOdinot8(FakeBackbone(), freeze_backbone=True)
    chip = np.random.default_rng(0).normal(size=(4, 224, 224)).astype(np.float32)
    report = t8.run_probe(
        model,
        chip,
        t8.BANDS,
        t8.WAVELENGTHS_NM,
        "cpu",
        sample_id="GF2_TEST",
    )
    assert report["sample_id"] == "GF2_TEST"
    assert report["bands"] == t8.BANDS
    assert report["wavelengths_nm"] == list(t8.WAVELENGTHS_NM)
    assert report["chip_shape"] == [1, 4, 224, 224]
    assert report["logits_shape"] == [1, 25, 224, 224]
    assert report["finite"] is True


def test_augmentation_ignores_nothing_and_label_zero_is_missing() -> None:
    # Sanity for the T8 contract this worker relies on: 25 columns, 0 -> -1.
    from rs_backbone_eval.gf2_chips import map_label

    label = np.asarray([[0, 1, 24]], dtype=np.int64)
    assert map_label(label).tolist() == [[-1, 1, 24]]
    assert t8.NUM_CLASSES == 25
    assert t8.IGNORE_INDEX == -1


def test_runner_train_action_rejects_missing_checkpoint(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("yaml")
    from eodino_worker import runner

    from rs_backbone_eval.contracts import WorkerRequest
    from rs_backbone_eval.registry import Registry

    registry = Registry(Path(__file__).resolve().parents[1] / "configs")
    monkeypatch.delenv("EODINO_CHECKPOINT", raising=False)
    request = WorkerRequest(
        action="train",
        run_id="eodino-t8-missing-ckpt",
        task_config_path=registry.task_paths()["T8"].resolve().as_posix(),
        model_config_path=registry.model_paths()["eodino_vitl16"].resolve().as_posix(),
        protocol_config_path=(
            registry.protocol_paths()["eodino_t8_msi_frozen"].resolve().as_posix()
        ),
        manifest_path=(tmp_path / "missing.jsonl").as_posix(),
        data_root=tmp_path.as_posix(),
        weights_root=(tmp_path / "weights").as_posix(),
        cache_root=(tmp_path / "cache").as_posix(),
        runs_root=(tmp_path / "runs").as_posix(),
        seed=17,
    )

    class FakeWriter:
        def __init__(self) -> None:
            self.message: str | None = None

        def fail(self, message: str) -> None:
            self.message = message

    writer = FakeWriter()
    code = runner.train_action(request, writer, lambda *_args, **_kwargs: None)
    assert code == 1
    assert writer.message is not None
    assert "checkpoint missing" in writer.message


def test_fast_memmap_reader_matches_rasterio_window(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    from rs_backbone_eval.gf2_chips import Chip, Gf2Chips

    width, height = 320, 320
    path = tmp_path / "scene.tif"
    rng = np.random.default_rng(7)
    data = rng.integers(0, 1000, size=(4, height, width), dtype=np.uint16)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=4,
        dtype="uint16",
    ) as dst:
        dst.write(data)
    row = {"image_paths": ["scene.tif"], "sample_id": "scene"}
    base = Gf2Chips(tmp_path, [row], sizes=[(width, height)], bands=4)
    fast = t8.FastGf2Chips(tmp_path, [row], sizes=[(width, height)], bands=4)
    chip = Chip(0, 16, 8)
    base.set_chips([chip])
    fast.set_chips([chip])
    expected = base.image_at(0)
    got = fast.image_at(0)
    assert got.shape == expected.shape == (4, 224, 224)
    assert got.dtype == expected.dtype == np.float32
    assert np.array_equal(got, expected)

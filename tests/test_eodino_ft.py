"""CPU checks for EO-DINO full fine-tune (FT) wiring (worker env with torch)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402
from eodino_worker import t8, t11p, t13  # noqa: E402
from eodino_worker.hierarchical import hierarchical_tokens  # noqa: E402
from torch import nn  # noqa: E402


class _TokenBackbone(nn.Module):
    """Small token emitter that still has a trainable backbone parameter."""

    def __init__(self, side: int) -> None:
        super().__init__()
        self.side = side
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, images: torch.Tensor, wvs: torch.Tensor | None = None) -> torch.Tensor:
        batch = images.shape[0]
        side = self.side
        tokens = torch.zeros(batch, side * side, 4096)
        tokens = tokens + images.mean(dim=(1, 2, 3)).view(batch, 1, 1)
        return tokens * self.scale


def test_t8_ft_wrapper_unfreezes_backbone_and_backpropagates() -> None:
    backbone = _TokenBackbone(side=14)
    model = t8.EOdinot8(backbone, freeze_backbone=False)
    assert all(p.requires_grad for p in backbone.parameters())
    model.train()
    assert backbone.training
    images = torch.randn(1, 4, 224, 224)
    waves = torch.tensor(t8.WAVELENGTHS_NM).expand(1, -1)
    logits = model(images, waves)
    assert logits.shape == (1, 25, 224, 224)
    logits.mean().backward()
    assert backbone.scale.grad is not None


def test_t13_ft_wrapper_unfreezes_backbone_and_backpropagates() -> None:
    backbone = _TokenBackbone(side=32)
    model = t13.EOdinot13(backbone, freeze_backbone=False)
    assert all(p.requires_grad for p in backbone.parameters())
    model.train()
    assert backbone.training
    images = torch.randn(1, 4, 512, 512)
    waves = torch.tensor(t13.WAVELENGTHS_NM).expand(1, -1)
    logits = model(images, waves)
    assert logits.shape == (1, 8, 512, 512)
    logits.mean().backward()
    assert backbone.scale.grad is not None


def test_t11p_ft_wrapper_unfreezes_backbone_and_backpropagates() -> None:
    backbone = _TokenBackbone(side=8)
    model = t11p.EODinoT11P(backbone, freeze_backbone=False)
    assert all(p.requires_grad for p in backbone.parameters())
    model.train()
    assert backbone.training
    images = torch.randn(1, 4, 6, 128, 128)
    waves = torch.tensor(t11p.WAVELENGTHS_NM)
    logits = model(images, waves)
    assert logits.shape == (1, 20, 128, 128)
    logits.mean().backward()
    assert backbone.scale.grad is not None


class _TinyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor, _rope=None) -> torch.Tensor:
        return self.linear(x)


class _TinyViT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = SimpleNamespace(_wvs=None, _force_msi=False)
        self.rope_embed = None
        self.n_storage_tokens = 0
        self.untie_cls_and_patch_norms = False
        self.blocks = nn.ModuleList([_TinyBlock(), _TinyBlock()])
        self.norm = nn.LayerNorm(4)

    def prepare_tokens_with_masks(self, x: torch.Tensor):
        return x.unsqueeze(1).expand(-1, 3, -1), (1, 1)


class _TinyBackbone(nn.Module):
    HIERARCHICAL_LAYERS = [0, 1]

    def __init__(self) -> None:
        super().__init__()
        self.vit = _TinyViT()

    def forward(self, images: torch.Tensor, wvs: torch.Tensor | None = None) -> torch.Tensor:
        base, _ = self.vit.prepare_tokens_with_masks(images)
        x = base
        feats = []
        for index, block in enumerate(self.vit.blocks):
            x = block(x)
            if index in self.HIERARCHICAL_LAYERS:
                feats.append(self.vit.norm(x)[:, self.vit.n_storage_tokens + 1 :])
        return torch.cat(feats, dim=-1)


def test_hierarchical_checkpoint_matches_plain_forward_and_gradients() -> None:
    torch.manual_seed(0)
    backbone = _TinyBackbone()
    waves = torch.ones(2, 4)
    x = torch.randn(2, 4, requires_grad=True)
    plain = hierarchical_tokens(backbone, x, waves, checkpoint_blocks=False)
    plain.sum().backward()
    plain_grads = [p.grad.detach().clone() for p in backbone.parameters()]
    plain_x_grad = x.grad.detach().clone()
    backbone.zero_grad(set_to_none=True)
    x.grad = None

    checkpointed = hierarchical_tokens(backbone, x, waves, checkpoint_blocks=True)
    checkpointed.sum().backward()
    assert torch.allclose(plain, checkpointed)
    assert torch.allclose(plain_x_grad, x.grad)
    for expected, parameter in zip(plain_grads, backbone.parameters(), strict=True):
        assert parameter.grad is not None
        assert torch.allclose(expected, parameter.grad)


@pytest.mark.parametrize(
    ("module", "task_id", "function_name"),
    [
        (t8, "T8", "train_t8"),
        (t13, "T13", "train_t13"),
        (t11p, "T11P", "train_t11p"),
    ],
)
def test_ft_requires_declared_backbone_learning_rate(module, task_id: str, function_name: str):
    protocol = SimpleNamespace(
        protocol_id=f"eodino_{task_id.lower()}_ft",
        regime="full_finetune",
        train_backbone=True,
        epochs=1,
        learning_rate=0.001,
        lr_schedule=None,
    )
    request = SimpleNamespace(
        run_id="ft-config-check",
        manifest_path="/nonexistent.jsonl",
        data_root="/nonexistent",
        seed=17,
    )
    task_spec = SimpleNamespace(task_id=task_id)
    with pytest.raises(ValueError, match="backbone_learning_rate"):
        getattr(module, function_name)(
            request,
            SimpleNamespace(),
            lambda *_args, **_kwargs: None,
            protocol=protocol,
            task_spec=task_spec,
            checkpoint=Path("/nonexistent.pt"),
            model_id="eodino_vitl16",
        )


@pytest.mark.parametrize(
    ("module", "task_id", "function_name"),
    [
        (t8, "T8", "train_t8"),
        (t13, "T13", "train_t13"),
        (t11p, "T11P", "train_t11p"),
    ],
)
def test_ft_rejects_frozen_regime_with_train_backbone(module, task_id: str, function_name: str):
    protocol = SimpleNamespace(
        protocol_id=f"eodino_{task_id.lower()}_bad",
        regime="frozen_probe",
        train_backbone=True,
        epochs=1,
        learning_rate=0.001,
        backbone_learning_rate=0.00005,
        lr_schedule=None,
    )
    request = SimpleNamespace(
        run_id="ft-config-check",
        manifest_path="/nonexistent.jsonl",
        data_root="/nonexistent",
        seed=17,
    )
    task_spec = SimpleNamespace(task_id=task_id)
    with pytest.raises(ValueError, match="requires full_finetune"):
        getattr(module, function_name)(
            request,
            SimpleNamespace(),
            lambda *_args, **_kwargs: None,
            protocol=protocol,
            task_spec=task_spec,
            checkpoint=Path("/nonexistent.pt"),
            model_id="eodino_vitl16",
        )


def test_t13_training_skips_all_ignored_microbatch(tmp_path: Path, monkeypatch) -> None:
    """A micro-batch with only background (ignore=0) labels must be skipped."""
    from rs_backbone_eval.contracts import ManifestSample
    from rs_backbone_eval.data.manifest import write_manifest
    from rs_backbone_eval.registry import Registry

    task = next(
        t
        for t in Registry(Path(__file__).resolve().parents[1] / "configs").tasks()
        if t.task_id == "T13"
    )
    rows = [
        ManifestSample.model_validate(
            {
                "task_id": "T13",
                "sample_id": f"train-{index}",
                "group_id": f"group-train-{index}",
                "split": "train",
                "image_paths": ["image.tif"],
                "label_path": "label.tif",
                "sensor": task.sensor,
                "bands": list(task.bands),
                "timestamps": ["2020-01-01"] * task.time_steps,
                "temporal_mask": [True] * task.time_steps,
                "gsd_m": 4.0,
                "checksum": "a" * 64,
            }
        )
        for index in range(10)
    ]
    for split in ("validation", "test"):
        rows.append(
            ManifestSample.model_validate(
                {
                    "task_id": "T13",
                    "sample_id": split,
                    "group_id": f"group-{split}",
                    "split": split,
                    "image_paths": ["image.tif"],
                    "label_path": "label.tif",
                    "sensor": task.sensor,
                    "bands": list(task.bands),
                    "timestamps": ["2020-01-01"] * task.time_steps,
                    "temporal_mask": [True] * task.time_steps,
                    "gsd_m": 4.0,
                    "checksum": "a" * 64,
                }
            )
        )
    manifest = tmp_path / "t13-manifest.jsonl"
    write_manifest(manifest, rows)

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Linear(1, 1, bias=False)
            self.head = nn.Linear(1, 1, bias=False)

        def forward(self, images: torch.Tensor, _waves: torch.Tensor) -> torch.Tensor:
            batch = images.shape[0]
            value = (self.backbone.weight.sum() + self.head.weight.sum()) * 0.0
            return torch.zeros(batch, 8, 512, 512) + value

    class FakeDataset:
        def __init__(self) -> None:
            self.epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __len__(self) -> int:
            return 10

        def __getitem__(self, index: int) -> dict:
            label = 0 if index < 2 else 1
            return {
                "image": torch.zeros(4, 512, 512, dtype=torch.uint8),
                "label": torch.full((512, 512), label, dtype=torch.long),
            }

    class FakeLoader:
        def __init__(self, dataset, batch_size: int, **_kwargs) -> None:
            self.dataset = dataset
            self.batch_size = batch_size

        def __len__(self) -> int:
            return len(self.dataset) // self.batch_size

        def __iter__(self):
            for start in range(0, len(self.dataset), self.batch_size):
                items = [self.dataset[i] for i in range(start, start + self.batch_size)]
                yield {
                    "image": torch.stack([item["image"] for item in items]),
                    "label": torch.stack([item["label"] for item in items]),
                }

    class Writer:
        def __init__(self, run_dir: Path) -> None:
            self.run_dir = run_dir
            self.tags: dict[str, str] = {}
            self.notes: str | None = None
            self.completed = False

        def update(self, **changes) -> None:
            if isinstance(changes.get("tags"), dict):
                self.tags.update(changes["tags"])

        def update_training(self, **_fields) -> None:
            return None

        def update_input(self, **_fields) -> None:
            return None

        def add_curve(self, *_args) -> None:
            return None

        def add_metrics(self, *_args, **_kwargs) -> None:
            return None

        def add_confusion(self, *_args, **_kwargs) -> None:
            return None

        def add_artifact(self, *_args, **_kwargs) -> None:
            return None

        def complete(self, notes: str | None = None) -> None:
            self.notes = notes
            self.completed = True

    run_id = "ft-t13-empty-batch"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    writer = Writer(run_dir)
    model = FakeModel()
    monkeypatch.setattr(t13, "T13Tiles", lambda *_a, **_k: FakeDataset())
    monkeypatch.setattr(t13, "DataLoader", FakeLoader)
    monkeypatch.setattr(
        t13,
        "band_statistics",
        lambda *_a, **_k: (np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32)),
    )
    monkeypatch.setattr(t13, "build_backbone", lambda *_a, **_k: nn.Module())
    monkeypatch.setattr(t13, "EOdinot13", lambda *_a, **_k: model)
    monkeypatch.setattr(
        t13,
        "score_sheets",
        lambda *_a, **_k: ({"mean_iou": 0.5, "macro_f1": 0.5}, {"group": []}),
    )
    monkeypatch.setenv("EODINO_WORKER_DEVICE", "cpu")
    monkeypatch.setenv("EODINO_WORKER_MICRO_BATCH", "2")
    monkeypatch.setenv("EODINO_WORKER_GRAD_ACCUM", "4")
    monkeypatch.setenv("EODINO_WORKER_GRAD_CHECKPOINT", "0")
    monkeypatch.setenv("EODINO_WORKER_NUM_WORKERS", "0")
    monkeypatch.delenv("EODINO_WORKER_LIMIT_BATCHES", raising=False)
    monkeypatch.delenv("EODINO_WORKER_EVAL_SHEETS", raising=False)
    protocol = SimpleNamespace(
        protocol_id="eodino_t13_msi_ft",
        regime="full_finetune",
        train_backbone=True,
        backbone_learning_rate=0.00005,
        epochs=1,
        learning_rate=0.001,
        lr_schedule=None,
    )
    request = SimpleNamespace(
        run_id=run_id,
        manifest_path=str(manifest),
        data_root=str(tmp_path),
        seed=17,
    )
    code = t13.train_t13(
        request,
        writer,
        lambda *_args, **_kwargs: None,
        protocol=protocol,
        task_spec=task,
        checkpoint=tmp_path / "dummy.pt",
        model_id="eodino_vitl16",
    )
    assert code == 0
    assert writer.completed is True
    assert writer.tags["backbone_frozen"] == "False"
    assert writer.tags["checkpoint_scope"] == "full_model"
    payload = torch.load(run_dir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    assert payload["checkpoint_scope"] == "full_model"
    assert any(key.startswith("backbone.") for key in payload["state_dict"])

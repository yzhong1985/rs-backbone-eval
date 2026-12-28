"""CPU checks for EO-DINO full fine-tune (FT) wiring (worker env with torch)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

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

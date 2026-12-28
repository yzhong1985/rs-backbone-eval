"""Hierarchical EO-DINO forward with optional per-block gradient checkpointing.

``EODINO.forward(..., return_hierarchical=True)`` concatenates the normed
tokens from layers 4/11/17/23, but its vendored implementation runs all 24
ViT-L blocks without activation checkpointing.  Full fine-tuning on a 24 GB
card needs checkpointing for the 512 px T13 tiles; the vendored model file is
kept byte-identical to the upstream extraction, so the checkpointed forward
lives here and mirrors ``VisionTransformer.get_intermediate_layers`` exactly.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def hierarchical_tokens(
    backbone,
    images: Tensor,
    waves: Tensor,
    *,
    checkpoint_blocks: bool = False,
) -> Tensor:
    """Return ``(B, N, 4096)`` tokens, optionally checkpointing every block."""
    if not checkpoint_blocks:
        return backbone(images, wvs=waves)

    vit = backbone.vit
    patch_embed = vit.patch_embed
    # Same routing fields EODINO.forward sets before calling the ViT.
    patch_embed._wvs = waves
    patch_embed._force_msi = False
    x, (height, width) = vit.prepare_tokens_with_masks(images)
    rope = vit.rope_embed(H=height, W=width) if vit.rope_embed is not None else None
    layers = tuple(backbone.HIERARCHICAL_LAYERS)
    outputs: list[Tensor] = []
    for index, block in enumerate(vit.blocks):

        def run_block(hidden: Tensor, *, _block=block, _rope=rope) -> Tensor:
            return _block(hidden, _rope)

        x = checkpoint(run_block, x, use_reentrant=False)
        if index in layers:
            outputs.append(x)
    if len(outputs) != len(layers):
        raise RuntimeError(f"expected {len(layers)} hierarchical layers, got {len(outputs)}")
    features: list[Tensor] = []
    for out in outputs:
        if vit.untie_cls_and_patch_norms:
            cls = vit.cls_norm(out[:, : vit.n_storage_tokens + 1])
            patch = vit.norm(out[:, vit.n_storage_tokens + 1 :])
            normed = torch.cat((cls, patch), dim=1)
        else:
            normed = vit.norm(out)
        features.append(normed[:, vit.n_storage_tokens + 1 :])
    return torch.cat(features, dim=-1)

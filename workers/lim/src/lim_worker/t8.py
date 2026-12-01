"""T8 (Five-Billion-Pixels, GF-2 out-of-domain) with LIM MiT-Huge and a UPerNet head.

Full fine-tune from the pretrained LIM encoder. The pretrained patch embedding takes three
RGB channels, so it is expanded to four bands with a zero-initialised NIR input (the same
step as whu_ft_b0_4band). The GF-2 band order is BLUE, GREEN, RED, NIR, so the first three
bands are reordered to RED, GREEN, BLUE before the encoder sees them.

Chips come from ``rs_backbone_eval.gf2_chips`` (224 px, the same chips the other T8 arms
use). Label 0 is unlabeled and ignored; classes 1..24 are kept as they are, so the head
has 25 outputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rs_backbone_eval.evaluation.confusion import ConfusionMatrix
from rs_backbone_eval.gf2_chips import (
    IGNORE_INDEX,
    TRAIN_CHIPS_PER_SCENE,
    VALIDATION_CHIPS_PER_SCENE,
    VALIDATION_DRAW_SEED,
    Gf2Chips,
    channel_statistics,
    epoch_seed,
    load_split,
)

from .arms import ArmModel
from .mit import load_encoder, mit_huge
from .t13 import CHANNELS, expand_patch_embed

NUM_CLASSES = 25  # 0 (unused, ignored) and 1..24 land-cover classes
# Column order of the BLUE, GREEN, RED, NIR_BROAD release bands fed to the RGB-trained stem.
RGBN_ORDER = (2, 1, 0, 3)


def build_encoder(checkpoint: Path, in_chans: int = 4) -> torch.nn.Module:
    """MiT-Huge with the pretrained RGB weights, expanded to ``in_chans`` bands (NIR zeroed)."""
    rgb = mit_huge(in_chans=3)
    counts = load_encoder(checkpoint, rgb)
    # load_encoder loads with strict=False, so the counts are the only evidence of a full load.
    if counts["missing"] or counts["unexpected"] or counts["loaded"] == 0:
        raise RuntimeError(f"{checkpoint}: encoder weights did not load cleanly: {counts}")
    if in_chans == 3:
        return rgb
    encoder = mit_huge(in_chans=in_chans)
    encoder.load_state_dict(expand_patch_embed(rgb.state_dict()), strict=True)
    return encoder


def build_model(checkpoint: Path) -> tuple[torch.nn.Module, ArmModel]:
    """Four-band encoder and a UPerNet head with NUM_CLASSES outputs."""
    return build_encoder(checkpoint, 4), ArmModel("B0", CHANNELS, NUM_CLASSES)


def chips_for(manifest: Path, split: str, scene_root: Path, *, limit: int = 0) -> Gf2Chips:
    """Chip dataset for one split. ``limit`` caps the scene count for smoke runs."""
    rows = load_split(manifest, split)
    if limit:
        rows = rows[:limit]
    return Gf2Chips(scene_root, rows, bands=4)


def normalise(image: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """``[B, 4, H, W]`` chips in release band order: standardise with the release-order
    statistics, then reorder the bands to RED, GREEN, BLUE, NIR for the encoder."""
    return ((image - mean) / std)[:, list(RGBN_ORDER)]


def confusion(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``[C, C]`` counts (rows true, columns predicted), ignored pixels skipped."""
    valid = target != IGNORE_INDEX
    index = target[valid] * NUM_CLASSES + pred[valid]
    counts = torch.bincount(index.flatten(), minlength=NUM_CLASSES * NUM_CLASSES)
    return counts.reshape(NUM_CLASSES, NUM_CLASSES)


def mean_iou(matrix: torch.Tensor) -> float:
    """Mean IoU with the public ConfusionMatrix rules: every class seen in the truth or the
    prediction counts, so a predicted class 0 scores 0 and lowers the mean."""
    scorer = ConfusionMatrix.from_counts(matrix.cpu().numpy().astype("int64"))
    scores = [scorer.iou(c) for c in scorer.present_classes(ground_truth_only=False)]
    return float(sum(scores) / len(scores)) if scores else 0.0


def forward(encoder: torch.nn.Module, model: ArmModel, image: torch.Tensor) -> torch.Tensor:
    feats = encoder(image)
    return model.head(feats, output_size=tuple(image.shape[-2:]))


def _train_epoch(encoder, model, loader, optimizer, mean, std, accumulation, limit_steps):
    """One pass over the train loader. Micro-batches are summed into one optimizer step."""
    encoder.train()
    model.head.train()
    total, micro, pending, steps = 0.0, 0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    for batch in loader:
        target = batch["label"].cuda()
        if int((target != IGNORE_INDEX).sum()) == 0:
            continue  # nothing to learn from this micro-batch
        image = normalise(batch["image"].cuda().float(), mean, std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(encoder, model, image)
        loss = F.cross_entropy(logits.float(), target, ignore_index=IGNORE_INDEX)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss; the run is stopped")
        (loss / accumulation).backward()
        total += float(loss.detach())
        micro += 1
        pending += 1
        if pending == accumulation:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            pending = 0
            if limit_steps and steps >= limit_steps:
                break
    if pending:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps += 1
    return total / max(micro, 1), steps


@torch.no_grad()
def _evaluate(encoder, model, loader, mean, std) -> float:
    """Mean IoU on a validation loader. The test split never reaches this function."""
    encoder.eval()
    model.head.eval()
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    for batch in loader:
        image = normalise(batch["image"].cuda().float(), mean, std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(encoder, model, image)
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite validation logits; no checkpoint is selected")
        matrix += confusion(logits.argmax(dim=1).cpu(), batch["label"])
    return mean_iou(matrix)


def train_t8(
    manifest: Path,
    scene_root: Path,
    checkpoint: Path,
    out: Path,
    *,
    epochs: int = 50,
    micro_batch: int = 2,
    accumulation: int = 1,
    head_lr: float = 1e-3,
    backbone_lr: float = 5e-5,
    weight_decay: float = 1e-4,
    seed: int = 17,
    workers: int = 6,
    limit_scenes: int = 0,
    limit_steps: int = 0,
) -> None:
    """Full fine-tune of the four-band LIM encoder and UPerNet head on T8.

    Validation mean IoU picks ``best.pt``; ``last.pt`` is written every epoch. The test
    split is not read here. choice: constant learning rates, no warm-up or decay yet.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for T8 training")
    if accumulation != 1:
        # Per-micro-batch means do not match a valid-pixel mean over an accumulated group.
        raise ValueError("accumulation > 1 is not implemented for T8; use micro_batch 2")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already holds a run; pick a new directory")
    torch.manual_seed(seed)
    device = "cuda"
    train_ds = chips_for(manifest, "train", scene_root, limit=limit_scenes)
    val_ds = chips_for(manifest, "validation", scene_root, limit=limit_scenes)
    val_ds.set_chips(val_ds.draw(VALIDATION_CHIPS_PER_SCENE, VALIDATION_DRAW_SEED))
    # Statistics from one fixed draw of training chips, in release band order.
    mean_np, std_np = channel_statistics(train_ds, train_ds.draw(TRAIN_CHIPS_PER_SCENE, seed))
    mean = torch.tensor(mean_np, device=device).view(1, 4, 1, 1)
    std = torch.tensor(std_np, device=device).view(1, 4, 1, 1)

    encoder, model = build_model(checkpoint)
    encoder, model = encoder.to(device), model.to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": backbone_lr},
            {"params": model.head.parameters(), "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(epochs):
        train_ds.set_chips(train_ds.draw(TRAIN_CHIPS_PER_SCENE, epoch_seed(seed, epoch)))
        loader = DataLoader(train_ds, batch_size=micro_batch, shuffle=True, num_workers=workers)
        val_loader = DataLoader(val_ds, batch_size=micro_batch, num_workers=workers)
        loss, steps = _train_epoch(
            encoder, model, loader, optimizer, mean, std, accumulation, limit_steps
        )
        miou = _evaluate(encoder, model, val_loader, mean, std)
        record = {
            "epoch": epoch + 1,
            "train_loss": loss,
            "optimizer_steps": steps,
            "val_mean_iou": miou,
        }
        with (out / "log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        state = {
            "epoch": epoch + 1,
            "encoder": encoder.state_dict(),
            "head": model.head.state_dict(),
            "mean": mean_np.tolist(),
            "std": std_np.tolist(),
            "val_mean_iou": miou,
        }
        torch.save(state, out / "last.pt")
        if miou > best:
            best = miou
            torch.save(state, out / "best.pt")

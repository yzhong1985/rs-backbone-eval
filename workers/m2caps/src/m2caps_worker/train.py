"""M2Caps training on T13 WHU-OPT-SAR (plan section 4).

AdamW at lr 8e-4 with weight decay 1e-4, one epoch of linear warm-up then cosine decay.
Micro-batch 4 and 2 accumulated micro-batches give the effective batch of 8. Each
optimizer step covers one group of micro-batches and is weighted by labelled pixels:
cross-entropy is summed over labelled pixels and divided by the group total, and Dice is
averaged over the micro-batches that have labels. A group with no labelled pixel takes
no step. Validation pastes tile predictions onto their sheet, so each labelled pixel is
scored once. The best checkpoint is chosen by that mean IoU. The test split is never read.

Run directly for smoke checks. Formal runs must go through ``rs-eval dispatch``; that
step is not wired yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load as safetensors_load
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .data import (
    CE_IGNORE,
    M2CapsTiles,
    load_rows,
    load_sar_entries,
    sar_statistics,
)
from .model import M2Caps
from .objective import DICE_WEIGHT, NUM_CLASSES, group_dice_loss, mean_iou

INPUT_SIZE = 512
MICRO_BATCH = 4
ACCUMULATION = 2
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 1e-4
# choice: ImageNet RGB statistics, since the encoders start from ImageNet-style stems.
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
# SHA-256 of timm/resnext50_32x4d.fb_swsl_ig1b_ft_in1k model.safetensors (the value the
# mirror reports as its LFS hash; not re-checked against huggingface.co from this host).
PRETRAINED_SHA256 = "0b4dde63ba53dea11e7ebd899ffea68d640289c7f18deebc7d97acc8840166bf"


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Multiplier on the base lr: linear warm-up to 1, then cosine decay to 0."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def normalise(
    rgb: torch.Tensor, sar: torch.Tensor, sar_mean: float, sar_std: float, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(RGB_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device=device).view(1, 3, 1, 1)
    rgb = (rgb.to(device).float() / 255.0 - mean) / std
    sar = (sar.to(device).float() - sar_mean) / sar_std
    return rgb, sar


def sheet_sizes(rows: list[dict]) -> dict[str, tuple[int, int]]:
    """(height, width) of each sheet's canvas, from the extent of its tile windows."""
    sizes: dict[str, tuple[int, int]] = {}
    for row in rows:
        x, y, w, h = row["window"]
        height, width = sizes.get(row["group_id"], (0, 0))
        sizes[row["group_id"]] = (max(height, y + h), max(width, x + w))
    return sizes


def _step_group(model, group, optimizer, scheduler, sar_stats, device):
    """One optimizer step over a group of micro-batches. Returns (loss, stepped).

    Cross-entropy is summed over the labelled pixels of the group and divided by the group
    total. Dice is taken once over the group's pixels. Every micro-batch graph stays alive
    until a single backward, so the gradient is that of one batch of the whole group.
    """
    labelled = [int((batch["target"] != CE_IGNORE).sum()) for batch in group]
    valid_total = sum(labelled)
    if valid_total == 0:
        return None, False  # AdamW would still move the weights, so take no step
    optimizer.zero_grad(set_to_none=True)
    logits_list, targets = [], []
    ce_total = 0.0
    for batch, count in zip(group, labelled, strict=True):
        if count == 0:
            continue
        target = batch["target"].to(device)
        rgb, sar = normalise(batch["rgb"], batch["sar"], *sar_stats, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(rgb, sar).float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite training logits; the run is stopped")
        ce_total = ce_total + F.cross_entropy(
            logits, target, ignore_index=CE_IGNORE, reduction="sum"
        )
        logits_list.append(logits)
        targets.append(target)
    loss = ce_total / valid_total + DICE_WEIGHT * group_dice_loss(logits_list, targets)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite training loss; the run is stopped")
    loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach()), True


def train_epoch(model, loader, optimizer, scheduler, sar_stats, device, limit_steps=0):
    """One pass over the train loader. Returns the mean group loss and optimizer steps."""
    model.train()
    losses, steps, group = [], 0, []
    for batch in loader:
        group.append(batch)
        if len(group) < ACCUMULATION:
            continue
        value, stepped = _step_group(model, group, optimizer, scheduler, sar_stats, device)
        group = []
        if stepped:
            losses.append(value)
            steps += 1
        if limit_steps and steps >= limit_steps:
            break
    if group and not (limit_steps and steps >= limit_steps):
        value, stepped = _step_group(model, group, optimizer, scheduler, sar_stats, device)
        if stepped:
            losses.append(value)
            steps += 1
    return (sum(losses) / len(losses) if losses else 0.0), steps


def _new_canvas(size: tuple[int, int]):
    """Label, logit-sum and coverage canvases for one sheet."""
    labels = np.full(size, CE_IGNORE, np.int16)
    sums = np.zeros((NUM_CLASSES, *size), np.float32)
    counts = np.zeros(size, np.int16)
    return labels, sums, counts


def _sheet_matrix(labels, sums, counts) -> torch.Tensor:
    """Confusion counts of one finished sheet: argmax of the mean logits over covering tiles."""
    covered = counts > 0
    mean_logits = sums / np.maximum(counts, 1)
    pred = mean_logits.argmax(axis=0).astype(np.int64)
    valid = (labels != CE_IGNORE) & covered
    index = labels[valid].astype(np.int64) * NUM_CLASSES + pred[valid]
    return torch.bincount(torch.from_numpy(index), minlength=NUM_CLASSES * NUM_CLASSES)


@torch.no_grad()
def evaluate(model, loader, sar_stats, sizes, device) -> float:
    """Mean IoU with each labelled pixel scored once.

    Tile logits are summed on a canvas per sheet and divided by the number of tiles that
    cover each pixel, so an overlap takes the mean of its tiles' logits and then the
    argmax, the same rule as the T13 baseline. Ignored and uncovered pixels are skipped.
    Validation only.
    """
    model.eval()
    matrix = torch.zeros(NUM_CLASSES * NUM_CLASSES, dtype=torch.long)
    current, canvas, finished = None, None, set()
    for batch in loader:
        rgb, sar = normalise(batch["rgb"], batch["sar"], *sar_stats, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(rgb, sar).float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite validation logits; no checkpoint is selected")
        logits_np = logits.cpu().numpy()
        target = batch["target"].numpy().astype(np.int16)
        for i, group in enumerate(batch["group"]):
            if group != current:
                if current is not None:
                    matrix += _sheet_matrix(*canvas)
                    finished.add(current)
                if group in finished:
                    raise ValueError(f"validation tiles of sheet {group} are not contiguous")
                current, canvas = group, _new_canvas(sizes[group])
            x, y, w, h = (int(v) for v in batch["window"][i].tolist())
            labels, sums, counts = canvas
            labels[y : y + h, x : x + w] = target[i]
            sums[:, y : y + h, x : x + w] += logits_np[i]
            counts[y : y + h, x : x + w] += 1
    if current is not None:
        matrix += _sheet_matrix(*canvas)
    return mean_iou(matrix.reshape(NUM_CLASSES, NUM_CLASSES))


RUN_LOCK = "RUN.lock"


def claim_run_dir(out: Path) -> None:
    """Take the run directory for this process. An exclusive lock file makes the claim atomic,
    so of two processes started together one is refused. A directory that holds any other
    file is refused too."""
    out.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(out / RUN_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise SystemExit(f"{out} is claimed by another run") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    stray = sorted(p.name for p in out.iterdir() if p.name != RUN_LOCK)
    if stray:
        raise SystemExit(f"{out} already holds files {stray[:3]}; choose a new run directory")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M2Caps training on T13 WHU-OPT-SAR")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--limit-steps", type=int, default=0, help="smoke only: optimizer steps per epoch"
    )
    parser.add_argument("--formal", action="store_true", help="hash every SAR sheet first")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="timm ResNeXt-50 state dict (model.safetensors) for both encoders",
    )
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for training")
    claim_run_dir(args.out)

    # The file is read once. The hash and the loaded tensors come from the same bytes, so
    # a replacement on disk after this point cannot change what was loaded.
    init_weights, state = None, None
    if args.weights is not None:
        raw = args.weights.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != PRETRAINED_SHA256:
            raise SystemExit(f"{args.weights}: SHA-256 {digest} is not the pinned weight file")
        state = safetensors_load(raw)
        init_weights = {"path": str(args.weights), "sha256": digest}

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"

    train_rows = load_rows(args.manifest, "train")
    # Tiles of one sheet must be adjacent: the evaluation paints one sheet at a time.
    val_rows = sorted(load_rows(args.manifest, "validation"), key=lambda row: row["group_id"])
    if not train_rows or not val_rows:
        raise SystemExit("the manifest needs train and validation tiles")
    entries = load_sar_entries(args.data_root, train_rows + val_rows, formal=args.formal)
    mean, std = sar_statistics(train_rows, args.data_root, entries, samples=256, seed=args.seed)
    sar_stats = (float(mean), float(std))
    sizes = sheet_sizes(val_rows)

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        M2CapsTiles(train_rows, args.data_root, entries),
        batch_size=MICRO_BATCH,
        shuffle=True,
        generator=generator,
        num_workers=args.workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        M2CapsTiles(val_rows, args.data_root, entries),
        batch_size=MICRO_BATCH,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    model = M2Caps(input_size=INPUT_SIZE, weights=state).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(train_loader) / ACCUMULATION)
    total = steps_per_epoch * args.epochs
    scheduler = LambdaLR(optimizer, lambda s: lr_factor(s, steps_per_epoch, total))

    args.out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(args.epochs):
        loss, steps = train_epoch(
            model, train_loader, optimizer, scheduler, sar_stats, device, args.limit_steps
        )
        miou = evaluate(model, val_loader, sar_stats, sizes, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": loss,
            "optimizer_steps": steps,
            "val_mean_iou": miou,
            "lr": optimizer.param_groups[0]["lr"],
        }
        with (args.out / "log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        checkpoint = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "sar_mean": sar_stats[0],
            "sar_std": sar_stats[1],
            "val_mean_iou": miou,
            "init_weights": init_weights,
        }
        torch.save(checkpoint, args.out / "last.pt")
        if miou > best:
            best = miou
            torch.save(checkpoint, args.out / "best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

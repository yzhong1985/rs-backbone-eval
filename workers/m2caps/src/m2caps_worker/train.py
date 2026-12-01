"""M2Caps training on T13 WHU-OPT-SAR (plan section 4).

AdamW at lr 8e-4 with weight decay 1e-4, one epoch of linear warm-up then cosine decay.
Micro-batch 4 with 2 accumulation steps gives the effective batch of 8. The loss is
CE + 1.4 * Dice. The best checkpoint is chosen by validation mean IoU. The test split is
never read here.

Run directly for smoke checks. Formal runs must go through ``rs-eval dispatch``; that
step is not wired yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .data import M2CapsTiles, load_rows, load_sar_entries, sar_statistics
from .model import M2Caps
from .objective import NUM_CLASSES, confusion, mean_iou, total_loss

INPUT_SIZE = 512
MICRO_BATCH = 4
EFFECTIVE_BATCH = 8
ACCUMULATION = EFFECTIVE_BATCH // MICRO_BATCH
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 1e-4
# choice: ImageNet RGB statistics, since the encoders start from ImageNet-style stems.
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
# SHA-256 of timm/resnext50_32x4d.fb_swsl_ig1b_ft_in1k model.safetensors (the value the
# mirror reports as its LFS hash; not re-checked against huggingface.co from this host).
PRETRAINED_SHA256 = "0b4dde63ba53dea11e7ebd899ffea68d640289c7f18deebc7d97acc8840166bf"


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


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


def train_epoch(model, loader, optimizer, scheduler, sar_stats, limit_steps: int = 0):
    """One pass over the train loader. Returns the mean micro-batch loss and optimizer steps."""
    model.train()
    device = "cuda"
    running, micro_count, steps = 0.0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    pending = 0
    for batch in loader:
        rgb, sar = normalise(batch["rgb"], batch["sar"], *sar_stats, device)
        target = batch["target"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(rgb, sar)
        loss = total_loss(logits, target)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss; the run is stopped")
        (loss / ACCUMULATION).backward()
        running += float(loss.detach())
        micro_count += 1
        pending += 1
        if pending == ACCUMULATION:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            pending = 0
            if limit_steps and steps >= limit_steps:
                break
    if pending:  # leftover micro-batches at the end of the epoch
        # Each micro-batch was scaled by 1/ACCUMULATION; rescale so the step is their mean.
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(ACCUMULATION / pending)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        steps += 1
    return running / max(micro_count, 1), steps


@torch.no_grad()
def evaluate(model, loader, sar_stats) -> float:
    """Mean IoU over the seven classes on a loader. Used for validation only."""
    model.eval()
    device = "cuda"
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    for batch in loader:
        rgb, sar = normalise(batch["rgb"], batch["sar"], *sar_stats, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(rgb, sar)
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite validation logits; no checkpoint is selected")
        pred = logits.argmax(dim=1).cpu()
        matrix += confusion(pred, batch["target"]).cpu()
    return mean_iou(matrix)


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
    if (args.out / "log.jsonl").exists():
        raise SystemExit(f"{args.out} already holds a run; choose a new directory")
    init_weights = None
    if args.weights is not None:
        digest = file_sha256(args.weights)
        if digest != PRETRAINED_SHA256:
            raise SystemExit(f"{args.weights}: SHA-256 {digest} is not the pinned weight file")
        init_weights = {"path": str(args.weights), "sha256": digest}
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_rows = load_rows(args.manifest, "train")
    val_rows = load_rows(args.manifest, "validation")
    if not train_rows or not val_rows:
        raise SystemExit("the manifest needs train and validation tiles")
    entries = load_sar_entries(args.data_root, train_rows + val_rows, formal=args.formal)
    mean, std = sar_statistics(train_rows, args.data_root, entries, samples=256, seed=args.seed)
    sar_stats = (float(mean), float(std))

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

    model = M2Caps(input_size=INPUT_SIZE, weights=args.weights).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(train_loader) / ACCUMULATION)
    total = steps_per_epoch * args.epochs
    scheduler = LambdaLR(optimizer, lambda s: lr_factor(s, steps_per_epoch, total))

    args.out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(args.epochs):
        loss, steps = train_epoch(
            model, train_loader, optimizer, scheduler, sar_stats, args.limit_steps
        )
        miou = evaluate(model, val_loader, sar_stats)
        record = {
            "epoch": epoch + 1,
            "train_loss": loss,
            "optimizer_steps": steps,
            "val_mean_iou": miou,
            "lr": optimizer.param_groups[0]["lr"],
        }
        with (args.out / "log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        state = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "sar_mean": sar_stats[0],
            "sar_std": sar_stats[1],
            "val_mean_iou": miou,
            "init_weights": init_weights,
        }
        torch.save(state, args.out / "last.pt")
        if miou > best:
            best = miou
            torch.save(state, args.out / "best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

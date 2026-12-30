#!/usr/bin/env python3
"""S4-A diagnostic: frozen SAM 3 image encoder + trainable adapters + UPerNet head on T8.

Input is the fixed T8 RGB preprocessing (B,G,R -> R,G,B; clip raw DN [0,1023]
to uint8 [0,255]) resized to SAM3's native 1008x1008, then normalized to [-1,1].
The SAM3 vision backbone (ViT + FPN neck) is frozen in eval mode; all four raw
neck levels before ``scalp=1`` are used (strides 4/8/16/32 relative to the 72x72
ViT grid, i.e. 288/144/72/36 at 1008 input). Trainable adapters map each 256-d
level to the shared UPerNet input channels (256/512/1024/2048), followed by the
same ``rs_backbone_eval.heads.UPerNetHead`` used by S0. The classifier has 25
outputs (ignore channel + 24 FBP classes); CE with ignore=-1, AdamW lr 1e-3,
weight decay 1e-4, effective batch 2, 50 epochs, warmup1-cosine, fixed 768-chip
validation draw for best-checkpoint selection.

This is a diagnostic script (not a formal ledger worker yet); outputs are in
the audit directory with checkpoints and metadata for later promotion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src",):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from rs_backbone_eval.gf2_chips import (  # noqa: E402
    IGNORE_INDEX,
    TRAIN_CHIPS_PER_SCENE,
    VALIDATION_CHIPS_PER_SCENE,
    VALIDATION_DRAW_SEED,
    Gf2Chips,
    epoch_seed,
    load_split,
)
from rs_backbone_eval.heads import UPerNetHead  # noqa: E402
from rs_backbone_eval.schedule import build_scheduler  # noqa: E402

NUM_CLASSES = 25
CHANNELS = (256, 512, 1024, 2048)
SAM3_LEVEL_CHANNELS = 256
SAM3_RESOLUTION = 1008


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FeatureAdapters(torch.nn.Module):
    """Map SAM3's four 256-d FPN levels to LIM's shared UPerNet channel widths."""

    def __init__(self, in_channels: int = SAM3_LEVEL_CHANNELS, out_channels=CHANNELS):
        super().__init__()
        self.projs = torch.nn.ModuleList(
            torch.nn.Conv2d(in_channels, out_channels[i], kernel_size=1)
            for i in range(len(out_channels))
        )

    def forward(self, features):
        if len(features) != len(self.projs):
            raise RuntimeError(f"expected {len(self.projs)} feature levels, got {len(features)}")
        return [conv(level) for conv, level in zip(self.projs, features, strict=True)]


def to_sam3_input(images: torch.Tensor) -> torch.Tensor:
    """images: [B,4,224,224] release B,G,R,NIR float -> normalized 1008x1008 RGB."""
    rgb = images[:, [2, 1, 0], :, :]
    rgb = torch.round(rgb.clamp(0.0, 1023.0) / 1023.0 * 255.0)
    rgb = F.interpolate(
        rgb / 255.0,
        size=(SAM3_RESOLUTION, SAM3_RESOLUTION),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return (rgb - 0.5) / 0.5


def backbone_features(vision_backbone, images: torch.Tensor):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        feats, _pos, _, _ = vision_backbone.forward(images)
        out = []
        for level in feats:
            if hasattr(level, "tensors"):
                level = level.tensors
            out.append(level)
        return out


def logits_from_features(adapters, head, feats, output_size=(224, 224)):
    adapted = adapters(feats)
    return head(adapted, output_size=output_size)


def confusion_counts(pred: torch.Tensor, target: torch.Tensor):
    valid = target != IGNORE_INDEX
    idx = target[valid] * NUM_CLASSES + pred[valid]
    return torch.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(
        NUM_CLASSES, NUM_CLASSES
    )


def miou_from_matrix(matrix: torch.Tensor, min_class: int = 0) -> float:
    m = matrix.detach().cpu().numpy().astype(np.int64)
    ious = []
    for c in range(min_class, NUM_CLASSES):
        tp = int(m[c, c])
        total = int(m[c, :].sum() + m[:, c].sum())
        if total:
            ious.append(tp / (total - tp))
    return float(np.mean(ious)) if ious else 0.0


@torch.no_grad()
def evaluate(vision_backbone, adapters, head, loader, limit_steps: int = 0):
    adapters.eval()
    head.eval()
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    for step, batch in enumerate(loader, start=1):
        images = to_sam3_input(batch["image"].cuda().float())
        feats = backbone_features(vision_backbone, images)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = logits_from_features(adapters, head, feats, (224, 224))
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite validation logits")
        pred = logits.argmax(dim=1).cpu()
        matrix += confusion_counts(pred, batch["label"])
        if limit_steps and step >= limit_steps:
            break
    if int(matrix.sum()) == 0:
        raise RuntimeError("no valid validation pixels")
    return {
        "miou_hist": miou_from_matrix(matrix, min_class=0),
        "miou_fg24": miou_from_matrix(matrix, min_class=1),
        "valid_pixels": int(matrix.sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam3-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bpe", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-steps", type=int, default=0)
    parser.add_argument("--limit-scenes", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    args = parser.parse_args()

    sys.path.insert(0, str(args.sam3_repo.resolve()))
    from sam3.model_builder import build_sam3_image_model

    out = args.out_dir.resolve()
    if (out / "best.pt").exists():
        raise RuntimeError(f"{out} already has best.pt")
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_rows = load_split(args.manifest, "train")
    val_rows = load_split(args.manifest, "validation")
    if args.limit_scenes:
        train_rows = train_rows[: args.limit_scenes]
        val_rows = val_rows[: max(1, min(args.limit_scenes, len(val_rows)))]
    train_ds = Gf2Chips(args.scene_root, train_rows, bands=4, chip=224)
    val_ds = Gf2Chips(args.scene_root, val_rows, bands=4, chip=224)
    val_ds.set_chips(val_ds.draw(VALIDATION_CHIPS_PER_SCENE, VALIDATION_DRAW_SEED))
    if args.val_limit:
        val_ds.set_chips(val_ds.chips[: args.val_limit])
    print(
        f"train scenes {len(train_rows)}, val chips {len(val_ds)}, "
        f"first train draw {len(train_ds.draw(TRAIN_CHIPS_PER_SCENE, args.seed))}",
        flush=True,
    )

    t0 = time.time()
    model = build_sam3_image_model(
        bpe_path=str(args.bpe.resolve()),
        checkpoint_path=str(args.checkpoint.resolve()),
        device="cuda",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    vision = model.backbone.vision_backbone
    vision.eval()
    adapters = FeatureAdapters().cuda()
    head = UPerNetHead(CHANNELS, NUM_CLASSES, fpn_dim=256).cuda()
    n_adapter = sum(p.numel() for p in adapters.parameters())
    n_head = sum(p.numel() for p in head.parameters())
    print(
        f"SAM3 loaded in {time.time() - t0:.1f}s; adapters {n_adapter} params, "
        f"head {n_head} params",
        flush=True,
    )

    # Record feature geometry once.
    with torch.no_grad():
        sample_img = torch.zeros(1, 3, SAM3_RESOLUTION, SAM3_RESOLUTION, device="cuda")
        sample_feats = backbone_features(vision, sample_img)
        feature_shapes = [list(x.shape) for x in sample_feats]
    print("SAM3 raw neck feature shapes:", feature_shapes, flush=True)

    params = list(adapters.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    first_draw = train_ds.draw(TRAIN_CHIPS_PER_SCENE, args.seed)
    steps_per_epoch = -(-len(first_draw) // args.micro_batch)
    total_steps = args.epochs * steps_per_epoch
    scheduler = build_scheduler(optimizer, total_steps, steps_per_epoch)

    meta = {
        "tag": "s4a_frozen_sam3_upernet",
        "seed": args.seed,
        "epochs": args.epochs,
        "effective_batch": args.micro_batch,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "lr_schedule": "warmup1-cosine",
        "sam3_checkpoint": str(args.checkpoint.resolve()),
        "sam3_checkpoint_sha256": sha256_file(args.checkpoint),
        "sam3_repo_commit": None,
        "input": {
            "source": "GF-2 Image_16bit_BGRNir release bands",
            "rgb_mapping": "release B,G,R -> R,G,B; clip raw DN [0,1023] to uint8 [0,255]",
            "sam3_resize": (
                f"bilinear antialias to {SAM3_RESOLUTION}x{SAM3_RESOLUTION}; "
                "normalize mean=0.5,std=0.5"
            ),
            "resolution": SAM3_RESOLUTION,
        },
        "encoder": "frozen SAM3 vision_backbone (ViT + FPN neck), eval/no_grad",
        "feature_levels": "raw Sam3DualViTDetNeck 4 levels before scalp=1",
        "feature_shapes_1x3x1008x1008": feature_shapes,
        "adapters": "1x1 Conv2d 256 -> [256,512,1024,2048] per level, trainable",
        "head": "rs_backbone_eval.heads.UPerNetHead(CHANNELS,25,fpn_dim=256), trainable",
        "loss": "cross_entropy ignore_index=-1",
        "trainable_parameters": int(sum(p.numel() for p in params)),
        "head_parameters": int(sum(p.numel() for p in head.parameters())),
        "adapter_parameters": int(sum(p.numel() for p in adapters.parameters())),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "train_scenes": len(train_rows),
        "val_chips": len(val_ds),
        "smoke": bool(args.limit_steps or args.limit_scenes or args.val_limit),
        "git_commit": None,
    }
    try:
        import subprocess

        meta["git_commit"] = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        pass
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    log_path = out / "log.jsonl"
    best = -1.0
    best_epoch = 0
    peak_mb = 0.0
    total_steps_done = 0
    started = time.time()
    for epoch in range(args.epochs):
        epoch_t0 = time.time()
        train_ds.set_chips(train_ds.draw(TRAIN_CHIPS_PER_SCENE, epoch_seed(args.seed, epoch)))
        loader = DataLoader(
            train_ds,
            batch_size=args.micro_batch,
            shuffle=True,
            num_workers=args.workers,
            generator=torch.Generator().manual_seed(epoch_seed(args.seed, epoch)),
        )
        adapters.train()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        steps = 0
        for batch in loader:
            target = batch["label"].cuda()
            if int((target != IGNORE_INDEX).sum()) == 0:
                continue
            images = to_sam3_input(batch["image"].cuda().float())
            feats = backbone_features(vision, images)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = logits_from_features(adapters, head, feats, (224, 224))
            loss = F.cross_entropy(logits.float(), target, ignore_index=IGNORE_INDEX)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.detach())
            steps += 1
            total_steps_done += 1
            if args.limit_steps and total_steps_done >= args.limit_steps:
                break
        train_s = time.time() - epoch_t0
        val_loader = DataLoader(
            val_ds, batch_size=args.micro_batch, num_workers=args.workers, shuffle=False
        )
        val_t0 = time.time()
        val = evaluate(
            vision,
            adapters,
            head,
            val_loader,
            limit_steps=(-(-len(val_ds) // args.micro_batch)) if not args.val_limit else 0,
        )
        val_s = time.time() - val_t0
        peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1024**2)
        record = {
            "epoch": epoch + 1,
            "optimizer_steps": steps,
            "train_loss": loss_sum / max(steps, 1),
            "train_seconds": round(train_s, 1),
            "val_seconds": round(val_s, 1),
            "val_miou_hist": round(val["miou_hist"], 6),
            "val_miou_fg24": round(val["miou_fg24"], 6),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"epoch {epoch + 1}/{args.epochs} steps={steps} loss={record['train_loss']:.4f} "
            f"val_miou_hist={record['val_miou_hist']:.4f} "
            f"val_miou_fg24={record['val_miou_fg24']:.4f} "
            f"train={train_s:.0f}s val={val_s:.0f}s",
            flush=True,
        )
        state = {
            "adapters": adapters.state_dict(),
            "head": head.state_dict(),
            "epoch": epoch + 1,
            "val_miou_hist": val["miou_hist"],
            "val_miou_fg24": val["miou_fg24"],
        }
        torch.save(state, out / "last.pt")
        if val["miou_hist"] > best:
            best = val["miou_hist"]
            best_epoch = epoch + 1
            torch.save(state, out / "best.pt")
        if args.limit_steps and total_steps_done >= args.limit_steps:
            break

    meta.update(
        {
            "best_val_miou_hist": best,
            "best_val_miou_fg24": None,
            "best_epoch": best_epoch,
            "wall_seconds": round(time.time() - started, 1),
            "peak_gpu_memory_mb": round(peak_mb, 1),
            "total_steps": total_steps_done,
            "status": "smoke" if meta["smoke"] else "completed",
        }
    )
    # Read best epoch's metrics from log for metadata.
    for line in log_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["epoch"] == best_epoch:
            meta["best_val_miou_fg24"] = rec["val_miou_fg24"]
            meta["best_epoch_train_loss"] = rec["train_loss"]
    (out / "result.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"done best_epoch={best_epoch} best_val_miou_hist={best:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

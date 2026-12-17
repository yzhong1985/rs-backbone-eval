#!/usr/bin/env python3
"""Train a same-head 24-class AEF64-only probe for the P1-A AEF comparison.

No archived compatible 24-class AEF-only checkpoint exists (see
scripts/t8_p0_aef_asset_audit.py), so this runs the permitted lightweight-head
budget with the SAME 1x1 conv head, training draw (32 chips/scene, seed 17),
optimizer/schedule and 64-chip/scene validation selection draw as the archived
OE128-only head.  It never reads the test labels.

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_aef64_only_head.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.arms import decode_aef  # noqa: E402
from lim_worker.t8 import T8AefChips, mean_iou  # noqa: E402

from rs_backbone_eval.evaluation.label_groups import GID5_LABEL_LUT, merge_confusion  # noqa: E402
from rs_backbone_eval.gf2_chips import (  # noqa: E402
    IGNORE_INDEX,
    TRAIN_CHIPS_PER_SCENE,
    VALIDATION_CHIPS_PER_SCENE,
    VALIDATION_DRAW_SEED,
    load_split,
)

DEFAULT_MANIFEST = (
    "/geodata/rs-eval/data/manifests/T8/"
    "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
)
DEFAULT_AEF = "/home/yzhong/rs-eval-cache/t8-aef2017-v2/extract"
DEFAULT_OUT = Path("/home/yzhong/rs-eval/audits/t8_followup_2026-12-17")
NUM_CLASSES = 25
HEAD_FORMAT = "t8-external-probe-head-v1"


def _groups(channels: int, preferred: int = 8) -> int:
    for groups in (preferred, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class EmbeddingMLPHead(nn.Module):
    """Same 1x1 conv / GroupNorm / GELU / 1x1 classifier as the OE-only head."""

    def __init__(self, embedding_dims: int, hidden: int = 128, num_classes: int = 25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(int(embedding_dims), hidden, 1),
            nn.GroupNorm(_groups(hidden, 8), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, num_classes, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class _LabelEmbeddingChips(T8AefChips):
    """Read labels + embedding codes without reading the four-band image chips."""

    def image_at(self, index: int) -> np.ndarray:
        return np.zeros((self.bands, self.chip, self.chip), dtype=np.float32)


def _upsample_valid(valid: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(valid.float(), size=size, mode="nearest")[:, 0] > 0.5


def _head_logits(
    head: EmbeddingMLPHead, codes: torch.Tensor, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    features, valid = decode_aef(codes.to(device))
    logits16 = head(features)
    logits = F.interpolate(logits16.float(), size=(224, 224), mode="bilinear", align_corners=False)
    return logits, _upsample_valid(valid, (224, 224))


def _preload_codes_labels(
    manifest: Path,
    split: str,
    scene_root: Path,
    aef_root: Path,
    *,
    draw: tuple[int, int],
    workers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dataset = _LabelEmbeddingChips(
        scene_root,
        load_split(manifest, split),
        bands=4,
        aef_root=aef_root,
        mode="real",
        aef_year=2017,
        aef_size=16,
        chip=224,
        source="aef",
        dims=64,
    )
    dataset.set_chips(dataset.draw(draw[0], draw[1]))
    loader = DataLoader(dataset, batch_size=16, num_workers=workers)
    codes, labels = [], []
    for batch in loader:
        codes.append(batch["aef"].numpy().astype(np.int8))
        labels.append(batch["label"].numpy().astype(np.int16))
    return (
        torch.from_numpy(np.concatenate(codes)),
        torch.from_numpy(np.concatenate(labels)),
    )


@torch.no_grad()
def _validation_score(
    head: EmbeddingMLPHead,
    val_codes: torch.Tensor,
    val_labels: torch.Tensor,
    device: str,
) -> tuple[float, np.ndarray]:
    head.eval()
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    for start in range(0, len(val_codes), 16):
        target = val_labels[start : start + 16].to(device).long()
        logits, valid_up = _head_logits(head, val_codes[start : start + 16], device)
        target = target.masked_fill(~valid_up, IGNORE_INDEX)
        pred = logits.argmax(dim=1)
        keep = target != IGNORE_INDEX
        if keep.any():
            counts = torch.bincount(
                target[keep] * NUM_CLASSES + pred[keep], minlength=NUM_CLASSES**2
            )
            matrix += counts.reshape(NUM_CLASSES, NUM_CLASSES).cpu()
    if matrix.sum() == 0:
        raise RuntimeError("AEF validation has no valid pixels")
    return mean_iou(matrix, min_class=0), matrix.numpy()


def _class_metrics(matrix: np.ndarray) -> dict:
    rows, cols, diag = matrix.sum(axis=1), matrix.sum(axis=0), np.diag(matrix)
    per_class = {}
    for cls in range(1, NUM_CLASSES):
        union = int(rows[cls] + cols[cls] - diag[cls])
        per_class[str(cls)] = {
            "iou": round(float(diag[cls] / union), 6) if union else None,
            "support": int(rows[cls]),
        }
    grouped = merge_confusion(matrix.astype(np.int64), GID5_LABEL_LUT, 6)
    return {
        "miou": round(float(mean_iou(torch.from_numpy(matrix.astype(np.int64)), 0)), 6),
        "gid5_merged_miou": round(float(mean_iou(torch.from_numpy(grouped), 1)), 6),
        "per_class": per_class,
        "confusion": matrix.tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    ap.add_argument("--aef-root", type=Path, default=Path(DEFAULT_AEF))
    ap.add_argument(
        "--scene-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")),
    )
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the light probe")
    manifest = args.manifest.expanduser().resolve()
    scene_root = args.scene_root.expanduser().resolve()
    aef_root = args.aef_root.expanduser().resolve()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    started = time.time()
    train_codes, train_labels = _preload_codes_labels(
        manifest,
        "train",
        scene_root,
        aef_root,
        draw=(TRAIN_CHIPS_PER_SCENE, args.seed),
        workers=args.workers,
    )
    val_codes, val_labels = _preload_codes_labels(
        manifest,
        "validation",
        scene_root,
        aef_root,
        draw=(VALIDATION_CHIPS_PER_SCENE, VALIDATION_DRAW_SEED),
        workers=args.workers,
    )
    print(f"train chips {len(train_codes)} validation chips {len(val_codes)}", flush=True)
    head = EmbeddingMLPHead(64, hidden=128, num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_codes) / args.batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * steps_per_epoch
    )
    best_val, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(args.epochs):
        head.train()
        order = torch.randperm(
            len(train_codes), generator=torch.Generator().manual_seed(args.seed + epoch)
        )
        total, count = 0.0, 0
        for start in range(0, len(order), args.batch_size):
            idx = order[start : start + args.batch_size]
            target = train_labels[idx].to(device).long()
            features, valid = decode_aef(train_codes[idx].to(device))
            logits16 = head(features)
            logits = F.interpolate(
                logits16.float(), size=(224, 224), mode="bilinear", align_corners=False
            )
            valid_up = _upsample_valid(valid, (224, 224))
            target = target.masked_fill(~valid_up, IGNORE_INDEX)
            if not (target != IGNORE_INDEX).any():
                continue
            loss = F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite AEF probe loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
            count += 1
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            score, matrix = _validation_score(head, val_codes, val_labels, device)
            history.append({"epoch": epoch + 1, "aef_val_miou": round(float(score), 6)})
            print(f"epoch {epoch + 1}: AEF64-only val mIoU {score:.6f}", flush=True)
            if score > best_val:
                best_val, best_epoch = float(score), epoch + 1
                best_state = {
                    key: value.detach().cpu().clone() for key, value in head.state_dict().items()
                }
    if best_state is None:
        raise RuntimeError("AEF probe never selected a validation checkpoint")
    head.load_state_dict(best_state)
    head.eval()
    best_val, best_matrix = _validation_score(head, val_codes, val_labels, device)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    head_path = out_dir / "aef64_only_s17.head.pt"
    payload = {
        "format": HEAD_FORMAT,
        "embedding_source": "aef",
        "embedding_dims": 64,
        "hidden": 128,
        "num_classes": NUM_CLASSES,
        "seed": args.seed,
        "epoch": best_epoch,
        "alpha": None,
        "state_dict": best_state,
    }
    torch.save(payload, head_path)
    digest = hashlib.sha256(head_path.read_bytes()).hexdigest()
    result = {
        "format": "t8-aef64-only-head-v1",
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "embedding_source": "aef",
        "embedding_dims": 64,
        "embedding_root": str(aef_root),
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "train_chips": int(len(train_codes)),
        "validation_chips": int(len(val_codes)),
        "validation_draw_seed": VALIDATION_DRAW_SEED,
        "best_val_miou": round(best_val, 6),
        "best_val_epoch": best_epoch,
        "history": history,
        "validation": _class_metrics(best_matrix),
        "head": str(head_path),
        "head_sha256": digest,
        "seconds": round(time.time() - started, 1),
        "note": (
            "Same 1x1 head, train draw (32 chips/scene, seed 17), optimizer/schedule "
            "and 64-chip/scene validation draw as the archived OE128-only head; "
            "light probe only, no test labels read."
        ),
    }
    (out_dir / "aef64_only_s17.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"best val {best_val:.6f} epoch {best_epoch} seconds={result['seconds']} head={head_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

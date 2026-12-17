#!/usr/bin/env python3
"""AEF-only linear probe: does the 2017 AEF prior carry any class signal?

Trains a small convolutional head on the *AEF tensor alone* (64 bands on the
native 16x16 window; no GF-2 pixels at all) and scores it on the same locked
test grid as the segmentation models.  This separates two explanations for the
flat AEF arms:

* AEF alone predicts the classes well -> the signal is there and the injection
  design is losing it;
* AEF alone is far below the image baseline -> the prior does not contain the
  class information, so no injection can recover it.

The probe is deliberately small and diagnostic; it is never a headline cell.
The 24-class matrix is also merged into the five GID parent classes (snow and
bareland ignored) to line up with the label-hierarchy experiment.

Usage (from a deployment directory):

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_aef_probe.py \
        --manifest .../T8/<sha>.jsonl \
        --out /tmp/aef_probe.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
from lim_worker.t8 import IGNORE_INDEX, chips_for  # noqa: E402

from rs_backbone_eval.evaluation.label_groups import (  # noqa: E402
    GID5_LABEL_LUT,
    merge_confusion,
)

NUM_CLASSES = 25
TRAIN_CHIPS_PER_SCENE = 32
VAL_CHIPS_PER_SCENE = 16


class AefProbe(nn.Module):
    """3x3 conv stack on the native 16x16 embedding window; logits upsampled to the chip."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        hidden: int = 128,
        embedding_dims: int = 64,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(int(embedding_dims) + 1, hidden, 3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, num_classes, 1),
        )

    def forward(self, codes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        features, valid = decode_aef(codes)
        logits = self.net(torch.cat([features, valid], dim=1))
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


def confusion_from_logits(
    logits: torch.Tensor, target: torch.Tensor, num_classes: int
) -> np.ndarray:
    pred = logits.argmax(dim=1).cpu().numpy()
    truth = target.numpy()
    valid = truth != IGNORE_INDEX
    return np.bincount(num_classes * truth[valid] + pred[valid], minlength=num_classes**2).reshape(
        num_classes, num_classes
    )


def score_matrix(matrix: np.ndarray, min_class: int = 0) -> float:
    rows, cols = matrix.sum(axis=1), matrix.sum(axis=0)
    diag = np.diag(matrix)
    # Match the worker: a predicted class 0 enters the 24-class macro mean, but
    # GID-5 scores only the five foreground classes.  The ignore *column* still
    # holds the false negatives for those classes (review 2026-12-12 P1).
    seen = [i for i in range(matrix.shape[0]) if i >= min_class and (rows[i] or cols[i])]
    return float(np.mean([diag[i] / (rows[i] + cols[i] - diag[i]) for i in seen])) if seen else 0.0


def per_class(matrix: np.ndarray) -> dict:
    rows, cols, diag = matrix.sum(axis=1), matrix.sum(axis=0), np.diag(matrix)
    out = {}
    for index in range(1, matrix.shape[0]):
        union = int(rows[index] + cols[index] - diag[index])
        out[str(index)] = {
            "iou": round(float(diag[index] / union), 6) if union else None,
            "support": int(rows[index]),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--embedding-source",
        choices=["aef", "olmoearth"],
        default="aef",
        help="annual embedding product to probe",
    )
    parser.add_argument(
        "--dims",
        type=int,
        choices=[64, 128],
        default=None,
        help="leading embedding channels; defaults to 64 for AEF and 128 for OlmoEarth",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    scene_root = Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")).resolve()
    if args.embedding_source == "olmoearth":
        root_value = os.environ.get(
            "RS_EVAL_T8_OLMOEARTH_ROOT",
            "/home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract",
        )
    else:
        root_value = os.environ.get(
            "RS_EVAL_T8_AEF_ROOT",
            "/home/yzhong/rs-eval-cache/t8-aef2017-v2/extract",
        )
    aef_root = Path(root_value).resolve()
    source_dim = 64 if args.embedding_source == "aef" else 128
    embedding_dims = int(args.dims if args.dims is not None else source_dim)
    if args.embedding_source == "aef" and embedding_dims != 64:
        parser.error("AEF has 64 channels")
    if embedding_dims > source_dim:
        parser.error(
            f"{args.embedding_source} has {source_dim} channels, cannot use {embedding_dims}"
        )

    def dataset(split: str):
        return chips_for(
            args.manifest,
            split,
            scene_root,
            aef_root=aef_root,
            aef_mode="real",
            aef_year=2017,
            chip=224,
            embedding_source=args.embedding_source,
            embedding_dims=embedding_dims,
        )

    # Fixed training draw, preloaded: AEF chips are 16 KB each, so the probe is
    # compute-free and the only cost is one pass over the images it ignores.
    train = dataset("train")
    train.set_chips(train.draw(TRAIN_CHIPS_PER_SCENE, args.seed))
    codes, labels = [], []
    for batch in DataLoader(train, batch_size=32, num_workers=args.num_workers):
        codes.append(batch["aef"].numpy().astype(np.int8))
        # int16 keeps the -1 ignore sentinel; uint8 turned it into 255 and
        # cross-entropy then rejected the label (review P1).
        labels.append(batch["label"].numpy().astype(np.int16))
    codes = torch.from_numpy(np.concatenate(codes)).to(args.device)
    labels = torch.from_numpy(np.concatenate(labels).astype(np.int64)).to(args.device)
    print(f"train chips {codes.shape[0]}")

    val = dataset("validation")
    val.set_chips(val.draw(VAL_CHIPS_PER_SCENE, 99))
    val_loader = DataLoader(val, batch_size=args.batch_size, num_workers=args.num_workers)

    model = AefProbe(embedding_dims=embedding_dims).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = args.epochs * max(1, len(codes) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    best, best_epoch, best_state = -1.0, 0, None
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(codes))
        for start in range(0, len(codes) - args.batch_size + 1, args.batch_size):
            index = order[start : start + args.batch_size]
            logits = model(codes[index], (224, 224))
            loss = F.cross_entropy(logits, labels[index], ignore_index=IGNORE_INDEX)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            model.eval()
            matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
            with torch.no_grad():
                for batch in val_loader:
                    matrix += confusion_from_logits(
                        model(batch["aef"].to(args.device), (224, 224)),
                        batch["label"],
                        NUM_CLASSES,
                    )
            miou = score_matrix(matrix)
            print(f"epoch {epoch + 1}: val mIoU {miou:.4f}")
            if miou > best:
                best, best_epoch = miou, epoch + 1
                best_state = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
    if best_state is None:
        raise RuntimeError("the probe never selected a validation checkpoint")
    # Score the validation-selected weights, not the final epoch's weights
    # (review 2026-12-17 P2).
    model.load_state_dict(best_state)
    print(f"best val {best:.4f} at epoch {best_epoch}")

    model.eval()
    test = dataset("test")
    test.set_chips(test.full_grid())
    test_loader = DataLoader(test, batch_size=args.batch_size, num_workers=args.num_workers)
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for batch in test_loader:
            matrix += confusion_from_logits(
                model(batch["aef"].to(args.device), (224, 224)), batch["label"], NUM_CLASSES
            )
    grouped = merge_confusion(matrix, GID5_LABEL_LUT, 6)
    result = {
        "manifest": str(args.manifest),
        "embedding_source": args.embedding_source,
        "embedding_dims": embedding_dims,
        "embedding_root": str(aef_root),
        "epochs": args.epochs,
        "seed": args.seed,
        "train_chips": int(codes.shape[0]),
        "test_chips": int(len(test)),
        "best_val_miou": round(best, 6),
        "best_val_epoch": best_epoch,
        "test_miou_24": round(score_matrix(matrix), 6),
        "test_per_class": per_class(matrix),
        "test_miou_gid5": round(score_matrix(grouped, min_class=1), 6),
        "test_per_class_gid5": per_class(grouped),
        "confusion": matrix.tolist(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"{args.embedding_source} probe ({embedding_dims}d): val {best:.4f}, "
        f"test 24-class {result['test_miou_24']:.4f}, "
        f"test GID-5 {result['test_miou_gid5']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

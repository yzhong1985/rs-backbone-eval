#!/usr/bin/env python3
"""T8 scheme 1: lightweight OlmoEarth classifier + FT-B0 probability fusion.

Reuses the seed-matched full-fine-tuned pure-image T8 checkpoint (FT-B0) and
trains a small per-cell MLP on the 128-d OlmoEarth v1.3 2017 embedding window.
LIM and UPerNet are NOT retrained.  The two 25-channel probability maps are
blended on the validation split over a fixed weight grid (alpha=0 is FT-B0);
the validation-selected alpha is then applied once to the locked test split.
All metrics keep the historical T8 mIoU definition (``min_class=0``).

This is a diagnostic screen (not a formal ledger entry).  The script runs in
the LIM worker environment from the repository root:

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_result_fusion.py \
        --out /home/yzhong/rs-eval/audits/t8_result_fusion_oe128_s17.json
"""

from __future__ import annotations

import argparse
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

from lim_worker.arms import ArmModel, decode_aef  # noqa: E402
from lim_worker.mit import mit_huge  # noqa: E402
from lim_worker.t8 import (  # noqa: E402
    AEF_SIZE,
    CHANNELS,
    NUM_CLASSES,
    T8AefChips,
    aef_extraction_fingerprint,
    chips_for,
    mean_iou,
    normalise,
)
from lim_worker.t8_residual import _load_base  # noqa: E402

from rs_backbone_eval.evaluation.label_groups import (  # noqa: E402
    GID5_CLASSES,
    GID5_LABEL_LUT,
    merge_confusion,
)
from rs_backbone_eval.gf2_chips import (  # noqa: E402
    IGNORE_INDEX,
    TRAIN_CHIPS_PER_SCENE,
    VALIDATION_CHIPS_PER_SCENE,
    VALIDATION_DRAW_SEED,
    load_split,
)

FBP_CLASSES = {
    1: "industrial",
    2: "paddy",
    3: "irrigated",
    4: "dry cropland",
    5: "garden",
    6: "arbor forest",
    7: "shrub forest",
    8: "park",
    9: "natural meadow",
    10: "artificial meadow",
    11: "river",
    12: "urban residential",
    13: "lake",
    14: "pond",
    15: "fish pond",
    16: "snow",
    17: "bareland",
    18: "rural residential",
    19: "stadium",
    20: "square",
    21: "road",
    22: "overpass",
    23: "railway station",
    24: "airport",
}


def alpha_grid(step: float) -> list[float]:
    """Return a convex [0, 1] alpha grid whose step never leaves the simplex."""
    step = float(step)
    if not (0.0 < step <= 1.0):
        raise ValueError(f"alpha step must be in (0, 1], got {step}")
    count = int(math.floor(1.0 / step + 1e-9))
    values = [round(i * step, 6) for i in range(count + 1)]
    values = [min(max(value, 0.0), 1.0) for value in values if value <= 1.0 + 1e-9]
    if not values or values[0] != 0.0:
        values.insert(0, 0.0)
    if values[-1] != 1.0:
        values.append(1.0)
    return sorted(set(values))


class EmbeddingMLPHead(nn.Module):
    """1x1 conv MLP over the native 16x16 embedding grid -> 25 class logits."""

    def __init__(self, embedding_dims: int = 128, hidden: int = 128, num_classes: int = 25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(int(embedding_dims), hidden, 1),
            nn.GroupNorm(_groups(hidden, 8), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, num_classes, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def _groups(channels: int, preferred: int = 8) -> int:
    for groups in (preferred, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class _LabelEmbeddingChips(T8AefChips):
    """T8AefChips without image reads, used to preload labels + embedding codes."""

    def image_at(self, index: int) -> np.ndarray:
        return np.zeros((self.bands, self.chip, self.chip), dtype=np.float32)


def _upsample_valid(valid: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(valid.float(), size=size, mode="nearest")[:, 0] > 0.5


def _head_logits(
    head: EmbeddingMLPHead, codes: torch.Tensor, size: tuple[int, int], device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    features, valid = decode_aef(codes.to(device))
    logits16 = head(features)
    logits = F.interpolate(logits16.float(), size=size, mode="bilinear", align_corners=False)
    return logits, _upsample_valid(valid, size)


@torch.no_grad()
def _base_logits(
    encoder: nn.Module,
    base_head: nn.Module,
    image: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
) -> torch.Tensor:
    image = normalise(image.to(device).float(), mean, std)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        feats = encoder(image)
        logits = base_head(feats, output_size=tuple(image.shape[-2:]))
    return logits.float()


def _preload_codes_labels(
    manifest: Path,
    split: str,
    scene_root: Path,
    embedding_root: Path,
    source: str,
    dims: int,
    *,
    draw: tuple[int, int] | None,
    workers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = load_split(manifest, split)
    dataset = _LabelEmbeddingChips(
        scene_root,
        rows,
        bands=4,
        aef_root=embedding_root,
        mode="real",
        aef_year=2017,
        aef_size=AEF_SIZE,
        chip=224,
        source=source,
        dims=dims,
    )
    dataset.set_chips(dataset.draw(draw[0], draw[1]) if draw is not None else dataset.full_grid())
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
def _oe_validation_score(
    head: EmbeddingMLPHead,
    codes: torch.Tensor,
    labels: torch.Tensor,
    device: str,
    batch_size: int = 16,
) -> float:
    head.eval()
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    for start in range(0, len(codes), batch_size):
        batch_codes = codes[start : start + batch_size]
        target = labels[start : start + batch_size].to(device).long()
        logits, valid_up = _head_logits(head, batch_codes, (224, 224), device)
        target = target.masked_fill(~valid_up, IGNORE_INDEX)
        pred = logits.argmax(dim=1)
        keep = target != IGNORE_INDEX
        if keep.any():
            counts = torch.bincount(
                target[keep] * NUM_CLASSES + pred[keep], minlength=NUM_CLASSES**2
            )
            matrix += counts.reshape(NUM_CLASSES, NUM_CLASSES).cpu()
    if matrix.sum() == 0:
        raise RuntimeError("OE validation has no valid pixels")
    return mean_iou(matrix, min_class=0)


def _class_metrics(matrix: np.ndarray) -> dict:
    rows = matrix.sum(axis=1)
    cols = matrix.sum(axis=0)
    diag = np.diag(matrix)
    per_class = {}
    for cls in range(1, NUM_CLASSES):
        union = int(rows[cls] + cols[cls] - diag[cls])
        per_class[str(cls)] = {
            "name": FBP_CLASSES[cls],
            "iou": round(float(diag[cls] / union), 6) if union else None,
            "support": int(rows[cls]),
        }
    gid = merge_confusion(matrix.astype(np.int64), GID5_LABEL_LUT, 6)
    gid_rows = gid.sum(axis=1)
    gid_cols = gid.sum(axis=0)
    gid_diag = np.diag(gid)
    gid_per_class = {}
    for cls in range(1, 6):
        union = int(gid_rows[cls] + gid_cols[cls] - gid_diag[cls])
        gid_per_class[str(cls)] = {
            "name": GID5_CLASSES[cls],
            "iou": round(float(gid_diag[cls] / union), 6) if union else None,
            "support": int(gid_rows[cls]),
        }
    return {
        "miou": round(float(mean_iou(torch.from_numpy(matrix.astype(np.int64)), 0)), 6),
        "per_class": per_class,
        "gid5": {
            "miou": round(float(mean_iou(torch.from_numpy(gid.astype(np.int64)), 1)), 6),
            "per_class": gid_per_class,
        },
        "confusion": matrix.tolist(),
    }


def _matrix_from_pred(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    keep = target != IGNORE_INDEX
    return np.bincount(NUM_CLASSES * target[keep] + pred[keep], minlength=NUM_CLASSES**2).reshape(
        NUM_CLASSES, NUM_CLASSES
    )


def _add_correction(
    base_pred: np.ndarray,
    oe_pred: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    fix_counts: np.ndarray,
    hurt_counts: np.ndarray,
    support: np.ndarray,
) -> None:
    keep = mask & (truth != IGNORE_INDEX)
    if not keep.any():
        return
    t = truth[keep]
    b = base_pred[keep]
    o = oe_pred[keep]
    fix = (b != t) & (o == t)
    hurt = (b == t) & (o != t)
    np.add.at(fix_counts, t[fix], 1)
    np.add.at(hurt_counts, t[hurt], 1)
    np.add.at(support, t, 1)


def _format_correction(fix: np.ndarray, hurt: np.ndarray, support: np.ndarray) -> dict:
    per_class = {}
    for cls in range(1, NUM_CLASSES):
        total = int(support[cls])
        per_class[str(cls)] = {
            "name": FBP_CLASSES[cls],
            "support": total,
            "base_wrong_oe_correct": int(fix[cls]),
            "base_correct_oe_wrong": int(hurt[cls]),
            "net_corrected_fraction": round(float((fix[cls] - hurt[cls]) / total), 6)
            if total
            else None,
        }
    return {
        "base_wrong_oe_correct": int(fix.sum()),
        "base_correct_oe_wrong": int(hurt.sum()),
        "per_class": per_class,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("/geodata/rs-eval/runs"))
    parser.add_argument("--base-run", default="lim_mit_huge-T8-lim_t8_finetune_cos-17-v3")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_MANIFEST", "")),
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--embedding-source", choices=["aef", "olmoearth"], default="olmoearth")
    parser.add_argument("--dims", type=int, choices=[64, 128], default=None)
    parser.add_argument("--embedding-root", type=Path, default=None)
    parser.add_argument(
        "--scene-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--alpha-step", type=float, default=0.05)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--head-out", type=Path, default=None)
    args = parser.parse_args()

    manifest = args.manifest.expanduser()
    if not manifest.is_file():
        raise FileNotFoundError(f"set --manifest or RS_EVAL_MANIFEST: {manifest}")
    if not torch.cuda.is_available() and args.device == "cuda":
        raise RuntimeError("CUDA is required for base model inference")
    source = args.embedding_source
    source_dims = 64 if source == "aef" else 128
    dims = args.dims if args.dims is not None else source_dims
    if dims > source_dims:
        raise ValueError(f"{source} has {source_dims} channels, got dims={dims}")
    if source == "aef" and dims != 64:
        raise ValueError("AEF has 64 channels")
    if args.embedding_root is not None:
        embedding_root = args.embedding_root.expanduser().resolve()
    elif source == "olmoearth":
        embedding_root = Path(
            os.environ.get(
                "RS_EVAL_T8_OLMOEARTH_ROOT",
                "/home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract",
            )
        ).resolve()
    else:
        embedding_root = Path(
            os.environ.get(
                "RS_EVAL_T8_AEF_ROOT",
                "/home/yzhong/rs-eval-cache/t8-aef2017-v2/extract",
            )
        ).resolve()
    if not embedding_root.is_dir():
        raise FileNotFoundError(embedding_root)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    started = time.time()
    train_val_fingerprint = aef_extraction_fingerprint(
        manifest,
        embedding_root,
        2017,
        splits=("train", "validation"),
        source=source,
        aef_size=AEF_SIZE,
    )
    test_fingerprint = aef_extraction_fingerprint(
        manifest,
        embedding_root,
        2017,
        splits=("test",),
        source=source,
        aef_size=AEF_SIZE,
    )
    base_state, base_sha, base_record = _load_base(
        args.base_run,
        args.runs_root,
        "lim_mit_huge",
        seed=args.seed,
        manifest_path=manifest,
        config_root=REPO / "configs",
    )
    encoder = mit_huge(in_chans=4)
    encoder.load_state_dict(base_state["encoder"], strict=True)
    base_model = ArmModel("B0", CHANNELS, NUM_CLASSES)
    base_model.head.load_state_dict(base_state["head"], strict=True)
    encoder, base_model = encoder.to(device).eval(), base_model.to(device).eval()
    mean = torch.tensor(base_state["mean"], device=device).view(1, 4, 1, 1)
    std = torch.tensor(base_state["std"], device=device).view(1, 4, 1, 1)

    # Train the lightweight OE head on one fixed training draw (same 32 chips/scene
    # as the T8 embedding-only probe), selecting its epoch on validation only.
    print("preloading head train labels/embeddings ...", flush=True)
    train_codes, train_labels = _preload_codes_labels(
        manifest,
        "train",
        args.scene_root,
        embedding_root,
        source,
        dims,
        draw=(TRAIN_CHIPS_PER_SCENE, args.seed),
        workers=args.num_workers,
    )
    print(f"train chips {len(train_codes)}", flush=True)
    val_codes, val_labels = _preload_codes_labels(
        manifest,
        "validation",
        args.scene_root,
        embedding_root,
        source,
        dims,
        draw=(VALIDATION_CHIPS_PER_SCENE, VALIDATION_DRAW_SEED),
        workers=args.num_workers,
    )
    print(f"validation chips {len(val_codes)}", flush=True)

    head = EmbeddingMLPHead(dims, hidden=128, num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_codes) / args.train_batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * steps_per_epoch
    )
    best_val, best_epoch, best_state = -1.0, 0, None
    head_history = []
    for epoch in range(args.epochs):
        head.train()
        order = torch.randperm(
            len(train_codes), generator=torch.Generator().manual_seed(args.seed + epoch)
        )
        total, count = 0.0, 0
        for start in range(0, len(order), args.train_batch_size):
            idx = order[start : start + args.train_batch_size]
            codes = train_codes[idx]
            target = train_labels[idx].to(device).long()
            features, valid = decode_aef(codes.to(device))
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
                raise RuntimeError("non-finite result-fusion head loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
            count += 1
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            score = _oe_validation_score(head, val_codes, val_labels, device)
            head_history.append({"epoch": epoch + 1, "oe_val_miou": round(score, 6)})
            print(f"head epoch {epoch + 1}: val OE-only mIoU {score:.4f}", flush=True)
            if score > best_val:
                best_val, best_epoch = score, epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()

    try:
        alphas = alpha_grid(args.alpha_step)
    except ValueError as exc:
        parser.error(str(exc))

    def make_loader(split: str) -> tuple[DataLoader, int]:
        dataset = chips_for(
            manifest,
            split,
            args.scene_root,
            aef_root=embedding_root,
            aef_mode="real",
            aef_year=2017,
            aef_size=AEF_SIZE,
            chip=224,
            embedding_source=source,
            embedding_dims=dims,
        )
        if split == "validation":
            dataset.set_chips(dataset.draw(VALIDATION_CHIPS_PER_SCENE, VALIDATION_DRAW_SEED))
        else:
            dataset.set_chips(dataset.full_grid())
        return (
            DataLoader(
                dataset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            ),
            len(dataset),
        )

    @torch.no_grad()
    def scan_alpha() -> list[dict]:
        loader, chips = make_loader("validation")
        matrices = {a: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64) for a in alphas}
        labelled = 0
        valid_pixels = 0
        for batch in loader:
            image = batch["image"]
            target = batch["label"].numpy().astype(np.int64)
            base_logits = _base_logits(encoder, base_model.head, image, mean, std, device)
            base_probs = torch.softmax(base_logits, dim=1)
            oe_logits, valid_up = _head_logits(head, batch["aef"], (224, 224), device)
            oe_probs = torch.softmax(oe_logits, dim=1)
            valid_np = valid_up.cpu().numpy()
            mask = valid_up.unsqueeze(1).float()
            delta = mask * (oe_probs - base_probs)
            keep = target != IGNORE_INDEX
            labelled += int(keep.sum())
            valid_pixels += int((keep & valid_np).sum())
            for alpha in alphas:
                blended = base_probs if alpha == 0.0 else base_probs + alpha * delta
                pred = blended.argmax(dim=1)[:, :, :].cpu().numpy()
                matrices[alpha] += _matrix_from_pred(pred, target)
        rows = []
        for alpha in alphas:
            miou = float(mean_iou(torch.from_numpy(matrices[alpha]), 0))
            rows.append({"alpha": alpha, "val_miou": round(miou, 6)})
            print(f"alpha {alpha:.2f}: val mIoU {miou:.4f}", flush=True)
        return rows

    alpha_scan = scan_alpha()
    best_row = max(alpha_scan, key=lambda row: row["val_miou"])
    alpha = float(best_row["alpha"])
    print(f"selected alpha={alpha:.2f} (val mIoU {best_row['val_miou']:.4f})", flush=True)

    @torch.no_grad()
    def evaluate_split(split: str) -> dict:
        loader, chips = make_loader(split)
        base_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        oe_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        fused_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        common_base = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        common_oe = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        common_fused = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        fix = np.zeros(NUM_CLASSES, dtype=np.int64)
        hurt = np.zeros(NUM_CLASSES, dtype=np.int64)
        support = np.zeros(NUM_CLASSES, dtype=np.int64)
        labelled = 0
        valid_labelled = 0
        for batch in loader:
            image = batch["image"]
            target = batch["label"].numpy().astype(np.int64)
            base_logits = _base_logits(encoder, base_model.head, image, mean, std, device)
            base_probs = torch.softmax(base_logits, dim=1)
            oe_logits, valid_up = _head_logits(head, batch["aef"], (224, 224), device)
            oe_probs = torch.softmax(oe_logits, dim=1)
            valid_np = valid_up.cpu().numpy()
            mask = valid_up.unsqueeze(1).float()
            delta = mask * (oe_probs - base_probs)
            blended = base_probs if alpha == 0.0 else base_probs + alpha * delta
            base_pred = base_probs.argmax(dim=1).cpu().numpy()
            oe_pred = oe_probs.argmax(dim=1).cpu().numpy()
            fused_pred = blended.argmax(dim=1).cpu().numpy()
            keep = target != IGNORE_INDEX
            labelled += int(keep.sum())
            common = keep & valid_np
            valid_labelled += int(common.sum())
            base_matrix += _matrix_from_pred(base_pred, target)
            oe_matrix += _matrix_from_pred(oe_pred, target)
            fused_matrix += _matrix_from_pred(fused_pred, target)
            common_base += _matrix_from_pred(base_pred, np.where(common, target, IGNORE_INDEX))
            common_oe += _matrix_from_pred(oe_pred, np.where(common, target, IGNORE_INDEX))
            common_fused += _matrix_from_pred(fused_pred, np.where(common, target, IGNORE_INDEX))
            _add_correction(base_pred, oe_pred, target, common, fix, hurt, support)
        return {
            "chips": int(chips),
            "labelled_pixels": int(labelled),
            "embedding_valid_labelled_pixels": int(valid_labelled),
            "embedding_valid_fraction": round(valid_labelled / max(labelled, 1), 6),
            "base": _class_metrics(base_matrix),
            "oe_only": _class_metrics(oe_matrix),
            "fused": _class_metrics(fused_matrix),
            "common_valid": {
                "pixels": int(valid_labelled),
                "base_miou": round(float(mean_iou(torch.from_numpy(common_base), 0)), 6),
                "oe_miou": round(float(mean_iou(torch.from_numpy(common_oe), 0)), 6),
                "fused_miou": round(float(mean_iou(torch.from_numpy(common_fused), 0)), 6),
            },
            "correction": _format_correction(fix, hurt, support),
        }

    print("evaluating selected alpha on validation ...", flush=True)
    validation = evaluate_split("validation")
    print(
        f"validation: base {validation['base']['miou']:.4f}, "
        f"fused {validation['fused']['miou']:.4f}, "
        f"coverage {validation['embedding_valid_fraction']:.4f}",
        flush=True,
    )
    print("evaluating selected alpha on locked test once ...", flush=True)
    test = evaluate_split("test")
    print(
        f"test: base {test['base']['miou']:.4f}, "
        f"fused {test['fused']['miou']:.4f}, "
        f"coverage {test['embedding_valid_fraction']:.4f}",
        flush=True,
    )

    if (
        aef_extraction_fingerprint(
            manifest,
            embedding_root,
            2017,
            splits=("train", "validation"),
            source=source,
            aef_size=AEF_SIZE,
        )
        != train_val_fingerprint
        or aef_extraction_fingerprint(
            manifest,
            embedding_root,
            2017,
            splits=("test",),
            source=source,
            aef_size=AEF_SIZE,
        )
        != test_fingerprint
    ):
        raise RuntimeError("embedding extraction changed during result fusion")

    head_out = args.head_out or args.out.with_suffix(".head.pt")
    head_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "t8-result-fusion-head-v1",
            "embedding_source": source,
            "embedding_dims": dims,
            "hidden": 128,
            "num_classes": NUM_CLASSES,
            "seed": args.seed,
            "epoch": best_epoch,
            "alpha": alpha,
            "state_dict": best_state,
        },
        head_out,
    )
    result = {
        "format": "t8-result-fusion-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seconds": round(time.time() - started, 1),
        "base_run": args.base_run,
        "base_checkpoint_sha256": base_sha,
        "base_protocol": base_record.get("protocol_id"),
        "seed": args.seed,
        "embedding_source": source,
        "embedding_dims": dims,
        "embedding_root": str(embedding_root),
        "manifest": str(manifest),
        "aef_year": 2017,
        "aef_size": AEF_SIZE,
        "train_val_fingerprint": train_val_fingerprint,
        "test_fingerprint": test_fingerprint,
        "head": {
            "architecture": "Conv1x1(128) + GroupNorm(8) + GELU + Conv1x1(25)",
            "hidden": 128,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "train_chips": int(len(train_codes)),
            "train_draw_seed": args.seed,
            "selected_epoch": best_epoch,
            "oe_val_miou": round(best_val, 6),
            "history": head_history,
            "checkpoint": str(head_out),
        },
        "alpha_grid": alphas,
        "alpha_scan_validation": alpha_scan,
        "alpha_selected": alpha,
        "validation": validation,
        "test": test,
        "protocol_note": (
            "Diagnostic only: FT-B0 checkpoint frozen; OE head trained on train "
            "split, head epoch and alpha selected on validation, test scored once. "
            "Embedding invalid cells fall back to FT-B0; common_valid reports the "
            "intersection. FBP images predate 2017 embedding, so 2017 is a proxy."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {head_out}; seconds {result['seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

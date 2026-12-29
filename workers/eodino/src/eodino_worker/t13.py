"""T13 (WHU-OPT-SAR optical) frozen MSI probe for EO-DINO ViT-L/16.

The manifest windows are 512 px tiles of four uint8 bands in R, G, B, NIR
order (bands [RED, GREEN, BLUE, NIR_BROAD]); labels are raw values 0, 10, ...,
70 mapped to 0..7, with background 0 ignored (metrics over classes 1..7).  This
track mirrors ``whu_b0`` (frozen encoder + UPerNet, 20 epochs, warmup1-cosine,
effective batch 8, 3 seeds in the baseline) for a same-task EO-DINO comparison.

Input policy: all four bands go through EO-DINO's dynamic-wavelength MSI head
with wavelengths in file order (red 660, green 560, blue 480, NIR 830 nm), and
are standardised with per-run train-tile per-band mean/std over labelled
pixels (the same fixed train sample as the T13 LIM reference).  The backbone is
frozen; layers 4/11/17/23 are concatenated to 4096-d tokens at stride 16
(512 px -> 32x32), decoded by a single-level ``UPerNetHead([4096], 8)`` and
bilinearly upsampled to 512.  Evaluation averages overlapping tile logits onto
each sheet canvas, forces background logit 0 to -inf (never predicted), and
scores the 7 labelled classes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from rasterio.windows import Window
from torch import nn
from torch.utils.data import DataLoader, Dataset

from rs_backbone_eval.contracts import WorkerRequest
from rs_backbone_eval.data.manifest import require_no_group_leakage
from rs_backbone_eval.evaluation import to_metric_records
from rs_backbone_eval.evaluation.confusion import GroupConfusion
from rs_backbone_eval.evaluation.segmentation import multiclass_metrics
from rs_backbone_eval.heads import UPerNetHead, count_parameters
from rs_backbone_eval.normalization import normalization_seed
from rs_backbone_eval.repro import random_init_requested
from rs_backbone_eval.schedule import build_scheduler, resolve_budget
from rs_backbone_eval.selection import BestCheckpoint, validation_every
from rs_backbone_eval.training import scale_accumulated_gradients
from rs_backbone_eval.worker_runtime import RunWriter

from .EODINOModel import build_eodino
from .hierarchical import hierarchical_tokens
from .validation import audit_eodino_manifest

TASK_ID = "T13"
BANDS = ["RED", "GREEN", "BLUE", "NIR_BROAD"]
# File order is R, G, B, NIR; GF-1 PMS centres in nm.
WAVELENGTHS_NM = (660.0, 560.0, 480.0, 830.0)
NUM_CLASSES = 8
IGNORE_INDEX = 0
EFFECTIVE_BATCH = 8
OFFICIAL_EPOCHS = 20
OFFICIAL_LR = 1e-3
TILE = 512
FEATURE_DIM = 4096


def _int_env(name: str, default: int = 0) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def load_rows(manifest: Path, split: str) -> list[dict]:
    rows: list[dict] = []
    with Path(manifest).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("task_id") == TASK_ID and row.get("split") == split:
                rows.append(row)
    return rows


def _window(row: dict) -> Window:
    x, y, w, h = (int(v) for v in row["window"])
    return Window(x, y, w, h)


def read_image(data_root: Path, row: dict) -> np.ndarray:
    """``[4, H, W]`` uint8 in file order R, G, B, NIR."""
    with rasterio.open(data_root / row["image_paths"][0]) as src:
        return src.read(window=_window(row))


def read_label(data_root: Path, row: dict) -> np.ndarray:
    """``[H, W]`` int64 class ids 0..7; raw labels are 0, 10, ..., 70."""
    with rasterio.open(data_root / row["label_path"]) as src:
        raw = src.read(1, window=_window(row))
    if np.any(raw % 10) or raw.max(initial=0) // 10 >= NUM_CLASSES:
        raise ValueError(f"{row['sample_id']}: label values outside {{0, 10, ..., 70}}")
    return (raw // 10).astype(np.int64)


def flip_image_label(
    image: np.ndarray, label: np.ndarray, flips: tuple[bool, bool]
) -> tuple[np.ndarray, np.ndarray]:
    horizontal, vertical = flips
    if horizontal:
        image, label = image[..., ::-1], label[..., ::-1]
    if vertical:
        image, label = image[..., ::-1, :], label[..., ::-1, :]
    return image, label


class T13Tiles(Dataset):
    """Training/eval tiles with the T13 deterministic h/v flip augmentation."""

    def __init__(
        self,
        rows: list[dict],
        data_root: Path,
        *,
        augment: bool,
        seed: int = 0,
    ) -> None:
        self.rows = rows
        self.data_root = data_root
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        image = read_image(self.data_root, row)
        label = read_label(self.data_root, row)
        if self.augment:
            rng = np.random.default_rng((self.seed, self.epoch, index))
            flips = (bool(rng.integers(2)), bool(rng.integers(2)))
            image, label = flip_image_label(image, label, flips)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "label": torch.from_numpy(np.ascontiguousarray(label)),
        }


def band_statistics(
    rows: list[dict], data_root: Path, samples: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-band mean/std over labelled pixels of a fixed train-tile sample."""
    if not rows:
        raise ValueError("no rows to compute band statistics")
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(rows), size=min(samples, len(rows)), replace=False)
    total = np.zeros(4, dtype=np.float64)
    total_sq = np.zeros(4, dtype=np.float64)
    count = 0
    for index in sorted(int(i) for i in picks):
        image = read_image(data_root, rows[index]).astype(np.float64)
        keep = read_label(data_root, rows[index]) != IGNORE_INDEX
        values = image[:, keep]
        total += values.sum(axis=1)
        total_sq += (values**2).sum(axis=1)
        count += values.shape[1]
    if not count:
        raise ValueError("sampled train tiles have no labelled pixels")
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 1e-6))
    return mean.astype(np.float32), std.astype(np.float32)


def build_backbone(checkpoint: Path, *, freeze: bool = True):
    weights = None if random_init_requested() else str(checkpoint)
    backbone = build_eodino(weights_path=weights, state_key=None, strict=True)
    for parameter in backbone.parameters():
        parameter.requires_grad_(not freeze)
    backbone.return_hierarchical = True
    if freeze:
        backbone.eval()
    return backbone


class EOdinot13(nn.Module):
    """EO-DINO ViT-L/16 + single-level UPerNet head for T13.

    ``freeze_backbone=True`` is the frozen probe; full fine-tuning unfreezes
    the whole ViT-L and defaults to per-block gradient checkpointing for the
    512 px tiles.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        freeze_backbone: bool = True,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = UPerNetHead(FEATURE_DIM, NUM_CLASSES)
        self.freeze_backbone = freeze_backbone
        self.grad_checkpoint = grad_checkpoint
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor, waves: torch.Tensor) -> torch.Tensor:
        device_type = images.device.type
        context = torch.no_grad() if self.freeze_backbone else torch.enable_grad()
        checkpoint_blocks = self.grad_checkpoint and not self.freeze_backbone and self.training
        with (
            context,
            torch.autocast(
                device_type=device_type,
                dtype=torch.bfloat16,
                enabled=device_type == "cuda",
            ),
        ):
            tokens = hierarchical_tokens(
                self.backbone, images, waves, checkpoint_blocks=checkpoint_blocks
            )
        tokens = tokens.float()
        batch, count, dim = tokens.shape
        side = math.isqrt(count)
        if side * side != count or dim != FEATURE_DIM:
            raise ValueError(f"unexpected EO-DINO token shape {tuple(tokens.shape)}")
        features = tokens.transpose(1, 2).reshape(batch, FEATURE_DIM, side, side)
        logits = self.head([features])
        return F.interpolate(logits, size=(TILE, TILE), mode="bilinear", align_corners=False)


def score_sheets(
    rows: list[dict],
    data_root: Path,
    predict: Callable[[torch.Tensor], torch.Tensor],
    *,
    batch: int,
    limit: int = 0,
) -> tuple[dict, dict]:
    """Average overlapping tile logits onto each sheet canvas and score classes 1..7."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["group_id"], []).append(row)
    keys = sorted(groups)[: limit or None]
    collector = GroupConfusion(NUM_CLASSES)
    uncovered = 0
    for key in keys:
        tiles = groups[key]
        with rasterio.open(data_root / tiles[0]["label_path"]) as src:
            height, width = src.height, src.width
        canvas = np.zeros((NUM_CLASSES, height, width), dtype=np.float32)
        counts = np.zeros((height, width), dtype=np.float32)
        label = np.zeros((height, width), dtype=np.int64)
        for start in range(0, len(tiles), batch):
            chunk = tiles[start : start + batch]
            image = torch.from_numpy(np.stack([read_image(data_root, r) for r in chunk]))
            logits = predict(image).float().cpu().numpy()
            if not np.isfinite(logits).all():
                raise RuntimeError("non-finite evaluation logits; refusing to score")
            for row, tile_logits in zip(chunk, logits, strict=True):
                x, y, w, h = (int(v) for v in row["window"])
                canvas[:, y : y + h, x : x + w] += tile_logits
                counts[y : y + h, x : x + w] += 1
                label[y : y + h, x : x + w] = read_label(data_root, row)
        uncovered += int((counts == 0).sum())
        canvas[IGNORE_INDEX] = -np.inf
        prediction = canvas.argmax(axis=0)
        collector.update(key, label, prediction, ignore_index=IGNORE_INDEX)
    metrics = multiclass_metrics(collector.combined())
    metrics["uncovered_pixels"] = float(uncovered)
    if not all(math.isfinite(float(value)) for value in metrics.values()):
        raise RuntimeError(f"non-finite evaluation metrics: {metrics}")
    return metrics, collector.to_json()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def train_t13(
    request: WorkerRequest,
    writer: RunWriter,
    emit: Callable[..., None],
    *,
    protocol,
    task_spec,
    checkpoint: Path,
    model_id: str,
) -> int:
    if task_spec.task_id != TASK_ID:
        raise ValueError(f"eodino T13 worker got task {task_spec.task_id}")
    epochs, lr, lr_schedule = resolve_budget(
        protocol,
        official_epochs=OFFICIAL_EPOCHS,
        default_lr=OFFICIAL_LR,
        epochs_override=os.environ.get("EODINO_WORKER_EPOCHS"),
        lr_override=os.environ.get("EODINO_WORKER_LR"),
    )
    device = os.environ.get("EODINO_WORKER_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    freeze = not protocol.train_backbone
    ft = not freeze
    regime = getattr(protocol, "regime", None)
    if ft:
        if regime not in (None, "full_finetune"):
            raise ValueError(
                f"{protocol.protocol_id}: train_backbone=true requires full_finetune, got {regime}"
            )
        backbone_lr = float(getattr(protocol, "backbone_learning_rate", None) or 0)
        if not backbone_lr:
            raise ValueError(
                f"{protocol.protocol_id}: full fine-tune must declare backbone_learning_rate"
            )
    else:
        if regime == "full_finetune":
            raise ValueError(
                f"{protocol.protocol_id}: full_finetune protocol must set train_backbone=true"
            )
        backbone_lr = None
    grad_checkpoint = ft and _int_env("EODINO_WORKER_GRAD_CHECKPOINT", 1) == 1
    micro = _int_env("EODINO_WORKER_MICRO_BATCH", 2 if ft else EFFECTIVE_BATCH)
    accumulation = _int_env("EODINO_WORKER_GRAD_ACCUM", EFFECTIVE_BATCH // max(micro, 1))
    if micro <= 0 or accumulation <= 0 or micro * accumulation != EFFECTIVE_BATCH:
        raise ValueError(
            f"T13 needs effective batch {EFFECTIVE_BATCH}; got {micro} x {accumulation}"
        )
    limit = _int_env("EODINO_WORKER_LIMIT_BATCHES", 0)
    eval_sheets = _int_env("EODINO_WORKER_EVAL_SHEETS", 0)
    workers = _int_env("EODINO_WORKER_NUM_WORKERS", 4)
    eval_batch = _int_env("EODINO_WORKER_EVAL_BATCH", micro)
    smoke = bool(limit or eval_sheets)
    run_id, seed = request.run_id, request.seed
    data_root = Path(request.data_root)
    manifest = Path(request.manifest_path)
    audit = audit_eodino_manifest(manifest, task_spec)

    train_rows = load_rows(manifest, "train")
    val_rows = load_rows(manifest, "validation")
    test_rows = load_rows(manifest, "test")
    require_no_group_leakage(manifest, TASK_ID)
    if not (train_rows and val_rows and test_rows):
        raise ValueError("T13 manifest needs train, validation and test tiles")

    torch.manual_seed(seed)
    np.random.seed(seed)
    band_mean, band_std = band_statistics(train_rows, data_root, 256, normalization_seed())
    means = torch.tensor(band_mean, device=device).view(1, 4, 1, 1)
    stds = torch.tensor(band_std, device=device).view(1, 4, 1, 1)
    waves = torch.tensor(WAVELENGTHS_NM, dtype=torch.float32, device=device).unsqueeze(0)

    backbone = build_backbone(checkpoint, freeze=freeze)
    model = EOdinot13(backbone, freeze_backbone=freeze, grad_checkpoint=grad_checkpoint).to(device)
    head_params = count_parameters(model.head)
    head_trainable = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    backbone_trainable = (
        sum(
            p.numel()
            for p in getattr(model, "backbone", nn.Module()).parameters()
            if p.requires_grad
        )
        if hasattr(model, "backbone")
        else 0
    )
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = count_parameters(model)
    emit(
        run_id,
        "train.prepare",
        f"EO-DINO T13 (freeze={freeze}, ft={ft}, grad_ckpt={grad_checkpoint}): "
        f"{len(train_rows)} train / {len(val_rows)} val / "
        f"{len(test_rows)} test tiles, head {head_params} params, "
        f"{trainable_params} trainable, {NUM_CLASSES} classes, "
        f"bands {BANDS}, wavelengths_nm {WAVELENGTHS_NM}",
    )
    writer.update_training(
        head_id="upernet_eodino_msi",
        trainable_parameters=trainable_params,
        total_parameters=total_params,
    )
    writer.update_input(preprocessing_id="t13_trainfold_zscore_eodino_msi")
    host = torch.cuda.get_device_name(0).lower().replace(" ", "-") if device == "cuda" else "cpu"
    writer.update(
        tags={
            "host": host,
            "hostname": socket.gethostname(),
            "torch": torch.__version__,
            "device": device,
            "arm": "B0",
            "eodino_backbone": "vit_large_patch16",
            "eodino_head": "msi_dynamic_patchify",
            "eodino_model_py_sha256": _sha256_file(Path(__file__).with_name("EODINOModel.py")),
            "feature_dim": str(FEATURE_DIM),
            "head_parameters": str(head_params),
            "backbone_frozen": str(freeze),
            "bands": ",".join(BANDS),
            "band_order": "R,G,B,NIR",
            "wavelengths_nm": ",".join(f"{value:g}" for value in WAVELENGTHS_NM),
            "normalization": f"train-fold z-score mean {band_mean.round(3).tolist()} "
            f"std {band_std.round(3).tolist()}",
            "normalization_domain": (
                "WHU-OPT-SAR uint8 R/G/B/NIR standardised per channel with "
                "train-fold labelled-pixel mean/std (no S2 reflectance DN remap)"
            ),
            "label_mapping": "value // 10; 0 background = ignore, never predicted",
            "metric_classes": "1..7 (mean_iou over the 7 labelled classes)",
            "split": "upstream 80/20 sheets; 8 train sheets held out as validation (seed 17)",
            "augmentation": "h/v flips, shared by image and label",
            "learning_rate": f"{lr:g}",
            "lr_schedule": lr_schedule or "constant",
            "epochs_budget": str(epochs),
            "micro_batch": str(micro),
            "grad_accum": str(accumulation),
            "effective_batch": str(EFFECTIVE_BATCH),
            "checkpoint_identity": "upstream_pretrained",
            "manifest_samples": str(audit.sample_count),
            "manifest_leakage_groups": str(len(audit.leakage)),
            "model_id": model_id,
            "smoke": "yes" if smoke else "no",
            **(
                {
                    "backbone_learning_rate": f"{backbone_lr:g}",
                    "amp": (
                        "bf16 autocast (CUDA only; fp32 on CPU), fp32 master weights, no GradScaler"
                    ),
                    "gradient_checkpointing": ("on (per ViT block)" if grad_checkpoint else "off"),
                    "trainable_parameters_backbone": str(backbone_trainable),
                    "trainable_parameters_head": str(head_trainable),
                }
                if ft
                else {}
            ),
        }
    )

    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="sum")

    def forward_logits(images: torch.Tensor) -> torch.Tensor:
        normalized = (images.to(device).float() - means) / stds
        return model(normalized, waves.expand(normalized.shape[0], -1))

    def evaluate(rows: list[dict]) -> tuple[dict, dict]:
        model.eval()
        with torch.inference_mode():
            return score_sheets(
                rows,
                data_root,
                lambda image: forward_logits(image),
                batch=eval_batch,
                limit=eval_sheets,
            )

    if ft:
        backbone_parameters = [p for p in model.backbone.parameters() if p.requires_grad]
        head_parameters = [p for p in model.head.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_parameters, "lr": backbone_lr},
                {"params": head_parameters, "lr": lr},
            ],
            weight_decay=1e-4,
        )
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
        )
    optimizer_parameters = [p for group in optimizer.param_groups for p in group["params"]]
    holder: nn.Module = model if ft else model.head
    dataset = T13Tiles(train_rows, data_root, augment=True, seed=seed)
    loader = DataLoader(
        dataset,
        batch_size=micro,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=workers,
        drop_last=True,
        persistent_workers=False,
    )
    limit_epoch = limit
    steps_per_epoch = math.ceil((limit_epoch or len(loader)) / accumulation)
    scheduler = (
        build_scheduler(optimizer, epochs * steps_per_epoch, steps_per_epoch)
        if lr_schedule == "warmup1-cosine"
        else None
    )
    best = BestCheckpoint()
    best_metrics: dict[str, float] | None = None
    val_every = validation_every()
    started = time.time()
    optimizer_steps = 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(epochs):
        dataset.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss_sum = 0.0
        total_valid = 0
        pending = 0
        window_valid = 0
        for batch_index, batch in enumerate(loader):
            labels = batch["label"].to(device, non_blocking=True)
            # CrossEntropyLoss(ignore_index=0) is NaN when an entire micro-batch
            # is background-only. Count it in the original accumulation window
            # but do not backpropagate it; the window steps whenever it has at
            # least one valid pixel (review 2026-12-29 P1 follow-up).
            valid_pixels = int((labels != IGNORE_INDEX).sum().item())
            if valid_pixels > 0:
                logits = forward_logits(batch["image"])
                if not torch.isfinite(logits).all():
                    raise RuntimeError("non-finite training logits; refusing to continue")
                loss_sum = criterion(logits.float(), labels)
                if not torch.isfinite(loss_sum):
                    raise RuntimeError("non-finite training loss; refusing to continue")
                loss_sum.backward()
                window_valid += valid_pixels
                total_loss_sum += float(loss_sum.detach())
                total_valid += valid_pixels
            pending += 1
            if pending == accumulation:
                if window_valid > 0:
                    scale_accumulated_gradients(optimizer_parameters, window_valid)
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer_steps += 1
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                window_valid = 0
            if limit and batch_index + 1 >= limit:
                break
        # Match the T13 reference: a trailing partial accumulation group takes no step.
        if pending:
            optimizer.zero_grad(set_to_none=True)
        # Report this epoch's mean CE over valid pixels (window-scaled objective).
        mean_loss = total_loss_sum / max(total_valid, 1)
        writer.add_curve("loss", "train", epoch, mean_loss)
        emit(
            run_id,
            "train.epoch",
            f"epoch {epoch + 1}/{epochs} loss={mean_loss:.4f}",
            progress=(epoch + 1) / epochs,
        )
        if (epoch + 1) % val_every == 0 or epoch + 1 == epochs:
            validation, _ = evaluate(val_rows)
            writer.add_curve("mean_iou", "validation", epoch, validation["mean_iou"])
            if best.offer(validation["mean_iou"], epoch + 1, holder):
                best_metrics = validation
            if device == "cuda":
                torch.cuda.empty_cache()

    if optimizer_steps == 0:
        raise RuntimeError(
            "no valid optimizer updates: accumulation never completed a step "
            "or every training batch had only ignored labels"
        )
    if best.state is None or not math.isfinite(best.score):
        raise RuntimeError(
            "no finite validation selection result; refusing to save or evaluate the model"
        )
    wall = time.time() - started
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    if best.state is not None:
        holder.load_state_dict(best.state)
        checkpoint_scope = "full_model" if ft else "head_only_frozen_backbone"
        path = writer.run_dir / "best_checkpoint.pt"
        torch.save(
            {
                "epoch": best.epoch,
                "score": best.score,
                "state_dict": best.state,
                "checkpoint_scope": checkpoint_scope,
                "head_id": "upernet_eodino_msi",
                "feature_dim": FEATURE_DIM,
                "protocol": protocol.protocol_id,
                **({"backbone_learning_rate": backbone_lr} if backbone_lr is not None else {}),
            },
            path,
        )
        writer.add_artifact(
            "checkpoint",
            "best_checkpoint.pt",
            (
                "validation-selected EO-DINO T13 full model weights (full fine-tune)"
                if ft
                else "validation-selected EO-DINO T13 head weights (frozen backbone)"
            ),
        )
        writer.update(
            tags={
                "selection": "best_validation_mean_iou",
                "selected_epoch": str(best.epoch),
                "validation_selection_score": f"{best.score:.4f}",
                "checkpoint_scope": checkpoint_scope,
            }
        )
        if best_metrics is not None:
            writer.add_metrics(
                to_metric_records(
                    best_metrics,
                    primary_name="mean_iou",
                    direction="maximize",
                    split="validation",
                    primary=False,
                )
            )

    emit(run_id, "train.eval", f"evaluating on {len(test_rows)} test tiles")
    if device == "cuda":
        torch.cuda.empty_cache()
    metrics, groups = evaluate(test_rows)
    writer.add_metrics(
        to_metric_records(metrics, primary_name="mean_iou", direction="maximize", split="test")
    )
    writer.add_confusion(groups, NUM_CLASSES)
    writer.update_training(
        epochs_completed=epochs,
        optimizer_steps=optimizer_steps,
        wall_time_seconds=wall,
        peak_gpu_memory_mb=peak_mb,
    )
    writer.update(
        tags={
            "optimizer_steps": str(optimizer_steps),
            "test_sheets": str(len({r["group_id"] for r in test_rows})),
            "test_tiles": str(len(test_rows)),
            "validation_tiles": str(len(val_rows)),
            "selected_epoch": str(best.epoch),
            "validation_selection_score": f"{best.score:.4f}",
            "peak_gpu_memory_mb": f"{peak_mb:.1f}",
        }
    )
    summary = (
        f"mean_iou={metrics['mean_iou']:.4f} macro_f1={metrics['macro_f1']:.4f} "
        f"({protocol.protocol_id}, {epochs} epochs, "
        f"{'full fine-tune' if ft else 'frozen'}, trainable {trainable_params} params, "
        f"{wall / 60:.1f} min)"
    )
    if limit or eval_sheets:
        summary += " [SMOKE]"
    elif epochs != OFFICIAL_EPOCHS:
        summary += " [REDUCED-BUDGET]"
    writer.complete(summary)
    emit(run_id, "train.metrics", summary)
    return 0

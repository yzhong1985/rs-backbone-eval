"""T8 (Five-Billion-Pixels / GF-2) frozen MSI probe for EO-DINO ViT-L/16.

The GF-2 product is 16-bit four-band (B, G, R, NIR) with no radiometric
calibration metadata.  We keep all four bands and route them through EO-DINO's
dynamic-wavelength **MSI** patchify head (480/560/660/830 nm), standardising
raw DN with the per-run train-scene per-channel mean/std exactly like the other
T8 frozen probes.  The frozen backbone emits the four middle-layer tokens
(layers 4/11/17/23, 1024-d each, concatenated to 4096-d at stride 16); a
shared ``LiteSpatialHead`` is trained on the 14x14 token grid and bilinearly
upsampled to the 224 px chip.

T8 chips follow the shared ``rs_backbone_eval.gf2_chips`` protocol: train draws
32 chips/scene/epoch, validation uses a fixed 64 chips/scene draw, and test uses
the full non-overlapping grid.  Label 0 is mapped to ignore (-1), classes
1..24 are kept; metric is the historical 25-column confusion mIoU.

Only the frozen probe is implemented in this first pass.  ``probe`` and smoke
runs are supported through the same worker; ``EODINO_WORKER_LIMIT_BATCHES`` and
``EODINO_WORKER_EVAL_LIMIT`` are smoke-only caps and are tagged in the run.
"""

from __future__ import annotations

import hashlib
import math
import os
import socket
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from rs_backbone_eval.contracts import WorkerRequest
from rs_backbone_eval.evaluation import to_metric_records
from rs_backbone_eval.evaluation.groups import GroupedSegmentation
from rs_backbone_eval.evaluation.segmentation import multiclass_metrics
from rs_backbone_eval.gf2_chips import (
    CHIP,
    TRAIN_CHIPS_PER_SCENE,
    VALIDATION_CHIPS_PER_SCENE,
    VALIDATION_DRAW_SEED,
    Gf2Chips,
    channel_statistics,
    epoch_seed,
    load_split,
)
from rs_backbone_eval.heads import LiteSpatialHead, count_parameters
from rs_backbone_eval.repro import random_init_requested
from rs_backbone_eval.schedule import build_scheduler
from rs_backbone_eval.selection import BestCheckpoint, validation_every
from rs_backbone_eval.training import scale_accumulated_gradients
from rs_backbone_eval.worker_runtime import RunWriter

from .EODINOModel import EODINO, build_eodino
from .hierarchical import hierarchical_tokens
from .validation import audit_eodino_manifest

BANDS = ["BLUE", "GREEN", "RED", "NIR_BROAD"]
# GF-2 PMS spectral centres (µm -> nm); the MSI head uses these only to select
# the dynamic patchify kernel, not to remap the values into S2 DN.
WAVELENGTHS_NM = (480.0, 560.0, 660.0, 830.0)
NUM_CLASSES = 25
IGNORE_INDEX = -1
GSD_M = 4.0
OFFICIAL_EPOCHS = 50
OFFICIAL_BATCH_SIZE = 2
OFFICIAL_NORM_SCENES = 20
OFFICIAL_LR = 1e-3
FEATURE_DIM = 4096


def _int_env(name: str, default: int = 0) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def scene_root() -> Path:
    return Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")).resolve()


class FastGf2Chips(Gf2Chips):
    """Gf2Chips with a memmap image reader for the uncompressed GF-2 TIFFs.

    The raw GF-2 files are pixel-interleaved YXS uint16 with 1-row strips.
    ``rasterio.read(window=224x224)`` reads 224 full 7300-column strips per
    chip (~13 MB) because of that strip layout, so a full T8 epoch moved
    ~45 GB from disk and took ~10 min with two workers.  The TIFF is
    uncompressed, so a per-scene ``tifffile.memmap`` lets us slice only the
    requested 224x224x4 pixels (~0.4 MB) with identical values and band order.
    The synthetic/other-layout path falls back to the shared rasterio reader.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._scene_maps: dict[int, object] = {}

    def _scene_map(self, scene: int):
        mm = self._scene_maps.get(scene)
        if mm is not None:
            return mm
        row = self.rows[scene]
        path = self.root / row["image_paths"][0]
        try:
            candidate = tifffile.memmap(path, mode="r")
        except Exception:  # noqa: BLE001 - unusual layout falls back to rasterio
            return None
        width, height = self.sizes[scene]
        if (
            candidate.ndim != 3
            or candidate.shape[0] != height
            or candidate.shape[1] != width
            or candidate.shape[2] < self.bands
        ):
            return None
        self._scene_maps[scene] = candidate
        return candidate

    def image_at(self, index: int) -> np.ndarray:
        chip = self.chips[index]
        self._check_label_budget(chip)
        mm = self._scene_map(chip.scene)
        if mm is None:
            return super().image_at(index)
        window = mm[
            chip.row : chip.row + self.chip,
            chip.col : chip.col + self.chip,
            : self.bands,
        ]
        return np.ascontiguousarray(window.transpose(2, 0, 1), dtype=np.float32)


def split_chips(manifest_path: Path, split: str) -> Gf2Chips:
    rows = load_split(manifest_path, split)
    return FastGf2Chips(scene_root(), rows, bands=len(BANDS))


def require_chip_grid(dataset: Gf2Chips, split: str) -> int:
    """Refuse a split whose scene(s) cannot produce one 224x224 chip."""
    chips = dataset.full_grid()
    if not chips:
        sizes = list(getattr(dataset, "sizes", []))[:5]
        raise ValueError(
            f"T8 {split} split has no {CHIP}x{CHIP} chip; "
            f"scene sizes (w,h)={sizes}; refusing to start"
        )
    return len(chips)


def require_split_chips(manifest_path: Path) -> dict[str, int]:
    """Check train/validation/test can each cut at least one 224x224 chip."""
    return {
        split: require_chip_grid(split_chips(manifest_path, split), split)
        for split in ("train", "validation", "test")
    }


def build_backbone(checkpoint: Path, *, freeze: bool = True) -> EODINO:
    """Build EO-DINO and load the user-provided bare ``vit.*`` checkpoint."""
    weights = None if random_init_requested() else str(checkpoint)
    backbone = build_eodino(weights_path=weights, state_key=None, strict=True)
    for parameter in backbone.parameters():
        parameter.requires_grad_(not freeze)
    backbone.return_hierarchical = True
    if freeze:
        backbone.eval()
    return backbone


class EOdinot8(nn.Module):
    """EO-DINO MSI backbone + shared spatial segmentation head.

    ``freeze_backbone=True`` is the frozen probe; full fine-tuning unfreezes
    every backbone parameter and optionally checkpoints each ViT block.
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
        self.head = LiteSpatialHead(FEATURE_DIM, NUM_CLASSES)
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
        logits = self.head(features)
        return F.interpolate(logits, size=(CHIP, CHIP), mode="bilinear", align_corners=False)


def build_model(
    backbone: nn.Module,
    *,
    freeze_backbone: bool = True,
    grad_checkpoint: bool = False,
) -> EOdinot8:
    return EOdinot8(backbone, freeze_backbone=freeze_backbone, grad_checkpoint=grad_checkpoint)


def read_probe_chip(manifest_path: Path) -> tuple[str, np.ndarray]:
    """First valid T8 train chip as ``(sample_id, float32 [4, 224, 224])`` for probe."""
    rows = load_split(manifest_path, "train")
    if not rows:
        raise ValueError(f"no T8 train rows in {manifest_path}")
    for row in rows:
        dataset = Gf2Chips(scene_root(), [row], bands=len(BANDS))
        chips = dataset.draw(1, seed=0)
        if not chips:
            continue
        dataset.set_chips(chips)
        return row["sample_id"], dataset.image_at(0)
    raise ValueError(f"no T8 train scene in {manifest_path} has a {CHIP}x{CHIP} chip")


def run_probe(
    model: nn.Module,
    chip: np.ndarray,
    bands: list[str],
    wavelengths_nm: tuple[float, ...],
    device: str,
    sample_id: str = "first_train_chip",
) -> dict:
    """Normalise one chip with its own channel stats and run one forward."""
    image = torch.from_numpy(np.asarray(chip, dtype=np.float32)).unsqueeze(0).to(device)
    mean = image.mean(dim=(2, 3), keepdim=True)
    std = image.std(dim=(2, 3), keepdim=True).clamp_min(1e-3)
    waves = torch.tensor(wavelengths_nm, dtype=torch.float32, device=device).unsqueeze(0)
    model.eval()
    with torch.inference_mode():
        logits = model((image - mean) / std, waves)
    finite = bool(torch.isfinite(logits).all().item())
    return {
        "sample_id": sample_id,
        "bands": bands,
        "wavelengths_nm": list(wavelengths_nm),
        "chip_shape": list(image.shape),
        "logits_shape": list(logits.shape),
        "finite": finite,
        "logits_min": float(logits.min().item()),
        "logits_max": float(logits.max().item()),
    }


def _evaluate(
    model: nn.Module,
    dataset: Gf2Chips,
    means: torch.Tensor,
    stds: torch.Tensor,
    waves: torch.Tensor,
    device: str,
    *,
    workers: int,
    batch_size: int,
) -> tuple[dict[str, float], dict[str, list[list[int]]]]:
    collector = GroupedSegmentation(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    with torch.inference_mode():
        for batch in loader:
            images = (batch["image"].to(device) - means) / stds
            labels = batch["label"].numpy()
            batch_waves = waves.expand(images.shape[0], -1)
            logits = model(images, batch_waves)
            if not torch.isfinite(logits).all():
                raise RuntimeError("non-finite evaluation logits; refusing to score")
            collector.update(
                list(batch["group"]),
                labels,
                logits.argmax(dim=1).cpu().numpy(),
            )
    metrics = multiclass_metrics(collector.global_matrix)
    if not all(math.isfinite(float(value)) for value in metrics.values()):
        raise RuntimeError(f"non-finite evaluation metrics: {metrics}")
    return metrics, collector.group_confusion()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def train_t8(
    request: WorkerRequest,
    writer: RunWriter,
    emit: Callable[..., None],
    *,
    protocol,
    task_spec,
    checkpoint: Path,
    model_id: str,
) -> int:
    if task_spec.task_id != "T8":
        raise ValueError(f"eodino T8 worker got task {task_spec.task_id}")
    from rs_backbone_eval.schedule import resolve_budget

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
    batch_size = _int_env("EODINO_WORKER_BATCH_SIZE", OFFICIAL_BATCH_SIZE)
    if batch_size <= 0:
        raise ValueError(f"EODINO_WORKER_BATCH_SIZE must be positive, got {batch_size}")
    accumulation = _int_env("EODINO_WORKER_GRAD_ACCUM", max(1, OFFICIAL_BATCH_SIZE // batch_size))
    if accumulation <= 0:
        raise ValueError(f"EODINO_WORKER_GRAD_ACCUM must be positive, got {accumulation}")
    effective_batch = batch_size * accumulation
    norm_scenes = _int_env("EODINO_WORKER_NORM_SCENES", OFFICIAL_NORM_SCENES)
    if norm_scenes <= 0:
        raise ValueError(f"EODINO_WORKER_NORM_SCENES must be positive, got {norm_scenes}")
    eval_batch = _int_env("EODINO_WORKER_EVAL_BATCH", 8)
    workers = _int_env("EODINO_WORKER_NUM_WORKERS", 2)
    limit = _int_env("EODINO_WORKER_LIMIT_BATCHES", 0) or None
    eval_limit = _int_env("EODINO_WORKER_EVAL_LIMIT", 0)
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
    # Per-block checkpointing is off by default for the 224 px T8 chip (small
    # token batch) and can be enabled for a tighter memory budget.
    grad_checkpoint = ft and _int_env("EODINO_WORKER_GRAD_CHECKPOINT", 0) == 1

    manifest = Path(request.manifest_path)
    audit = audit_eodino_manifest(manifest, task_spec)
    train_ds = split_chips(manifest, "train")
    val_ds = split_chips(manifest, "validation")
    eval_ds = split_chips(manifest, "test")
    for split, dataset in (
        ("train", train_ds),
        ("validation", val_ds),
        ("test", eval_ds),
    ):
        require_chip_grid(dataset, split)
    val_ds.set_chips(val_ds.draw(VALIDATION_CHIPS_PER_SCENE, VALIDATION_DRAW_SEED))
    eval_ds.set_chips(eval_ds.full_grid())
    if eval_limit:
        val_ds.set_chips(val_ds.chips[:eval_limit])
        eval_ds.set_chips(eval_ds.chips[:eval_limit])
    norm_chips = [
        chip for chip in train_ds.draw(4, VALIDATION_DRAW_SEED) if chip.scene < norm_scenes
    ]
    mean_array, std_array = channel_statistics(train_ds, norm_chips)
    means = torch.tensor(mean_array, device=device).view(1, -1, 1, 1)
    stds = torch.tensor(std_array, device=device).view(1, -1, 1, 1)
    waves = torch.tensor(WAVELENGTHS_NM, dtype=torch.float32, device=device).unsqueeze(0)

    backbone = build_backbone(checkpoint, freeze=freeze)
    model = build_model(backbone, freeze_backbone=freeze, grad_checkpoint=grad_checkpoint).to(
        device
    )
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
    run_id = request.run_id
    emit(
        run_id,
        "train.prepare",
        f"EO-DINO T8 (freeze={freeze}, ft={ft}, grad_ckpt={grad_checkpoint}): "
        f"{len(train_ds.rows)} train scenes "
        f"({TRAIN_CHIPS_PER_SCENE} chips each per epoch), {len(val_ds)} validation chips, "
        f"{len(eval_ds)} test chips, head {head_params} params, "
        f"{trainable_params} trainable, {NUM_CLASSES} classes, "
        f"bands {BANDS}, wavelengths_nm {WAVELENGTHS_NM}",
    )
    writer.update_training(
        head_id="lite_spatial_head_eodino_msi",
        trainable_parameters=trainable_params,
        total_parameters=total_params,
    )
    preprocessing_id = "gf2_train_stats_four_band_eodino_msi"
    if norm_scenes != OFFICIAL_NORM_SCENES:
        preprocessing_id += f"_norm{norm_scenes}"
    writer.update_input(preprocessing_id=preprocessing_id)
    host = torch.cuda.get_device_name(0).lower().replace(" ", "-") if device == "cuda" else "cpu"
    writer.update(
        tags={
            "host": host,
            "hostname": socket.gethostname(),
            "torch": torch.__version__,
            "device": device,
            "eodino_backbone": "vit_large_patch16",
            "eodino_head": "msi_dynamic_patchify",
            "eodino_model_py_sha256": _sha256_file(Path(__file__).with_name("EODINOModel.py")),
            "feature_dim": str(FEATURE_DIM),
            "head_parameters": str(head_params),
            "backbone_frozen": str(freeze),
            "bands": ",".join(BANDS),
            "wavelengths_nm": ",".join(f"{value:g}" for value in WAVELENGTHS_NM),
            "normalization_scenes": str(norm_scenes),
            "normalization": f"train-scene mean {mean_array.tolist()} std {std_array.tolist()}",
            "normalization_domain": (
                "GF-2 16-bit raw DN standardized per channel with train-scene mean/std "
                "(not remapped to S2 reflectance DN)"
            ),
            "label_mapping": "0 -> ignore, 1..24 kept",
            "cross_domain_note": (
                "4 m GF-2 four-band B/G/R/NIR into "
                f"{'frozen' if freeze else 'fine-tuned'} EO-DINO ViT-L/16 MSI head; "
                "no SWIR, no acquisition dates; train-scene train-only channel stats"
            ),
            "band_order_source": "readme (16-bit B/G/R/NIR), not independently verified",
            "source_product": "Image_16bit_BGRNir",
            "learning_rate": f"{lr:g}",
            "lr_schedule": lr_schedule or "constant",
            "epochs_budget": str(epochs),
            "chip_protocol": (
                f"{CHIP}px; train {TRAIN_CHIPS_PER_SCENE}/scene/epoch redrawn, "
                f"validation {VALIDATION_CHIPS_PER_SCENE}/scene fixed, test full grid"
            ),
            "micro_batch": str(batch_size),
            "grad_accum": str(accumulation),
            "effective_batch": str(effective_batch),
            "eval_batch": str(eval_batch),
            "chip_reader": "tifffile_memmap_yxs_slice (fallback: rasterio window)",
            "checkpoint_identity": "upstream_pretrained",
            "manifest_samples": str(audit.sample_count),
            "manifest_leakage_groups": str(len(audit.leakage)),
            "model_id": model_id,
            "smoke": "yes" if (limit or eval_limit) else "no",
            **({"batch_override": str(batch_size)} if batch_size != OFFICIAL_BATCH_SIZE else {}),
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
            **(
                {"preprocessing_override": f"norm_scenes={norm_scenes}"}
                if norm_scenes != OFFICIAL_NORM_SCENES
                else {}
            ),
        }
    )

    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="sum")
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
    val_every = validation_every()
    scheduler = None
    best = BestCheckpoint()
    best_metrics: dict[str, float] | None = None
    started = time.time()
    optimizer_steps = 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(epochs):
        model.train()
        train_ds.set_chips(train_ds.draw(TRAIN_CHIPS_PER_SCENE, epoch_seed(request.seed, epoch)))
        loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
        )
        steps_per_epoch = min(len(loader), limit) if limit else len(loader)
        steps_per_epoch = max(1, math.ceil(steps_per_epoch / accumulation))
        if lr_schedule == "warmup1-cosine" and scheduler is None:
            scheduler = build_scheduler(optimizer, epochs * steps_per_epoch, steps_per_epoch)
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        window_valid = 0
        total_loss_sum, total_valid = 0.0, 0
        for batch_index, batch in enumerate(loader):
            images = (batch["image"].to(device) - means) / stds
            labels = batch["label"].to(device)
            valid_pixels = int((labels != IGNORE_INDEX).sum().item())
            if valid_pixels > 0:
                logits = model(images, waves.expand(images.shape[0], -1))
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
        # A trailing partial accumulation group takes no optimizer step.
        if pending:
            optimizer.zero_grad(set_to_none=True)
        mean_loss = total_loss_sum / max(total_valid, 1)
        writer.add_curve("loss", "train", epoch, mean_loss)
        emit(
            request.run_id,
            "train.epoch",
            f"epoch {epoch + 1}/{epochs} loss={mean_loss:.4f}",
            progress=(epoch + 1) / epochs,
        )
        if (epoch + 1) % val_every == 0 or epoch + 1 == epochs:
            validation, _ = _evaluate(
                model,
                val_ds,
                means,
                stds,
                waves,
                device,
                workers=workers,
                batch_size=eval_batch,
            )
            writer.add_curve("mean_iou", "validation", epoch, validation["mean_iou"])
            if best.offer(validation["mean_iou"], epoch + 1, holder):
                best_metrics = validation
            if device == "cuda":
                torch.cuda.empty_cache()

    if optimizer_steps == 0:
        raise RuntimeError(
            "no valid optimizer updates: every training batch contained only ignored labels"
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
                "head_id": "lite_spatial_head_eodino_msi",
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
                "validation-selected EO-DINO T8 full model weights (full fine-tune)"
                if ft
                else "validation-selected EO-DINO T8 head weights (frozen backbone)"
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

    emit(request.run_id, "train.eval", f"evaluating on {len(eval_ds)} test chips")
    if device == "cuda":
        torch.cuda.empty_cache()
    metrics, group_json = _evaluate(
        model,
        eval_ds,
        means,
        stds,
        waves,
        device,
        workers=workers,
        batch_size=eval_batch,
    )
    writer.add_metrics(
        to_metric_records(
            metrics,
            primary_name="mean_iou",
            direction="maximize",
            split="test",
        )
    )
    writer.add_confusion(group_json, NUM_CLASSES)
    writer.update_training(
        epochs_completed=epochs,
        optimizer_steps=optimizer_steps,
        wall_time_seconds=wall,
        peak_gpu_memory_mb=peak_mb,
    )
    writer.update(
        tags={
            "optimizer_steps": str(optimizer_steps),
            "test_chips": str(len(eval_ds)),
            "validation_chips": str(len(val_ds)),
            "selected_epoch": str(best.epoch),
            "validation_selection_score": f"{best.score:.4f}",
            "peak_gpu_memory_mb": f"{peak_mb:.1f}",
        }
    )
    summary = (
        f"mean_iou={metrics['mean_iou']:.4f} macro_f1={metrics['macro_f1']:.4f} "
        f"({protocol.protocol_id}, {epochs} epochs, "
        f"{'full fine-tune' if ft else 'frozen'}, "
        f"trainable {trainable_params} params, {wall / 60:.1f} min)"
    )
    if limit or eval_limit:
        summary += " [SMOKE]"
    elif (
        epochs != OFFICIAL_EPOCHS
        or effective_batch != OFFICIAL_BATCH_SIZE
        or norm_scenes != OFFICIAL_NORM_SCENES
    ):
        summary += " [REDUCED-BUDGET]"
    writer.complete(summary)
    emit(request.run_id, "train.metrics", summary)
    return 0

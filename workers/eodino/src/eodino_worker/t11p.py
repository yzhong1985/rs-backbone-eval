"""T11P (PASTIS-HD six-band) frozen MSI probe for EO-DINO ViT-L/16.

Matched-pair counterpart to the Clay/Prithvi/AnySat T11P raw probe: PASTIS-HD
patches at 10 m, six Sentinel-2 bands B02/B03/B04/B8A/B11/B12 (columns
0/1/2/7/8/9 of the 10-band S2 stack), four 2019 dates selected by the shared
``select_2019_frames`` rule, 128x128 patches, 20 classes (void 19 ignored).

EO-DINO is single-frame, so each of the four frames passes the frozen
hierarchical backbone independently (layers 4/11/17/23 -> 4096-d at stride 16,
8x8 tokens on 128 px) and the token features are averaged over time before the
shared 1x1-conv head (4096 -> 128 -> 20) and bilinear 128 px readout.  This is
the same temporal-mean readout definition as the matched-pair probes.
Normalisation is the PASTIS train-split per-band mean/std over raw DN (fixed
40-patch sample, seed 17), as in the Prithvi/Clay T11P probes.

The six bands go through EO-DINO's dynamic-wavelength MSI head with
490/560/665/865/1610/2190 nm; no resizing to 224 (EO-DINO RoPE accepts the
128 px patch, 8x8 tokens).  ``probe_raw`` recipe: 8 epochs, lr 3e-3, AdamW
weight_decay 1e-4, effective batch 2 patches, constant LR; validation and test
are evaluated once after training (no epoch selection), matching the existing
matched-pair raw probes.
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
import torch
import torch.nn.functional as F
from torch import nn

from rs_backbone_eval.contracts import WorkerRequest
from rs_backbone_eval.data.datasets.pastis_hd import dates_s2_digest, select_2019_frames
from rs_backbone_eval.evaluation import to_metric_records
from rs_backbone_eval.evaluation.groups import GroupedSegmentation
from rs_backbone_eval.evaluation.segmentation import multiclass_metrics
from rs_backbone_eval.matrix import (
    OFFICIAL_TEST_SAMPLES,
    OFFICIAL_VALIDATION_SAMPLES,
)
from rs_backbone_eval.repro import random_init_requested
from rs_backbone_eval.schedule import build_scheduler, resolve_budget
from rs_backbone_eval.training import scale_accumulated_gradients
from rs_backbone_eval.worker_runtime import RunWriter

from .EODINOModel import build_eodino
from .hierarchical import hierarchical_tokens
from .validation import audit_eodino_manifest, require_formal_pastis_manifest

TASK_ID = "T11P"
BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
S2_INDICES = [0, 1, 2, 7, 8, 9]
MAX_FRAMES = 4
CHIP = 128
GRID = CHIP // 16  # 8x8 tokens, 160 m token spacing
NUM_CLASSES = 20
IGNORE_INDEX = 19
VOID_CLASS = 19
WAVELENGTHS_NM = (490.0, 560.0, 665.0, 865.0, 1610.0, 2190.0)
FEATURE_DIM = 4096
OFFICIAL_EPOCHS = 8
OFFICIAL_LR = 3e-3
OFFICIAL_BATCH_SIZE = 2


def _int_env(name: str, default: int = 0) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _float_env(name: str, default: float = 0.0) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _load_manifest(manifest: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(manifest).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _labels(row: dict, data_root: Path) -> np.ndarray:
    labels = np.load(data_root / row["label_path"])[0].astype(np.int64)
    if labels.max(initial=0) >= NUM_CLASSES:
        raise ValueError(f"{row['sample_id']}: label values outside 0..19")
    return labels


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


_FILE_SHA256_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}


def _file_identity(stat) -> tuple[int, int, int, int, int]:
    """Identity of the actual file on disk: device, inode, ctime, mtime, size."""
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_ctime_ns,
        stat.st_mtime_ns,
        stat.st_size,
    )


def _cached_file_sha256(path: Path) -> str:
    stat = path.stat()
    identity = _file_identity(stat)
    key = (str(path), *identity)
    cached = _FILE_SHA256_CACHE.get(key)
    if cached is None:
        cached = _sha256_file(path)
        if _file_identity(path.stat()) != identity:
            raise ValueError(f"{path}: S2 stack file changed while hashing")
        for old_key in [item for item in _FILE_SHA256_CACHE if item[0] == str(path)]:
            del _FILE_SHA256_CACHE[old_key]
        _FILE_SHA256_CACHE[key] = cached
    return cached


def _assert_file_identity(path: Path, identity: tuple[int, ...], sample_id: str) -> None:
    try:
        now = _file_identity(path.stat())
    except FileNotFoundError as exc:
        raise ValueError(f"sample {sample_id}: S2 stack disappeared before reading") from exc
    if now != identity:
        raise ValueError(
            f"sample {sample_id}: S2 stack file identity changed after checksum "
            "verification; refusing to read swapped frames"
        )


def _verify_s2_checksum(row: dict, data_root: Path) -> tuple[int, ...]:
    """Verify the S2 stack bytes against ``ManifestSample.checksum``.

    T11P's builder stores the SHA-256 of ``S2_<id>.npy`` in ``checksum``;
    swapping two frames on disk must be refused even when the date sidecar and
    frame indices are unchanged (review 2026-12-29 P2).
    """
    aux = row.get("aux_paths") or {}
    stack_path = aux.get("s2_path") or row["image_paths"][0]
    stack_file = data_root / stack_path
    expected = row.get("checksum")
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or any(char not in "0123456789abcdef" for char in expected.lower())
    ):
        raise ValueError(
            f"sample {row.get('sample_id', '?')}: manifest lacks a sha256 checksum; "
            "refusing to read an unverified S2 stack"
        )
    if not stack_file.is_file():
        raise ValueError(f"sample {row.get('sample_id', '?')}: S2 stack missing: {stack_path}")
    identity = _file_identity(stack_file.stat())
    actual = _cached_file_sha256(stack_file)
    _assert_file_identity(stack_file, identity, str(row.get("sample_id", "?")))
    if actual != expected.lower():
        raise ValueError(
            f"sample {row.get('sample_id', '?')}: S2 stack sha256 {actual} != manifest "
            f"checksum {expected}; refusing swapped or modified frames"
        )
    return identity


def verify_manifest_checksums(rows: list[dict], data_root: Path) -> None:
    """Preflight every selected row before any model weights are loaded."""
    for row in rows:
        _verify_s2_checksum(row, data_root)


def _frames(row: dict, data_root: Path) -> np.ndarray:
    """``(T=4, 6, 128, 128)`` float32 raw DN for the four 2019 frames."""
    aux = row.get("aux_paths") or {}
    stack_path = aux.get("s2_path") or row["image_paths"][0]
    identity = _verify_s2_checksum(row, data_root)
    dates_source = aux.get("dates_source")
    if not dates_source:
        raise ValueError(f"sample {row['sample_id']}: aux_paths has no dates_source")
    dates = [
        int(date)
        for date in json.loads((data_root / dates_source).read_text(encoding="utf-8"))["dates_s2"]
    ]
    frames = select_2019_frames(dates, MAX_FRAMES)
    if len(frames) != MAX_FRAMES:
        raise ValueError(
            f"sample {row['sample_id']}: expected {MAX_FRAMES} 2019 frames, got {len(frames)}"
        )
    selected_dates = [str(dates[index]) for index in frames]
    manifest_dates = [str(value) for value in (row.get("timestamps") or [])]
    if selected_dates != manifest_dates:
        raise ValueError(
            f"sample {row['sample_id']}: dates_source selects {selected_dates}, "
            f"but manifest timestamps are {manifest_dates}; refusing to read drifted frames"
        )
    stack_file = data_root / stack_path
    _assert_file_identity(stack_file, identity, str(row["sample_id"]))
    stack = np.load(stack_file, mmap_mode="r")
    if len(dates) != stack.shape[0]:
        raise ValueError(
            f"sample {row['sample_id']}: dates_source has {len(dates)} dates but "
            f"S2 stack has {stack.shape[0]} frames; refusing misaligned time phases"
        )
    if stack.shape[1] < len(BANDS) or max(S2_INDICES) >= stack.shape[1]:
        raise ValueError(f"sample {row['sample_id']}: S2 stack has shape {stack.shape}")
    pinned_digest = aux.get("dates_s2_sha256")
    pinned_indices_raw = aux.get("frame_indices")
    if pinned_digest is None and pinned_indices_raw is None:
        raise ValueError(
            f"sample {row['sample_id']}: manifest lacks frame_indices/dates_s2_sha256 "
            "pins; rebuild the T11P manifest with pinned date provenance before reading"
        )
    if pinned_digest is not None and str(pinned_digest) != dates_s2_digest(dates):
        raise ValueError(
            f"sample {row['sample_id']}: dates_source digest {dates_s2_digest(dates)} "
            f"!= manifest dates_s2_sha256 {pinned_digest}; refusing drifted date sequence"
        )
    if pinned_indices_raw is not None:
        try:
            pinned_indices = [
                int(value) for value in str(pinned_indices_raw).split(",") if value.strip()
            ]
        except ValueError as exc:
            raise ValueError(
                f"sample {row['sample_id']}: malformed manifest frame_indices "
                f"{pinned_indices_raw!r}"
            ) from exc
        if pinned_indices != frames:
            raise ValueError(
                f"sample {row['sample_id']}: dates_source selects frame indices {frames}, "
                f"but manifest pins {pinned_indices}; refusing shifted frame indices"
            )
    values = np.asarray(stack[frames][:, S2_INDICES], dtype=np.float32)
    _assert_file_identity(stack_file, identity, str(row["sample_id"]))
    return values


def channel_statistics(
    rows: list[dict], data_root: Path, samples: int = 40
) -> tuple[list[float], list[float]]:
    """Per-band mean/std of raw DN over a fixed, seeded train sample."""
    rng = np.random.default_rng(17)
    chosen = rows if len(rows) <= samples else [rows[i] for i in rng.choice(len(rows), samples)]
    total = 0.0
    squares = 0.0
    pixels = 0
    for row in chosen:
        frames = _frames(row, data_root)
        total += frames.sum(axis=(0, 2, 3), dtype=np.float64)
        squares += np.square(frames, dtype=np.float64).sum(axis=(0, 2, 3))
        pixels += frames.shape[0] * frames.shape[2] * frames.shape[3]
    mean = total / pixels
    std = np.sqrt(np.maximum(squares / pixels - mean**2, 1e-6))
    return [float(value) for value in mean], [float(value) for value in std]


def build_backbone(checkpoint: Path, *, freeze: bool = True):
    weights = None if random_init_requested() else str(checkpoint)
    backbone = build_eodino(weights_path=weights, state_key=None, strict=True)
    for parameter in backbone.parameters():
        parameter.requires_grad_(not freeze)
    backbone.return_hierarchical = True
    if freeze:
        backbone.eval()
    return backbone


def build_head(in_channels: int = FEATURE_DIM, hidden: int = 128) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(in_channels, hidden, 1),
        nn.GroupNorm(8, hidden),
        nn.GELU(),
        nn.Conv2d(hidden, NUM_CLASSES, 1),
    )


class EODinoT11P(nn.Module):
    """EO-DINO MSI backbone + temporal-mean tokens + 1x1-conv head."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        freeze_backbone: bool = True,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = build_head()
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

    def encode(self, images: torch.Tensor, waves: torch.Tensor) -> torch.Tensor:
        """(B,T,6,128,128) normalised -> (B,4096,8,8) temporal-mean tokens."""
        batch, time, channels, height, width = images.shape
        flat = images.reshape(batch * time, channels, height, width)
        flat_waves = waves.unsqueeze(0).expand(batch * time, -1)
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
                self.backbone, flat, flat_waves, checkpoint_blocks=checkpoint_blocks
            )
        tokens = tokens.float()
        count = tokens.shape[1]
        side = math.isqrt(count)
        if side * side != count or tokens.shape[2] != FEATURE_DIM:
            raise ValueError(f"unexpected EO-DINO token shape {tuple(tokens.shape)}")
        features = tokens.reshape(batch, time, count, FEATURE_DIM).mean(dim=1)
        return features.transpose(1, 2).reshape(batch, FEATURE_DIM, side, side)

    def forward(self, images: torch.Tensor, waves: torch.Tensor) -> torch.Tensor:
        features = self.encode(images, waves)
        logits = self.head(features)
        return F.interpolate(logits, size=(CHIP, CHIP), mode="bilinear", align_corners=False)


def _evaluate(
    model: EODinoT11P,
    rows: list[dict],
    data_root: Path,
    means: torch.Tensor,
    stds: torch.Tensor,
    waves: torch.Tensor,
    device: str,
    *,
    batch_size: int,
) -> tuple[dict[str, float], dict[str, list[list[int]]]]:
    collector = GroupedSegmentation(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            images = torch.from_numpy(np.stack([_frames(row, data_root) for row in chunk])).to(
                device
            )
            images = (images - means) / stds
            labels = np.stack([_labels(row, data_root) for row in chunk])
            logits = model(images, waves)
            if not torch.isfinite(logits).all():
                raise RuntimeError("non-finite evaluation logits; refusing to score")
            collector.update(
                [row["group_id"] for row in chunk],
                labels,
                logits.argmax(dim=1).cpu().numpy(),
            )
    metrics = multiclass_metrics(collector.global_matrix)
    if not all(math.isfinite(float(value)) for value in metrics.values()):
        raise RuntimeError(f"non-finite evaluation metrics: {metrics}")
    return metrics, collector.group_confusion()


def train_t11p(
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
        raise ValueError(f"eodino T11P worker got task {task_spec.task_id}")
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
    eval_limit = _int_env("EODINO_WORKER_EVAL_LIMIT", 0)
    train_limit = _int_env("EODINO_WORKER_TRAIN_LIMIT", 0)
    limit = _int_env("EODINO_WORKER_LIMIT_BATCHES", 0) or None
    smoke = bool(limit or eval_limit or train_limit)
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
    # T11P patches are 128 px (8x8 tokens), so per-block checkpointing is off
    # by default; it can be enabled if the memory budget is tightened.
    grad_checkpoint = ft and _int_env("EODINO_WORKER_GRAD_CHECKPOINT", 0) == 1
    run_id, seed = request.run_id, request.seed
    data_root = Path(request.data_root)
    manifest = Path(request.manifest_path)
    audit = audit_eodino_manifest(manifest, task_spec)
    rows = _load_manifest(manifest)
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "validation"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if not smoke:
        require_formal_pastis_manifest(
            manifest, TASK_ID, len(train_rows), len(val_rows), len(test_rows)
        )
    if train_limit:
        train_rows = train_rows[:train_limit]
    if eval_limit:
        val_rows = val_rows[:eval_limit]
        test_rows = test_rows[:eval_limit]
    verify_manifest_checksums(train_rows + val_rows + test_rows, data_root)

    torch.manual_seed(seed)
    np.random.seed(seed)
    mean, std = channel_statistics([row for row in rows if row["split"] == "train"], data_root)
    means = torch.tensor(mean, device=device).view(1, 1, -1, 1, 1)
    stds = torch.tensor(std, device=device).view(1, 1, -1, 1, 1)
    waves = torch.tensor(WAVELENGTHS_NM, dtype=torch.float32, device=device)

    backbone = build_backbone(checkpoint, freeze=freeze)
    model = EODinoT11P(backbone, freeze_backbone=freeze, grad_checkpoint=grad_checkpoint).to(device)
    head_params = sum(p.numel() for p in model.head.parameters())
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
    total_params = sum(p.numel() for p in model.parameters())
    emit(
        run_id,
        "train.prepare",
        f"EO-DINO T11P (freeze={freeze}, ft={ft}, grad_ckpt={grad_checkpoint}): "
        f"{len(train_rows)} train / "
        f"{len(val_rows)} val / {len(test_rows)} test patches, head {head_params} params, "
        f"{trainable_params} trainable, {NUM_CLASSES} classes, "
        f"bands {BANDS}, wavelengths_nm {WAVELENGTHS_NM}",
    )
    writer.update_training(
        head_id="conv1x1_eodino_t11p",
        trainable_parameters=trainable_params,
        total_parameters=total_params,
    )
    writer.update_input(preprocessing_id="pastis_s2_sixband_train_stats_eodino_msi")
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
            "wavelengths_nm": ",".join(f"{value:g}" for value in WAVELENGTHS_NM),
            "normalization": "PASTIS train-split per-band mean/std (raw DN)",
            "normalization_mean": ",".join(f"{value:.2f}" for value in mean),
            "normalization_std": ",".join(f"{value:.2f}" for value in std),
            "normalization_domain": (
                "PASTIS S2 raw DN standardised per band with train-split mean/std; "
                "not remapped to S2 scene reflectance DN"
            ),
            "temporal_aggregation": (
                f"mean of {'frozen' if freeze else 'fine-tuned'} per-frame 4096-d tokens "
                "over 4 x 2019 frames"
            ),
            "token_grid": f"{GRID}x{GRID}",
            "label_mapping": "0..19 kept; void 19 ignored",
            "learning_rate": f"{lr:g}",
            "lr_schedule": lr_schedule or "constant",
            "epochs_budget": str(epochs),
            "micro_batch": str(batch_size),
            "grad_accum": str(accumulation),
            "effective_batch_patches": str(effective_batch),
            "checkpoint_scope": "full_model" if ft else "head_only_frozen_backbone",
            "checkpoint_identity": "upstream_pretrained",
            "manifest_samples": str(audit.sample_count),
            "manifest_leakage_groups": str(len(audit.leakage)),
            "model_id": model_id,
            "smoke": "yes" if smoke else "no",
            **({"batch_override": str(batch_size)} if batch_size != OFFICIAL_BATCH_SIZE else {}),
            "validation_samples_evaluated": str(len(val_rows)),
            "validation_manifest_samples": str(len(val_rows)),
            "validation_expected_samples": str(OFFICIAL_VALIDATION_SAMPLES[TASK_ID]),
            "test_samples_evaluated": str(len(test_rows)),
            "test_manifest_samples": str(len(test_rows)),
            "test_expected_samples": str(OFFICIAL_TEST_SAMPLES[TASK_ID]),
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
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=lr, weight_decay=1e-4)
    optimizer_parameters = [p for group in optimizer.param_groups for p in group["params"]]
    micro_steps_per_epoch = math.ceil(len(train_rows) / batch_size)
    if limit:
        micro_steps_per_epoch = min(micro_steps_per_epoch, limit)
    steps_per_epoch = max(1, math.ceil(micro_steps_per_epoch / accumulation))
    scheduler = (
        build_scheduler(optimizer, epochs * steps_per_epoch, steps_per_epoch)
        if lr_schedule == "warmup1-cosine"
        else None
    )
    started = time.time()
    optimizer_steps = 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(
            len(train_rows),
            generator=torch.Generator().manual_seed(1_000 * seed + epoch),
        ).tolist()
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        window_valid = 0
        total_loss_sum, total_valid = 0.0, 0
        for batch_index, start in enumerate(range(0, len(order), batch_size)):
            if limit and batch_index >= limit:
                break
            chunk = [train_rows[i] for i in order[start : start + batch_size]]
            images = torch.from_numpy(np.stack([_frames(row, data_root) for row in chunk])).to(
                device
            )
            images = (images - means) / stds
            labels = torch.from_numpy(np.stack([_labels(row, data_root) for row in chunk])).to(
                device
            )
            valid_pixels = int((labels != IGNORE_INDEX).sum().item())
            if valid_pixels > 0:
                logits = model(images, waves)
                if not torch.isfinite(logits).all():
                    raise RuntimeError("non-finite training logits; refusing to continue")
                loss_sum = criterion(logits.float(), labels)
                if not torch.isfinite(loss_sum):
                    raise RuntimeError("non-finite training loss; refusing to continue")
                loss_sum.backward()
                window_valid += valid_pixels
                total_loss_sum += float(loss_sum.detach())
                total_valid += valid_pixels
            # Two all-void patches would make CrossEntropyLoss(mean) NaN; count
            # the original micro-batch in the accumulation window but skip its
            # loss, and let the zero-update guard fail if every batch is empty.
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
        # A trailing partial accumulation group takes no optimizer step.
        if pending:
            optimizer.zero_grad(set_to_none=True)
        mean_loss = total_loss_sum / max(total_valid, 1)
        writer.add_curve("loss", "train", epoch, mean_loss)
        emit(
            run_id,
            "train.epoch",
            f"epoch {epoch + 1}/{epochs} loss={mean_loss:.4f}",
            progress=(epoch + 1) / epochs,
        )

    if optimizer_steps == 0:
        raise RuntimeError(
            "no valid optimizer updates: every training batch contained only ignored labels"
        )
    wall = time.time() - started
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    if ft:
        checkpoint_name = "model.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "checkpoint_scope": "full_model",
                "head_id": "conv1x1_eodino_t11p",
                "feature_dim": FEATURE_DIM,
                "protocol": protocol.protocol_id,
                "backbone_learning_rate": backbone_lr,
            },
            writer.run_dir / checkpoint_name,
        )
        writer.add_artifact(
            "checkpoint",
            checkpoint_name,
            "EO-DINO T11P temporal-mean full model weights (full fine-tune)",
        )
    else:
        checkpoint_name = "head.pt"
        torch.save(
            {
                "state_dict": model.head.state_dict(),
                "checkpoint_scope": "head_only_frozen_backbone",
                "head_id": "conv1x1_eodino_t11p",
                "feature_dim": FEATURE_DIM,
                "protocol": protocol.protocol_id,
            },
            writer.run_dir / checkpoint_name,
        )
        writer.add_artifact(
            "checkpoint",
            checkpoint_name,
            "EO-DINO T11P temporal-mean head weights (frozen backbone)",
        )
    validation, _ = _evaluate(
        model, val_rows, data_root, means, stds, waves, device, batch_size=max(batch_size, 2)
    )
    test, test_groups = _evaluate(
        model, test_rows, data_root, means, stds, waves, device, batch_size=max(batch_size, 2)
    )
    if not (
        math.isfinite(float(validation["mean_iou"])) and math.isfinite(float(test["mean_iou"]))
    ):
        raise RuntimeError("non-finite validation/test selection result; refusing to complete")
    writer.add_curve("mean_iou", "validation", epochs, validation["mean_iou"])
    writer.add_metrics(
        to_metric_records(test, primary_name="mean_iou", direction="maximize", split="test")
    )
    writer.add_metrics(
        to_metric_records(
            validation,
            primary_name="mean_iou",
            direction="maximize",
            split="validation",
            primary=False,
        )
    )
    writer.add_confusion(test_groups, NUM_CLASSES)
    writer.update_training(
        epochs_completed=epochs,
        optimizer_steps=optimizer_steps,
        wall_time_seconds=wall,
        peak_gpu_memory_mb=peak_mb,
    )
    writer.update(
        tags={
            "selection": "final_epoch",
            "selected_epoch": str(epochs),
            "validation_selection_score": f"{validation['mean_iou']:.4f}",
            "optimizer_steps": str(optimizer_steps),
            "peak_gpu_memory_mb": f"{peak_mb:.1f}",
        }
    )
    summary = (
        f"mean_iou={test['mean_iou']:.4f} macro_f1={test['macro_f1']:.4f} "
        f"({protocol.protocol_id}, {epochs} epochs, "
        f"{'full fine-tune' if ft else 'frozen'} temporal-mean, "
        f"trainable {trainable_params} params, {wall / 60:.1f} min)"
    )
    if smoke:
        summary += " [SMOKE]"
    elif epochs != OFFICIAL_EPOCHS or effective_batch != OFFICIAL_BATCH_SIZE:
        summary += " [REDUCED-BUDGET]"
    writer.complete(summary)
    emit(run_id, "train.metrics", summary)
    return 0

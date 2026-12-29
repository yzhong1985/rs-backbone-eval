"""T11 (PASTIS-HD) S2 20-bin EO-DINO ViT-L/16 worker.

This is the T11 main-table S2 track (``*_s2_20bin``), not T11P's matched
four-frame six-band subset: each row's ``aux_paths.s2_path`` PASTIS S2 stack
(43-61 dates x 10 bands x 128x128 int16 raw DN) is reduced with the shared
deterministic 20-bin linspace selection, and all ten S2 bands enter EO-DINO's
dynamic-wavelength MSI head with their real central wavelengths.  Per-frame
ViT-L tokens (layers 4/11/17/23 -> 4096-d, 8x8 grid) are folded over the 20
frames by the shared LTAE2d temporal encoder (days-since-PASTIS-reference
positions), then decoded by a single-level UPerNet head.

The frozen protocol trains the LTAE2d + UPerNet head only; the fine-tune
protocol unfreezes all 24 ViT-L blocks + MSI head with a separate backbone LR.
Both use the T11 main-table recipe: 8 epochs, constant LR, effective batch 8
(micro 2 x grad accumulation 4), final-epoch readout on validation (482) and
test (496), void 19 ignored, 20 output classes (background 0 included).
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
from rs_backbone_eval.data.datasets.pastis_hd import dates_s2_digest, t11_bin_indices
from rs_backbone_eval.evaluation import to_metric_records
from rs_backbone_eval.evaluation.groups import GroupedSegmentation
from rs_backbone_eval.evaluation.segmentation import multiclass_metrics
from rs_backbone_eval.heads import UPerNetHead
from rs_backbone_eval.matrix import OFFICIAL_TEST_SAMPLES, OFFICIAL_VALIDATION_SAMPLES
from rs_backbone_eval.repro import random_init_requested
from rs_backbone_eval.schedule import build_scheduler, resolve_budget
from rs_backbone_eval.temporal import LTAE2d
from rs_backbone_eval.timeutil import PASTIS_REFERENCE_DATE, days_since_reference
from rs_backbone_eval.training import scale_accumulated_gradients
from rs_backbone_eval.worker_runtime import RunWriter

from .EODINOModel import build_eodino
from .hierarchical import hierarchical_tokens
from .validation import audit_eodino_manifest, require_formal_pastis_manifest

TASK_ID = "T11"
BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
# Sentinel-2 L2A central wavelengths (nm), same order as the PASTIS S2 stack.
WAVELENGTHS_NM = (
    490.0,
    560.0,
    665.0,
    705.0,
    740.0,
    783.0,
    842.0,
    865.0,
    1610.0,
    2190.0,
)
MAX_FRAMES = 20
BINS = MAX_FRAMES
CHIP = 128
GRID = CHIP // 16
NUM_CLASSES = 20
IGNORE_INDEX = 19
VOID_CLASS = 19
FEATURE_DIM = 4096
OFFICIAL_EPOCHS = 8
OFFICIAL_LR = 1e-3
OFFICIAL_BACKBONE_LR = 1e-4
OFFICIAL_BATCH_SIZE = 8
STATS_PATCHES = 40
LTAE_D_MODEL = 256
LTAE_N_HEAD = 16
LTAE_D_K = 8
LTAE_DROPOUT = 0.2
LTAE_T = 1000


def _int_env(name: str, default: int = 0) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _load_manifest(manifest: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(manifest).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _bin_indices(frame_count: int) -> list[int]:
    """Deterministic linspace bin selection over the sorted date list."""
    return t11_bin_indices(frame_count, BINS)


def _date_position(date_int: int) -> int:
    return days_since_reference(int(date_int))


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


def _parse_frame_indices(raw, sample_id: str) -> list[int]:
    try:
        parsed = [int(value) for value in str(raw).split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError(f"sample {sample_id}: malformed manifest frame_indices {raw!r}") from exc
    if len(parsed) != MAX_FRAMES or len(set(parsed)) != MAX_FRAMES or parsed != sorted(parsed):
        raise ValueError(
            f"sample {sample_id}: frame_indices must be {MAX_FRAMES} strictly increasing "
            f"indices, got {raw!r}"
        )
    return parsed


def _verify_row_pins_full(
    row: dict, data_root: Path
) -> tuple[Path, list[int], list[int], tuple[int, int, int, int, int]]:
    """Verify date-sequence, 20-bin index and S2 stack digest pins for one row."""
    aux = row.get("aux_paths") or {}
    s2_rel = aux.get("s2_path")
    if not s2_rel:
        raise ValueError(f"sample {row['sample_id']}: aux_paths has no s2_path")
    sidecar = (data_root / row["image_paths"][0]).with_suffix(".json")
    if not sidecar.is_file():
        raise ValueError(f"sample {row['sample_id']}: sidecar {sidecar.name} missing")
    sidecar_dates = json.loads(sidecar.read_text(encoding="utf-8")).get("dates_s2") or []
    dates = [int(value) for value in sidecar_dates]
    pinned_digest = aux.get("dates_s2_sha256")
    pinned_indices_raw = aux.get("frame_indices")
    pinned_s2 = aux.get("s2_sha256")
    if not pinned_digest or not pinned_indices_raw or not pinned_s2:
        raise ValueError(
            f"sample {row['sample_id']}: manifest lacks frame_indices/dates_s2_sha256/"
            "s2_sha256 pins; rebuild the T11 manifest with pinned date and stack provenance"
        )
    if not isinstance(pinned_digest, str) or str(pinned_digest) != dates_s2_digest(dates):
        raise ValueError(
            f"sample {row['sample_id']}: dates_source digest {dates_s2_digest(dates)} "
            f"!= manifest dates_s2_sha256 {pinned_digest}; refusing drifted date sequence"
        )
    pinned_indices = _parse_frame_indices(pinned_indices_raw, row["sample_id"])
    selected = _bin_indices(len(dates))
    if pinned_indices != selected:
        raise ValueError(
            f"sample {row['sample_id']}: sidecar dates select 20-bin indices {selected}, "
            f"but manifest pins {pinned_indices}; refusing shifted frames"
        )
    stack_file = data_root / s2_rel
    if not stack_file.is_file():
        raise ValueError(f"sample {row['sample_id']}: S2 stack missing: {s2_rel}")
    if (
        not isinstance(pinned_s2, str)
        or len(pinned_s2) != 64
        or any(char not in "0123456789abcdef" for char in pinned_s2.lower())
    ):
        raise ValueError(f"sample {row['sample_id']}: malformed s2_sha256 pin {pinned_s2!r}")
    identity = _file_identity(stack_file.stat())
    actual_s2 = _cached_file_sha256(stack_file)
    _assert_file_identity(stack_file, identity, str(row["sample_id"]))
    if actual_s2 != pinned_s2.lower():
        raise ValueError(
            f"sample {row['sample_id']}: S2 stack sha256 {actual_s2} != manifest "
            f"s2_sha256 {pinned_s2}; refusing swapped or modified frames"
        )
    return stack_file, dates, pinned_indices, identity


def verify_row_pins(row: dict, data_root: Path) -> tuple[Path, list[int], list[int]]:
    stack_file, dates, pinned_indices, _identity = _verify_row_pins_full(row, data_root)
    return stack_file, dates, pinned_indices


def verify_manifest_pins(rows: list[dict], data_root: Path) -> None:
    """Preflight all selected rows before any backbone weights are loaded."""
    for row in rows:
        verify_row_pins(row, data_root)


def _decode_row(row: dict, data_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``((20,10,128,128) raw DN, labels, positions)`` for one T11 row."""
    stack_file, dates, indices, identity = _verify_row_pins_full(row, data_root)
    _assert_file_identity(stack_file, identity, str(row["sample_id"]))
    stack = np.load(stack_file, mmap_mode="r")
    if stack.shape[0] != len(dates):
        raise ValueError(
            f"sample {row['sample_id']}: S2 stack T={stack.shape[0]} vs sidecar {len(dates)}"
        )
    if stack.shape[1] < len(BANDS):
        raise ValueError(f"sample {row['sample_id']}: S2 stack has shape {stack.shape}")
    if max(indices) >= stack.shape[0]:
        raise ValueError(f"sample {row['sample_id']}: frame index outside stack {stack.shape}")
    frames = np.asarray(stack[indices][:, : len(BANDS)], dtype=np.float32)
    labels = np.load(data_root / row["label_path"])[0].astype(np.int64)
    if labels.shape != frames.shape[-2:]:
        raise ValueError(
            f"sample {row['sample_id']}: label grid {labels.shape} != {frames.shape[-2:]}"
        )
    if labels.max(initial=0) >= NUM_CLASSES:
        raise ValueError(f"sample {row['sample_id']}: label values outside 0..19")
    labels = np.where(labels == VOID_CLASS, IGNORE_INDEX, labels)
    positions = np.asarray(
        [_date_position(int(dates[index])) for index in indices], dtype=np.float32
    )
    _assert_file_identity(stack_file, identity, str(row["sample_id"]))
    return frames, labels, positions


def channel_statistics(
    rows: list[dict], data_root: Path, samples: int = STATS_PATCHES
) -> tuple[list[float], list[float]]:
    """Per-band mean/std of raw DN over a fixed, seeded train-patch sample."""
    if not rows:
        raise ValueError("no train rows to compute channel statistics")
    rng = np.random.default_rng(17)
    chosen = (
        rows
        if len(rows) <= samples
        else [rows[int(index)] for index in rng.choice(len(rows), samples, replace=False)]
    )
    total = np.zeros(len(BANDS), dtype=np.float64)
    squares = np.zeros(len(BANDS), dtype=np.float64)
    pixels = 0
    for row in chosen:
        frames, _, _ = _decode_row(row, data_root)
        values = frames.astype(np.float64)
        total += values.sum(axis=(0, 2, 3))
        squares += (values**2).sum(axis=(0, 2, 3))
        pixels += frames.shape[0] * frames.shape[2] * frames.shape[3]
    mean = total / max(pixels, 1)
    std = np.sqrt(np.maximum(squares / max(pixels, 1) - mean**2, 1e-6))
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


class EODinoT11(nn.Module):
    """EO-DINO ViT-L/16 MSI backbone + LTAE2d + UPerNet head for T11."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        freeze_backbone: bool = True,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.temporal = LTAE2d(
            in_channels=FEATURE_DIM,
            n_head=LTAE_N_HEAD,
            d_k=LTAE_D_K,
            mlp=[LTAE_D_MODEL, LTAE_D_MODEL],
            dropout=LTAE_DROPOUT,
            d_model=LTAE_D_MODEL,
            T=LTAE_T,
        )
        self.head = UPerNetHead(
            [LTAE_D_MODEL] * 4,
            NUM_CLASSES,
            fpn_dim=LTAE_D_MODEL,
        )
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

    def forward(
        self,
        images: torch.Tensor,
        waves: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        batch, time, channels, height, width = images.shape
        if channels != len(BANDS):
            raise ValueError(f"expected {len(BANDS)} S2 bands, got {channels}")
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
        features = (
            tokens.reshape(batch, time, count, FEATURE_DIM)
            .permute(0, 1, 3, 2)
            .reshape(batch, time, FEATURE_DIM, side, side)
        )
        fused = self.temporal(features, positions)
        levels = [fused]
        for _ in range(3):
            levels.append(F.avg_pool2d(levels[-1], 2))
        return self.head(levels, output_size=(height, width))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _evaluate(
    model: EODinoT11,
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
            decoded = [_decode_row(row, data_root) for row in chunk]
            images = torch.from_numpy(np.stack([item[0] for item in decoded])).to(device)
            images = (images - means) / stds
            labels = np.stack([item[1] for item in decoded])
            positions = torch.from_numpy(np.stack([item[2] for item in decoded])).to(device)
            logits = model(images, waves, positions)
            if not torch.isfinite(logits).all():
                raise RuntimeError("non-finite evaluation logits; refusing to score")
            collector.update(
                [row["sample_id"] for row in chunk],
                labels,
                logits.argmax(dim=1).cpu().numpy(),
            )
    metrics = multiclass_metrics(collector.global_matrix)
    foreground = [
        float(metrics[f"iou/class_{index}"])
        for index in range(1, IGNORE_INDEX)
        if f"iou/class_{index}" in metrics and math.isfinite(float(metrics[f"iou/class_{index}"]))
    ]
    metrics["mean_iou_foreground"] = float(np.mean(foreground)) if foreground else math.nan
    if not all(math.isfinite(float(value)) for value in metrics.values()):
        raise RuntimeError(f"non-finite evaluation metrics: {metrics}")
    return metrics, collector.group_confusion()


def train_t11(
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
        raise ValueError(f"eodino T11 worker got task {task_spec.task_id}")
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
    micro = _int_env("EODINO_WORKER_MICRO_BATCH", 2)
    accumulation = _int_env("EODINO_WORKER_GRAD_ACCUM", 4)
    if micro <= 0 or accumulation <= 0 or micro * accumulation != OFFICIAL_BATCH_SIZE:
        raise ValueError(
            f"T11 needs effective batch {OFFICIAL_BATCH_SIZE}; got micro {micro} x "
            f"accum {accumulation}"
        )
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
    if not (train_rows and val_rows and test_rows):
        raise ValueError("T11 manifest needs train, validation and test rows")
    verify_manifest_pins(train_rows + val_rows + test_rows, data_root)

    torch.manual_seed(seed)
    np.random.seed(seed)
    mean, std = channel_statistics([row for row in rows if row["split"] == "train"], data_root)
    means = torch.tensor(mean, device=device).view(1, 1, -1, 1, 1)
    stds = torch.tensor(std, device=device).view(1, 1, -1, 1, 1)
    waves = torch.tensor(WAVELENGTHS_NM, dtype=torch.float32, device=device)

    backbone = build_backbone(checkpoint, freeze=freeze)
    model = EODinoT11(backbone, freeze_backbone=freeze, grad_checkpoint=grad_checkpoint).to(device)
    head_params = sum(p.numel() for p in model.temporal.parameters()) + sum(
        p.numel() for p in model.head.parameters()
    )
    head_trainable = sum(p.numel() for p in model.temporal.parameters() if p.requires_grad) + sum(
        p.numel() for p in model.head.parameters() if p.requires_grad
    )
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
    head_id = "ltae2d_upernet_eodino_msi10"
    emit(
        run_id,
        "train.prepare",
        f"EO-DINO T11 S2-20bin (freeze={freeze}, ft={ft}, grad_ckpt={grad_checkpoint}): "
        f"{len(train_rows)} train / {len(val_rows)} val / {len(test_rows)} test patches, "
        f"head {head_params} params, {trainable_params} trainable, {NUM_CLASSES} classes, "
        f"bands {BANDS}, wavelengths_nm {WAVELENGTHS_NM}",
    )
    writer.update_training(
        head_id=head_id,
        trainable_parameters=trainable_params,
        total_parameters=total_params,
    )
    writer.update_input(preprocessing_id="pastis_s2_tenband_20bin_trainstats_eodino_msi")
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
            "band_order": ",".join(BANDS),
            "wavelengths_nm": ",".join(f"{value:g}" for value in WAVELENGTHS_NM),
            "temporal_encoder": (
                f"LTAE2d(in_channels={FEATURE_DIM}, n_head={LTAE_N_HEAD}, "
                f"d_k={LTAE_D_K}, d_model={LTAE_D_MODEL}, dropout={LTAE_DROPOUT}, "
                f"T={LTAE_T}, days since {PASTIS_REFERENCE_DATE})"
            ),
            "temporal_positions": f"days since {PASTIS_REFERENCE_DATE}",
            "ltae_T": str(LTAE_T),
            "temporal_aggregation": "LTAE2d over 20 deterministic linspace frames",
            "true_input": (
                "aux s2_path stack (T,10,128,128) int16 raw DN -> 20 linspace frames, "
                "10 S2 bands into EO-DINO MSI head"
            ),
            "normalization": "PASTIS train-split per-band mean/std (raw DN, 40-patch sample)",
            "normalization_mean": ",".join(f"{value:.2f}" for value in mean),
            "normalization_std": ",".join(f"{value:.2f}" for value in std),
            "normalization_domain": (
                "PASTIS S2 raw DN standardized per band with train-split mean/std; "
                "not remapped to S2 scene reflectance DN"
            ),
            "token_grid": f"{GRID}x{GRID}",
            "label_mapping": "0..19 kept; void 19 ignored",
            "learning_rate": f"{lr:g}",
            "lr_schedule": lr_schedule or "constant",
            "epochs_budget": str(epochs),
            "micro_batch": str(micro),
            "grad_accum": str(accumulation),
            "effective_batch_patches": str(micro * accumulation),
            "checkpoint_scope": "full_model" if ft else "temporal_head_only_frozen_backbone",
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
    head_parameters = [p for p in model.temporal.parameters() if p.requires_grad] + [
        p for p in model.head.parameters() if p.requires_grad
    ]
    if ft:
        backbone_parameters = [p for p in model.backbone.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_parameters, "lr": backbone_lr},
                {"params": head_parameters, "lr": lr},
            ],
            weight_decay=1e-4,
        )
    else:
        optimizer = torch.optim.AdamW(head_parameters, lr=lr, weight_decay=1e-4)
    optimizer_parameters = [p for group in optimizer.param_groups for p in group["params"]]
    micro_steps_per_epoch = math.ceil(len(train_rows) / micro)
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
        for batch_index, start in enumerate(range(0, len(train_rows), micro)):
            if limit and batch_index >= limit:
                break
            chunk = [train_rows[index] for index in order[start : start + micro]]
            decoded = [_decode_row(row, data_root) for row in chunk]
            images = torch.from_numpy(np.stack([item[0] for item in decoded])).to(device)
            images = (images - means) / stds
            labels_np = np.stack([item[1] for item in decoded])
            valid_pixels = int((labels_np != IGNORE_INDEX).sum())
            if valid_pixels > 0:
                labels = torch.from_numpy(labels_np).to(device)
                positions = torch.from_numpy(np.stack([item[2] for item in decoded])).to(device)
                logits = model(images, waves, positions)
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
                "head_id": head_id,
                "feature_dim": FEATURE_DIM,
                "protocol": protocol.protocol_id,
                "backbone_learning_rate": backbone_lr,
            },
            writer.run_dir / checkpoint_name,
        )
        writer.add_artifact(
            "checkpoint",
            checkpoint_name,
            "EO-DINO T11 S2-20bin LTAE2d+UPerNet full model weights (full fine-tune)",
        )
    else:
        checkpoint_name = "head.pt"
        state = {
            key: value
            for key, value in model.state_dict().items()
            if not key.startswith("backbone.")
        }
        torch.save(
            {
                "state_dict": state,
                "checkpoint_scope": "temporal_head_only_frozen_backbone",
                "head_id": head_id,
                "feature_dim": FEATURE_DIM,
                "protocol": protocol.protocol_id,
            },
            writer.run_dir / checkpoint_name,
        )
        writer.add_artifact(
            "checkpoint",
            checkpoint_name,
            "EO-DINO T11 S2-20bin LTAE2d+UPerNet head weights (frozen backbone)",
        )

    validation, _ = _evaluate(
        model, val_rows, data_root, means, stds, waves, device, batch_size=micro
    )
    test, test_groups = _evaluate(
        model, test_rows, data_root, means, stds, waves, device, batch_size=micro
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
            "validation_samples_evaluated": str(len(val_rows)),
            "validation_manifest_samples": str(len(val_rows)),
            "validation_expected_samples": str(OFFICIAL_VALIDATION_SAMPLES[TASK_ID]),
            "test_samples_evaluated": str(len(test_rows)),
            "test_manifest_samples": str(len(test_rows)),
            "test_expected_samples": str(OFFICIAL_TEST_SAMPLES[TASK_ID]),
        }
    )
    summary = (
        f"mean_iou={test['mean_iou']:.4f} macro_f1={test['macro_f1']:.4f} "
        f"({protocol.protocol_id}, {epochs} epochs, "
        f"{'full fine-tune' if ft else 'frozen'} temporal LTAE2d, "
        f"trainable {trainable_params} params, {wall / 60:.1f} min)"
    )
    if smoke:
        summary += " [SMOKE]"
    elif epochs != OFFICIAL_EPOCHS:
        summary += " [REDUCED-BUDGET]"
    writer.complete(summary)
    emit(run_id, "train.metrics", summary)
    return 0

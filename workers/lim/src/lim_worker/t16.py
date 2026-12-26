"""T16 (Hebei forestry, 乔木/灌木/背景) LIM baseline and AEF injection arms.

Four protocols share the T13 recipe (512 px windows, effective batch 8,
20 epochs, warmup1-cosine, ImageNet RGB normalization, CE):

=====================  =====  ===========================================
protocol               arm    note
=====================  =====  ===========================================
lim_t16_frozen         B0     frozen LIM + UPerNet head, image only
lim_t16_frozen_aef     R      same, + AEF 2024 AdaLN-Zero deep injection
lim_t16_finetune       B0     full fine-tune of LIM + head, image only
lim_t16_finetune_aef   R      full fine-tune + AEF 2024 AdaLN-Zero
=====================  =====  ===========================================

AEF is extracted per 1024 px tile as a 64x64 grid of int8 codes
(``data_root/derived/t16-aef2024/<sample_id>.npz``); a 512 px training/eval
window reads the exact 32x32 sub-grid, which matches the stride-16 feature
level.  Each 1024 tile is evaluated with four non-overlapping 512 windows and
the logits are stitched before scoring; the primary metric is 3-class mIoU
(background/乔木/灌木), with foreground-only mIoU and per-region mIoU also
recorded.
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
from PIL import Image
from rasterio.windows import Window
from torch import nn
from torch.utils.data import DataLoader, Dataset

from rs_backbone_eval.contracts import WorkerRequest
from rs_backbone_eval.data.manifest import require_no_group_leakage
from rs_backbone_eval.evaluation import to_metric_records
from rs_backbone_eval.evaluation.confusion import ConfusionMatrix, GroupConfusion
from rs_backbone_eval.evaluation.segmentation import multiclass_metrics
from rs_backbone_eval.heads import UPerNetHead
from rs_backbone_eval.matrix import stopped_short_of_budget
from rs_backbone_eval.normalization import imagenet_rgb
from rs_backbone_eval.registry import ProtocolSpec, TaskSpec
from rs_backbone_eval.schedule import build_scheduler
from rs_backbone_eval.selection import BestCheckpoint, validation_every
from rs_backbone_eval.t16_aef import (
    AEF_GRID_FIXED64,
    AEF_GRID_NATIVE10M,
    aef_input_identity,
    source_path_years,
    validate_t16_aef_grid,
)
from rs_backbone_eval.worker_runtime import RunWriter

from .arms import AEF_DIM, ArmModel, decode_aef, head_hash
from .mit import load_encoder, mit_huge
from .t13 import (
    FULL_CHECKPOINT,
    FullModel,
    amp_context,
    finetune_limit,
    make_optimizer,
    require_finetune_steps,
    run_train_epoch,
    save_full_checkpoint,
)

TASK_ID = "T16"
NUM_CLASSES = 3
IGNORE_INDEX = 255
CHANNELS = (256, 512, 1024, 2048)
EFFECTIVE_BATCH = 8
TILE = 1024
CROP = 512
AEF_SIZE = 64
AEF_CROP = 32
AEF_NATIVE_CROP_SIZE = 64
AEF_YEAR = 2024
AEF_FILL = -128

PROTOCOLS: dict[str, dict] = {
    "lim_t16_frozen": {"arm": "B0"},
    "lim_t16_frozen_e40": {"arm": "B0"},
    "lim_t16_frozen_aef": {"arm": "R", "aef": "real", "inject": "adaln"},
    # AEF injection/level ablations (diagnostic; see
    # docs/design/T16_河北林草_AEF注入消融_预声明_2026-12-24.md).
    "lim_t16_frozen_aef_zero": {"arm": "R", "aef": "zero", "inject": "adaln"},
    "lim_t16_frozen_aef_mlp": {"arm": "R", "aef": "real", "inject": "mlp"},
    "lim_t16_frozen_aef_mlp_zero": {"arm": "R", "aef": "zero", "inject": "mlp"},
    "lim_t16_frozen_aef_s3": {"arm": "R", "aef": "real", "inject": "adaln"},
    # AEF-only direct-input diagnostic (no LIM, no RGB): decoded AEF 2024
    # fixed64 grid -> single-level UPerNet head -> bilinear upsample.
    "aef_t16_only_upernet": {"arm": "AEF", "head": "upernet"},
    "aef_t16_only_upernet_e40": {"arm": "AEF", "head": "upernet"},
    # AEF injection mechanism variants (diagnostic smoke, 2026-12-24): gate,
    # direct 1x1 residual and per-level channel concat, frozen + full fine-tune.
    "lim_t16_frozen_aef_gate": {"arm": "R", "aef": "real", "inject": "gate"},
    "lim_t16_frozen_aef_residual": {"arm": "R", "aef": "real", "inject": "residual"},
    "lim_t16_frozen_aef_concat": {"arm": "R", "aef": "real", "inject": "concat"},
    # AEF native ~10m grid realignment (diagnostic, 2026-12-25; seed17 first).
    "lim_t16_frozen_aef10m": {"arm": "R", "aef": "real", "inject": "adaln"},
    "lim_t16_finetune": {"arm": "B0", "finetune": True},
    "lim_t16_finetune_aef": {
        "arm": "R",
        "aef": "real",
        "inject": "adaln",
        "finetune": True,
    },
    "lim_t16_finetune_aef_gate": {
        "arm": "R",
        "aef": "real",
        "inject": "gate",
        "finetune": True,
    },
    "lim_t16_finetune_aef_residual": {
        "arm": "R",
        "aef": "real",
        "inject": "residual",
        "finetune": True,
    },
    "lim_t16_finetune_aef_concat": {
        "arm": "R",
        "aef": "real",
        "inject": "concat",
        "finetune": True,
    },
    "lim_t16_finetune_aef10m": {
        "arm": "R",
        "aef": "real",
        "inject": "adaln",
        "finetune": True,
    },
    # Seed-17 LR sweep arms (diagnostic; see docs/design/T16_河北林草_LR扫描预声明_2026-12-23.md).
    "lim_t16_frozen_lr1e4": {"arm": "B0"},
    "lim_t16_frozen_lr3e3": {"arm": "B0"},
    "lim_t16_finetune_lr1e5": {"arm": "B0", "finetune": True},
    "lim_t16_finetune_lr1e4": {"arm": "B0", "finetune": True},
    "lim_t16_finetune_lr2e4": {"arm": "B0", "finetune": True},
}
T16_PROTOCOLS = PROTOCOLS
FINETUNE_ARMS = ("B0", "R")


def aef_dir_name(year: int, grid_mode: str = AEF_GRID_FIXED64) -> str:
    if grid_mode == AEF_GRID_FIXED64:
        return f"t16-aef{year}"
    return f"t16-aef{year}-{grid_mode}"


def aef_tile_path(
    data_root: Path, row: dict, year: int = AEF_YEAR, grid_mode: str = AEF_GRID_FIXED64
) -> Path:
    return data_root / "derived" / aef_dir_name(year, grid_mode) / f"{row['sample_id']}.npz"


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(manifest: Path, split: str) -> list[dict]:
    rows = []
    with Path(manifest).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("task_id") == TASK_ID and row.get("split") == split:
                rows.append(row)
    return rows


def read_image_window(data_root: Path, row: dict, window: tuple[int, int, int, int]) -> np.ndarray:
    """``[3, h, w]`` uint8 RGB window."""
    x, y, w, h = window
    with rasterio.open(data_root / row["image_paths"][0]) as src:
        if src.count != 3:
            raise ValueError(f"{row['sample_id']}: expected 3 RGB bands, got {src.count}")
        return src.read(window=Window(x, y, w, h))


def read_label_window(data_root: Path, row: dict, window: tuple[int, int, int, int]) -> np.ndarray:
    """``[h, w]`` int64 labels in {0, 1, 2}."""
    x, y, w, h = window
    with Image.open(data_root / row["label_path"]) as image:
        array = np.asarray(image.crop((x, y, x + w, y + h)))
    if array.ndim != 2:
        raise ValueError(f"{row['sample_id']}: expected a single-band label, got {array.shape}")
    label = array.astype(np.int64)
    if label.min() < 0 or label.max() >= NUM_CLASSES:
        raise ValueError(f"{row['sample_id']}: label values outside 0..2")
    return label


def validate_aef_summary(
    summary: dict,
    summary_path: Path,
    aef_year: int,
    grid_mode: str = AEF_GRID_FIXED64,
) -> list[str] | None:
    """Reject an AEF summary whose year/grid or source COG provenance disagrees.

    Review 2026-12-24: ``--year`` could label 2017 source tiles as 2024, and the
    worker only checked the summary's self-declared year.  The extractor now
    verifies the tiles directory; the worker independently checks the recorded
    year, optional ``source_year_verified`` and every source COG's path.  A
    no-marker tiles directory explicitly attested with ``--source-year`` is
    accepted only when ``source_year_verified`` agrees with the requested year
    (review 2026-12-24 P2: extractor and training disagreed).

    Returns the expected sorted source COG identities when the summary records
    them (new extractor) or they can be derived from local source files; the
    preflight uses them to check every tile's ``cog_ids`` (review P1).
    """
    if int(summary.get("year", -1)) != int(aef_year):
        raise ValueError(f"{summary_path}: expected AEF {aef_year}, got year={summary.get('year')}")
    if grid_mode == AEF_GRID_FIXED64:
        if (
            str(summary.get("grid_mode") or AEF_GRID_FIXED64) != AEF_GRID_FIXED64
            or int(summary.get("aef_size", -1)) != AEF_SIZE
        ):
            raise ValueError(
                f"{summary_path}: expected fixed64 AEF {aef_year} / {AEF_SIZE}x{AEF_SIZE}, "
                f"got grid={summary.get('grid_mode')} size={summary.get('aef_size')}"
            )
    elif str(summary.get("grid_mode") or "") != grid_mode:
        raise ValueError(
            f"{summary_path}: expected AEF grid {grid_mode!r}, got {summary.get('grid_mode')!r}"
        )
    verified = summary.get("source_year_verified")
    verified_year = int(verified) if verified is not None else None
    if verified_year is not None and verified_year != int(aef_year):
        raise ValueError(
            f"{summary_path}: source_year_verified={verified} != requested AEF {aef_year}"
        )
    source_ids = summary.get("source_cog_ids")
    expected_ids: list[str] | None = None
    if source_ids is not None:
        if (
            not isinstance(source_ids, list)
            or not source_ids
            or any(not isinstance(value, str) or not value for value in source_ids)
        ):
            raise ValueError(f"{summary_path}: malformed source_cog_ids")
        expected_ids = sorted(source_ids)
        for source_id in expected_ids:
            years = source_path_years(source_id, identity=True)
            if years and years != {int(aef_year)}:
                raise ValueError(
                    f"{summary_path}: source COG identity {source_id} is from AEF "
                    f"year(s) {sorted(years)}, not requested AEF {aef_year}"
                )
            if not years and verified_year is None:
                raise ValueError(
                    f"{summary_path}: source COG identity {source_id} has no "
                    "t16-aef<year> marker and the summary records no source_year_verified"
                )
    source_paths = [str(source) for source in summary.get("source_cogs", [])]
    for source in source_paths:
        years = source_path_years(source)
        if years and years != {int(aef_year)}:
            raise ValueError(f"{summary_path}: source COG {source} is not from AEF {aef_year}")
        resolved_years = source_path_years(str(Path(source).resolve()))
        if resolved_years and resolved_years != {int(aef_year)}:
            raise ValueError(
                f"{summary_path}: source COG {source} resolves to AEF year(s) "
                f"{sorted(resolved_years)}, not requested AEF {aef_year}"
            )
        if not years and verified_year is None:
            raise ValueError(
                f"{summary_path}: source COG {source} has no t16-aef<year> marker and "
                "the summary records no source_year_verified"
            )
    if expected_ids is None and source_ids is None and not source_paths and verified_year is None:
        raise ValueError(
            f"{summary_path}: no source year evidence; summary must record "
            "source_cogs/source_cog_ids with t16-aef<year> markers or source_year_verified"
        )
    if expected_ids is None and source_paths and all(Path(p).is_file() for p in source_paths):
        # Legacy summaries recorded the logical source paths (possibly through a
        # host symlink alias) without source_cog_ids. Keep the recorded alias
        # path here; resolving it would rewrite e.g. /home/yzhong/rs-eval-cache
        # to rs-eval/cache on another host and reject an unchanged cache.
        expected_ids = sorted(
            f"{os.path.abspath(p)}:{Path(p).stat().st_size}:{Path(p).stat().st_mtime_ns}"
            for p in source_paths
        )
    return expected_ids


def read_aef(
    data_root: Path,
    row: dict,
    year: int = AEF_YEAR,
    grid_mode: str = AEF_GRID_FIXED64,
    source_ids: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    """``[64, H, W]`` int8 AEF codes for one 1024 tile (fixed64 or native10m).

    The cached grid's geometric identity (tile affine, pixel window, grid mode
    and shape) is validated against the manifest row before it can be used; a
    stale cache under the same sample_id raises instead of silently training
    on moved features (review P1 2026-12-23).  ``source_ids`` is the source
    lock returned by ``preflight_aef_grids``: every read re-checks the tile's
    recorded ``cog_ids`` against it so a same-geometry cache swap after
    preflight is rejected (review 2026-12-25 P2).
    """
    path = aef_tile_path(data_root, row, year, grid_mode)
    if not path.is_file():
        raise FileNotFoundError(f"{row['sample_id']}: missing AEF grid {path}")
    with np.load(path) as payload:
        validate_t16_aef_grid(
            payload,
            row,
            year,
            AEF_SIZE,
            source_ids=source_ids,
            grid_mode=grid_mode,
        )
        codes = payload["codes"]
        return codes.astype(np.int8, copy=True)


def preflight_aef_grids(
    rows: list[dict],
    data_root: Path,
    year: int = AEF_YEAR,
    source_ids: list[str] | tuple[str, ...] | None = None,
    grid_mode: str = AEF_GRID_FIXED64,
    source_year_verified: int | None = None,
) -> list[str]:
    """Validate every AEF cache's affine/window/year/source before training starts.

    Mirrors the extractor's identity check (shared ``t16_aef`` helper) over
    train/validation/test rows so a stale cache fails before the first step.
    When the summary has no explicit source identity (legacy cache), still
    require all tiles to share one ``cog_ids`` set so tiles re-extracted from a
    different source cannot be mixed silently (review 2026-12-24 P1).

    Returns the locked sorted source IDs: the summary's declared set when
    given, otherwise the single set observed across the preflighted tiles.
    Callers must pass this lock to every training/validation/test read so a
    same-geometry cache swap after preflight is rejected (review 2026-12-25
    P2).
    """
    missing: list[str] = []
    for row in rows:
        if not aef_tile_path(data_root, row, year, grid_mode).is_file():
            missing.append(row["sample_id"])
    if missing:
        raise FileNotFoundError(
            f"AEF grid missing for {len(missing)} tiles, e.g. {sorted(missing)[:3]}"
        )
    expected = sorted(str(value) for value in source_ids) if source_ids is not None else None
    seen_source: tuple[str, ...] | None = None
    seen_sample: str | None = None
    for row in rows:
        path = aef_tile_path(data_root, row, year, grid_mode)
        with np.load(path) as payload:
            got_ids = validate_t16_aef_grid(
                payload,
                row,
                year,
                AEF_SIZE,
                source_ids=expected,
                grid_mode=grid_mode,
                allow_unmarked_sources=(
                    expected is not None
                    or (source_year_verified is not None and int(source_year_verified) == int(year))
                ),
            )
        if expected is None:
            if seen_source is None:
                seen_source, seen_sample = got_ids, row["sample_id"]
            elif got_ids != seen_source:
                raise ValueError(
                    f"{row['sample_id']}: AEF cache source COG ids differ from "
                    f"{seen_sample}'s; tiles were extracted from different sources"
                )
    if expected is not None:
        return expected
    return list(seen_source or ())


def flip_arrays(
    image: np.ndarray,
    label: np.ndarray,
    aef: np.ndarray | None,
    flips: tuple[bool, bool],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    horizontal, vertical = flips
    if horizontal:
        image = image[:, :, ::-1]
        label = label[:, ::-1]
        aef = None if aef is None else aef[:, :, ::-1]
    if vertical:
        image = image[:, ::-1, :]
        label = label[::-1, :]
        aef = None if aef is None else aef[:, ::-1, :]
    return image, label, aef


def flip_label_aef(
    label: np.ndarray, aef: np.ndarray | None, flips: tuple[bool, bool]
) -> tuple[np.ndarray, np.ndarray | None]:
    """Flips shared by a label and an AEF crop when no RGB image is read."""
    horizontal, vertical = flips
    if horizontal:
        label = label[:, ::-1]
        aef = None if aef is None else aef[:, :, ::-1]
    if vertical:
        label = label[::-1, :]
        aef = None if aef is None else aef[:, ::-1, :]
    return label, aef


def crop_aef(
    codes: np.ndarray,
    row: dict,
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    grid_mode: str = AEF_GRID_FIXED64,
) -> np.ndarray:
    """Crop the AEF codes for one image window (no flips applied)."""
    if grid_mode == AEF_GRID_FIXED64:
        step = TILE // AEF_SIZE
        side = w // step
        ax, ay = x // step, y // step
        return codes[:, ay : ay + side, ax : ax + side]
    if grid_mode != AEF_GRID_NATIVE10M:
        raise ValueError(f"unknown AEF grid mode {grid_mode!r}")
    # Native ~10 m cache is aligned to the tile pixel axes; resample it by
    # nearest cell to a fixed 64x64 crop grid so batches have a stable shape.
    # Upsampling duplicates native cells (no 10 m values dropped); the model's
    # injector then bilinearly resamples decoded features to stage 3/4.
    tile_h, tile_w = int(row["window"][3]), int(row["window"][2])
    grid_h, grid_w = codes.shape[1:]
    target = AEF_NATIVE_CROP_SIZE
    xs = x + (np.arange(target, dtype=np.float64) + 0.5) * (w / target)
    ys = y + (np.arange(target, dtype=np.float64) + 0.5) * (h / target)
    ix = np.clip(np.floor(xs * grid_w / tile_w).astype(np.int64), 0, grid_w - 1)
    iy = np.clip(np.floor(ys * grid_h / tile_h).astype(np.int64), 0, grid_h - 1)
    return codes[:, iy[:, None], ix[None, :]]


class T16Tiles(Dataset):
    """Random 512 px crops from 1024 px T16 tiles; image/label/AEF share flips."""

    def __init__(
        self,
        rows: list[dict],
        data_root: Path,
        *,
        with_aef: bool,
        augment: bool,
        seed: int = 0,
        aef_year: int = AEF_YEAR,
        aef_grid: str = AEF_GRID_FIXED64,
        with_image: bool = True,
        source_ids: list[str] | tuple[str, ...] | None = None,
    ):
        self.rows = rows
        self.data_root = data_root
        self.with_aef = with_aef
        self.with_image = with_image
        self.augment = augment
        self.seed = seed
        self.aef_year = aef_year
        self.aef_grid = aef_grid
        self.source_ids = tuple(str(value) for value in source_ids) if source_ids else None
        self.epoch = 0
        self.step = TILE // AEF_SIZE

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        rng = np.random.default_rng((self.seed, self.epoch, index))
        if self.augment:
            choices = (TILE - CROP) // self.step + 1
            x = int(rng.integers(0, choices)) * self.step
            y = int(rng.integers(0, choices)) * self.step
            flips = (bool(rng.integers(2)), bool(rng.integers(2)))
        else:
            x = y = 0
            flips = (False, False)
        image = (
            read_image_window(self.data_root, row, (x, y, CROP, CROP)) if self.with_image else None
        )
        label = read_label_window(self.data_root, row, (x, y, CROP, CROP))
        aef = None
        if self.with_aef:
            codes = read_aef(
                self.data_root,
                row,
                self.aef_year,
                self.aef_grid,
                source_ids=self.source_ids,
            )
            aef = crop_aef(codes, row, x=x, y=y, w=CROP, h=CROP, grid_mode=self.aef_grid)
        if self.augment:
            if image is not None:
                image, label, aef = flip_arrays(image, label, aef, flips)
            else:
                label, aef = flip_label_aef(label, aef, flips)
        item: dict[str, torch.Tensor] = {
            "label": torch.from_numpy(np.ascontiguousarray(label)),
        }
        if image is not None:
            item["image"] = torch.from_numpy(np.ascontiguousarray(image))
        if aef is not None:
            item["aef"] = torch.from_numpy(np.ascontiguousarray(aef))
        return item


class T16Inputs:
    """ImageNet RGB normalization and frozen/fine-tune encoder calls."""

    def __init__(self, encoder: nn.Module, device: str, *, finetune: bool = False):
        rgb_mean, rgb_std = imagenet_rgb()
        self.encoder = encoder
        self.device = device
        self.finetune = finetune
        self.rgb_mean = torch.tensor(rgb_mean, device=device).view(1, 3, 1, 1)
        self.rgb_std = torch.tensor(rgb_std, device=device).view(1, 3, 1, 1)
        self.dtype = torch.float16 if device == "cuda" else torch.float32

    def autocast(self):
        return amp_context(self.device, self.finetune)

    def features(self, image: torch.Tensor, *, grad: bool = False) -> list[torch.Tensor]:
        rgb = (image[:, :3].float() - self.rgb_mean) / self.rgb_std
        if not self.finetune:
            with torch.no_grad():
                return [level.float() for level in self.encoder(rgb.to(self.dtype))]
        with torch.set_grad_enabled(grad), self.autocast():
            levels = self.encoder(rgb)
        return [level.float() for level in levels]


def aef_input(codes: torch.Tensor, mode: str = "real") -> torch.Tensor:
    features, valid = decode_aef(codes)
    if mode == "zero":
        return torch.zeros_like(features)
    if mode != "real":
        raise ValueError(f"unknown AEF mode {mode!r}")
    return features * valid


def aef_only_logits(head: nn.Module, codes: torch.Tensor) -> torch.Tensor:
    """AEF-only direct path: decode codes -> UPerNet([64]) -> bilinear 512 px logits."""
    if codes.ndim != 4 or codes.shape[1] != AEF_DIM:
        raise ValueError(f"expected AEF codes [B,{AEF_DIM},h,w], got {tuple(codes.shape)}")
    features = aef_input(codes, "real").float()
    logits = head([features]).float()
    return F.interpolate(logits, size=(CROP, CROP), mode="bilinear", align_corners=False)


def score_tiles(
    rows: list[dict],
    data_root: Path,
    predict: Callable[[torch.Tensor | None, torch.Tensor | None], torch.Tensor],
    *,
    with_aef: bool,
    batch: int,
    limit: int = 0,
    aef_year: int = AEF_YEAR,
    aef_grid: str = AEF_GRID_FIXED64,
    with_image: bool = True,
    source_ids: list[str] | tuple[str, ...] | None = None,
) -> tuple[dict, dict]:
    """Score each 1024 tile through four non-overlapping 512 windows.

    ``limit`` caps the number of tiles (smoke runs); returns overall metrics,
    per-region metrics and the per-block confusion JSON.  ``with_image`` is
    False for the AEF-only direct head, which never reads RGB.
    """
    if not with_image and not with_aef:
        raise ValueError("score_tiles needs at least one of with_image / with_aef")
    rows = sorted(rows, key=lambda row: (row["group_id"], row["sample_id"]))
    if limit:
        rows = rows[:limit]
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["group_id"], []).append(row)
    keys = sorted(groups)
    collector = GroupConfusion(NUM_CLASSES)
    regions: dict[str, ConfusionMatrix] = {}
    windows = ((0, 0), (CROP, 0), (0, CROP), (CROP, CROP))
    for key in keys:
        for row in groups[key]:
            image = (
                torch.from_numpy(read_image_window(data_root, row, (0, 0, TILE, TILE)))
                if with_image
                else None
            )
            label = read_label_window(data_root, row, (0, 0, TILE, TILE))
            aef_codes = (
                read_aef(data_root, row, aef_year, aef_grid, source_ids=source_ids)
                if with_aef
                else None
            )
            canvas = torch.zeros((NUM_CLASSES, TILE, TILE), dtype=torch.float32)
            for start in range(0, len(windows), batch):
                chunk = windows[start : start + batch]
                crops = (
                    [image[:, y : y + CROP, x : x + CROP] for x, y in chunk]
                    if image is not None
                    else None
                )
                aef_crops = None
                if aef_codes is not None:
                    aef_crops = torch.stack(
                        [
                            torch.from_numpy(
                                np.ascontiguousarray(
                                    crop_aef(
                                        aef_codes,
                                        row,
                                        x=x,
                                        y=y,
                                        w=CROP,
                                        h=CROP,
                                        grid_mode=aef_grid,
                                    )
                                )
                            )
                            for x, y in chunk
                        ]
                    )
                logits = (
                    predict(torch.stack(crops) if crops is not None else None, aef_crops)
                    .float()
                    .cpu()
                )
                for (x, y), tile_logits in zip(chunk, logits, strict=True):
                    canvas[:, y : y + CROP, x : x + CROP] = tile_logits
            prediction = canvas.argmax(dim=0).numpy().astype(np.int64)
            collector.update(key, label, prediction)
            region = row["sample_id"].split("_", 1)[0]
            matrix = regions.get(region)
            if matrix is None:
                matrix = ConfusionMatrix(NUM_CLASSES)
                regions[region] = matrix
            matrix.update(label, prediction)
    combined = collector.combined()
    metrics = multiclass_metrics(combined)
    fg = [combined.iou(index) for index in (1, 2)]
    fg = [value for value in fg if math.isfinite(value)]
    metrics["mean_iou_foreground"] = float(np.mean(fg)) if fg else math.nan
    for region, matrix in sorted(regions.items()):
        region_metrics = multiclass_metrics(matrix)
        metrics[f"mean_iou_{region}"] = region_metrics["mean_iou"]
        fg_region = [matrix.iou(index) for index in (1, 2)]
        fg_region = [value for value in fg_region if math.isfinite(value)]
        metrics[f"mean_iou_foreground_{region}"] = (
            float(np.mean(fg_region)) if fg_region else math.nan
        )
    return metrics, collector.to_json()


def train_t16(
    request: WorkerRequest,
    writer: RunWriter,
    emit: Callable[..., None],
    *,
    protocol: ProtocolSpec,
    task_spec: TaskSpec,
    checkpoint: Path | None,
    model_id: str,
) -> int:
    recipe = PROTOCOLS.get(protocol.protocol_id)
    if recipe is None:
        raise ValueError(f"T16 does not implement protocol {protocol.protocol_id}")
    arm = recipe["arm"]
    is_aef_only = arm == "AEF"
    run_id, seed = request.run_id, request.seed
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_root = Path(request.data_root)
    manifest = Path(request.manifest_path)

    epochs = int(protocol.epochs or 0)
    lr = float(protocol.learning_rate or 0)
    if not epochs or not lr:
        raise ValueError(
            f"{protocol.protocol_id}: T16 protocols must declare epochs and learning_rate"
        )
    if is_aef_only:
        if recipe.get("head") != "upernet":
            raise ValueError(f"{protocol.protocol_id}: AEF-only T16 needs head=upernet")
        if (
            recipe.get("finetune")
            or protocol.regime != "frozen_probe"
            or protocol.train_backbone
            or not protocol.train_head
            or protocol.train_input_adapter
        ):
            raise ValueError(
                f"{protocol.protocol_id}: AEF-only direct UPerNet must be a "
                "frozen_probe with train_backbone=false, train_head=true"
            )
    ft = bool(recipe.get("finetune"))
    if not is_aef_only and (
        ft != (protocol.regime == "full_finetune") or ft != protocol.train_backbone
    ):
        raise ValueError(
            f"{protocol.protocol_id}: recipe fine-tune={ft} disagrees with regime "
            f"{protocol.regime} and train_backbone={protocol.train_backbone}"
        )
    backbone_lr = float(protocol.backbone_learning_rate or 0) if ft else None
    if ft and not backbone_lr:
        raise ValueError(
            f"{protocol.protocol_id}: full fine-tune must declare backbone_learning_rate"
        )
    grad_checkpoint = ft and _int_env("LIM_WORKER_GRAD_CHECKPOINT", 0) == 1
    micro = _int_env("LIM_WORKER_MICRO_BATCH", 2 if ft else EFFECTIVE_BATCH)
    accumulation = _int_env("LIM_WORKER_GRAD_ACCUM", EFFECTIVE_BATCH // max(micro, 1))
    if micro * accumulation != EFFECTIVE_BATCH:
        raise ValueError(
            f"T16 needs effective batch {EFFECTIVE_BATCH}; got {micro} x {accumulation}"
        )
    limit = _int_env("LIM_WORKER_LIMIT_BATCHES", 0)
    eval_limit = _int_env("LIM_WORKER_EVAL_IMAGES", 0)
    workers = _int_env("LIM_WORKER_NUM_WORKERS", 6)

    train_rows = load_rows(manifest, "train")
    val_rows = load_rows(manifest, "validation")
    test_rows = load_rows(manifest, "test")
    require_no_group_leakage(manifest, task_spec.task_id)
    if not (train_rows and val_rows and test_rows):
        raise ValueError("T16 manifest needs train, validation and test tiles")
    needs_aef = arm in ("R", "AEF")
    aef_year = protocol.aef_year or AEF_YEAR
    aef_grid = str(protocol.aef_grid or AEF_GRID_FIXED64)
    aef_mode = recipe.get("aef", "real")
    if is_aef_only and aef_grid != AEF_GRID_FIXED64:
        raise ValueError(
            f"{protocol.protocol_id}: AEF-only direct UPerNet currently supports "
            f"fixed64 AEF grid only, got {aef_grid!r}"
        )
    summary_path: Path | None = None
    source_ids: list[str] | None = None
    if needs_aef:
        summary_path = data_root / "derived" / aef_dir_name(aef_year, aef_grid) / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"missing AEF summary {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        declared_source_ids = validate_aef_summary(summary, summary_path, aef_year, aef_grid)
        verified_year = summary.get("source_year_verified")
        source_ids = preflight_aef_grids(
            train_rows + val_rows + test_rows,
            data_root,
            aef_year,
            source_ids=declared_source_ids,
            grid_mode=aef_grid,
            source_year_verified=int(verified_year) if verified_year is not None else None,
        )
        if is_aef_only:
            # There is no model checkpoint for a direct feature probe; record the
            # stable validated AEF input identity as the upstream feature-product
            # identity (review 2026-12-26 P2: extraction timing is not part of it).
            aef_identity = aef_input_identity(summary, source_ids=source_ids)
            writer.update(model_checkpoint_sha256=aef_identity)

    torch.manual_seed(seed)
    np.random.seed(seed)
    if is_aef_only:
        if checkpoint is not None:
            raise ValueError("AEF-only T16 runs do not load a LIM checkpoint")
        encoder = None
        inputs = None
        model = UPerNetHead([AEF_DIM], NUM_CLASSES).to(device)
        trainable = list(model.parameters())
        backbone_params = []
        count_backbone = 0
        count_head = sum(p.numel() for p in model.parameters())
        count_injector = 0
        count_trainable = count_head
        load_stats = {"loaded": 0, "missing": 0, "unexpected": 0}
        backbone_id = writer.record.model_checkpoint_sha256 or ""
        head_id = "upernet_aef64"
        deep_levels: tuple[int, ...] = ()
    else:
        assert checkpoint is not None
        encoder = mit_huge(in_chans=3)
        load_stats = load_encoder(checkpoint, encoder)
        if load_stats["missing"] or load_stats["unexpected"]:
            raise RuntimeError(f"LIM encoder did not load cleanly: {load_stats}")
        encoder = encoder.to(device)
        if ft:
            encoder.use_checkpoint = grad_checkpoint
            for parameter in encoder.parameters():
                parameter.requires_grad_(True)
        else:
            encoder = encoder.eval()
            for parameter in encoder.parameters():
                parameter.requires_grad_(False)
            if device == "cuda":
                encoder = encoder.half()
        inputs = T16Inputs(encoder, device, finetune=ft)
        backbone_id = writer.record.model_checkpoint_sha256 or _file_sha256(checkpoint)
        deep_levels = tuple(protocol.aef_levels or (2, 3))
        model = ArmModel(
            arm,
            CHANNELS,
            NUM_CLASSES,
            inject_mode=str(recipe.get("inject", "mlp")),
            deep_levels=deep_levels,
        ).to(device)
        trainable = model.configure_trainable(train_head=True)
        backbone_params = list(encoder.parameters()) if ft else []
        count_backbone = sum(p.numel() for p in backbone_params)
        count_head = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
        count_injector = (
            sum(p.numel() for p in model.injectors.parameters() if p.requires_grad)
            if model.injectors is not None
            else 0
        )
        count_trainable = count_backbone + sum(p.numel() for p in trainable)
        head_id = "upernet_gn"
    host = torch.cuda.get_device_name(0).lower().replace(" ", "-") if device == "cuda" else "cpu"
    tags: dict[str, str] = {
        "device": device,
        "host": host,
        "hostname": socket.gethostname(),
        "torch": torch.__version__,
        "arm": arm,
        "inject_mode": str(recipe.get("inject", "mlp")) if arm == "R" else "none",
        "encoder": (
            "none (AEF-only direct UPerNet head)"
            if is_aef_only
            else "MiT-Huge fine-tuned, fp32 weights, bf16 autocast"
            if ft
            else "MiT-Huge frozen, fp16 live forward"
        ),
        "encoder_keys_loaded": str(load_stats["loaded"]),
        "encoder_normalization": (
            "none (AEF signed-square decode, invalid cells zero)"
            if is_aef_only
            else "imagenet RGB (0-255 stats)"
        ),
        "label_mapping": "0 background, 1 乔木 tree, 2 灌木 shrub; padding 255 ignored",
        "metric_classes": "0..2 (3-class mean_iou); foreground and per-region mIoU reported",
        "split": "6x6 tile spatial blocks, seed 17",
        "augmentation": (
            "random 512 px crop (16 px grid) + h/v flips, shared by label/AEF (no RGB)"
            if is_aef_only
            else "random 512 px crop (16 px grid) + h/v flips, shared by image/label/AEF"
        ),
        "learning_rate": f"{lr:g}",
        "lr_schedule": protocol.lr_schedule or "constant",
        "epochs_budget": str(epochs),
        "micro_batch": str(micro),
        "grad_accum": str(accumulation),
        "effective_batch": str(EFFECTIVE_BATCH),
        "teacher_product": (
            (
                f"AEF {aef_year} annual (int8, native ~10m grid per tile)"
                if aef_grid == AEF_GRID_NATIVE10M
                else f"AEF {aef_year} annual (int8, 64x64 grid per tile)"
            )
            if needs_aef
            else "none"
        ),
        "deploy_inputs": (
            "AEF only (no RGB, no LIM)"
            if is_aef_only
            else "image + AEF (reference)"
            if needs_aef
            else "image only"
        ),
        "head_hash": head_hash(model if is_aef_only else model.head, backbone_id),
        "regime": protocol.regime,
        "trainable_parameters": str(count_trainable),
        "trainable_parameters_backbone": str(count_backbone),
        "trainable_parameters_head": str(count_head),
        "trainable_parameters_injector": str(count_injector),
    }
    if needs_aef:
        tags["aef_mode"] = aef_mode
        tags["aef_year"] = str(aef_year)
        tags["aef_grid"] = aef_grid
        if is_aef_only:
            tags["aef_head"] = "upernet_single_level"
            tags["checkpoint_identity"] = "aef2024_input_identity"
            tags["aef_input_sha256"] = aef_identity
        else:
            tags["aef_levels"] = ",".join(str(level) for level in deep_levels)
    if ft:
        tags |= {
            "backbone_learning_rate": f"{backbone_lr:g}",
            "amp": "bf16 autocast (CUDA only; fp32 on CPU), fp32 master weights",
            "gradient_checkpointing": "on (per MiT block)" if grad_checkpoint else "off",
        }
    writer.update(tags=tags)
    writer.update_training(
        head_id=head_id,
        trainable_parameters=count_trainable,
        total_parameters=sum(p.numel() for p in model.parameters())
        + (sum(p.numel() for p in encoder.parameters()) if encoder is not None else 0),
    )
    writer.update_input(
        preprocessing_id="t16_aef2024_direct" if is_aef_only else "t16_imagenet_rgb"
    )
    emit(
        run_id,
        "train.prepare",
        f"T16 {protocol.protocol_id} ({arm}): {len(train_rows)} train / {len(val_rows)} val / "
        f"{len(test_rows)} test tiles, {count_trainable} trainable",
    )

    def forward(
        image_u8: torch.Tensor | None,
        codes: torch.Tensor | None,
        *,
        grad: bool = False,
    ) -> torch.Tensor:
        if is_aef_only:
            if codes is None:
                raise RuntimeError("AEF-only T16 forward needs AEF codes")
            with torch.set_grad_enabled(grad):
                return aef_only_logits(model, codes.to(device, non_blocking=True))
        if image_u8 is None:
            raise RuntimeError("T16 image arm forward needs an RGB image")
        image = image_u8.to(device, non_blocking=True)
        feats = inputs.features(image, grad=grad)
        aef = aef_input(codes.to(device), aef_mode) if arm == "R" else None
        with inputs.autocast():
            out = model(feats, image.float(), aef)
        return out["logits"].float()

    eval_batch = 4 if not ft else 2

    def evaluate(rows: list[dict]) -> tuple[dict, dict]:
        model.eval()
        if encoder is not None:
            encoder.eval()
        with torch.inference_mode():
            return score_tiles(
                rows,
                data_root,
                lambda image, codes: forward(image, codes, grad=False),
                with_aef=needs_aef,
                with_image=not is_aef_only,
                batch=eval_batch,
                limit=eval_limit,
                aef_year=aef_year,
                aef_grid=aef_grid,
                source_ids=source_ids,
            )

    torch.multiprocessing.set_sharing_strategy("file_system")
    dataset = T16Tiles(
        train_rows,
        data_root,
        with_aef=needs_aef,
        with_image=not is_aef_only,
        augment=True,
        seed=seed,
        aef_year=aef_year,
        aef_grid=aef_grid,
        source_ids=source_ids,
    )
    loader = DataLoader(
        dataset,
        batch_size=micro,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=workers,
        drop_last=True,
        persistent_workers=False,
    )
    optimizer = make_optimizer(trainable, backbone_params, head_lr=lr, backbone_lr=backbone_lr)
    limit_epoch = finetune_limit(limit, accumulation) if ft else limit
    steps_per_epoch = math.ceil((limit_epoch or len(loader)) / accumulation)
    scheduler = (
        build_scheduler(optimizer, epochs * steps_per_epoch, steps_per_epoch)
        if protocol.lr_schedule == "warmup1-cosine"
        else None
    )
    best = BestCheckpoint()
    holder: nn.Module = FullModel(encoder, model) if ft else model
    val_every = validation_every()
    optimizer_steps = 0
    started = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def micro_loss(batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        labels = batch["label"].to(device, non_blocking=True)
        codes = batch.get("aef")
        logits = forward(
            batch.get("image"),
            codes if needs_aef else None,
            grad=ft or is_aef_only,
        )
        ce = F.cross_entropy(logits, labels, ignore_index=IGNORE_INDEX)
        return ce, ce, ce * 0.0

    for epoch in range(epochs):
        dataset.set_epoch(epoch)
        model.train()
        if encoder is not None:
            encoder.train(ft)
        totals, batches, epoch_steps = run_train_epoch(
            loader, micro_loss, optimizer, scheduler, accumulation, limit_epoch
        )
        optimizer_steps += epoch_steps
        writer.add_curve("loss", "train", epoch, totals["loss"] / max(batches, 1))
        emit(
            run_id,
            "train.epoch",
            f"epoch {epoch + 1}/{epochs} loss={totals['loss'] / max(batches, 1):.4f}",
            progress=(epoch + 1) / epochs,
        )
        if (epoch + 1) % val_every == 0 or epoch + 1 == epochs:
            validation, _ = evaluate(val_rows)
            writer.add_curve("mean_iou", "validation", epoch, validation["mean_iou"])
            best.offer(validation["mean_iou"], epoch + 1, holder)
    train_seconds = time.time() - started
    if ft:
        require_finetune_steps(optimizer_steps, protocol.protocol_id)

    best.restore(holder)
    if ft:
        save_full_checkpoint(best, writer.run_dir / FULL_CHECKPOINT)
        writer.add_artifact(
            "checkpoint",
            FULL_CHECKPOINT,
            "validation-selected backbone, head and injector weights (full fine-tune)",
        )
    else:
        best.save(writer.run_dir / "best_checkpoint.pt")
        writer.add_artifact(
            "checkpoint",
            "best_checkpoint.pt",
            "validation-selected AEF-only UPerNet head weights"
            if is_aef_only
            else "validation-selected weights",
        )

    metrics, groups = evaluate(test_rows)
    records = to_metric_records(
        metrics, primary_name="mean_iou", direction="maximize", split="test"
    )
    writer.add_metrics(records)
    writer.add_confusion(groups, NUM_CLASSES)
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0
    writer.update_training(
        epochs_completed=epochs,
        optimizer_steps=optimizer_steps,
        wall_time_seconds=time.time() - started,
        peak_gpu_memory_mb=peak,
    )
    writer.update(tags={"peak_gpu_memory_mb": f"{peak:.1f}"})
    writer.update(
        tags={
            "selection": "best_validation_mean_iou",
            "selected_epoch": str(best.epoch),
            "validation_selection_score": f"{best.score:.4f}",
            "optimizer_steps": str(optimizer_steps),
            "train_seconds": f"{train_seconds:.1f}",
            "test_tiles": str(len(test_rows)),
            "validation_tiles": str(len(val_rows)),
            "train_tiles": str(len(train_rows)),
        }
    )
    arm_label = "AEF-only" if is_aef_only else f"{arm}{' full fine-tune' if ft else ''}"
    summary = (
        f"mean_iou={metrics['mean_iou']:.4f} "
        f"foreground={metrics.get('mean_iou_foreground', float('nan')):.4f} "
        f"neiqiu={metrics.get('mean_iou_neiqiu', float('nan')):.4f} "
        f"zhangbei={metrics.get('mean_iou_zhangbei', float('nan')):.4f} "
        f"({arm_label}, {epochs} epochs, best epoch {best.epoch})"
    )
    if limit or eval_limit:
        summary += " [SMOKE]"
    elif stopped_short_of_budget(task_spec.task_id, epochs_completed=epochs):
        summary += " [REDUCED-BUDGET]"
    writer.complete(summary)
    emit(run_id, "train.metrics", summary)
    return 0

#!/usr/bin/env python3
"""T15 (b3 general change) first baseline: frozen LIM Siamese |f2-f1|.

The pre-cut b3 tiles are 512x512 JPEG pairs (A=pre, B=post) with binary
0/1 PNG masks. The model is the T14 change head (shared UPerNet over the
absolute feature difference of the frozen LIM encoder), so this is a direct
re-use of the repo's change-detection architecture on the new data.

This is a standalone diagnostic, not a ledger run: it writes metrics and the
best head to --out. It uses the T15 manifest built by
scripts/build_t15_manifest.py.

``--loss focal_dice`` replaces the class-weighted CE with
Focal(γ=2, α=0.25) + Soft Dice (1:1) for sparse change masks.

With ``--aef-mode real|zero`` the change head gets the same T8-style deep
residual injectors (MLP / FiLM / AdaLN / Gate) conditioned on the scene's 2017
AEF grid; ``zero`` is the constant-input control. ``pair`` conditions the two
Siamese branches with two annual AEF maps (``--aef-root`` for t1 and
``--aef-root-t2`` for t2). ``none`` keeps the image-only B0 baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image
from rasterio.warp import transform as warp_transform
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.arms import AEF_DIM, ConditionInjector, ZeroInjector  # noqa: E402
from lim_worker.mit import load_encoder, mit_huge  # noqa: E402
from lim_worker.t14 import (  # noqa: E402
    ChangeHead,
    Normalisation,
    change_features,
    change_loss,
    change_scores,
    encode,
)

from rs_backbone_eval.evaluation.confusion import ConfusionMatrix  # noqa: E402

TASK = "T15"
CLASSES = 2
AEF_SIZE = 16
AEF_DEEP_LEVELS = (2, 3)
AEF_TILE_RE = re.compile(r"__y(\d+)_x(\d+)$")
# Shared across the train/validation/test datasets in one process: a scene's
# 10 m AEF grid is ~10-20 MB, and the three DataLoaders would otherwise keep
# three copies.
_AEF_GRIDS: dict[tuple[Path, str], np.ndarray] = {}


def tile_offset(sample_id: str) -> tuple[int, int]:
    """``...__y00123_x00456`` -> (row, col) on the raw scene raster."""
    match = AEF_TILE_RE.search(sample_id)
    if match is None:
        raise ValueError(f"{sample_id}: cannot parse tile row/col")
    return int(match.group(1)), int(match.group(2))


class AefGeometry:
    """Map each 512 px b3 tile to a crop of its scene's 10 m AEF grid."""

    def __init__(self, rows: list[dict], aef_root: Path, scenes_path: Path):
        self.aef_root = aef_root
        self.boxes: dict[str, tuple[int, int, int, int]] = {}
        self.exact: dict[str, tuple[float, float, float, float]] = {}
        self.sample_rows: dict[str, np.ndarray] = {}
        self.sample_cols: dict[str, np.ndarray] = {}
        self.meta: dict[str, dict] = {}
        scenes = json.loads(scenes_path.read_text(encoding="utf-8"))
        raw_paths = {
            row["scene"]: scenes_path.parent / row["A"]
            for row in scenes
            if row.get("batch") == "b3"
        }
        transforms: dict[str, tuple] = {}
        for row in rows:
            scene = row["group_id"]
            if scene not in raw_paths:
                raise FileNotFoundError(f"no raw scene path for {scene}")
            if scene not in transforms:
                with rasterio.open(raw_paths[scene]) as image:
                    if image.crs is None:
                        raise ValueError(f"{scene}: raw image has no CRS")
                    transforms[scene] = (image.transform, image.crs)
            if scene not in self.meta:
                key = (self.aef_root, scene)
                with np.load(self.aef_root / f"{scene}.npz") as payload:
                    if key not in _AEF_GRIDS:
                        _AEF_GRIDS[key] = payload["features"].astype(np.float16)
                    fallback = float(payload["cell"])
                    self.meta[scene] = {
                        "crs": str(payload["crs"]),
                        "east0": float(payload["east0"]),
                        "north0": float(payload["north0"]),
                        "cell_x": float(payload["cell_x"])
                        if "cell_x" in payload.files
                        else fallback,
                        "cell_y": float(payload["cell_y"])
                        if "cell_y" in payload.files
                        else fallback,
                    }
            transform, raw_crs = transforms[scene]
            box, exact = self._crop_box(row["sample_id"], scene, transform, raw_crs)
            self.boxes[row["sample_id"]] = box
            self.exact[row["sample_id"]] = exact
            rows_i, cols_i = self._code_indices(row["sample_id"], scene, transform, raw_crs)
            self.sample_rows[row["sample_id"]] = rows_i
            self.sample_cols[row["sample_id"]] = cols_i

    def _crop_box(
        self, sample_id: str, scene: str, transform, raw_crs
    ) -> tuple[tuple[int, int, int, int], tuple[float, float, float, float]]:
        y, x = tile_offset(sample_id)
        corners_x = np.array([x, x + 512, x, x + 512], dtype=np.float64)
        corners_y = np.array([y, y, y + 512, y + 512], dtype=np.float64)
        px = transform * (corners_x, corners_y)
        meta = self.meta[scene]
        east, north = warp_transform(raw_crs, meta["crs"], px[0], px[1])
        col_lo = (float(min(east)) - meta["east0"]) / meta["cell_x"]
        col_hi = (float(max(east)) - meta["east0"]) / meta["cell_x"]
        row_lo = (float(min(north)) - meta["north0"]) / meta["cell_y"]
        row_hi = (float(max(north)) - meta["north0"]) / meta["cell_y"]
        col0 = int(np.floor(col_lo))
        col1 = int(np.ceil(col_hi)) + 1
        row0 = int(np.floor(row_lo))
        row1 = int(np.ceil(row_hi)) + 1
        grid = _AEF_GRIDS[(self.aef_root, scene)]
        height, width = grid.shape[1:]
        row0, row1 = max(0, row0), min(height, row1)
        col0, col1 = max(0, col0), min(width, col1)
        if row1 <= row0 or col1 <= col0:
            raise ValueError(f"{sample_id}: AEF crop is empty")
        return (row0, row1, col0, col1), (row_lo, row_hi, col_lo, col_hi)

    def full_crop(self, sample_id: str) -> np.ndarray:
        """North-up AEF crop at native resolution (for QC/PCA, not the model)."""
        scene = sample_id.split("__", 1)[0]
        grid = _AEF_GRIDS[(self.aef_root, scene)]
        row0, row1, col0, col1 = self.boxes[sample_id]
        return grid[:, row0:row1, col0:col1][:, ::-1, :].astype(np.float32)

    def full_context(
        self, sample_id: str, pad_factor: float = 2.0
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """North-up context crop plus the tile rectangle inside it, in crop cells."""
        scene = sample_id.split("__", 1)[0]
        grid = _AEF_GRIDS[(self.aef_root, scene)]
        row0, row1, col0, col1 = self.boxes[sample_id]
        pad_r = int(round((row1 - row0) * pad_factor))
        pad_c = int(round((col1 - col0) * pad_factor))
        height, width = grid.shape[1:]
        r0, r1 = max(0, row0 - pad_r), min(height, row1 + pad_r)
        c0, c1 = max(0, col0 - pad_c), min(width, col1 + pad_c)
        crop = grid[:, r0:r1, c0:c1][:, ::-1, :].astype(np.float32)
        # The crop is flipped vertically: convert the tile's south-up rows to
        # north-up crop coordinates.
        crop_height = r1 - r0
        top = crop_height - (row1 - r0)
        bottom = crop_height - (row0 - r0)
        return crop, (top, bottom, col0 - c0, col1 - c0)

    def _code_indices(
        self, sample_id: str, scene: str, transform, raw_crs
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project each of the 16x16 tile-subdivision centres independently.

        Output cell (i, j) is the centre of the i-th/j-th equal subdivision of
        the **tile** in image pixel space; that point is mapped through the raw
        image transform and the CRS warp to the AEF grid and the nearest native
        cell is taken. This handles rotated / non-north-up imagery exactly,
        unlike interpolating over the UTM bounding box of the tile corners
        (review 2026-12-15 P1: rotated 15 deg synthetic tile gave 12.9 cell
        error with the bbox interior sampling).
        """
        y, x = tile_offset(sample_id)
        meta = self.meta[scene]
        step = 512.0 / AEF_SIZE
        centres = (np.arange(AEF_SIZE) + 0.5) * step
        cols_px, rows_px = np.meshgrid(x + centres, y + centres)
        east_raw, north_raw = transform * (cols_px.ravel(), rows_px.ravel())
        east, north = warp_transform(raw_crs, meta["crs"], east_raw, north_raw)
        east = np.asarray(east).reshape(AEF_SIZE, AEF_SIZE)
        north = np.asarray(north).reshape(AEF_SIZE, AEF_SIZE)
        col_f = (east - meta["east0"]) / meta["cell_x"]
        row_f = (north - meta["north0"]) / meta["cell_y"]
        grid = _AEF_GRIDS[(self.aef_root, scene)]
        height, width = grid.shape[1:]
        rows = np.clip(np.floor(row_f).astype(int), 0, height - 1)
        cols = np.clip(np.floor(col_f).astype(int), 0, width - 1)
        return rows.astype(np.int32), cols.astype(np.int32)

    def codes(self, sample_id: str, mode: str) -> np.ndarray:
        """Tile-exact ``AEF_SIZE`` x ``AEF_SIZE`` sampling of the grid (north-up).

        Output cell (i, j) is the AEF cell nearest the centre of the i-th/j-th
        equal subdivision of the *tile*, with the tile point projected through
        the real image transform (handles rotation and CRS convergence).
        """
        if mode == "zero":
            return np.zeros((AEF_DIM, AEF_SIZE, AEF_SIZE), dtype=np.float16)
        scene = sample_id.split("__", 1)[0]
        grid = _AEF_GRIDS[(self.aef_root, scene)]
        rows = self.sample_rows[sample_id]
        cols = self.sample_cols[sample_id]
        return grid[:, rows, cols].astype(np.float16)


def rows_by_split(manifest: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["task_id"] != TASK:
            raise ValueError(f"{row['sample_id']}: not a T15 row")
        out[row["split"]].append(row)
    return out


class ChangeTiles(Dataset):
    def __init__(
        self,
        rows: list[dict],
        root: Path,
        *,
        train: bool,
        seed: int = 0,
        aef_root: Path | None = None,
        aef_mode: str = "none",
        scenes_path: Path | None = None,
        aef_root_t2: Path | None = None,
    ):
        self.rows = rows
        self.root = root
        self.train = train
        self.seed = seed
        self.epoch = 0
        self.aef_mode = aef_mode
        self.geometry = None
        self.geometry_t2 = None
        if aef_mode in ("real", "zero", "pair"):
            if aef_root is None or scenes_path is None:
                raise ValueError("AEF arms need --aef-root and --aef-scenes")
            self.geometry = AefGeometry(rows, aef_root, scenes_path)
        if aef_mode == "pair":
            if aef_root_t2 is None:
                raise ValueError("pair AEF needs --aef-root-t2")
            self.geometry_t2 = AefGeometry(rows, aef_root_t2, scenes_path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        a = np.asarray(Image.open(self.root / row["image_paths"][0]).convert("RGB"))
        b = np.asarray(Image.open(self.root / row["image_paths"][1]).convert("RGB"))
        mask = np.asarray(Image.open(self.root / row["label_path"]).convert("L"))
        if self.aef_mode == "pair_zero":
            aef = np.zeros((AEF_DIM, AEF_SIZE, AEF_SIZE), dtype=np.float16)
            aef_t2 = np.zeros((AEF_DIM, AEF_SIZE, AEF_SIZE), dtype=np.float16)
        else:
            aef = (
                None
                if self.geometry is None
                else self.geometry.codes(row["sample_id"], self.aef_mode)
            )
            aef_t2 = (
                None
                if self.geometry_t2 is None
                else self.geometry_t2.codes(row["sample_id"], "real")
            )
        if self.train:
            # Deterministic per (seed, epoch, tile): a wall-clock seed made the
            # same command produce a different baseline on every rerun.
            rng = random.Random(f"{self.seed}-{self.epoch}-{index}")
            if rng.random() < 0.5:
                a, b, mask = a[:, ::-1], b[:, ::-1], mask[:, ::-1]
                if aef is not None:
                    aef = aef[:, :, ::-1]
                if aef_t2 is not None:
                    aef_t2 = aef_t2[:, :, ::-1]
            if rng.random() < 0.5:
                a, b, mask = a[::-1], b[::-1], mask[::-1]
                if aef is not None:
                    aef = aef[:, ::-1, :]
                if aef_t2 is not None:
                    aef_t2 = aef_t2[:, ::-1, :]
            k = rng.randrange(4)
            if k:
                a = np.rot90(a, k)
                b = np.rot90(b, k)
                mask = np.rot90(mask, k)
                if aef is not None:
                    aef = np.rot90(aef, k, axes=(1, 2))
                if aef_t2 is not None:
                    aef_t2 = np.rot90(aef_t2, k, axes=(1, 2))
        sample = {
            "t1": torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))),
            "t2": torch.from_numpy(np.ascontiguousarray(b.transpose(2, 0, 1))),
            "label": torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64))),
            "index": index,
        }
        if aef is not None:
            sample["aef_t1"] = torch.from_numpy(np.ascontiguousarray(aef))
        if aef_t2 is not None:
            sample["aef_t2"] = torch.from_numpy(np.ascontiguousarray(aef_t2))
        return sample


class ChangeHeadAEF(ChangeHead):
    """Change head with a T8-style AEF residual injector on deep levels.

    The AEF prior is static, so it conditions the Siamese feature difference;
    ``mlp`` starts as the identity (last conv zeroed), ``film``/``adaln``/``gate``
    start as the identity by construction. With AEF=0 the arm is B0.
    """

    def __init__(self, inject: str, deep_levels: tuple[int, ...] = AEF_DEEP_LEVELS):
        super().__init__()
        self.inject_mode = inject
        self.deep_levels = deep_levels
        if inject == "mlp":
            self.injectors = torch.nn.ModuleDict(
                {
                    str(level): ZeroInjector(AEF_DIM, self.head.in_channels[level], "mlp")
                    for level in deep_levels
                }
            )
        elif inject in ("gate", "film", "adaln"):
            self.injectors = torch.nn.ModuleDict(
                {
                    str(level): ConditionInjector(AEF_DIM, self.head.in_channels[level], inject)
                    for level in deep_levels
                }
            )
        else:
            raise ValueError(f"unknown inject mode {inject!r}")

    def forward(self, feats1, feats2, aef, output_size=None):
        diff = change_features(feats1, feats2)
        # AEF grids are stored as float16 on disk; the head runs in float32.
        aef = aef.float()
        for level in self.deep_levels:
            if self.inject_mode == "mlp":
                diff[level] = diff[level] + self.injectors[str(level)](aef, diff[level].shape[-2:])
            else:
                diff[level] = diff[level] + self.injectors[str(level)](aef, diff[level])
        return self.head(diff, output_size=output_size)


class ChangeHeadAEFPair(ChangeHead):
    """Two-date AEF: condition the pre/post feature pyramids separately.

    ``aef_t1``/``aef_t2`` come from different annual AEF maps (for the b3 proxy:
    2017 and 2025). Each branch has its own zero-initialised injector; the
    change head still sees only ``|f2 - f1|``, so the temporal AEF difference
    acts through the two conditioned pyramids.
    """

    def __init__(self, inject: str, deep_levels: tuple[int, ...] = AEF_DEEP_LEVELS):
        super().__init__()
        self.inject_mode = inject
        self.deep_levels = deep_levels
        modules = {}
        for prefix in ("t1", "t2"):
            if inject == "mlp":
                modules[prefix] = torch.nn.ModuleDict(
                    {
                        str(level): ZeroInjector(AEF_DIM, self.head.in_channels[level], "mlp")
                        for level in deep_levels
                    }
                )
            elif inject in ("gate", "film", "adaln"):
                modules[prefix] = torch.nn.ModuleDict(
                    {
                        str(level): ConditionInjector(AEF_DIM, self.head.in_channels[level], inject)
                        for level in deep_levels
                    }
                )
            else:
                raise ValueError(f"unknown inject mode {inject!r}")
        self.injectors_t1 = modules["t1"]
        self.injectors_t2 = modules["t2"]

    def forward(self, feats1, feats2, aef_t1, aef_t2, output_size=None):
        # Copy the level lists: this head reassigns conditioned levels in place,
        # and callers may reuse the same frozen pyramid for another model.
        feats1 = list(feats1)
        feats2 = list(feats2)
        aef_t1 = aef_t1.float()
        aef_t2 = aef_t2.float()
        for level in self.deep_levels:
            if self.inject_mode == "mlp":
                feats1[level] = feats1[level] + self.injectors_t1[str(level)](
                    aef_t1, feats1[level].shape[-2:]
                )
                feats2[level] = feats2[level] + self.injectors_t2[str(level)](
                    aef_t2, feats2[level].shape[-2:]
                )
            else:
                feats1[level] = feats1[level] + self.injectors_t1[str(level)](aef_t1, feats1[level])
                feats2[level] = feats2[level] + self.injectors_t2[str(level)](aef_t2, feats2[level])
        return self.head(change_features(feats1, feats2), output_size=output_size)


class ChangeHeadAux(ChangeHead):
    """B0 change head plus an AEF-prediction auxiliary head on the deep diff.

    The aux head is trained to predict the static AEF grid from the change
    feature and is discarded at inference; the change head itself is
    image-only. ``aux_shuffle`` breaks the tile/target pairing as a content
    control without changing the loss or the inference graph.
    """

    def __init__(self, aux_dim: int = AEF_DIM):
        super().__init__()
        # The aux head reads the decoder's fused feature, not the frozen
        # encoder difference; otherwise its loss trains nothing that inference
        # uses (review 2026-12-14 P1).
        self.aux = torch.nn.Conv2d(self.head.classifier.in_channels, aux_dim, 1)

    def forward(self, feats1, feats2, output_size=None, return_aux: bool = False):
        diff = change_features(feats1, feats2)
        if not return_aux:
            return self.head(diff, output_size=output_size)
        logits, fused = self.head.forward_features(diff, output_size=output_size)
        aux = self.aux(fused)
        if aux.shape[-2:] != (AEF_SIZE, AEF_SIZE):
            aux = F.interpolate(aux, size=(AEF_SIZE, AEF_SIZE), mode="bilinear")
        return logits, aux


def focal_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    gamma: float = 2.0,
    alpha: float = 0.25,
    eps: float = 1.0,
) -> torch.Tensor:
    """Focal(γ=2, α=0.25) + Soft Dice, 1:1, for sparse binary change masks."""
    target = target.float()
    # Both terms must use the same two-class foreground probability; using
    # sigmoid for focal and softmax for Dice changes the loss when the same
    # constant is added to both logits (review 2026-12-14 P1).
    prob = torch.softmax(logits, dim=1)[:, 1]
    log_prob = F.log_softmax(logits, dim=1)
    # Background pixels must use -log P(background), not -log P(foreground).
    log_p_t = target * log_prob[:, 1] + (1.0 - target) * log_prob[:, 0]
    p_t = torch.exp(log_p_t)
    ce = -log_p_t
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    focal = alpha_t * (1.0 - p_t).pow(gamma) * ce
    intersection = (prob * target).sum()
    dice = 1.0 - (2.0 * intersection + eps) / (prob.sum() + target.sum() + eps)
    return focal.mean() + dice


@torch.no_grad()
def score(
    encoder,
    head,
    norm,
    rows,
    root,
    batch: int,
    workers: int,
    *,
    aef_root: Path | None = None,
    aef_mode: str = "none",
    scenes_path: Path | None = None,
    aef_root_t2: Path | None = None,
    aux_aef: bool = False,
) -> dict:
    # Validation and test must run with dropout off.  Leaving the head in train
    # mode made two scores of the same weights disagree (review 2026-12-12 P1).
    head.eval()
    dataset_mode = "real" if aux_aef else aef_mode
    loader = DataLoader(
        ChangeTiles(
            rows,
            root,
            train=False,
            aef_root=aef_root,
            aef_mode=dataset_mode,
            scenes_path=scenes_path,
            aef_root_t2=aef_root_t2,
        ),
        batch_size=batch,
        num_workers=workers,
    )
    matrix = ConfusionMatrix(CLASSES)
    for batch_data in loader:
        t1 = batch_data["t1"]
        t2 = batch_data["t2"]
        feats1 = encode(encoder, t1, norm)
        feats2 = encode(encoder, t2, norm)
        if aux_aef or aef_mode == "none":
            logits = head(feats1, feats2, output_size=(512, 512))
        elif aef_mode in ("pair", "pair_zero"):
            logits = head(
                feats1,
                feats2,
                batch_data["aef_t1"].to(feats1[0].device),
                batch_data["aef_t2"].to(feats1[0].device),
                output_size=(512, 512),
            )
        else:
            logits = head(
                feats1,
                feats2,
                batch_data["aef_t1"].to(feats1[0].device),
                output_size=(512, 512),
            )
        pred = logits.argmax(dim=1).cpu().numpy()
        truth = batch_data["label"].numpy()
        matrix.update(truth, pred)
    return change_scores(matrix)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/geodata/cd_dataset"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path(os.environ.get("LIM_CHECKPOINT", ""))
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--change-weight", type=float, default=8.0)
    parser.add_argument("--loss", choices=("ce", "focal_dice"), default="ce")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--aef-root", type=Path, default=None)
    parser.add_argument("--aef-root-t2", type=Path, default=None)
    parser.add_argument(
        "--aef-mode",
        choices=("none", "real", "zero", "pair", "pair_zero"),
        default="none",
    )
    parser.add_argument("--inject", choices=("mlp", "film", "adaln", "gate"), default="mlp")
    parser.add_argument("--aux-aef", action="store_true")
    parser.add_argument("--aux-weight", type=float, default=0.1)
    parser.add_argument("--aux-shuffle", action="store_true")
    parser.add_argument(
        "--aef-scenes", type=Path, default=Path("/geodata/cd_dataset/raw/scenes.json")
    )
    args = parser.parse_args()
    if args.aef_mode in ("real", "zero", "pair") and args.aef_root is None:
        parser.error("--aef-mode real/zero/pair needs --aef-root")
    if args.aef_mode == "pair" and args.aef_root_t2 is None:
        parser.error("--aef-mode pair needs --aef-root-t2")
    if args.aux_aef and args.aef_root is None:
        parser.error("--aux-aef needs --aef-root")
    if args.aux_aef and args.aef_mode != "none":
        parser.error("--aux-aef is image-only; do not combine it with --aef-mode")
    if args.aux_shuffle and not args.aux_aef:
        parser.error("--aux-shuffle needs --aux-aef")

    def task_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if args.loss == "focal_dice":
            return focal_dice_loss(logits, target, gamma=args.focal_gamma, alpha=args.focal_alpha)
        return change_loss(logits, target, None, args.change_weight)

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"LIM checkpoint not found: {args.checkpoint}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    splits = rows_by_split(args.manifest)
    for name in ("train", "validation", "test"):
        if not splits[name]:
            raise ValueError(f"manifest has no {name} rows")
        if args.limit:
            splits[name] = splits[name][: args.limit]

    device = args.device
    encoder = mit_huge(in_chans=3)
    counts = load_encoder(args.checkpoint, encoder)
    if counts["missing"] or counts["unexpected"]:
        raise RuntimeError(f"LIM encoder did not load cleanly: {counts}")
    encoder = encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    dtype = torch.float16 if device == "cuda" else torch.float32
    if device == "cuda":
        encoder = encoder.half()
    norm = Normalisation(device, dtype)

    if args.aux_aef:
        head = ChangeHeadAux().to(device)
    elif args.aef_mode == "none":
        head = ChangeHead().to(device)
    elif args.aef_mode in ("pair", "pair_zero"):
        head = ChangeHeadAEFPair(args.inject).to(device)
    else:
        head = ChangeHeadAEF(args.inject).to(device)
    dataset_mode = "real" if args.aux_aef else args.aef_mode
    train_set = ChangeTiles(
        splits["train"],
        args.data_root,
        train=True,
        seed=args.seed,
        aef_root=args.aef_root,
        aef_mode=dataset_mode,
        scenes_path=args.aef_scenes,
        aef_root_t2=args.aef_root_t2,
    )
    loader = DataLoader(
        train_set,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    best = {"change_f1": -1.0, "epoch": 0, "val": None}
    started = time.time()
    for epoch in range(args.epochs):
        head.train()
        train_set.epoch = epoch
        total = 0.0
        for batch_data in loader:
            t1 = batch_data["t1"]
            t2 = batch_data["t2"]
            target = batch_data["label"].to(device)
            feats1 = encode(encoder, t1, norm)
            feats2 = encode(encoder, t2, norm)
            if args.aux_aef:
                logits, aux = head(feats1, feats2, output_size=(512, 512), return_aux=True)
                aux_target = batch_data["aef_t1"].to(device).float()
                if args.aux_shuffle:
                    aux_target = aux_target[torch.randperm(aux_target.shape[0], device=device)]
                loss = task_loss(logits, target)
                loss = loss + args.aux_weight * F.mse_loss(aux, aux_target)
            elif args.aef_mode == "none":
                logits = head(feats1, feats2, output_size=(512, 512))
                loss = task_loss(logits, target)
            elif args.aef_mode in ("pair", "pair_zero"):
                logits = head(
                    feats1,
                    feats2,
                    batch_data["aef_t1"].to(device),
                    batch_data["aef_t2"].to(device),
                    output_size=(512, 512),
                )
                loss = task_loss(logits, target)
            else:
                logits = head(
                    feats1,
                    feats2,
                    batch_data["aef_t1"].to(device),
                    output_size=(512, 512),
                )
                loss = task_loss(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
        val = score(
            encoder,
            head,
            norm,
            splits["validation"],
            args.data_root,
            args.batch,
            args.workers,
            aef_root=args.aef_root,
            aef_mode=args.aef_mode,
            scenes_path=args.aef_scenes,
            aef_root_t2=args.aef_root_t2,
            aux_aef=args.aux_aef,
        )
        print(
            f"epoch {epoch + 1}: loss {total / max(len(loader), 1):.4f} "
            f"val change_f1 {val['change_f1']:.4f} iou {val['change_iou']:.4f}",
            flush=True,
        )
        if val["change_f1"] > best["change_f1"]:
            best = {"change_f1": val["change_f1"], "epoch": epoch + 1, "val": val}
            torch.save(
                {"epoch": epoch + 1, "head": head.state_dict(), "val": val},
                args.out.with_suffix(".pt"),
            )

    # The protocol selects the validation-best head.  The old code saved it but
    # then scored the test split with the last epoch's (unselected) weights, so
    # best_epoch and the delivered checkpoint disagreed with the test score
    # (review 2026-12-12 P1).
    best_path = args.out.with_suffix(".pt")
    if not best_path.is_file():
        raise RuntimeError("training produced no validation-best checkpoint")
    selected = torch.load(best_path, map_location=device, weights_only=True)
    head.load_state_dict(selected["head"])
    test = score(
        encoder,
        head,
        norm,
        splits["test"],
        args.data_root,
        args.batch,
        args.workers,
        aef_root=args.aef_root,
        aef_mode=args.aef_mode,
        scenes_path=args.aef_scenes,
        aef_root_t2=args.aef_root_t2,
        aux_aef=args.aux_aef,
    )
    result = {
        "task": TASK,
        "manifest": str(args.manifest),
        "checkpoint": str(args.checkpoint),
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "change_weight": args.change_weight,
        "loss": args.loss,
        "focal_gamma": args.focal_gamma if args.loss == "focal_dice" else None,
        "focal_alpha": args.focal_alpha if args.loss == "focal_dice" else None,
        "seed": args.seed,
        "aef_mode": args.aef_mode,
        "inject": args.inject if args.aef_mode != "none" else None,
        "aef_root": str(args.aef_root) if args.aef_root is not None else None,
        "aef_root_t2": str(args.aef_root_t2) if args.aef_root_t2 is not None else None,
        "aux_aef": args.aux_aef,
        "aux_weight": args.aux_weight if args.aux_aef else None,
        "aux_shuffle": args.aux_shuffle,
        "train_tiles": len(splits["train"]),
        "val_tiles": len(splits["validation"]),
        "test_tiles": len(splits["test"]),
        "best_epoch": best["epoch"],
        "best_val": best["val"],
        "test_weights": "validation_best",
        "test": test,
        "seconds": round(time.time() - started, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

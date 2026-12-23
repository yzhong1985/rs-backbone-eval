#!/usr/bin/env python3
"""T16 AEF 2024 alignment QC: class-association shift test + visual panels.

For a deterministic sample of T16 tiles this script:

1. decodes the 64x64 int8 AEF grids (10 m cells at 16 px per cell in the 1024
   tile) and fits a global 3-component PCA used only for visualisation;
2. tests spatial registration quantitatively: each 16x16 px cell is assigned
   its majority land-cover class (0 background / 1 tree / 2 shrub), and the
   mean per-feature class-association eta^2 of the decoded AEF vectors is
   computed at the aligned grid, at grid shifts of +/-1..3 cells and under the
   8 dihedral orientations.  A correct registration should put the maximum at
   shift (0, 0) / identity orientation (or be statistically indistinguishable
   from it);
3. correlates AEF PC1 edge strength with image-luminance edge strength at the
   same shifts as an image-side alignment signal;
4. writes per-region contact sheets (RGB / label / AEF PCA / 50-50 blend),
   seam mosaics of horizontally adjacent tiles, and 16 px cell-grid zooms for
   human visual inspection.

Run in the LIM worker environment (needs Pillow + rasterio)::

    workers/lim/.venv/bin/python scripts/t16_aef_align_qc.py \\
        --out /geodata/rs-eval/reports/t16_aef2024_align_qc
"""

from __future__ import annotations

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont

AEF_DIM = 64
AEF_SIZE = 64
TILE = 1024
CELL = TILE // AEF_SIZE
NUM_CLASSES = 3
NODATA = -128
LABEL_COLORS = np.array([[22, 24, 28], [46, 160, 70], [232, 150, 40]], dtype=np.uint8)
PANEL = 384
HEADER = 18

FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


@lru_cache(maxsize=8)
def _font(size: int = 14) -> ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


DEFAULT_DATA_ROOT = Path("/geodata/rs-eval/data")
DEFAULT_MANIFEST = Path(
    "/geodata/rs-eval/data/manifests/T16/"
    "4f57240654542020051eb4254a6fe4e426e9e45f6f15b55c2fe69bda46fc51ed.jsonl"
)


def load_rows(manifest: Path) -> list[dict]:
    rows = []
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("task_id") == "T16":
                    rows.append(row)
    if not rows:
        raise SystemExit(f"no T16 rows in {manifest}")
    return rows


def read_image(data_root: Path, row: dict) -> np.ndarray:
    with rasterio.open(data_root / row["image_paths"][0]) as src:
        return src.read()


def read_label(data_root: Path, row: dict) -> np.ndarray:
    with Image.open(data_root / row["label_path"]) as image:
        return np.asarray(image).astype(np.int64)


def read_aef(data_root: Path, row: dict, year: int) -> np.ndarray:
    path = data_root / "derived" / f"t16-aef{year}" / f"{row['sample_id']}.npz"
    with np.load(path) as payload:
        codes = payload["codes"].astype(np.int8, copy=False)
    if codes.shape != (AEF_DIM, AEF_SIZE, AEF_SIZE):
        raise ValueError(f"{path}: unexpected AEF shape {codes.shape}")
    return codes


def decode_aef(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``[64,64,64]`` int8 codes -> float features ``[64,64,64]`` + valid mask."""
    valid = (codes != NODATA).all(axis=0)
    q = codes.astype(np.float32)
    features = np.sign(q) * (np.abs(q) / 127.5) ** 2
    features[:, ~valid] = 0.0
    return features.astype(np.float32), valid


def cell_majority(labels: np.ndarray) -> np.ndarray:
    """Majority class per 16x16 px cell, ``(64, 64)`` int."""
    flat = labels.reshape(AEF_SIZE, CELL, AEF_SIZE, CELL).transpose(0, 2, 1, 3)
    counts = np.stack([(flat == c).reshape(AEF_SIZE, AEF_SIZE, -1).sum(axis=2) for c in range(3)])
    return counts.argmax(axis=0)


def fit_pca(tiles: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Global PCA on cell embeddings; returns mean, components[3,64], lo[3], hi[3]."""
    flat = np.concatenate([t.reshape(AEF_DIM, -1).T for t in tiles], axis=0)
    mean = flat.mean(axis=0)
    centered = flat - mean
    cov = centered.T @ centered / max(1, len(centered) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1][:3]
    components = eigenvectors[:, order].T.astype(np.float32)
    # deterministic sign: largest-magnitude weight is positive
    for i in range(3):
        pivot = int(np.argmax(np.abs(components[i])))
        if components[i, pivot] < 0:
            components[i] = -components[i]
    proj = centered @ components.T
    lo = np.percentile(proj, 2, axis=0).astype(np.float32)
    hi = np.percentile(proj, 98, axis=0).astype(np.float32)
    return mean.astype(np.float32), components, lo, hi


def pca_rgb(
    features: np.ndarray, mean: np.ndarray, components: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> np.ndarray:
    """``[64,64,64]`` features -> ``[64,64,3]`` uint8 visual (PCA clipped)."""
    proj = (features.reshape(AEF_DIM, -1).T - mean) @ components.T
    scaled = (proj - lo) / np.maximum(hi - lo, 1e-6)
    scaled = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    return scaled.reshape(AEF_SIZE, AEF_SIZE, 3)


def eta_squared(features: np.ndarray, cell_cls: np.ndarray) -> float:
    """Mean per-feature between-class variance share of cell-majority classes."""
    x = features.reshape(AEF_DIM, -1).T  # [cells, 64]
    labels = cell_cls.reshape(-1)
    total = ((x - x.mean(axis=0)) ** 2).sum(axis=0)
    between = np.zeros(AEF_DIM, dtype=np.float64)
    for c in range(NUM_CLASSES):
        mask = labels == c
        if not mask.any():
            continue
        diff = x[mask].mean(axis=0) - x.mean(axis=0)
        between += mask.sum() * diff**2
    usable = total > 1e-8
    if not usable.any():
        return float("nan")
    ratio = np.where(usable, between / np.maximum(total, 1e-12), np.nan)
    return float(np.nanmean(ratio))


def _crop(a: np.ndarray, dy: int, dx: int) -> tuple[np.ndarray, np.ndarray]:
    """Overlap slices for comparing ``a[r+dy, c+dx]`` with ``b[r, c]``."""
    y0, y1 = max(0, -dy), min(AEF_SIZE, AEF_SIZE - dy)
    x0, x1 = max(0, -dx), min(AEF_SIZE, AEF_SIZE - dx)
    return (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx)), (slice(y0, y1), slice(x0, x1))


def score_alignment(
    features: np.ndarray, cell_cls: np.ndarray, shifts: range, *, input_is_hwc: bool = False
) -> dict:
    """Best shift / orientation of an AEF feature grid against cell classes.

    ``features`` is ``[64 dims, 64, 64]`` (or ``[64, 64, dims]`` when
    ``input_is_hwc``).  Retained ``best`` records the winning dihedral
    orientation and shift; the identity entry at (0, 0) is reported alongside.
    """
    grid = np.moveaxis(features, -1, 0) if input_is_hwc else features
    aligned = float(eta_squared(grid, cell_cls))
    best_shift = (0, 0)
    best_shift_score = aligned
    shift_scores = {}
    for dy in shifts:
        for dx in shifts:
            src, dst = _crop(grid, dy, dx)
            f = grid[(slice(None),) + src]
            c = cell_cls[dst]
            score = float(eta_squared(f, c))
            shift_scores[(dy, dx)] = score
            if score > best_shift_score:
                best_shift, best_shift_score = (dy, dx), score
    orientation_names = [
        "id",
        "rot90",
        "rot180",
        "rot270",
        "fliplr",
        "flipud",
        "transpose",
        "antitranspose",
    ]
    best_orientation = "id"
    best_orientation_score = aligned
    for k in range(4):
        rot = np.rot90(grid, k, axes=(1, 2)) if grid.ndim == 3 else grid
        for flip_name, candidate in (("", rot), ("flip", np.flip(rot, axis=2))):
            name = (
                orientation_names[k]
                if not flip_name
                else ("fliplr" if k == 0 else f"rot{90 * k}flip")
            )
            src, dst = _crop(candidate, 0, 0)
            score = float(eta_squared(candidate[(slice(None),) + src], cell_cls[dst]))
            if score > best_orientation_score:
                best_orientation, best_orientation_score = name, score
    return {
        "aligned": aligned,
        "best_shift": list(best_shift),
        "best_shift_score": best_shift_score,
        "best_orientation": best_orientation,
        "best_orientation_score": best_orientation_score,
        "shift_scores": {f"{dy},{dx}": round(s, 5) for (dy, dx), s in shift_scores.items()},
    }


def edge_correlation(
    features: np.ndarray, gray64: np.ndarray, shifts: range
) -> tuple[float, tuple[int, int], float]:
    """Pearson r of AEF PC1 and image luminance gradient magnitudes vs shift."""
    pc1 = features[0].astype(np.float64)
    gy, gx = np.gradient(pc1)
    aef_edge = np.hypot(gy, gx)
    gy, gx = np.gradient(gray64.astype(np.float64))
    img_edge = np.hypot(gy, gx)
    aef_edge = aef_edge - aef_edge.mean()
    img_edge = img_edge - img_edge.mean()
    aligned = float(np.corrcoef(aef_edge.ravel(), img_edge.ravel())[0, 1])
    best = (0, 0)
    best_score = aligned
    for dy in shifts:
        for dx in shifts:
            src, dst = _crop(aef_edge, dy, dx)
            a = aef_edge[src].ravel()
            b = img_edge[dst].ravel()
            if a.std() < 1e-9 or b.std() < 1e-9:
                continue
            score = float(np.corrcoef(a, b)[0, 1])
            if score > best_score:
                best, best_score = (dy, dx), score
    return aligned, best, best_score


def cell_targets(image: np.ndarray) -> np.ndarray:
    """Per-cell image descriptors ``[4096, 4]``: mean R/G/B + luminance std."""
    rgb = image[:3].astype(np.float32)
    mean = rgb.reshape(3, AEF_SIZE, CELL, AEF_SIZE, CELL).mean(axis=(2, 4))
    lum = rgb.mean(axis=0)
    std = lum.reshape(AEF_SIZE, CELL, AEF_SIZE, CELL).std(axis=(1, 3))
    return np.concatenate([mean, std[None]], axis=0).reshape(4, -1).T.astype(np.float64)


def _fit_ridge(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    eye = np.eye(x.shape[1])
    eye[-1, -1] = 0.0  # bias column is not penalised
    return np.linalg.solve(x.T @ x + lam * eye, x.T @ y)


def _r2(pred: np.ndarray, truth: np.ndarray) -> float:
    ss_res = ((truth - pred) ** 2).sum(axis=0)
    ss_tot = ((truth - truth.mean(axis=0)) ** 2).sum(axis=0)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-9)
    return float(np.mean(r2[:3]))  # image-mean channels; std is reported separately


def regression_alignment(tiles: dict[str, dict], shifts: range) -> tuple[dict[str, dict], dict]:
    """Within-tile block-split ridge R^2: predict 16x16 cell image colour from AEF.

    AEF embeddings describe the same surface as the RGB tile; with a correct
    registration an aligned model (trained on even 8x8-cell blocks, evaluated
    on interior odd blocks) should peak at shift (0, 0) and identity
    orientation.  Shifting a feature grid by 1-3 cells (16-48 px) moves its
    edges off the imagery and lowers held-out R^2.
    """
    row_idx, col_idx = np.mgrid[0:AEF_SIZE, 0:AEF_SIZE]
    block_parity = ((row_idx // 8) + (col_idx // 8)) % 2
    train_mask = block_parity == 0
    interior = (row_idx >= 3) & (row_idx < AEF_SIZE - 3) & (col_idx >= 3) & (col_idx < AEF_SIZE - 3)
    test_mask = (block_parity == 1) & interior
    per_tile: dict[str, dict] = {}
    for name in sorted(tiles):
        feats = tiles[name]["features"].reshape(AEF_DIM, -1).T.astype(np.float64)
        targets = cell_targets(tiles[name]["image"])
        train_mask_flat = train_mask.reshape(-1)
        mu = feats[train_mask_flat].mean(axis=0)
        sigma = feats[train_mask_flat].std(axis=0) + 1e-6
        x = (feats - mu) / sigma
        x_train = np.concatenate(
            [x[train_mask_flat], np.ones((int(train_mask_flat.sum()), 1))], axis=1
        )
        eye = np.eye(AEF_DIM + 1)
        eye[-1, -1] = 0.0
        w = np.linalg.solve(x_train.T @ x_train + eye, x_train.T @ targets[train_mask_flat])

        def predict(feature_grid: np.ndarray, w: np.ndarray = w) -> np.ndarray:
            aug = np.concatenate([feature_grid, np.ones((*feature_grid.shape[:2], 1))], axis=2)
            selected = aug[test_mask]
            return selected @ w

        grid = x.reshape(AEF_SIZE, AEF_SIZE, -1)
        target = targets.reshape(AEF_SIZE, AEF_SIZE, -1)
        y_test = target[test_mask]
        aligned_r2 = _r2(predict(grid), y_test)
        best_shift, best_shift_r2 = (0, 0), aligned_r2
        for dy in shifts:
            for dx in shifts:
                src, dst = _crop(grid[..., 0], dy, dx)
                # map the fixed interior-odd test cells into the shifted source grid
                dst_ok = test_mask[dst]
                if not dst_ok.any():
                    continue
                src_cells = grid[src][dst_ok]
                aug = np.concatenate([src_cells, np.ones((len(src_cells), 1))], axis=1)
                score = _r2(aug @ w, target[dst][dst_ok])
                if score > best_shift_r2:
                    best_shift, best_shift_r2 = (dy, dx), score
        best_orientation, best_orientation_r2 = "id", aligned_r2
        for k in range(4):
            rotated = np.rot90(grid, k, axes=(0, 1))
            for flip in (False, True):
                cand = np.flip(rotated, axis=1) if flip else rotated
                score = _r2(predict(cand), y_test)
                if score > best_orientation_r2:
                    label = (
                        "id" if (k == 0 and not flip) else f"rot{90 * k}" + ("flip" if flip else "")
                    )
                    best_orientation, best_orientation_r2 = label, score
        per_tile[name] = {
            "rgb_r2_aligned": round(aligned_r2, 4),
            "rgb_r2_best_shift": list(best_shift),
            "rgb_r2_best_shift_score": round(best_shift_r2, 4),
            "rgb_r2_best_orientation": best_orientation,
            "rgb_r2_best_orientation_score": round(best_orientation_r2, 4),
        }
    summary = {
        "rgb_r2_aligned_mean": round(
            float(np.mean([p["rgb_r2_aligned"] for p in per_tile.values()])), 4
        ),
        "rgb_r2_best_shift_zero_count": sum(
            1 for p in per_tile.values() if p["rgb_r2_best_shift"] == [0, 0]
        ),
        "rgb_r2_best_orientation_identity_count": sum(
            1 for p in per_tile.values() if p["rgb_r2_best_orientation"] == "id"
        ),
        "rgb_r2_best_shift_gain_mean": round(
            float(
                np.mean(
                    [p["rgb_r2_best_shift_score"] - p["rgb_r2_aligned"] for p in per_tile.values()]
                )
            ),
            4,
        ),
    }
    return per_tile, summary


def colorize_label(label: np.ndarray) -> np.ndarray:
    return LABEL_COLORS[np.clip(label, 0, NUM_CLASSES - 1)]


def pca_rgb_codes(codes: np.ndarray) -> np.ndarray:
    """Raw-code PCA visual, same recipe as ``scripts/t8_aef_visual_qc.py``.

    Raw int8 codes are centred per band, the top-3 spatial components are
    stretched with 2/98 percentiles.  For a single tile this is the T8 visual;
    a seam mosaic must pass the horizontally concatenated pair as one array
    so both tiles share the PCA basis and colour stretch (review P2
    2026-12-23).  This is a visualisation only; the quantitative checks use
    the decoded float features.
    """
    bands, h, w = codes.shape
    x = codes.reshape(bands, -1).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    u, _, _ = np.linalg.svd(x, full_matrices=False)
    comps = (u[:, :3].T @ x).reshape(3, h, w)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for k in range(3):
        lo, hi = np.percentile(comps[k], [2, 98])
        rgb[..., k] = np.clip((comps[k] - lo) / max(hi - lo, 1e-6), 0, 1)
    return (rgb * 255).astype(np.uint8)


def to_panel(array: np.ndarray, size: int = PANEL, resample=Image.BILINEAR) -> Image.Image:
    return Image.fromarray(array).resize((size, size), resample)


COLUMN_TITLES = (
    "1. RGB 影像",
    "2. 标签：黑=背景 绿=乔木 橙=灌木",
    "3. AEF 2024 PCA（单瓦片，同 T8 法）",
    "4. RGB + AEF PCA 50/50 叠加",
)


def contact_sheet(
    entries: list[dict],
    title: str,
    *,
    panel_size: int = PANEL,
) -> Image.Image:
    cols = 4
    title_h, col_h, cap_h = 24, 22, 18
    row_h = cap_h + panel_size
    width = panel_size * cols
    top = title_h + col_h
    sheet = Image.new("RGB", (width, top + row_h * len(entries)), (12, 12, 14))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 4), title, fill=(255, 255, 255), font=_font(16))
    for col, label in enumerate(COLUMN_TITLES):
        draw.text((col * panel_size + 6, title_h + 4), label, fill=(255, 235, 150), font=_font(13))
    for i, entry in enumerate(entries):
        y = top + i * row_h
        draw.text((6, y + 2), entry["caption"], fill=(220, 220, 220), font=_font(12))
        panels = [
            entry["rgb_panel"],
            entry["label_panel"],
            entry["aef_panel"],
            entry["blend_panel"],
        ]
        for j, panel in enumerate(panels):
            if panel.size != (panel_size, panel_size):
                panel = panel.resize((panel_size, panel_size), Image.BILINEAR)
            sheet.paste(panel, (j * panel_size, y + cap_h))
    return sheet


def tile_panels(
    image: np.ndarray,
    label: np.ndarray,
    aef_rgb64: np.ndarray,
    *,
    zoom: bool = False,
    panel_size: int = PANEL,
) -> dict:
    rgb = np.ascontiguousarray(np.transpose(image[:3], (1, 2, 0)))
    label_rgb = colorize_label(label)
    aef_up = np.asarray(
        Image.fromarray(aef_rgb64).resize((TILE, TILE), Image.NEAREST), dtype=np.uint8
    )
    blend = ((rgb.astype(np.uint16) + aef_up.astype(np.uint16)) // 2).astype(np.uint8)
    out = {
        "rgb_panel": to_panel(rgb, panel_size),
        "label_panel": to_panel(label_rgb, panel_size),
        "aef_panel": to_panel(aef_up, panel_size, resample=Image.NEAREST),
        "blend_panel": to_panel(blend, panel_size),
    }
    if zoom:
        # Side-by-side zoom: 256 px (16 cells) crop at 2x with 16 px AEF cell grid.
        cy, cx = TILE // 2 - 128, TILE // 2 - 128
        grid = CELL * 2  # 32 px in the 2x zoom
        z_rgb = Image.fromarray(rgb[cy : cy + 256, cx : cx + 256]).resize((512, 512), Image.NEAREST)
        aef_crop = aef_rgb64[cy // CELL : cy // CELL + 16, cx // CELL : cx // CELL + 16]
        z_aef = Image.fromarray(aef_crop).resize((512, 512), Image.NEAREST)
        for img in (z_rgb, z_aef):
            d = ImageDraw.Draw(img)
            for g in range(0, 512, grid):
                d.line([(g, 0), (g, 511)], fill=(255, 255, 0), width=1)
                d.line([(0, g), (511, g)], fill=(255, 255, 0), width=1)
        zoom = Image.new("RGB", (1024, 512 + 24), (12, 12, 14))
        zd = ImageDraw.Draw(zoom)
        zd.text(
            (6, 4), "左：RGB 影像 + 16 px AEF 网格（黄线）", fill=(255, 235, 150), font=_font(14)
        )
        zd.text((518, 4), "右：AEF 2024 PCA（同格网）", fill=(255, 235, 150), font=_font(14))
        zoom.paste(z_rgb, (0, 24))
        zoom.paste(z_aef, (512, 24))
        out["zoom_grid"] = zoom
    return out


def find_adjacent_pair(rows: list[dict], region: str) -> tuple[dict, dict] | None:
    """Horizontally adjacent tiles on the 1024 lattice inside one spatial block."""
    region_rows = [r for r in rows if r["sample_id"].startswith(region + "_")]
    by_sw = {}
    for row in region_rows:
        west = round(row["transform"][2], 8)
        north = round(row["transform"][5], 8)
        by_sw[(west, north)] = row
    for row in sorted(region_rows, key=lambda r: r["sample_id"]):
        north = round(row["transform"][5], 8)
        east = round(row["transform"][2] + row["transform"][0] * TILE, 8)
        neighbor = by_sw.get((east, north))
        if neighbor is not None and neighbor["group_id"] == row["group_id"]:
            return row, neighbor
    return None


def mosaic_panel(
    pair: tuple[dict, dict],
    data_root: Path,
    year: int,
) -> tuple[Image.Image, dict]:
    left, right = pair
    imgs = [read_image(data_root, left), read_image(data_root, right)]
    labels = [read_label(data_root, left), read_label(data_root, right)]
    rgb = np.concatenate([imgs[0][:3], imgs[1][:3]], axis=2)
    label = np.concatenate(labels, axis=1)
    # Fit PCA and the 2/98 stretch ONCE on the two-tile mosaic: per-tile fits
    # paint the same 64-d boundary vector two different colours and create a
    # fake seam (review P2 2026-12-23).
    codes_mosaic = np.concatenate([read_aef(data_root, row, year) for row in pair], axis=2)
    aef_rgb = pca_rgb_codes(codes_mosaic)  # [64, 128, 3]
    rgb_m = np.transpose(rgb, (1, 2, 0))
    aef_up = np.asarray(Image.fromarray(aef_rgb).resize((TILE * 2, TILE), Image.NEAREST))
    blend = ((rgb_m.astype(np.uint16) + aef_up.astype(np.uint16)) // 2).astype(np.uint8)
    label_rgb = colorize_label(label)
    pw, ph = 512, 256  # 2:1 aspect, four panels in ONE horizontal row
    panels = []
    for arr in (rgb_m, label_rgb, aef_up, blend):
        panels.append(Image.fromarray(arr).resize((pw, ph), Image.BILINEAR))
    title_h, col_h = 32, 20
    sheet = Image.new("RGB", (pw * 4, title_h + col_h + ph), (12, 12, 14))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (6, 4),
        f"水平拼接缝检查：左 {left['sample_id']} | 右 {right['sample_id']}（每格正中是两块接缝）",
        fill=(255, 255, 255),
        font=_font(15),
    )
    titles = (
        "1. RGB 影像",
        "2. 标签",
        "3. AEF 2024 PCA（单瓦片原始码）",
        "4. RGB + AEF PCA 50/50 叠加",
    )
    for col, label_text in enumerate(titles):
        draw.text((col * pw + 6, title_h + 3), label_text, fill=(255, 235, 150), font=_font(14))
    for i, panel in enumerate(panels):
        sheet.paste(panel, (i * pw, title_h + col_h))
    info = {
        "left": left["sample_id"],
        "right": right["sample_id"],
        "left_west": left["transform"][2],
        "right_west": right["transform"][2],
        "right_east": right["transform"][2] + right["transform"][0] * TILE,
    }
    return sheet, info


def pick_samples(rows: list[dict], data_root: Path, region: str, n: int, seed: int) -> list[dict]:
    candidates = sorted(
        [r for r in rows if r["sample_id"].startswith(region + "_")],
        key=lambda r: r["sample_id"],
    )
    rng = random.Random(seed)
    rng.shuffle(candidates)
    picked: list[dict] = []
    for row in candidates:
        label = read_label(data_root, row)
        fg = float(((label == 1) | (label == 2)).mean())
        if not (0.05 <= fg <= 0.6):
            continue
        row = dict(row)
        row["_fg_fraction"] = fg
        picked.append(row)
        if len(picked) >= n:
            break
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument(
        "--out", type=Path, default=Path("/geodata/rs-eval/reports/t16_aef2024_align_qc")
    )
    parser.add_argument("--per-region", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--shifts", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.manifest)
    regions = ["neiqiu", "zhangbei"]
    selected: dict[str, list[dict]] = {}
    for region in regions:
        selected[region] = pick_samples(rows, args.data_root, region, args.per_region, args.seed)
    all_rows = [row for region in regions for row in selected[region]]

    loaded: dict[str, dict] = {}
    all_features: list[np.ndarray] = []
    for row in all_rows:
        codes = read_aef(args.data_root, row, args.year)
        feats, valid = decode_aef(codes)
        if not valid.all():
            raise RuntimeError(
                f"{row['sample_id']}: {int((~valid).sum())} cells without all 64 bands"
            )
        image = read_image(args.data_root, row)
        label = read_label(args.data_root, row)
        loaded[row["sample_id"]] = {
            "row": row,
            "image": image,
            "label": label,
            "features": feats,
            "codes": codes,
        }
        all_features.append(feats)
    mean, components, lo, hi = fit_pca(all_features)
    print("PCA explained ranges ready; sample tiles:", len(all_rows), flush=True)
    rgb_r2, rgb_r2_summary = regression_alignment(loaded, range(-args.shifts, args.shifts + 1))
    print("rgb regression alignment:", rgb_r2_summary, flush=True)

    shifts = range(-args.shifts, args.shifts + 1)
    summary: dict = {
        "task_id": "T16",
        "year": args.year,
        "aef_source": str(args.data_root / "derived" / f"t16-aef{args.year}"),
        "manifest": str(args.manifest),
        "per_region": args.per_region,
        "shifts_cells": args.shifts,
        "visual_columns": list(COLUMN_TITLES),
        "visual_pca": "per-tile raw int8 code PCA (same recipe as T8 visual QC)",
        "tiles": [],
        "regions": {},
    }
    for region in regions:
        entries = []
        for row in selected[region]:
            entry = loaded[row["sample_id"]]
            feats = entry["features"]
            label = entry["label"]
            cell_cls = cell_majority(label)
            alignment = score_alignment(feats, cell_cls, shifts)
            rgb64 = np.asarray(
                Image.fromarray(np.transpose(entry["image"][:3], (1, 2, 0))).resize(
                    (AEF_SIZE, AEF_SIZE), Image.BILINEAR
                )
            )
            gray64 = rgb64.astype(np.float32).mean(axis=2)
            aef_rgb64 = pca_rgb_codes(entry["codes"])
            pc1 = (feats.reshape(AEF_DIM, -1).T - mean) @ components.T
            pc1_img = pc1[:, 0].reshape(AEF_SIZE, AEF_SIZE)
            corr0, best_shift, best_corr = edge_correlation(pc1_img[None], gray64, shifts)
            is_first = row is selected[region][0]
            panels = tile_panels(entry["image"], label, aef_rgb64, zoom=is_first)
            record = {
                "sample_id": row["sample_id"],
                "split": row["split"],
                "group_id": row["group_id"],
                "fg_fraction": round(float(((label == 1) | (label == 2)).mean()), 4),
                "eta2_aligned": round(alignment["aligned"], 5),
                "best_shift": alignment["best_shift"],
                "best_shift_score": round(alignment["best_shift_score"], 5),
                "best_orientation": alignment["best_orientation"],
                "best_orientation_score": round(alignment["best_orientation_score"], 5),
                "edge_corr_aligned": round(corr0, 4),
                "edge_best_shift": list(best_shift),
                "edge_best_corr": round(best_corr, 4),
                **rgb_r2[row["sample_id"]],
            }
            summary["tiles"].append(record)
            entries.append(
                {
                    "caption": (
                        f"{row['sample_id']} split={row['split']} fg={record['fg_fraction']:.2f} "
                        f"eta2={record['eta2_aligned']:.3f} bestShift={record['best_shift']} "
                        f"bestOri={record['best_orientation']} R2={record['rgb_r2_aligned']:.3f} "
                        f"edgeR={record['edge_corr_aligned']:+.3f}"
                    ),
                    "rgb_panel": panels["rgb_panel"],
                    "label_panel": panels["label_panel"],
                    "aef_panel": panels["aef_panel"],
                    "blend_panel": panels["blend_panel"],
                }
            )
            if "zoom_grid" in panels:
                panels["zoom_grid"].save(args.out / f"zoom_grid_{region}_{row['sample_id']}.png")
            if is_first:
                big_panels = tile_panels(entry["image"], label, aef_rgb64, panel_size=512)
                big_entry = dict(
                    entries[-1],
                    **{
                        k: big_panels[k]
                        for k in ("rgb_panel", "label_panel", "aef_panel", "blend_panel")
                    },
                )
                single = contact_sheet(
                    [big_entry],
                    f"单瓦片对齐检查（512px/格，水平排列）：{row['sample_id']}",
                    panel_size=512,
                )
                single.save(args.out / f"single_{region}_{row['sample_id']}.png")
        sheet = contact_sheet(
            entries, f"T16 AEF {args.year} 对齐检查 - {region}（每行一块瓦片；列说明见顶部）"
        )
        sheet.save(args.out / f"contact_{region}.png")
        summary["regions"][region] = {
            "eta2_aligned_mean": round(
                float(
                    np.mean(
                        [
                            t["eta2_aligned"]
                            for t in summary["tiles"]
                            if t["sample_id"].startswith(region + "_")
                        ]
                    )
                ),
                5,
            ),
            "best_shift_counts": {},
            "contact_sheet": str(args.out / f"contact_{region}.png"),
        }
        pair = find_adjacent_pair(rows, region)
        if pair is not None:
            mosaic, info = mosaic_panel(pair, args.data_root, args.year)
            mosaic.save(args.out / f"mosaic_{region}.png")
            summary["regions"][region]["mosaic"] = info
            summary["regions"][region]["mosaic_image"] = str(args.out / f"mosaic_{region}.png")

    total = summary["tiles"]
    summary["overall"] = {
        "tiles": len(total),
        "eta2_aligned_mean": round(float(np.mean([t["eta2_aligned"] for t in total])), 5),
        "best_shift_zero_count": sum(1 for t in total if t["best_shift"] == [0, 0]),
        "best_orientation_identity_count": sum(1 for t in total if t["best_orientation"] == "id"),
        "edge_corr_aligned_mean": round(float(np.mean([t["edge_corr_aligned"] for t in total])), 4),
        "edge_best_shift_zero_count": sum(1 for t in total if t["edge_best_shift"] == [0, 0]),
        **rgb_r2_summary,
    }
    (args.out / "alignment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["overall"], indent=2, ensure_ascii=False))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

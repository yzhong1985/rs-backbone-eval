#!/usr/bin/env python3
"""Clear old-vs-new AEF comparison: enlarged tensors + difference heatmap."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

from rs_backbone_eval.gf2_chips import sample_oriented  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import rasterio  # noqa: E402
from rasterio.windows import Window  # noqa: E402

MANIFEST = Path(
    "/geodata/rs-eval/data/manifests/T8/"
    "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
)
SCENE_ROOT = Path("/datapool4/geodata-archive/Five-Billion-Pixels")
AEF_ROOT = Path("/home/yzhong/rs-eval-cache/t8-aef2017-v2/extract")
OUT = Path("/tmp/opencode/t8_aef_diff")
CHIP = 224
DISP = 224


def rows_by_id() -> dict[str, dict]:
    return {
        json.loads(line)["sample_id"]: json.loads(line)
        for line in MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def stretch(rgb: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgb, dtype=np.float32)
    for k in range(3):
        lo, hi = np.percentile(rgb[..., k], [2, 98])
        out[..., k] = np.clip((rgb[..., k] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


def pick_chip(scene: str):
    with np.load(AEF_ROOT / scene / "chips.npz") as p:
        origins, windows, corners = p["origins"], p["windows_raw"], p["corners"]
        frac, classes = p["label_fraction"], p["label_classes"]
    candidates = np.where((classes >= 4) & (frac > 0.6))[0]
    if len(candidates) == 0:
        candidates = np.arange(len(origins))
    centre = origins[candidates].mean(axis=0)
    index = int(candidates[np.argmin(np.linalg.norm(origins[candidates] - centre, axis=1))])
    return index, origins[index], windows[index], corners[index]


def pca(codes: np.ndarray, old16: np.ndarray, new16: np.ndarray):
    x = codes.reshape(codes.shape[0], -1).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    u, _, _ = np.linalg.svd(x, full_matrices=False)
    basis = u[:, :3]
    projs = []
    for t in (old16, new16):
        projs.append((basis.T @ t.reshape(t.shape[0], -1)).reshape(3, 16, 16))
    limits = []
    for k in range(3):
        lo, hi = np.percentile(np.concatenate([projs[0][k].ravel(), projs[1][k].ravel()]), [2, 98])
        limits.append((float(lo), float(hi)))
    rgbs = []
    for p in projs:
        rgb = np.zeros((16, 16, 3), dtype=np.float32)
        for k in range(3):
            lo, hi = limits[k]
            rgb[..., k] = np.clip((p[k] - lo) / max(hi - lo, 1e-6), 0, 1)
        rgbs.append(rgb)
    return rgbs


def up(rgb: np.ndarray, size: int, nearest: bool = True) -> np.ndarray:
    method = Image.NEAREST if nearest else Image.BICUBIC
    resized = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize(
        (size, size), method
    )
    return np.asarray(resized) / 255.0


def render(scene: str, row: dict, out: Path) -> None:
    index, origin, window, corners = pick_chip(scene)
    col, row0 = int(origin[0]), int(origin[1])
    with rasterio.open(SCENE_ROOT / row["image_paths"][0]) as src:
        chip = src.read(window=Window(col, row0, CHIP, CHIP))
        image = stretch(np.moveaxis(chip[[2, 1, 0]].astype(np.float32), 0, -1))
    r0, c0, r1, c1 = (int(v) for v in window)
    with rasterio.open(AEF_ROOT / scene / "aef10.tif") as src:
        transform = src.transform
        codes = src.read(window=Window(c0, r0, c1 - c0, r1 - r0))
        new16 = sample_oriented(
            codes.astype(np.int8, copy=False), corners, transform, c0, r0, 16, -128
        )
    h, w = codes.shape[1:]
    yi = (np.arange(16) * h // 16).clip(0, h - 1)
    xi = (np.arange(16) * w // 16).clip(0, w - 1)
    old16 = codes[:, yi[:, None], xi[None, :]]
    old_rgb, new_rgb = pca(codes, old16, new16)
    old_up, new_up = up(old_rgb, DISP), up(new_rgb, DISP)
    diff = np.abs(old16.astype(np.int16) - new16.astype(np.int16)).mean(axis=0)
    diff_up = up(diff / max(diff.max(), 1), DISP)
    pixel_diff = float((old16 != new16).any(axis=0).mean() * 100)
    angle = abs(np.degrees(np.arctan2(*(corners[1] - corners[0])[::-1])))

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("GF-2 RGB")
    axes[0, 1].imshow(old_up)
    axes[0, 1].set_title("OLD 16x16 (bbox) upsampled")
    axes[0, 2].imshow(new_up)
    axes[0, 2].set_title("NEW 16x16 (oriented) upsampled")
    im = axes[1, 0].imshow(diff_up, cmap="magma")
    axes[1, 0].set_title(f"|old-new| mean={diff.mean():.1f}, pixels {pixel_diff:.0f}% differ")
    plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    axes[1, 1].imshow(0.5 * image + 0.5 * old_up)
    axes[1, 1].set_title("OLD tensor 50/50")
    axes[1, 2].imshow(0.5 * image + 0.5 * new_up)
    axes[1, 2].set_title("NEW tensor 50/50")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{scene} chip#{index} rotation={angle:.1f} deg", fontsize=12)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out, f"rotation={angle:.1f} mean_diff={diff.mean():.1f} pixels={pixel_diff:.0f}%")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = rows_by_id()
    for scene in (
        "GF2_PMS2__L1A0001708230-MSS2",
        "GF2_PMS1__L1A0001680858-MSS1",
        "GF2_PMS1__L1A0001680851-MSS1",
    ):
        render(scene, rows[scene], OUT / f"diff_{scene}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

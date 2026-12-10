#!/usr/bin/env python3
"""Visual comparison: old bbox-resized AEF vs new oriented AEF.

For the same chips as the visual QC, renders:
  * GF-2 RGB,
  * the AEF bbox with the old bbox sampling grid (red) and new oriented points,
  * old 16x16 injector tensor (upsampled),
  * new 16x16 injector tensor (upsampled),
  * old tensor 50/50 with the image (what the old model effectively saw),
  * new tensor 50/50 with the image.
"""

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
OUT = Path("/tmp/opencode/t8_aef_old_vs_new")
CHIP = 224
DISP = 224


def rows_by_id() -> dict[str, dict]:
    out = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["sample_id"]] = row
    return out


def stretch(rgb: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgb, dtype=np.float32)
    for k in range(3):
        lo, hi = np.percentile(rgb[..., k], [2, 98])
        out[..., k] = np.clip((rgb[..., k] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


def pick_chip(scene: str) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(AEF_ROOT / scene / "chips.npz") as payload:
        origins = payload["origins"]
        windows = payload["windows_raw"]
        corners = payload["corners"]
        frac = payload["label_fraction"]
        classes = payload["label_classes"]
    candidates = np.where((classes >= 4) & (frac > 0.6))[0]
    if len(candidates) == 0:
        candidates = np.arange(len(origins))
    centre = origins[candidates].mean(axis=0)
    dist = np.linalg.norm(origins[candidates] - centre, axis=1)
    index = int(candidates[np.argmin(dist)])
    return index, origins[index], windows[index], corners[index]


def pca_basis(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = codes.reshape(codes.shape[0], -1).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    u, _, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, :3], x


def project(basis: np.ndarray, codes: np.ndarray) -> np.ndarray:
    return (basis.T @ codes.reshape(codes.shape[0], -1)).reshape(3, *codes.shape[1:])


def to_rgb(proj: np.ndarray, limits: list[tuple[float, float]]) -> np.ndarray:
    rgb = np.zeros((*proj.shape[1:], 3), dtype=np.float32)
    for k in range(3):
        lo, hi = limits[k]
        rgb[..., k] = np.clip((proj[k] - lo) / max(hi - lo, 1e-6), 0, 1)
    return rgb


def up(rgb: np.ndarray, size: int) -> np.ndarray:
    resized = Image.fromarray((rgb * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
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
    # old code: bbox -> 16x16 with left-edge sampling
    yi = (np.arange(16) * h // 16).clip(0, h - 1)
    xi = (np.arange(16) * w // 16).clip(0, w - 1)
    old16 = codes[:, yi[:, None], xi[None, :]]
    basis, _ = pca_basis(codes)
    old_p = project(basis, old16)
    new_p = project(basis, new16)
    limits = []
    for k in range(3):
        lo, hi = np.percentile(np.concatenate([old_p[k].ravel(), new_p[k].ravel()]), [2, 98])
        limits.append((float(lo), float(hi)))
    old_rgb, new_rgb = to_rgb(old_p, limits), to_rgb(new_p, limits)
    old_up, new_up = up(old_rgb, DISP), up(new_rgb, DISP)
    bbox_rgb = to_rgb(project(basis, codes), limits)

    # sampling points in bbox pixels
    old_x = np.array([(c0 + (j + 0.5) * w / 16) - c0 for j in range(16)])
    old_y = np.array([(r0 + (i + 0.5) * h / 16) - r0 for i in range(16)])
    a, _, x0, _, e, y0 = transform[:6]
    # sample_oriented geometry: map 16x16 cell centres through the quad
    coords = (np.arange(16) + 0.5) / 16
    u, v = coords[None, :], coords[:, None]
    tl, tr, bl, br = corners
    xs = (1 - u) * (1 - v) * tl[0] + u * (1 - v) * tr[0] + (1 - u) * v * bl[0] + u * v * br[0]
    ys = (1 - u) * (1 - v) * tl[1] + u * (1 - v) * tr[1] + (1 - u) * v * bl[1] + u * v * br[1]
    new_x = (xs - x0) / a - c0
    new_y = (ys - y0) / e - r0
    quad = np.array([[(x - x0) / a - c0, (y - y0) / e - r0] for x, y in corners])
    ang = abs(np.degrees(np.arctan2((corners[1] - corners[0])[1], (corners[1] - corners[0])[0])))

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("GF-2 RGB")
    axes[0, 1].imshow(bbox_rgb)
    axes[0, 1].plot(quad[:, 0], quad[:, 1], "-", color="white", lw=2)
    axes[0, 1].scatter(old_x, old_y, s=4, c="red", label="old bbox grid")
    axes[0, 1].scatter(new_x, new_y, s=4, c="cyan", label="new oriented")
    axes[0, 1].legend(loc="lower right", fontsize=7)
    axes[0, 1].set_title("AEF bbox: old grid (red) vs new points (cyan)")
    axes[0, 2].imshow(old_up)
    axes[0, 2].set_title("OLD 16x16 tensor (bbox resize), upsampled")
    axes[1, 0].imshow(new_up)
    axes[1, 0].set_title("NEW 16x16 tensor (oriented), upsampled")
    axes[1, 1].imshow(0.5 * image + 0.5 * old_up)
    axes[1, 1].set_title("OLD tensor 50/50 with image")
    axes[1, 2].imshow(0.5 * image + 0.5 * new_up)
    axes[1, 2].set_title("NEW tensor 50/50 with image")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{scene} chip#{index} rotation={ang:.1f} deg: old vs new AEF", fontsize=12)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = rows_by_id()
    for scene in (
        "GF2_PMS2__L1A0001708230-MSS2",
        "GF2_PMS1__L1A0001680858-MSS1",
        "GF2_PMS1__L1A0001680851-MSS1",
    ):
        render(scene, rows[scene], OUT / f"old_vs_new_{scene}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

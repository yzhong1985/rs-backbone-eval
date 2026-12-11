#!/usr/bin/env python3
"""Visual QC: GF-2 chip vs oriented AEF 2017 features (PCA visualisation).

For a few scenes, picks a labelled, class-rich chip, then renders:
  * GF-2 RGB,
  * AEF PCA (top-3 components) on the axis-aligned bbox, with the chip quad,
  * AEF PCA resampled onto the chip's own oriented grid (what the model sees),
  * a 50/50 image+AEF blend,
  * the label map and the 16x16 AEF tensor used by the injector.

PCA colours are for alignment inspection only; they are not class colours.
"""

from __future__ import annotations

import argparse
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
OUT = Path("/tmp/opencode/t8_aef_visual_qc")
CHIP = 224
DISP = 224


def rows_by_id() -> dict[str, dict]:
    out = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["sample_id"]] = row
    return out


def pca_rgb(codes: np.ndarray) -> np.ndarray:
    """Top-3 PCA of a (64,H,W) int8 AEF block -> float RGB in [0,1]."""
    bands, h, w = codes.shape
    x = codes.reshape(bands, -1).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    # 64 x N; left singular vectors are the spatial basis.
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    basis = u[:, :3]  # 64 x 3
    comps = (basis.T @ x).reshape(3, h, w)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for k in range(3):
        lo, hi = np.percentile(comps[k], [2, 98])
        rgb[..., k] = np.clip((comps[k] - lo) / max(hi - lo, 1e-6), 0, 1)
    return rgb


def stretch(rgb: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgb, dtype=np.float32)
    for k in range(3):
        lo, hi = np.percentile(rgb[..., k], [2, 98])
        out[..., k] = np.clip((rgb[..., k] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out


def resize(arr: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(arr).resize((size, size), Image.BICUBIC))


def pick_chip(scene: str) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(AEF_ROOT / scene / "chips.npz") as payload:
        origins = payload["origins"]
        windows = payload["windows_raw"]
        corners = payload["corners"]
        frac = payload["label_fraction"]
        classes = payload["label_classes"]
    # among chips with >=4 classes, take the one nearest the scene centre
    candidates = np.where((classes >= 4) & (frac > 0.6))[0]
    if len(candidates) == 0:
        candidates = np.arange(len(origins))
    centre = origins[candidates].mean(axis=0)
    dist = np.linalg.norm(origins[candidates] - centre, axis=1)
    index = int(candidates[np.argmin(dist)])
    return index, origins[index], windows[index], corners[index]


def render(scene: str, row: dict, out: Path, compact: bool = False) -> None:
    index, origin, window, corners = pick_chip(scene)
    col, row0 = int(origin[0]), int(origin[1])
    with rasterio.open(SCENE_ROOT / row["image_paths"][0]) as src:
        chip = src.read(window=Window(col, row0, CHIP, CHIP))
        image = stretch(np.moveaxis(chip[[2, 1, 0]].astype(np.float32), 0, -1))
    with rasterio.open(SCENE_ROOT / row["label_path"]) as src:
        label = src.read(1, window=Window(col, row0, CHIP, CHIP))
    r0, c0, r1, c1 = (int(v) for v in window)
    with rasterio.open(AEF_ROOT / scene / "aef10.tif") as src:
        transform = src.transform
        codes = src.read(window=Window(c0, r0, c1 - c0, r1 - r0))
        # oriented sampling on the chip's own grid, at display resolution
        oriented = sample_oriented(
            codes.astype(np.int8, copy=False), corners, transform, c0, r0, DISP, -128
        )
        # 16x16 injector tensor, also oriented
        sampled16 = sample_oriented(
            codes.astype(np.int8, copy=False), corners, transform, c0, r0, 16, -128
        )
    aef_bbox = pca_rgb(codes)
    aef_chip = (
        np.asarray(Image.fromarray((pca_rgb(oriented) * 255).astype(np.uint8)).resize((DISP, DISP)))
        / 255.0
    )
    # PCA basis fitted on the bbox, applied to the oriented 16x16 tensor
    bands, h, w = codes.shape
    x = codes.reshape(bands, -1).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    u, _, _ = np.linalg.svd(x, full_matrices=False)
    basis = u[:, :3]
    tiny = (basis.T @ sampled16.reshape(bands, -1).astype(np.float32)).reshape(3, 16, 16)
    tiny_rgb = np.zeros((16, 16, 3), dtype=np.float32)
    for k in range(3):
        lo, hi = np.percentile(tiny[k], [2, 98])
        tiny_rgb[..., k] = np.clip((tiny[k] - lo) / max(hi - lo, 1e-6), 0, 1)

    # quad in bbox pixel coordinates
    a, _, x0, _, e, y0 = transform[:6]
    quad = np.array([[(x - x0) / a - c0, (y - y0) / e - r0] for x, y in corners], dtype=np.float64)
    v = corners[1] - corners[0]
    angle = abs(np.degrees(np.arctan2(v[1], v[0])))

    if compact:
        # Report figure: panels 1/3/5 only (image, AEF resampled, label).
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        axes[0].imshow(image)
        axes[0].set_title(f"GF-2 RGB  {CHIP}px")
        axes[1].imshow(aef_chip)
        axes[1].set_title("AEF 2017 PCA resampled to chip grid")
        axes[2].imshow(label, cmap="tab20", interpolation="nearest")
        axes[2].set_title("label (0 = ignore)")
        flat = list(axes)
    else:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
        axes[0, 0].imshow(image)
        axes[0, 0].set_title(f"GF-2 RGB  {CHIP}px  origin=({col},{row0})")
        axes[0, 1].imshow(aef_bbox)
        axes[0, 1].plot(quad[:, 0], quad[:, 1], "-", color="white", lw=2)
        axes[0, 1].set_title("AEF 2017 PCA (bbox) + chip quad")
        axes[0, 2].imshow(aef_chip)
        axes[0, 2].set_title("AEF PCA resampled to chip grid")
        axes[1, 0].imshow(0.5 * image + 0.5 * aef_chip)
        axes[1, 0].set_title("50/50 blend (alignment check)")
        axes[1, 1].imshow(label, cmap="tab20", interpolation="nearest")
        axes[1, 1].set_title("label (0 = ignore)")
        axes[1, 2].imshow(tiny_rgb, interpolation="nearest")
        axes[1, 2].set_title("AEF 16x16 injector tensor")
        flat = list(axes.ravel())
    for ax in flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{scene}  chip#{index}  rotation={angle:.1f} deg", fontsize=12)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out, f"chip#{index} rotation={angle:.2f}")


DEFAULT_SCENES = [
    "GF2_PMS2__L1A0001708230-MSS2",
    "GF2_PMS1__L1A0001680858-MSS1",
    "GF2_PMS1__L1A0001680851-MSS1",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact", action="store_true", help="1x3 figure: image, AEF, label")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--scenes", nargs="*", default=None)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = rows_by_id()
    scenes = args.scenes or DEFAULT_SCENES
    for scene in scenes:
        if scene not in rows:
            raise KeyError(f"{scene} not in manifest")
        render(scene, rows[scene], out / f"{scene}.png", compact=args.compact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

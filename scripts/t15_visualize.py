#!/usr/bin/env python3
"""Qualitative T15 comparisons: pre/post, ground truth, prediction overlay, probability.

Run in a GPU worker env with matplotlib::

    PYTHONPATH=src:workers/lim/src workers/prithvi/.venv/bin/python \
        scripts/t15_visualize.py --out /geodata/rs-eval/reports/t15_viz_2026-12-14
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "workers/lim/src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.mit import load_encoder, mit_huge  # noqa: E402
from lim_worker.t14 import Normalisation, encode  # noqa: E402
from t15_baseline import (  # noqa: E402
    AefGeometry,
    ChangeHead,
    ChangeHeadAEFPair,
    ChangeHeadAux,
    ChangeTiles,
    rows_by_split,
)

DATA = Path("/geodata/cd_dataset")
MANIFEST = Path(
    "/geodata/rs-eval/data/manifests/T15/"
    "30b31d8c251cda0c304a299ddda3a803e28a53d59fc63091881b2c9ee38b93ec.jsonl"
)
AEF17 = Path("/home/yzhong/rs-eval-cache/t15-aef2017")
AEF25 = Path("/home/yzhong/rs-eval-cache/t15-aef2025")
SCENES = Path("/geodata/cd_dataset/raw/scenes.json")

# (label, checkpoint, kind)
MODELS = [
    ("B0 image-only", "/tmp/opencode/t15_b3_baseline.pt", "b0"),
    ("pair zero (2017/2025)", "/tmp/opencode/t15_aef_pairzero_mlp_s17.pt", "pair_zero"),
    ("pair real (2017/2025)", "/tmp/opencode/t15_aef_pair_real_mlp_s17.pt", "pair"),
    ("aux AEF", "/tmp/opencode/t15_aux_real_s17.pt", "aux"),
]


def make_head(kind: str):
    if kind == "pair":
        return ChangeHeadAEFPair("mlp")
    if kind == "pair_zero":
        return ChangeHeadAEFPair("mlp")
    if kind == "aux":
        return ChangeHeadAux()
    return ChangeHead()


def load_model(state_path: Path, kind: str, device: str):
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    head = make_head(kind)
    head.load_state_dict(state["head"], strict=True)
    return head.to(device).eval()


def overlay(base: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """TP green, FP red, FN blue on the post image."""
    out = base.astype(np.float32).copy()
    tp = (pred == 1) & (gt == 1)
    fp = (pred == 1) & (gt == 0)
    fn = (pred == 0) & (gt == 1)
    for mask, color in ((tp, (0, 220, 0)), (fp, (230, 40, 40)), (fn, (40, 80, 230))):
        out[mask] = 0.45 * out[mask] + 0.55 * np.array(color, dtype=np.float32)
    return out.astype(np.uint8)


def pca_rgb(aef: np.ndarray) -> np.ndarray:
    """[N,64,H,W] AEF features -> [N,512,512,3] RGB from the first 3 PCs.

    Keep the axes explicit: channels are the feature axis, H/W are spatial.
    """
    if aef.ndim != 4 or aef.shape[1] != 64:
        raise ValueError(f"expected [N,64,H,W] AEF, got {aef.shape}")
    n, channels, height, width = aef.shape
    flat = np.moveaxis(aef, 1, -1).reshape(n * height * width, channels).astype(np.float32)
    centered = flat - flat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = (centered @ vt[:3].T).reshape(n, height, width, 3)
    rgb = np.zeros_like(proj)
    for channel in range(3):
        lo, hi = np.percentile(proj[..., channel], [2, 98])
        rgb[..., channel] = np.clip((proj[..., channel] - lo) / (hi - lo + 1e-6), 0, 1)
    rgb = (rgb * 255).astype(np.uint8)
    return np.stack(
        [np.asarray(Image.fromarray(rgb[i]).resize((512, 512), Image.BICUBIC)) for i in range(n)]
    )


def blend(base: np.ndarray, pca: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    return ((1.0 - alpha) * base.astype(np.float32) + alpha * pca.astype(np.float32)).astype(
        np.uint8
    )


def per_tile_f1(pred: np.ndarray, gt: np.ndarray) -> float:
    tp = int(((pred == 1) & (gt == 1)).sum())
    fp = int(((pred == 1) & (gt == 0)).sum())
    fn = int(((pred == 0) & (gt == 1)).sum())
    denom = 2 * tp + fp + fn
    return 2.0 * tp / denom if denom else 1.0


def context_box_pixels(
    crop: np.ndarray, box: tuple[int, int, int, int], image_size: int = 512
) -> tuple[float, float, float, float]:
    """Scale the tile rectangle (in AEF crop cells) to the resized PCA image.

    ``pca_rgb`` resizes the crop to ``image_size``; the rectangle returned by
    ``full_context`` is in crop cells and must be converted before drawing
    (review 2026-12-15).
    """
    top, bottom, left, right = box
    crop_height, crop_width = crop.shape[1], crop.shape[2]
    scale_y = image_size / crop_height
    scale_x = image_size / crop_width
    return (
        left * scale_x,
        top * scale_y,
        (right - left) * scale_x,
        (bottom - top) * scale_y,
    )


def select_tiles(splits: dict[str, list[dict]], limit: int = 8) -> list[dict]:
    """Pick visually informative test tiles: high-change per scene + a hard/no-change one."""
    test = splits["test"]
    by_scene: dict[str, list[dict]] = {}
    for row in test:
        by_scene.setdefault(row["group_id"], []).append(row)
    best_per_scene = []
    for rows in by_scene.values():
        scored = []
        for row in rows:
            label = np.asarray(Image.open(DATA / row["label_path"]).convert("L"))
            scored.append((int(label.sum()), row))
        best_per_scene.append(max(scored, key=lambda item: item[0]))
    best_per_scene.sort(key=lambda item: item[0], reverse=True)
    chosen = [row for _, row in best_per_scene[: max(1, limit - 2)]]
    # add one low-change hard tile and one pure-negative tile if available
    low = min(best_per_scene, key=lambda item: item[0])
    if low[1] not in chosen:
        chosen.append(low[1])
    for row in test:
        label = np.asarray(Image.open(DATA / row["label_path"]).convert("L"))
        if label.sum() == 0 and row not in chosen:
            chosen.append(row)
            break
    if len(chosen) < limit:
        for row in test:
            if row not in chosen:
                chosen.append(row)
            if len(chosen) >= limit:
                break
    return chosen[:limit]


def select_pca_tiles(splits: dict[str, list[dict]], limit: int) -> list[dict]:
    """Tile spread for the PCA-only QC sheets.

    One first test tile per scene (linspace spread) plus the two
    extreme-coverage scenes (1839: lowest 2025 coverage, 6315: lowest 2017
    coverage), so the NoData zero-fill is visible next to full scenes.
    """
    test = splits["test"]
    first_any: dict[str, dict] = {}
    for rows in splits.values():
        for row in rows:
            first_any.setdefault(row["group_id"], row)
    test_first: dict[str, dict] = {}
    for row in test:
        test_first.setdefault(row["group_id"], row)
    picks = list(test_first.values())
    spread = max(1, limit - 2)
    if len(picks) > spread:
        idx = np.linspace(0, len(picks) - 1, spread).round().astype(int)
        picks = [picks[i] for i in idx]
    for scene in ("1839_城市_四川省", "6315_城市_河南省"):
        row = first_any.get(scene)
        if row is not None and row not in picks:
            picks.append(row)
    return picks


def model_input_sheet(rows, geom17, geom25, out: Path) -> None:
    """What the change head actually receives: the 16x16 codes, upscaled."""
    titles = [
        "pre (A)",
        "post (B)",
        "AEF 2017 (16x16 input)",
        "AEF 2017 on post",
        "AEF 2025 (16x16 input)",
        "AEF 2025 on post",
    ]
    fig, axes = plt.subplots(len(rows), 6, figsize=(19, 3.2 * len(rows)))
    for col, title in enumerate(titles):
        axes[0, col].set_title(title)
    for r, row in enumerate(rows):
        a = np.asarray(Image.open(DATA / row["image_paths"][0]).convert("RGB"))
        b = np.asarray(Image.open(DATA / row["image_paths"][1]).convert("RGB"))
        p17 = pca_rgb(geom17.codes(row["sample_id"], "real")[None])[0]
        p25 = pca_rgb(geom25.codes(row["sample_id"], "real")[None])[0]
        panels = [a, b, p17, blend(b, p17), p25, blend(b, p25)]
        for col, panel in enumerate(panels):
            axes[r, col].imshow(panel)
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
        axes[r, 0].set_ylabel(row["sample_id"], fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "aef_pca_model_input.png", dpi=140)
    plt.close(fig)


def context_sheet(rows, geom17, geom25, out: Path) -> None:
    """Native-resolution 5x context PCA with the tile rectangle outlined."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(15, 4 * len(rows)))
    for col, title in enumerate(
        ["post (B) tile", "AEF 2017 PCA (5x context)", "AEF 2025 PCA (5x context)"]
    ):
        axes[0, col].set_title(title)
    for r, row in enumerate(rows):
        b = np.asarray(Image.open(DATA / row["image_paths"][1]).convert("RGB"))
        axes[r, 0].imshow(b)
        for col, (geom, label) in enumerate(((geom17, "2017"), (geom25, "2025")), start=1):
            crop, (top, bottom, left, right) = geom.full_context(row["sample_id"], pad_factor=2.0)
            image = pca_rgb(crop[None])[0]
            rect_x, rect_y, rect_w, rect_h = context_box_pixels(crop, (top, bottom, left, right))
            axes[r, col].imshow(image)
            axes[r, col].add_patch(
                plt.Rectangle(
                    (rect_x, rect_y),
                    max(1.0, rect_w),
                    max(1.0, rect_h),
                    fill=False,
                    edgecolor="white",
                    linewidth=1.5,
                )
            )
            axes[r, col].set_title(f"AEF {label} PCA + tile")
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_ylabel(row["sample_id"], fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "aef_pca_context.png", dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--pca-only",
        action="store_true",
        help="skip the model sheets; emit the AEF PCA alignment QC only (CPU)",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    splits = rows_by_split(MANIFEST)

    if args.pca_only:
        rows = select_pca_tiles(splits, args.limit)
        geom17 = AefGeometry(rows, AEF17, SCENES)
        geom25 = AefGeometry(rows, AEF25, SCENES)
        model_input_sheet(rows, geom17, geom25, args.out)
        context_sheet(rows, geom17, geom25, args.out)
        print(
            json.dumps({"tiles": [row["sample_id"] for row in rows]}, ensure_ascii=False),
            flush=True,
        )
        return 0

    rows = select_tiles(splits, args.limit)
    device = args.device

    # The encoder is frozen and identical across checkpoints.
    encoder = mit_huge(in_chans=3)
    load_encoder(Path("/geodata/rs-eval/weights/lim/mit_huge_600.pth"), encoder)
    encoder = encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    dtype = torch.float16 if device == "cuda" else torch.float32
    if device == "cuda":
        encoder = encoder.half()
    norm = Normalisation(device, dtype)

    dataset = ChangeTiles(rows, DATA, train=False)
    batch = [dataset[i] for i in range(len(rows))]
    t1 = torch.stack([item["t1"] for item in batch]).to(device)
    t2 = torch.stack([item["t2"] for item in batch]).to(device)
    gt = np.stack([item["label"].numpy() for item in batch])
    feats1 = encode(encoder, t1, norm)
    feats2 = encode(encoder, t2, norm)

    geom17 = AefGeometry(rows, AEF17, SCENES)
    geom25 = AefGeometry(rows, AEF25, SCENES)
    aef17 = torch.stack(
        [torch.from_numpy(geom17.codes(row["sample_id"], "real")) for row in rows]
    ).to(device)
    aef25 = torch.stack(
        [torch.from_numpy(geom25.codes(row["sample_id"], "real")) for row in rows]
    ).to(device)
    zeros = torch.zeros_like(aef17)
    # PCA for QC uses the full-resolution 10/20 m crops, not the 16x16 model
    # tensor: the latter is too coarse to see roads/fields/water edges.
    pca17 = np.stack([pca_rgb(geom17.full_crop(row["sample_id"])[None])[0] for row in rows])
    pca25 = np.stack([pca_rgb(geom25.full_crop(row["sample_id"])[None])[0] for row in rows])

    models = []
    for label, path, kind in MODELS:
        if not Path(path).is_file():
            continue
        head = load_model(Path(path), kind, device)
        with torch.no_grad():
            if kind == "pair":
                logits = head(feats1, feats2, aef17, aef25, output_size=(512, 512))
            elif kind == "pair_zero":
                logits = head(feats1, feats2, zeros, zeros, output_size=(512, 512))
            else:
                logits = head(feats1, feats2, output_size=(512, 512))
            prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            pred = logits.argmax(dim=1).cpu().numpy()
        models.append((label, prob, pred))

    # Individual example sheets
    for index, row in enumerate(rows):
        a = np.asarray(Image.open(DATA / row["image_paths"][0]).convert("RGB"))
        b = np.asarray(Image.open(DATA / row["image_paths"][1]).convert("RGB"))
        label = gt[index]
        fig, axes = plt.subplots(3, 4, figsize=(20, 15), constrained_layout=True)
        axes = axes.ravel()
        axes[0].imshow(a)
        axes[0].set_title("pre (A)")
        axes[1].imshow(b)
        axes[1].set_title("post (B)")
        axes[2].imshow(label, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title("ground truth")
        axes[3].imshow(pca17[index])
        axes[3].set_title("AEF 2017 PCA")
        axes[4].imshow(blend(b, pca17[index]))
        axes[4].set_title("AEF 2017 PCA on post")
        axes[5].imshow(pca25[index])
        axes[5].set_title("AEF 2025 PCA")
        axes[6].imshow(blend(b, pca25[index]))
        axes[6].set_title("AEF 2025 PCA on post")
        for offset, (name, _prob, pred) in enumerate(models):
            f1 = per_tile_f1(pred[index], label)
            axes[7 + offset].imshow(overlay(b, pred[index], label))
            axes[7 + offset].set_title(f"{name}\nF1={f1:.3f}")
        for ax in axes:
            ax.axis("off")
        fig.suptitle(row["sample_id"], fontsize=12)
        fig.savefig(args.out / f"{index:02d}_{row['sample_id']}.png", dpi=140)
        plt.close(fig)

    # Context view: the AEF is 10/20 m, so a tile-only PCA looks like a grid.
    # Show a 5x tile context and outline the tile; this is much easier to read.
    context_sheet(rows, geom17, geom25, args.out)

    # AEF-only alignment sheet: does the coarse prior line up with the image?
    fig, axes = plt.subplots(len(rows), 6, figsize=(24, 3.6 * len(rows)))
    titles = [
        "pre (A)",
        "post (B)",
        "AEF 2017 PCA",
        "AEF 2017 PCA on post",
        "AEF 2025 PCA",
        "AEF 2025 PCA on post",
    ]
    for col, title in enumerate(titles):
        axes[0, col].set_title(title)
    for r, row in enumerate(rows):
        a = np.asarray(Image.open(DATA / row["image_paths"][0]).convert("RGB"))
        b = np.asarray(Image.open(DATA / row["image_paths"][1]).convert("RGB"))
        panels = [a, b, pca17[r], blend(b, pca17[r]), pca25[r], blend(b, pca25[r])]
        for col, panel in enumerate(panels):
            axes[r, col].imshow(panel)
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
        axes[r, 0].set_ylabel(row["sample_id"], fontsize=6)
    fig.tight_layout()
    fig.savefig(args.out / "aef_pca_alignment.png", dpi=130)
    plt.close(fig)

    # One model-comparison sheet: same tiles, columns = models.
    columns = 3 + len(models)
    fig, axes = plt.subplots(len(rows), columns, figsize=(4 * columns, 3.2 * len(rows)))
    for col, title in enumerate(["pre (A)", "post (B)", "ground truth"]):
        axes[0, col].set_title(title)
    for col, (name, _, _) in enumerate(models):
        axes[0, 3 + col].set_title(name)
    for r, row in enumerate(rows):
        a = np.asarray(Image.open(DATA / row["image_paths"][0]).convert("RGB"))
        b = np.asarray(Image.open(DATA / row["image_paths"][1]).convert("RGB"))
        axes[r, 0].imshow(a)
        axes[r, 1].imshow(b)
        axes[r, 2].imshow(gt[r], cmap="gray", vmin=0, vmax=1)
        for col, (_, _, pred) in enumerate(models):
            f1 = per_tile_f1(pred[r], gt[r])
            axes[r, 3 + col].imshow(overlay(b, pred[r], gt[r]))
            axes[r, 3 + col].set_xlabel(f"F1={f1:.3f}", fontsize=8)
        axes[r, 0].set_ylabel(row["sample_id"], fontsize=6)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(args.out / "model_comparison.png", dpi=130)
    plt.close(fig)

    metrics = {}
    for name, _, pred in models:
        metrics[name] = {
            row["sample_id"]: round(per_tile_f1(pred[i], gt[i]), 6) for i, row in enumerate(rows)
        }
    (args.out / "per_tile_f1.json").write_text(
        json.dumps(metrics, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                name: {r["sample_id"]: metrics[name][r["sample_id"]] for r in rows}
                for name, _, _ in models
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

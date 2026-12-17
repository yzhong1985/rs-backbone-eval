#!/usr/bin/env python3
"""Build the fixed 10% labelled-chip whitelist for P1-B L0/L1.

Denominator: every 224 px non-overlapping train chip with label_fraction > 0
and at least one class (102,932 of 103,680 train chips in the T8 manifest).
Per-scene quotas are proportional (largest remainder), and each scene's quota is
stratified by the cached label_classes count (1, 2, 3, 4+).  The selection is
deterministic from the declared seed and saved as a canonical JSONL list plus
metadata and SHA-256.

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_build_label_list_10pct.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from rs_backbone_eval.data.manifest import manifest_sha256  # noqa: E402
from rs_backbone_eval.evaluation.label_groups import GID5_LABEL_LUT  # noqa: E402
from rs_backbone_eval.gf2_chips import IGNORE_INDEX, load_split, map_label  # noqa: E402

DEFAULT_MANIFEST = (
    "/geodata/rs-eval/data/manifests/T8/"
    "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
)
DEFAULT_AEF = "/home/yzhong/rs-eval-cache/t8-aef2017-v2/extract"
DEFAULT_SCENE = "/geodata/Five-Billion-Pixels"
DEFAULT_OUT = Path("/home/yzhong/rs-eval/audits/t8_followup_2026-12-17/p1b_label_list")
SEED = 20261217
FRACTION = 0.1
CLASS_BINS = (1, 2, 3, 4)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _largest_remainder(weights: np.ndarray, total: int) -> np.ndarray:
    exact = weights * total / max(float(weights.sum()), 1.0)
    floor = np.floor(exact).astype(np.int64)
    remainder = total - int(floor.sum())
    if remainder > 0:
        order = np.argsort(-(exact - floor), kind="stable")
        floor[order[:remainder]] += 1
    return floor


def _bin_of(n_classes: int) -> int:
    for index, threshold in enumerate(CLASS_BINS):
        if n_classes <= threshold:
            return index
    return len(CLASS_BINS) - 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    ap.add_argument("--aef-root", type=Path, default=Path(DEFAULT_AEF))
    ap.add_argument("--scene-root", type=Path, default=Path(DEFAULT_SCENE))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    rows = load_split(args.manifest, "train")
    scenes = []
    eligible_total = 0
    for scene_index, row in enumerate(rows):
        sample_id = row["sample_id"]
        chips_path = args.aef_root / sample_id / "chips.npz"
        if not chips_path.is_file():
            raise FileNotFoundError(chips_path)
        with np.load(chips_path) as payload:
            origins = payload["origins"].astype(np.int64)
            fractions = payload["label_fraction"].astype(np.float32)
            n_classes = payload["label_classes"].astype(np.int32)
        eligible = (fractions > 0.0) & (n_classes >= 1)
        if not eligible.any():
            raise RuntimeError(f"{sample_id}: no eligible labelled chips")
        eligible_total += int(eligible.sum())
        scenes.append(
            {
                "scene_index": scene_index,
                "row": row,
                "origins": origins,
                "fractions": fractions,
                "n_classes": n_classes,
                "eligible": eligible,
            }
        )
    target_total = int(round(FRACTION * eligible_total))
    scene_eligible = np.asarray([int(item["eligible"].sum()) for item in scenes])
    scene_quota = _largest_remainder(scene_eligible, target_total)
    selected: list[dict] = []
    scene_meta = []
    for item, quota in zip(scenes, scene_quota, strict=True):
        quota = int(quota)
        eligible_idx = np.flatnonzero(item["eligible"])
        bins = np.asarray([_bin_of(int(c)) for c in item["n_classes"][eligible_idx]])
        bin_weights = np.asarray([(bins == b).sum() for b in range(len(CLASS_BINS))])
        if quota > len(eligible_idx):
            raise RuntimeError("quota exceeds eligible chips")
        bin_quotas = _largest_remainder(bin_weights.astype(np.float64), quota)
        chosen: list[int] = []
        for bin_id, bin_quota in enumerate(bin_quotas):
            if int(bin_quota) == 0:
                continue
            pool = eligible_idx[bins == bin_id]
            rng = np.random.default_rng(
                int.from_bytes(
                    hashlib.sha256(
                        f"{args.seed}:{item['row']['sample_id']}:{bin_id}".encode()
                    ).digest()[:8],
                    "little",
                )
            )
            picks = rng.choice(pool, size=int(bin_quota), replace=False)
            chosen.extend(int(i) for i in picks)
        if len(chosen) != quota or len(set(chosen)) != quota:
            raise RuntimeError("scene quota not met uniquely")
        for idx in sorted(chosen):
            col, row_y = (int(v) for v in item["origins"][idx])
            sample_id = item["row"]["sample_id"]
            selected.append(
                {
                    "sample_id": sample_id,
                    "group_id": item["row"]["group_id"],
                    "split": "train",
                    "col": col,
                    "row": row_y,
                    "chip_id": f"{sample_id}:{col}:{row_y}",
                    "label_fraction": round(float(item["fractions"][idx]), 6),
                    "label_classes": int(item["n_classes"][idx]),
                }
            )
        scene_meta.append(
            {
                "sample_id": item["row"]["sample_id"],
                "group_id": item["row"]["group_id"],
                "eligible": int(item["eligible"].sum()),
                "selected": quota,
            }
        )
    if len(selected) != target_total:
        raise RuntimeError(f"selected {len(selected)} != target {target_total}")
    selected.sort(key=lambda r: (r["sample_id"], r["col"], r["row"]))
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    list_path = out_dir / "train_label_list_10pct.jsonl"
    payload_lines = [
        json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for item in selected
    ]
    list_path.write_text("\n".join(payload_lines) + "\n", encoding="utf-8")
    list_sha = _sha256(list_path)

    # Report selected-list class/chip support by reading only the selected chips.
    import rasterio
    from rasterio.windows import Window

    class_pixels = np.zeros(25, dtype=np.int64)
    class_chips = np.zeros(25, dtype=np.int64)
    gid_pixels = np.zeros(6, dtype=np.int64)
    by_group: dict[str, dict] = {}
    by_scene = {
        meta["sample_id"]: {
            "sample_id": meta["sample_id"],
            "group_id": meta["group_id"],
            "eligible": meta["eligible"],
            "selected": meta["selected"],
            "labelled_pixels": 0,
            "unlabelled_pixels": 0,
        }
        for meta in scene_meta
    }
    selected_by_scene: dict[str, list[dict]] = {}
    for item in selected:
        selected_by_scene.setdefault(item["sample_id"], []).append(item)
    row_by_id = {row["sample_id"]: row for row in rows}
    for sample_id, items in sorted(selected_by_scene.items()):
        row = row_by_id[sample_id]
        with rasterio.open(args.scene_root / row["label_path"]) as source:
            for item in items:
                label = source.read(
                    1,
                    window=Window(item["col"], item["row"], 224, 224),
                ).astype(np.int64)
                mapped = map_label(label, None)
                valid = mapped != IGNORE_INDEX
                class_pixels += np.bincount(mapped[valid], minlength=25)
                unlabelled = int((~valid).sum())
                by_scene[sample_id]["labelled_pixels"] += int(valid.sum())
                by_scene[sample_id]["unlabelled_pixels"] += unlabelled
                present = np.unique(mapped[valid])
                for cls in present:
                    if 1 <= int(cls) <= 24:
                        class_chips[int(cls)] += 1
                groups = by_group.setdefault(
                    row["group_id"],
                    {"chips": 0, "labelled_pixels": 0, "scenes": set()},
                )
                groups["chips"] += 1
                groups["labelled_pixels"] += int(valid.sum())
                groups["scenes"].add(sample_id)
                counts = np.bincount(mapped[valid], minlength=25)
                for cls in range(1, 25):
                    gid_pixels[int(GID5_LABEL_LUT[cls])] += int(counts[cls])
    for info in by_group.values():
        info["scenes"] = len(info["scenes"])
    meta = {
        "format": "t8-label-budget-list-v1",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": manifest_sha256(args.manifest),
        "aef_root": str(args.aef_root.resolve()),
        "seed": args.seed,
        "requested_fraction": FRACTION,
        "denominator": (
            "all train 224 non-overlap chips with cached label_fraction > 0 and label_classes >= 1"
        ),
        "eligible_pool": eligible_total,
        "total_train_origins": int(sum(len(item["origins"]) for item in scenes)),
        "selected_chips": len(selected),
        "selected_fraction_of_eligible": round(len(selected) / max(eligible_total, 1), 6),
        "selected_fraction_of_all_train_origins": round(
            len(selected) / max(sum(len(item["origins"]) for item in scenes), 1), 6
        ),
        "list_path": str(list_path.resolve()),
        "list_sha256": list_sha,
        "selection": (
            "per-scene proportional largest-remainder quota; within scene stratified "
            "by cached label_classes bins (1,2,3,4+) with deterministic sha256-derived "
            "RNG per scene/bin; final list sorted by sample_id,col,row"
        ),
        "scenes_with_selected": len(selected_by_scene),
        "groups_with_selected": len(by_group),
        "per_scene": list(by_scene.values()),
        "per_group": {
            name: {
                "chips": info["chips"],
                "scenes": info["scenes"],
                "labelled_pixels": info["labelled_pixels"],
            }
            for name, info in sorted(by_group.items())
        },
        "class_pixels": {str(i): int(class_pixels[i]) for i in range(1, 25)},
        "class_chips": {str(i): int(class_chips[i]) for i in range(1, 25)},
        "class_pixels_total": int(class_pixels[1:25].sum()),
        "unlabelled_pixels_total": int(sum(v["unlabelled_pixels"] for v in by_scene.values())),
        "gid5_parent_pixels": {str(i): int(gid_pixels[i]) for i in range(1, 6)},
        "gid5_parent_pixels_total": int(gid_pixels[1:6].sum()),
        "classes_missing_from_selected_chips": [
            i for i in range(1, 25) if int(class_chips[i]) == 0
        ],
    }
    meta_path = out_dir / "train_label_list_10pct.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"eligible={eligible_total} selected={len(selected)} "
        f"({len(selected) / eligible_total:.4%}) list_sha256={list_sha}"
    )
    print(
        f"scenes={len(selected_by_scene)} groups={len(by_group)} "
        f"missing_classes={meta['classes_missing_from_selected_chips']}"
    )
    print(f"wrote {list_path} and {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

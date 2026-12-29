#!/usr/bin/env python3
"""Freeze the T8 SAM/LIM experiment inputs: 768 validation windows and prompt tables.

This script is CPU-only and does not touch the run ledger.  It writes deterministic
CSV/JSON assets for the SAM 3 + LIM comparison plan:

* ``windows_768.csv`` - the existing validation draw (12 scenes x 64 chips, seed
  20261026) with stable window IDs and a fixed 12-chip preflight subset;
* ``prompts_5.csv`` / ``prompts_24.csv`` - fixed English prompts for SAM 3;
* corresponding metadata files with SHA-256 hashes.

Run from the repository root:

    uv run python scripts/t8_sam_lim_prep.py \
        --manifest /geodata/rs-eval/data/manifests/T8/56bf...jsonl \
        --scene-root /home/yzhong/rs-eval/data-fbp \
        --out-dir /geodata/rs-eval/audits/t8_sam_lim_2026-12-29
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from rs_backbone_eval.data.manifest import manifest_sha256  # noqa: E402
from rs_backbone_eval.gf2_chips import (  # noqa: E402
    VALIDATION_CHIPS_PER_SCENE,
    VALIDATION_DRAW_SEED,
    Gf2Chips,
    load_split,
)

PROMPTS_5 = [
    (1, "built-up", "built-up area"),
    (2, "farmland", "farmland"),
    (3, "forest", "forest"),
    (4, "meadow", "meadow"),
    (5, "water", "water"),
]

# FBP release class names -> fixed open-vocabulary prompts.
PROMPTS_24 = [
    (1, "industrial", "industrial area"),
    (2, "paddy", "paddy field"),
    (3, "irrigated", "irrigated field"),
    (4, "dry cropland", "dry cropland"),
    (5, "garden", "garden land"),
    (6, "arbor forest", "arbor forest"),
    (7, "shrub forest", "shrub forest"),
    (8, "park", "park"),
    (9, "natural meadow", "natural meadow"),
    (10, "artificial meadow", "artificial meadow"),
    (11, "river", "river"),
    (12, "urban residential", "urban residential"),
    (13, "lake", "lake"),
    (14, "pond", "pond"),
    (15, "fish pond", "fish pond"),
    (16, "snow", "snow"),
    (17, "bareland", "bareland"),
    (18, "rural residential", "rural residential"),
    (19, "stadium", "stadium"),
    (20, "square", "square"),
    (21, "road", "road"),
    (22, "overpass", "overpass"),
    (23, "railway station", "railway station"),
    (24, "airport", "airport"),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_prompts(rows: list[tuple[int, str, str]]) -> None:
    if len({class_id for class_id, _, _ in rows}) != len(rows):
        raise ValueError("duplicate prompt class_id")
    for class_id, original, prompt in rows:
        if not original or not prompt:
            raise ValueError(f"empty name/prompt for class {class_id}")
        if original != " ".join(original.replace("_", " ").split()):
            raise ValueError(f"unnormalised original name for class {class_id}: {original!r}")
        if prompt != " ".join(prompt.replace("_", " ").split()):
            raise ValueError(f"unnormalised prompt for class {class_id}: {prompt!r}")
    prompts = [prompt.lower() for _, _, prompt in rows]
    if len(set(prompts)) != len(prompts):
        raise ValueError("duplicate prompt text")


def write_prompts(out_dir: Path, stem: str, rows: list[tuple[int, str, str]]) -> dict:
    validate_prompts(rows)
    path = out_dir / f"{stem}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_id", "original_name", "prompt_en"])
        writer.writerows(rows)
    return {"path": str(path), "rows": len(rows), "sha256": sha256_file(path)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "/geodata/rs-eval/data/manifests/T8/"
            "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
        ),
    )
    parser.add_argument("--scene-root", type=Path, default=Path("/home/yzhong/rs-eval/data-fbp"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/geodata/rs-eval/audits/t8_sam_lim_2026-12-29"),
    )
    args = parser.parse_args()

    manifest = args.manifest.expanduser().resolve()
    scene_root = args.scene_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_split(manifest, "validation")
    dataset = Gf2Chips(scene_root, rows, bands=4, chip=224)
    dataset.set_chips(dataset.draw(VALIDATION_CHIPS_PER_SCENE, VALIDATION_DRAW_SEED))
    if len(dataset.chips) != len(rows) * VALIDATION_CHIPS_PER_SCENE:
        raise RuntimeError(
            f"expected {len(rows)}x{VALIDATION_CHIPS_PER_SCENE} chips, got {len(dataset.chips)}"
        )

    first_of_scene: dict[int, int] = {}
    for index, chip in enumerate(dataset.chips):
        first_of_scene.setdefault(int(chip.scene), index)
    preflight_indices = set(first_of_scene.values())

    windows_path = out_dir / "windows_768.csv"
    fieldnames = [
        "window_id",
        "scene_index",
        "sample_id",
        "group_id",
        "col",
        "row",
        "is_preflight",
    ]
    per_scene: dict[str, int] = {}
    with windows_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, chip in enumerate(dataset.chips):
            row = rows[int(chip.scene)]
            sample_id = str(row["sample_id"])
            per_scene[sample_id] = per_scene.get(sample_id, 0) + 1
            writer.writerow(
                {
                    "window_id": f"{sample_id}_x{int(chip.col)}_y{int(chip.row)}",
                    "scene_index": int(chip.scene),
                    "sample_id": sample_id,
                    "group_id": str(row.get("group_id") or ""),
                    "col": int(chip.col),
                    "row": int(chip.row),
                    "is_preflight": "yes" if index in preflight_indices else "no",
                }
            )

    preflight_ids = [
        f"{rows[int(chip.scene)]['sample_id']}_x{int(chip.col)}_y{int(chip.row)}"
        for index, chip in enumerate(dataset.chips)
        if index in preflight_indices
    ]
    windows_meta = {
        "manifest": str(manifest),
        "manifest_sha256": manifest_sha256(manifest),
        "scene_root": str(scene_root),
        "split": "validation",
        "chip_size": 224,
        "valid_pixels_rule": "label != 0 (plus snow/bareland only when merged to GID-5)",
        "draw": {
            "chips_per_scene": VALIDATION_CHIPS_PER_SCENE,
            "seed": VALIDATION_DRAW_SEED,
            "candidate": "Gf2Chips.draw",
        },
        "window_count": len(dataset.chips),
        "scene_count": len(rows),
        "per_scene": per_scene,
        "group_count": len({str(row.get("group_id") or "") for row in rows}),
        "preflight_count": len(preflight_ids),
        "preflight_rule": "first chip in the frozen draw for each validation scene",
        "preflight_window_ids": preflight_ids,
        "windows_csv": str(windows_path),
        "windows_csv_sha256": sha256_file(windows_path),
    }
    windows_meta_path = out_dir / "windows_768_meta.json"
    windows_meta_path.write_text(
        json.dumps(windows_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    prompt_meta = {
        "prompts_5": write_prompts(out_dir, "prompts_5", PROMPTS_5),
        "prompts_24": write_prompts(out_dir, "prompts_24", PROMPTS_24),
        "note": "Prompt tables are frozen before any zero-shot result is inspected.",
    }
    prompt_meta_path = out_dir / "prompts_meta.json"
    prompt_meta_path.write_text(
        json.dumps(prompt_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(windows_path)
    print(windows_meta_path)
    print(out_dir / "prompts_5.csv")
    print(out_dir / "prompts_24.csv")
    print(prompt_meta_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

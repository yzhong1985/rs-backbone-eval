#!/usr/bin/env python3
"""SAM 3 + SegEarth-OV3 preflight on the fixed 12 T8 validation windows.

This is an engineering preflight only: it records resource use, alignment
checks, instance survival at three thresholds, mask statistics and S1/S2
prediction differences. Threshold/configuration selection must not use these
12 windows to judge model quality.

Provisional RGB preprocessing (to be frozen for the full 768-window run):
GF-2 release B/G/R bands (release order B,G,R,NIR) are reordered to R/G/B and
linearly mapped from 16-bit DN [0, 1023] to uint8 [0, 255].
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image


def read_windows(path: Path, window_filter: str) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if window_filter == "preflight":
        return [row for row in rows if row.get("is_preflight") == "yes"]
    return rows


def read_prompts(path: Path) -> list[tuple[int, str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [(int(r["class_id"]), r["original_name"], r["prompt_en"]) for r in rows]


def read_chip(manifest_row: dict, scene_root: Path, col: int, row: int, size: int = 224):
    with rasterio.open(scene_root / manifest_row["image_paths"][0]) as source:
        image = source.read(window=rasterio.windows.Window(col, row, size, size))
    with rasterio.open(scene_root / manifest_row["label_path"]) as source:
        label = source.read(1, window=rasterio.windows.Window(col, row, size, size))
    # release B,G,R,NIR -> RGB
    rgb = image[[2, 1, 0]].astype(np.float32)
    rgb = np.rint(np.clip(rgb, 0, 1023) / 1023.0 * 255.0).astype(np.uint8)
    rgb = np.transpose(rgb, (1, 2, 0))
    return rgb, label.astype(np.int64)


def percentile_summary(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"count": 0, "p10": None, "p50": None, "p90": None}
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return {
        "count": int(values.size),
        "p10": float(p10),
        "p50": float(p50),
        "p90": float(p90),
    }


def classify_outputs(
    sem: list[np.ndarray],
    masks: list[np.ndarray],
    scores: list[np.ndarray],
    presence: np.ndarray,
    class_ids: list[int],
    threshold: float,
) -> dict:
    """Compute S1/S2-F/S2 class maps and coverage for one window and prompt set."""
    h, w = sem[0].shape
    n_classes = len(class_ids)
    sem_stack = np.stack(sem, axis=0)
    fused_stack = sem_stack.copy()
    union = np.zeros((h, w), dtype=bool)
    areas: list[int] = []
    inst_total = 0
    inst_pass = 0
    per_class_pass: list[int] = []
    for k in range(n_classes):
        m = masks[k]
        s = scores[k]
        inst_total += int(s.size)
        if s.size == 0:
            per_class_pass.append(0)
            continue
        keep = s > threshold
        per_class_pass.append(int(keep.sum()))
        inst_pass += int(keep.sum())
        if keep.any():
            mk = m[keep]
            sk = s[keep]
            weighted = (mk * sk[:, None, None]).max(axis=0)
            fused_stack[k] = np.maximum(fused_stack[k], weighted)
            binary = mk > 0.5
            union |= binary.any(axis=0)
            areas.extend(int(a) for a in binary.sum(axis=(1, 2)))
    # Reference processor object_score already includes presence; S2 adds the
    # terminal presence multiplication again as specified by SegEarth-OV3.
    s2_stack = fused_stack * presence[:, None, None].astype(np.float32)
    s1_pred = np.asarray(class_ids)[sem_stack.argmax(axis=0)]
    s2f_pred = np.asarray(class_ids)[fused_stack.argmax(axis=0)]
    s2_pred = np.asarray(class_ids)[s2_stack.argmax(axis=0)]
    mismatch = float((s2f_pred != s1_pred).mean())
    return {
        "inst_total": inst_total,
        "inst_pass": inst_pass,
        "per_class_pass": per_class_pass,
        "no_instance_pairs": int(sum(1 for x in per_class_pass if x == 0)),
        "union_coverage": float(union.mean()),
        "s2f_s1_mismatch": mismatch,
        "s2_s1_mismatch": float((s2_pred != s1_pred).mean()),
        "areas": np.asarray(areas, dtype=np.int64),
        "s1_pred": s1_pred.astype(np.uint8),
        "s2f_pred": s2f_pred.astype(np.uint8),
        "s2_pred": s2_pred.astype(np.uint8),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--prompts-5", type=Path, required=True)
    parser.add_argument("--prompts-24", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sam3-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bpe", type=Path, required=True)
    parser.add_argument("--thresholds", default="0.50,0.30,0.10")
    parser.add_argument("--confidence-floor", type=float, default=0.0)
    parser.add_argument("--window-filter", choices=("preflight", "all"), default="preflight")
    args = parser.parse_args()

    # Import from the pinned SegEarth-OV3 checkout (its processor exposes the
    # semantic head and presence score needed by this preflight).
    import sys

    sys.path.insert(0, str(args.sam3_repo.resolve()))
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    out_dir = args.out_dir.resolve()
    (out_dir / "preds").mkdir(parents=True, exist_ok=True)

    windows = read_windows(args.windows, args.window_filter)
    manifest_rows = {
        json.loads(line)["sample_id"]: json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    prompt_sets = {
        "5": read_prompts(args.prompts_5),
        "24": read_prompts(args.prompts_24),
    }

    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = build_sam3_image_model(
        bpe_path=str(args.bpe.resolve()),
        checkpoint_path=str(args.checkpoint.resolve()),
        device="cuda",
    )
    model_load_s = time.time() - t0
    processor = Sam3Processor(
        model,
        resolution=1008,
        device="cuda",
        confidence_threshold=args.confidence_floor,
    )

    preflight_rows: list[dict] = []
    survival_rows: dict[tuple[str, float], dict] = {
        (name, t): {
            "prompt_set": name,
            "threshold": t,
            "inst_total": 0,
            "inst_pass": 0,
            "no_instance_pairs": 0,
            "window_class_pairs": 0,
            "union_coverage_values": [],
            "mismatch_values": [],
        }
        for name in prompt_sets
        for t in thresholds
    }
    s2_mismatch_values: dict[tuple[str, float], list[float]] = {}
    presence_rows: list[dict] = []
    mask_rows: list[dict] = []
    resource_rows: dict = {"model_load_s": model_load_s, "windows": []}

    for window in windows:
        window_id = window["window_id"]
        sample_id = window["sample_id"]
        col, row = int(window["col"]), int(window["row"])
        rgb, label = read_chip(manifest_rows[sample_id], args.scene_root, col, row)
        image = Image.fromarray(rgb, "RGB")
        win_resource: dict = {"window_id": window_id, "prompt_sets": {}}
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
            torch.cuda.synchronize()
            t_enc = time.time()
            state = processor.set_image(image)
            torch.cuda.synchronize()
            enc_s = time.time() - t_enc
            for name, prompts in prompt_sets.items():
                sem: list[np.ndarray] = []
                masks: list[np.ndarray] = []
                scores: list[np.ndarray] = []
                presence: list[float] = []
                prompt_times: list[float] = []
                for class_id, _original, prompt_text in prompts:
                    processor.reset_all_prompts(state)
                    torch.cuda.synchronize()
                    tp = time.time()
                    state = processor.set_text_prompt(prompt=prompt_text, state=state)
                    torch.cuda.synchronize()
                    prompt_times.append(time.time() - tp)
                    sem_i = state["semantic_mask_logits"].detach().float()
                    sem_i = sem_i.reshape(sem_i.shape[-2], sem_i.shape[-1]).cpu().numpy()
                    m_i = state["masks_logits"].detach().float()
                    if m_i.ndim > 1:
                        m_i = m_i.reshape(-1, m_i.shape[-2], m_i.shape[-1]).cpu().numpy()
                    else:
                        m_i = m_i.reshape(0, m_i.shape[-2], m_i.shape[-1]).cpu().numpy()
                    s_i = state["object_score"].detach().float().reshape(-1).cpu().numpy()
                    pres_i = float(state["presence_score"].detach().float().cpu())
                    sem.append(sem_i)
                    masks.append(m_i)
                    scores.append(s_i)
                    presence.append(pres_i)
                    presence_rows.append(
                        {
                            "window_id": window_id,
                            "prompt_set": name,
                            "class_id": class_id,
                            "prompt_en": prompt_text,
                            "presence_score": pres_i,
                            "semantic_mean": float(sem_i.mean()),
                            "semantic_max": float(sem_i.max()),
                            "instances_before": int(s_i.size),
                            "instances_ge_050": int((s_i > 0.5).sum()),
                        }
                    )
                presence_arr = np.asarray(presence, dtype=np.float32)
                class_ids = [c for c, _, _ in prompts]
                # Summary at every declared threshold; save predictions at the
                # highest threshold (0.50, the main configuration).
                baseline_arrays = None
                for threshold in thresholds:
                    result = classify_outputs(
                        sem, masks, scores, presence_arr, class_ids, threshold
                    )
                    key = (name, threshold)
                    surv = survival_rows[key]
                    surv["inst_total"] += result["inst_total"]
                    surv["inst_pass"] += result["inst_pass"]
                    surv["no_instance_pairs"] += result["no_instance_pairs"]
                    surv["window_class_pairs"] += len(prompts)
                    surv["union_coverage_values"].append(result["union_coverage"])
                    surv["mismatch_values"].append(result["s2f_s1_mismatch"])
                    s2_mismatch_values.setdefault(key, []).append(result["s2_s1_mismatch"])
                    if abs(threshold - thresholds[0]) < 1e-9:
                        baseline_arrays = (
                            result["s1_pred"],
                            result["s2f_pred"],
                            result["s2_pred"],
                        )
                        mask_rows.append(
                            {
                                "window_id": window_id,
                                "prompt_set": name,
                                "threshold": threshold,
                                "union_coverage": result["union_coverage"],
                                **percentile_summary(result["areas"]),
                                "small_area_fraction": float((result["areas"] < 16).mean())
                                if result["areas"].size
                                else None,
                            }
                        )
                        preflight_rows.append(
                            {
                                "window_id": window_id,
                                "prompt_set": name,
                                "threshold": threshold,
                                "inst_total": result["inst_total"],
                                "inst_pass": result["inst_pass"],
                                "no_instance_pairs": result["no_instance_pairs"],
                                "window_class_pairs": len(prompts),
                                "union_coverage": result["union_coverage"],
                                "s2f_s1_mismatch": result["s2f_s1_mismatch"],
                                "s2_s1_mismatch": result["s2_s1_mismatch"],
                            }
                        )
                        if name == "24":
                            cand_classes: list[int] = []
                            cand_scores: list[float] = []
                            cand_masks: list[np.ndarray] = []
                            for class_id, _orig, _prompt in prompts:
                                k = class_id - 1
                                s = scores[k]
                                m = masks[k]
                                keep = s > threshold
                                if keep.any():
                                    cand_classes.extend([class_id] * int(keep.sum()))
                                    cand_scores.extend(float(x) for x in s[keep])
                                    cand_masks.append((m[keep] > 0.5).astype(np.uint8))
                            if cand_masks:
                                stacked = np.concatenate(cand_masks, axis=0)
                            else:
                                stacked = np.zeros((0, 224, 224), dtype=np.uint8)
                            np.savez_compressed(
                                out_dir / "preds" / f"{window_id}_s2_24_masks.npz",
                                classes=np.asarray(cand_classes, dtype=np.uint8),
                                scores=np.asarray(cand_scores, dtype=np.float32),
                                masks=stacked,
                            )
                if baseline_arrays is not None:
                    s1p, s2fp, s2p = baseline_arrays
                    np.savez_compressed(
                        out_dir / "preds" / f"{window_id}_prompts{name}.npz",
                        s1=s1p,
                        s2f=s2fp,
                        s2=s2p,
                        label=label.astype(np.int16),
                    )
                win_resource["prompt_sets"][name] = {
                    "encode_s": enc_s,
                    "prompt_total_s": float(sum(prompt_times)),
                    "prompt_mean_s": float(np.mean(prompt_times)),
                    "n_classes": len(prompts),
                }
        resource_rows["windows"].append(win_resource)
        print(
            f"{window_id}: encode {enc_s:.3f}s "
            + " ".join(
                f"{n}:{win_resource['prompt_sets'][n]['prompt_total_s']:.2f}s" for n in prompt_sets
            ),
            flush=True,
        )

    # Aggregate survival table.
    survival_out = []
    for (name, threshold), surv in survival_rows.items():
        cov = np.asarray(surv.pop("union_coverage_values"), dtype=np.float64)
        mis = np.asarray(surv.pop("mismatch_values"), dtype=np.float64)
        survival_out.append(
            {
                **surv,
                "survival_fraction": (
                    surv["inst_pass"] / surv["inst_total"] if surv["inst_total"] else None
                ),
                "no_instance_pair_fraction": (
                    surv["no_instance_pairs"] / surv["window_class_pairs"]
                    if surv["window_class_pairs"]
                    else None
                ),
                "union_coverage_mean": float(cov.mean()) if cov.size else None,
                "s2f_s1_mismatch_mean": float(mis.mean()) if mis.size else None,
                "s2_s1_mismatch_mean": float(
                    np.mean(s2_mismatch_values.get((name, threshold), [0.0]))
                ),
            }
        )
    resource_rows["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    resource_rows["total_wall_seconds"] = round(time.time() - t0, 1)

    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(out_dir / "preflight_12.csv", preflight_rows)
    write_csv(out_dir / "instance_survival.csv", survival_out)
    write_csv(out_dir / "mask_quality.csv", mask_rows)
    write_csv(out_dir / "per_class_presence.csv", presence_rows)
    (out_dir / "resources.json").write_text(
        json.dumps(resource_rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote preflight outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

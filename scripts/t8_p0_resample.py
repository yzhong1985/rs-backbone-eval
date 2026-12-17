#!/usr/bin/env python3
"""P0.1 follow-up: split old 768 chips from the rest of full validation.

Uses the saved per-chip confusion matrices (no GPU inference):
* subtract the historical 64-chip/scene draw from the 11,520-chip full grid and
  report metrics for the old 768 vs remaining 10,752 chips;
* redraw fixed-checkpoint 64-chip/scene subsets and paired Concat - FT-B0 gaps;
* bootstrap footprint groups and report leave-one-group-out deltas.

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_p0_resample.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.t8 import mean_iou  # noqa: E402

from rs_backbone_eval.evaluation.label_groups import GID5_LABEL_LUT, merge_confusion  # noqa: E402

PAIRS = {
    "seed17": (
        "lim_mit_huge-T8-lim_t8_finetune_cos-17-v3",
        "lim_mit_huge-T8-lim_t8_decoder_olmo128-17-v1",
    ),
    "seed42": (
        "lim_mit_huge-T8-lim_t8_finetune_cos-42-v2",
        "lim_mit_huge-T8-lim_t8_decoder_olmo128-42-v1",
    ),
}
VAL_CHIPS_PER_SCENE = 64
N_DRAWS = 200
N_GROUP_BOOT = 2000
SEED = 20261217


def _miou(matrix: np.ndarray) -> float:
    return round(float(mean_iou(torch.from_numpy(matrix.astype(np.int64)), 0)), 6)


def _gid5(matrix: np.ndarray) -> float:
    merged = merge_confusion(matrix.astype(np.int64), GID5_LABEL_LUT, 6)
    return round(float(mean_iou(torch.from_numpy(merged), 1)), 6)


def _per_class(matrix: np.ndarray) -> dict:
    rows = matrix.sum(axis=1)
    cols = matrix.sum(axis=0)
    diag = np.diag(matrix)
    out = {}
    for cls in range(1, matrix.shape[0]):
        union = int(rows[cls] + cols[cls] - diag[cls])
        out[str(cls)] = {
            "iou": round(float(diag[cls] / union), 6) if union else None,
            "support": int(rows[cls]),
            "predicted": int(cols[cls]),
        }
    return out


def _sum_by_key(matrices: np.ndarray, keys: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in sorted(set(keys["group_id"].tolist())):
        mask = keys["group_id"] == name
        out[str(name)] = matrices[mask].sum(axis=0).astype(np.int64)
    return out


def _metrics(matrix: np.ndarray, group_matrices: dict[str, np.ndarray] | None = None) -> dict:
    out = {
        "miou": _miou(matrix),
        "gid5_merged_miou": _gid5(matrix),
        "per_class": _per_class(matrix),
    }
    if group_matrices is not None:
        out["per_group"] = {name: _miou(mat) for name, mat in sorted(group_matrices.items())}
    return out


def _pair_delta(
    base_matrix: np.ndarray,
    concat_matrix: np.ndarray,
    base_group: dict[str, np.ndarray],
    concat_group: dict[str, np.ndarray],
) -> dict:
    base_m, concat_m = _miou(base_matrix), _miou(concat_matrix)
    b_pc, c_pc = _per_class(base_matrix), _per_class(concat_matrix)
    per_class = {}
    for cls in b_pc:
        b_i, c_i = b_pc[cls]["iou"], c_pc[cls]["iou"]
        per_class[cls] = {
            "base": b_i,
            "concat": c_i,
            "delta": round(c_i - b_i, 6) if b_i is not None and c_i is not None else None,
            "base_support": b_pc[cls]["support"],
        }
    return {
        "base_miou": base_m,
        "concat_miou": concat_m,
        "delta": round(concat_m - base_m, 6),
        "per_class": per_class,
        "per_group_delta": {
            name: round(_miou(concat_group[name]) - _miou(base_group[name]), 6)
            for name in sorted(base_group)
        },
    }


def _pair_application(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path) as payload:
        return {key: payload[key] for key in payload.files}


def _key_index(full: dict[str, np.ndarray], draw: dict[str, np.ndarray]) -> np.ndarray:
    index = {}
    for i in range(len(full["sample_id"])):
        key = (
            str(full["sample_id"][i]),
            int(full["col"][i]),
            int(full["row"][i]),
        )
        index[key] = i
    out = []
    for i in range(len(draw["sample_id"])):
        key = (str(draw["sample_id"][i]), int(draw["col"][i]), int(draw["row"][i]))
        if key not in index:
            raise KeyError(f"old draw chip not found in full grid: {key}")
        out.append(index[key])
    return np.asarray(out, dtype=np.int64)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("/home/yzhong/rs-eval/audits/t8_oe128_v2_2026-12-17"),
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    audit_dir = args.audit_dir
    out_path = args.out or audit_dir / "p0_1_resample_summary.json"

    report: dict = {
        "format": "t8-p0-resample-v1",
        "audit_dir": str(audit_dir),
        "validation_chips_per_scene": VAL_CHIPS_PER_SCENE,
        "n_draws": N_DRAWS,
        "n_group_bootstrap": N_GROUP_BOOT,
        "seed": SEED,
        "pairs": {},
    }

    # Load all models and split old draw vs complement. The full and draw files
    # are saved by scripts/t8_p0_eval.py.
    models: dict[str, dict] = {}
    for pair_name, (base_id, concat_id) in PAIRS.items():
        pair_data = {}
        for role, run_id in (("base", base_id), ("concat", concat_id)):
            full = _pair_application(audit_dir / f"p0_1_{run_id}__full.npz")
            draw = _pair_application(audit_dir / f"p0_1_{run_id}__draw64.npz")
            idx = _key_index(full, draw)
            full_mat = full["matrix"].astype(np.int64)
            draw_mat = full_mat[idx]
            old_draw_mat = draw["matrix"].astype(np.int64)
            exact_match = bool(np.array_equal(draw_mat, old_draw_mat))
            if not exact_match:
                # Keep the old draw as recorded; subtracting per-chip full
                # entries is only exact when the re-evaluation matches.
                max_diff = int(np.abs(draw_mat - old_draw_mat).max())
                raise RuntimeError(
                    f"{run_id}: old draw64 matrices differ from full-grid subset "
                    f"(max abs diff {max_diff})"
                )
            rest_mat = full_mat.copy()
            rest_mat[idx] -= draw_mat
            if (rest_mat < 0).any():
                raise RuntimeError(f"{run_id}: negative complement matrix")
            full_keys = {k: full[k] for k in ("sample_id", "group_id", "col", "row", "scene")}
            draw_keys = {k: draw[k] for k in ("sample_id", "group_id", "col", "row", "scene")}
            rest_mask = np.ones(len(full_mat), dtype=bool)
            rest_mask[idx] = False
            rest_mat = full_mat[rest_mask]
            rest_keys = {k: v[rest_mask] for k, v in full_keys.items()}
            pair_data[role] = {
                "run_id": run_id,
                "full": full_mat,
                "full_keys": full_keys,
                "old": old_draw_mat,
                "old_keys": draw_keys,
                "rest": rest_mat,
                "rest_keys": rest_keys,
                "exact_match": exact_match,
            }
        models[pair_name] = pair_data

        # Per-model summaries.
        model_report = {}
        for role in ("base", "concat"):
            item = pair_data[role]
            old_group = _sum_by_key(item["old"], item["old_keys"])
            rest_group = _sum_by_key(item["rest"], item["rest_keys"])
            full_group = _sum_by_key(item["full"], item["full_keys"])
            old_m = _metrics(item["old"].sum(axis=0), old_group)
            rest_m = _metrics(item["rest"].sum(axis=0), rest_group)
            full_m = _metrics(item["full"].sum(axis=0), full_group)
            for metric in (old_m, rest_m, full_m):
                metric["chips"] = (
                    len(item["old"])
                    if metric is old_m
                    else len(item["rest"])
                    if metric is rest_m
                    else len(item["full"])
                )
            model_report[role] = {
                "run_id": item["run_id"],
                "old_768": old_m,
                "rest_10752": rest_m,
                "full_11520": full_m,
            }

        old_base_group = _sum_by_key(pair_data["base"]["old"], pair_data["base"]["old_keys"])
        old_concat_group = _sum_by_key(pair_data["concat"]["old"], pair_data["concat"]["old_keys"])
        rest_base_group = _sum_by_key(pair_data["base"]["rest"], pair_data["base"]["rest_keys"])
        rest_concat_group = _sum_by_key(
            pair_data["concat"]["rest"], pair_data["concat"]["rest_keys"]
        )
        full_base_group = _sum_by_key(pair_data["base"]["full"], pair_data["base"]["full_keys"])
        full_concat_group = _sum_by_key(
            pair_data["concat"]["full"], pair_data["concat"]["full_keys"]
        )
        pair_report = {
            "models": model_report,
            "old_768": _pair_delta(
                pair_data["base"]["old"].sum(axis=0),
                pair_data["concat"]["old"].sum(axis=0),
                old_base_group,
                old_concat_group,
            ),
            "rest_10752": _pair_delta(
                pair_data["base"]["rest"].sum(axis=0),
                pair_data["concat"]["rest"].sum(axis=0),
                rest_base_group,
                rest_concat_group,
            ),
            "full_11520": _pair_delta(
                pair_data["base"]["full"].sum(axis=0),
                pair_data["concat"]["full"].sum(axis=0),
                full_base_group,
                full_concat_group,
            ),
        }
        # Redraw fixed-checkpoint 64-chip/scene subsets.
        base_full = pair_data["base"]
        concat_full = pair_data["concat"]
        full_keys = base_full["full_keys"]
        scenes = sorted(set(full_keys["sample_id"].tolist()))
        scene_indices = {name: np.where(full_keys["sample_id"] == name)[0] for name in scenes}
        rng = np.random.default_rng(SEED)
        draw_base = np.empty((N_DRAWS, 25, 25), dtype=np.int64)
        draw_concat = np.empty((N_DRAWS, 25, 25), dtype=np.int64)
        for draw_i in range(N_DRAWS):
            selected = []
            for name in scenes:
                pool = scene_indices[name]
                take = min(VAL_CHIPS_PER_SCENE, len(pool))
                selected.append(rng.choice(pool, size=take, replace=False))
            idx = np.concatenate(selected)
            draw_base[draw_i] = base_full["full"][idx].sum(axis=0)
            draw_concat[draw_i] = concat_full["full"][idx].sum(axis=0)
        base_scores = np.array([_miou(m) for m in draw_base])
        concat_scores = np.array([_miou(m) for m in draw_concat])
        deltas = concat_scores - base_scores
        old_delta = pair_report["old_768"]["delta"]
        old_percentile = round(float((deltas <= old_delta).mean() * 100), 2)
        old_base = pair_report["old_768"]["base_miou"]
        old_concat = pair_report["old_768"]["concat_miou"]
        pair_report["redraw_64_per_scene"] = {
            "n_draws": N_DRAWS,
            "seed": SEED,
            "base_miou": {
                "mean": round(float(base_scores.mean()), 6),
                "std": round(float(base_scores.std()), 6),
                "quantiles_025_50_975": [
                    round(float(x), 6) for x in np.quantile(base_scores, [0.025, 0.5, 0.975])
                ],
                "old_draw": old_base,
                "old_percentile": round(float((base_scores <= old_base).mean() * 100), 2),
            },
            "concat_miou": {
                "mean": round(float(concat_scores.mean()), 6),
                "std": round(float(concat_scores.std()), 6),
                "quantiles_025_50_975": [
                    round(float(x), 6) for x in np.quantile(concat_scores, [0.025, 0.5, 0.975])
                ],
                "old_draw": old_concat,
                "old_percentile": round(float((concat_scores <= old_concat).mean() * 100), 2),
            },
            "delta_concat_minus_base": {
                "mean": round(float(deltas.mean()), 6),
                "std": round(float(deltas.std()), 6),
                "quantiles_025_50_975": [
                    round(float(x), 6) for x in np.quantile(deltas, [0.025, 0.5, 0.975])
                ],
                "fraction_positive": round(float((deltas > 0).mean()), 4),
                "old_draw_delta": old_delta,
                "old_delta_percentile": old_percentile,
            },
        }
        # Footprint-group bootstrap and leave-one-group-out.
        groups = sorted(full_base_group)
        base_group_stack = np.stack([full_base_group[g] for g in groups])
        concat_group_stack = np.stack([full_concat_group[g] for g in groups])
        group_deltas = [
            _miou(concat_group_stack[i]) - _miou(base_group_stack[i]) for i in range(len(groups))
        ]
        boot_rng = np.random.default_rng(SEED + 1)
        boot_deltas = []
        for _ in range(N_GROUP_BOOT):
            pick = boot_rng.integers(0, len(groups), size=len(groups))
            boot_deltas.append(
                _miou(concat_group_stack[pick].sum(axis=0))
                - _miou(base_group_stack[pick].sum(axis=0))
            )
        boot_deltas_arr = np.asarray(boot_deltas)
        loo = {}
        for i, g in enumerate(groups):
            keep = [j for j in range(len(groups)) if j != i]
            b_mat = base_group_stack[keep].sum(axis=0)
            c_mat = concat_group_stack[keep].sum(axis=0)
            loo[g] = round(_miou(c_mat) - _miou(b_mat), 6)
        pair_report["footprint_group_analysis"] = {
            "n_groups": len(groups),
            "groups": {
                g: {
                    "base": _miou(base_group_stack[i]),
                    "concat": _miou(concat_group_stack[i]),
                    "delta": round(group_deltas[i], 6),
                }
                for i, g in enumerate(groups)
            },
            "n_groups_positive_delta": int(sum(d > 0 for d in group_deltas)),
            "group_delta_mean": round(float(np.mean(group_deltas)), 6),
            "group_delta_std": round(float(np.std(group_deltas)), 6),
            "bootstrap_resample_groups": {
                "mean": round(float(boot_deltas_arr.mean()), 6),
                "std": round(float(boot_deltas_arr.std()), 6),
                "quantiles_025_50_975": [
                    round(float(x), 6) for x in np.quantile(boot_deltas_arr, [0.025, 0.5, 0.975])
                ],
                "fraction_positive": round(float((boot_deltas_arr > 0).mean()), 4),
            },
            "leave_one_group_out_delta": loo,
        }
        report["pairs"][pair_name] = pair_report

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    for pair_name, pair in report["pairs"].items():
        redraw = pair["redraw_64_per_scene"]["delta_concat_minus_base"]
        print(
            f"{pair_name}: old768 delta={pair['old_768']['delta'] * 100:+.2f} pt, "
            f"rest10752 delta={pair['rest_10752']['delta'] * 100:+.2f} pt, "
            f"full delta={pair['full_11520']['delta'] * 100:+.2f} pt; "
            f"redraw delta mean={redraw['mean'] * 100:+.2f} pt, "
            f"old percentile={redraw['old_delta_percentile']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

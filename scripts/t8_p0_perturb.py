#!/usr/bin/env python3
"""P0.3 OE branch dependence on the full validation set (Decoder Concat models).

Runs fixed checkpoints with the encoder/fused decoder computed once per batch,
then evaluates OE perturbations: normal, zero (mask kept), residual bypass,
cross-footprint-group donor, intra-chip shuffle and chip mean.  Saves overall,
per-class, per-footprint-group metrics and prediction-change rates.

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_p0_perturb.py --run-id <decoder_run_id>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.arms import decode_aef  # noqa: E402
from lim_worker.t8 import mean_iou, normalise  # noqa: E402
from lim_worker.t8_eval_common import (  # noqa: E402
    chip_keys,
    load_t8_run,
    make_eval_dataset,
)

from rs_backbone_eval.evaluation.label_groups import (  # noqa: E402
    GID5_LABEL_LUT,
    merge_confusion,
)
from rs_backbone_eval.gf2_chips import IGNORE_INDEX  # noqa: E402

DEFAULT_MANIFEST = (
    "/geodata/rs-eval/data/manifests/T8/"
    "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
)
OUT_DIR = Path("/home/yzhong/rs-eval/audits/t8_oe128_v2_2026-12-17")
MODES = ("normal", "zero", "bypass", "cross_scene", "shuffle", "mean")


def _stretch_metrics(matrix: np.ndarray) -> dict:
    m = torch.from_numpy(matrix.astype(np.int64))
    merged = merge_confusion(matrix.astype(np.int64), GID5_LABEL_LUT, 6)
    rows = matrix.sum(axis=1)
    cols = matrix.sum(axis=0)
    diag = np.diag(matrix)
    per_class = {}
    for cls in range(1, 25):
        union = int(rows[cls] + cols[cls] - diag[cls])
        per_class[str(cls)] = {
            "iou": round(float(diag[cls] / union), 6) if union else None,
            "support": int(rows[cls]),
        }
    return {
        "miou": round(float(mean_iou(m, 0)), 6),
        "gid5_merged_miou": round(float(mean_iou(torch.from_numpy(merged), 1)), 6),
        "per_class": per_class,
    }


def cross_scene_donors(dataset) -> tuple[np.ndarray, dict]:
    """Preload a donor cache window for every dataset chip from another group."""
    rows = dataset.rows
    scene_groups = [row["group_id"] for row in rows]
    scene_ids = [row["sample_id"] for row in rows]
    valid_share = []
    for row in rows:
        summary = json.loads((dataset.aef_root / row["sample_id"] / "summary.json").read_text())
        valid_share.append(float(summary.get("valid_sample_share", 1.0)))
    donor_scene: dict[int, int] = {}
    for s_idx in range(len(rows)):
        candidates = [j for j in range(len(rows)) if scene_groups[j] != scene_groups[s_idx]]
        if not candidates:
            raise RuntimeError("validation has fewer than two footprint groups")
        donor_scene[s_idx] = min(
            candidates,
            key=lambda j: (abs(valid_share[j] - valid_share[s_idx]), scene_ids[j]),
        )
    n = len(dataset)
    dims = int(dataset.embedding_dims)
    size = int(dataset.aef_size)
    donor_codes = np.empty((n, dims, size, size), dtype=np.int8)
    positions = np.zeros(n, dtype=np.int64)
    same_grid = 0
    missing_grid = 0
    donor_summary = {}
    for s_idx in range(len(rows)):
        target_indices = [i for i, chip in enumerate(dataset.chips) if chip.scene == s_idx]
        if not target_indices:
            continue
        d_idx = donor_scene[s_idx]
        donor_index, _, _, _, donor_cache = dataset._scene_aef(d_idx)
        donor_keys = np.asarray(list(donor_index.keys()), dtype=np.int64)
        donor_origins = {key: int(pos) for key, pos in donor_index.items()}
        for i in target_indices:
            chip = dataset.chips[i]
            key = (int(chip.col), int(chip.row))
            if key in donor_origins:
                pos = donor_origins[key]
                same_grid += 1
            else:
                missing_grid += 1
                d = ((donor_keys - np.asarray(key)) ** 2).sum(axis=1)
                pos = int(np.argmin(d))
            positions[i] = pos
            donor_codes[i] = np.asarray(donor_cache[pos], dtype=np.int8)
        donor_summary[scene_ids[s_idx]] = {
            "donor_scene": scene_ids[d_idx],
            "donor_group": scene_groups[d_idx],
            "group_disjoint": bool(scene_groups[d_idx] != scene_groups[s_idx]),
            "target_valid_share": valid_share[s_idx],
            "donor_valid_share": valid_share[d_idx],
            "chips": len(target_indices),
        }
    return donor_codes, {
        "scenes": donor_summary,
        "same_grid_position_fraction": round(same_grid / max(n, 1), 6),
        "fallback_nearest_position_chips": int(missing_grid),
    }


def perturb_shuffle(
    aef: torch.Tensor, valid: torch.Tensor, chip_indices: torch.Tensor, seed: int
) -> torch.Tensor:
    """Permute complete 128-d vectors only among valid positions of each chip."""
    out = aef.clone()
    batch, dims = aef.shape[0], aef.shape[1]
    for j in range(batch):
        pos = torch.nonzero(valid[j, 0].reshape(-1) > 0.5, as_tuple=False).flatten()
        if pos.numel() <= 1:
            continue
        rng = np.random.default_rng(seed + int(chip_indices[j]))
        perm = torch.from_numpy(rng.permutation(pos.numel())).to(aef.device)
        flat = out[j].reshape(dims, -1)
        values = flat[:, pos].clone()
        flat[:, pos] = values[:, perm]
    return out


def perturb_mean(aef: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Replace each valid position by the chip's valid-position channel mean."""
    out = aef.clone()
    batch, dims = aef.shape[0], aef.shape[1]
    for j in range(batch):
        pos = torch.nonzero(valid[j, 0].reshape(-1) > 0.5, as_tuple=False).flatten()
        if pos.numel() == 0:
            continue
        flat = out[j].reshape(dims, -1)
        mean = flat[:, pos].mean(dim=1, keepdim=True)
        flat[:, pos] = mean.expand(-1, pos.numel())
    return out


def _decoder_logits(
    model,
    fused: torch.Tensor,
    normalized: torch.Tensor,
    aef: torch.Tensor,
    valid: torch.Tensor,
    *,
    bypass: bool,
) -> torch.Tensor:
    if bypass:
        logits = model.head.classifier(fused)
    else:
        residual = model.fusion(fused, aef, valid)
        logits = model.head.classifier(fused + residual)
    if tuple(logits.shape[-2:]) != tuple(normalized.shape[-2:]):
        logits = F.interpolate(
            logits, size=tuple(normalized.shape[-2:]), mode="bilinear", align_corners=False
        )
    return logits.float()


@torch.no_grad()
def evaluate(
    bundle: dict,
    dataset,
    group_names: list[str],
    group_index: np.ndarray,
    modes: tuple[str, ...],
    *,
    device: str,
    batch_size: int,
    workers: int,
    seed: int,
    donor_codes: np.ndarray | None,
) -> tuple[dict, dict[str, np.ndarray]]:
    model = bundle["model"]
    encoder = bundle["encoder"]
    mean, std = bundle["mean"], bundle["std"]
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False)
    group_mats = {
        mode: torch.zeros(len(group_names), 25, 25, dtype=torch.int64, device=device)
        for mode in modes
    }
    if "cross_scene" in modes:
        group_mats["cross_normal_common"] = torch.zeros(
            len(group_names), 25, 25, dtype=torch.int64, device=device
        )
    scored = {mode: 0 for mode in modes}
    changed = {mode: 0 for mode in modes}
    offset = 0
    started = time.time()
    group_t = torch.as_tensor(group_index, dtype=torch.long, device=device)
    for batch in loader:
        image = batch["image"].to(device)
        target = batch["label"].to(device).long()
        raw_codes = batch["aef"].to(device)
        aef, valid = decode_aef(raw_codes)
        bsz = int(image.shape[0])
        chip_ids = torch.arange(offset, offset + bsz, dtype=torch.long, device=device)
        donor_aef = donor_valid = None
        donor_combined = None
        if "cross_scene" in modes:
            if donor_codes is None:
                raise RuntimeError("donor codes missing")
            donor_raw = torch.from_numpy(
                np.ascontiguousarray(donor_codes[offset : offset + bsz])
            ).to(device)
            donor_aef, donor_valid = decode_aef(donor_raw)
            donor_combined = valid * donor_valid
        with torch.autocast("cuda", dtype=torch.bfloat16):
            normalized = normalise(image.float(), mean, std)
            feats = encoder(normalized)
            fused = model.head.decode_fused(feats)
            logits_by_mode: dict[str, torch.Tensor] = {}
            if "normal" in modes:
                logits_by_mode["normal"] = _decoder_logits(
                    model, fused, normalized, aef, valid, bypass=False
                )
            if "zero" in modes:
                logits_by_mode["zero"] = _decoder_logits(
                    model,
                    fused,
                    normalized,
                    torch.zeros_like(aef),
                    valid,
                    bypass=False,
                )
            if "bypass" in modes:
                logits_by_mode["bypass"] = _decoder_logits(
                    model, fused, normalized, aef, valid, bypass=True
                )
            if "cross_scene" in modes:
                assert donor_aef is not None and donor_combined is not None
                logits_by_mode["cross_scene"] = _decoder_logits(
                    model,
                    fused,
                    normalized,
                    donor_aef * donor_combined,
                    donor_combined,
                    bypass=False,
                )
            if "shuffle" in modes:
                aef_shuffle = perturb_shuffle(aef, valid, chip_ids, seed)
                logits_by_mode["shuffle"] = _decoder_logits(
                    model, fused, normalized, aef_shuffle, valid, bypass=False
                )
            if "mean" in modes:
                aef_mean = perturb_mean(aef, valid)
                logits_by_mode["mean"] = _decoder_logits(
                    model, fused, normalized, aef_mean, valid, bypass=False
                )
        if not all(torch.isfinite(logits).all() for logits in logits_by_mode.values()):
            raise RuntimeError(f"non-finite logits in {bundle['run_id']}")
        pred_normal = logits_by_mode.get("normal", next(iter(logits_by_mode.values()))).argmax(1)
        common_up = None
        if "cross_scene" in modes:
            assert donor_combined is not None
            common_up = (
                F.interpolate(
                    donor_combined.float(), size=tuple(normalized.shape[-2:]), mode="nearest"
                )[:, 0]
                > 0.5
            )
        for mode, logits in logits_by_mode.items():
            pred = logits.argmax(1)
            mask = target != IGNORE_INDEX
            if mode == "cross_scene":
                assert common_up is not None
                mask = mask & common_up
            scored[mode] += int(mask.sum().item())
            changed[mode] += int(((pred != pred_normal) & mask).sum().item())
            for j in range(bsz):
                mask_j = mask[j]
                if not bool(mask_j.any()):
                    continue
                t = target[j][mask_j]
                p = pred[j][mask_j]
                counts = torch.zeros(625, dtype=torch.int64, device=device)
                counts.scatter_add_(
                    0,
                    t * 25 + p,
                    torch.ones_like(t, dtype=torch.int64),
                )
                group_mats[mode][int(group_t[offset + j])] += counts.reshape(25, 25)
                if mode == "cross_scene":
                    p_norm = pred_normal[j][mask_j]
                    counts_n = torch.zeros(625, dtype=torch.int64, device=device)
                    counts_n.scatter_add_(
                        0,
                        t * 25 + p_norm,
                        torch.ones_like(t, dtype=torch.int64),
                    )
                    group_mats["cross_normal_common"][int(group_t[offset + j])] += counts_n.reshape(
                        25, 25
                    )
        offset += bsz
    if offset != len(dataset):
        raise RuntimeError(f"processed {offset} chips, expected {len(dataset)}")
    group_np = {mode: matrix.cpu().numpy() for mode, matrix in group_mats.items()}
    normal_total = group_np["normal"].sum(axis=0)
    report = {
        "seconds": round(time.time() - started, 1),
        "groups": group_names,
        "modes": {},
    }
    for mode in modes:
        mode_group = group_np[mode]
        total = mode_group.sum(axis=0)
        reference_group = (
            group_np["cross_normal_common"] if mode == "cross_scene" else group_np["normal"]
        )
        reference_total = reference_group.sum(axis=0)
        group_report = {}
        for i, name in enumerate(group_names):
            miou = float(mean_iou(torch.from_numpy(mode_group[i]), 0))
            ref = float(mean_iou(torch.from_numpy(reference_group[i]), 0))
            group_report[name] = {
                "miou": round(miou, 6),
                "reference_miou": round(ref, 6),
                "delta": round(miou - ref, 6),
            }
        entry = {
            **_stretch_metrics(total),
            "reference_miou": round(float(mean_iou(torch.from_numpy(reference_total), 0)), 6),
            "delta_vs_normal": round(
                float(mean_iou(torch.from_numpy(total), 0))
                - float(mean_iou(torch.from_numpy(reference_total), 0)),
                6,
            ),
            "per_group": group_report,
            "scored_labelled_pixels": scored[mode],
            "prediction_change_rate": round(changed[mode] / max(scored[mode], 1), 6),
        }
        if mode == "cross_scene":
            entry["scoring_region"] = (
                "labelled pixels where both target and donor 16x16 valid masks "
                "are valid (upsampled nearest)"
            )
            entry["normal_all_labels_miou"] = round(
                float(mean_iou(torch.from_numpy(normal_total), 0)), 6
            )
        else:
            entry["scoring_region"] = "all labelled pixels"
        report["modes"][mode] = entry
    return report, group_np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_RUNS_ROOT", "/geodata/rs-eval/runs")),
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_MANIFEST", DEFAULT_MANIFEST)),
    )
    ap.add_argument(
        "--scene-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")),
    )
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--expected-normal-miou", type=float, default=None)
    args = ap.parse_args()
    modes = tuple(part.strip() for part in args.modes.split(",") if part.strip())
    unknown = sorted(set(modes) - set(MODES))
    if unknown:
        raise ValueError(f"unknown modes: {unknown}")
    if "normal" not in modes:
        raise ValueError("normal mode is required as the reference")
    manifest = args.manifest.expanduser().resolve()
    scene_root = args.scene_root.expanduser().resolve()
    bundle = load_t8_run(
        args.run_id, args.runs_root, manifest, REPO / "configs", device=args.device
    )
    if bundle["arm"] != "Decoder":
        raise RuntimeError(f"{args.run_id} is {bundle['arm']}, expected Decoder")
    dataset = make_eval_dataset(bundle, manifest, "validation", scene_root, draw=False)
    keys = chip_keys(dataset)
    group_names = sorted(set(keys["group_id"].tolist()))
    group_lookup = {name: i for i, name in enumerate(group_names)}
    chip_group = np.asarray([group_lookup[str(name)] for name in keys["group_id"]], dtype=np.int64)
    donor_codes, donor_summary = (None, None)
    if "cross_scene" in modes:
        print("building cross-footprint-group donor cache ...", flush=True)
        donor_codes, donor_summary = cross_scene_donors(dataset)
    print(
        f"{args.run_id} chips={len(dataset)} modes={modes} batch={args.batch_size}",
        flush=True,
    )
    report, group_np = evaluate(
        bundle,
        dataset,
        group_names,
        chip_group,
        modes,
        device=args.device,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
        donor_codes=donor_codes,
    )
    if "normal" in report["modes"]:
        normal_miou = report["modes"]["normal"]["miou"]
        if (
            args.expected_normal_miou is not None
            and abs(normal_miou - args.expected_normal_miou) > 2e-5
        ):
            raise RuntimeError(
                f"normal mIoU {normal_miou:.6f} != expected {args.expected_normal_miou:.6f}"
            )
    report.update(
        {
            "format": "t8-p0.3-perturb-v1",
            "run_id": args.run_id,
            "protocol_id": bundle["protocol_id"],
            "seed": bundle["record"].get("seed"),
            "checkpoint_sha256": bundle["checkpoint_sha256"],
            "manifest": str(manifest),
            "manifest_sha256": bundle["manifest_sha256"],
            "git_commit": bundle["git_commit"],
            "embedding_source": bundle["source"],
            "embedding_dims": bundle["dims"],
            "embedding_root": str(bundle["embedding_root"]),
            "batch_size": args.batch_size,
            "modes_run": list(modes),
            "mode_definitions": {
                "normal": "correct OE + original valid mask",
                "zero": "OE tensor zeroed, valid mask kept, branch path active",
                "bypass": "skip Decoder fusion residual; joint-finetuned image path kept",
                "cross_scene": "donor OE from another footprint group; common valid mask scoring",
                "shuffle": "complete 128-d vectors permuted among valid positions within chip",
                "mean": "valid-position channel mean broadcast back to valid positions",
            },
            "cross_scene_donors": donor_summary,
            "group_matrices": "saved alongside JSON in the .npz file",
        }
    )
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"p0_3_{args.run_id}"
    (out_dir / f"{stem}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        out_dir / f"{stem}.npz",
        groups=np.asarray(group_names),
        **{f"group_matrix_{mode}": matrix for mode, matrix in group_np.items()},
    )
    for mode, entry in report["modes"].items():
        print(
            f"{mode:12s} miou={entry['miou']:.6f} "
            f"delta={entry['delta_vs_normal'] * 100:+.2f}pt "
            f"change={entry['prediction_change_rate']:.4f} "
            f"px={entry['scored_labelled_pixels']:,}",
            flush=True,
        )
    print(f"seconds={report['seconds']} wrote {out_dir / (stem + '.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""P0.1 full-validation (or historical 64-chip) inference for a T8 run.

Saves per-chip 25x25 confusion matrices so downstream scripts can compute
full-grid metrics, footprint-group tables, and per-scene 64-chip resampling
without re-running the GPU models.

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_p0_eval.py --run-id lim_mit_huge-T8-lim_t8_finetune_cos-17-v3 \
        --mode draw64 --expected-miou 0.4417399427
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.t8 import aef_extraction_fingerprint  # noqa: E402
from lim_worker.t8_eval_common import (  # noqa: E402
    chip_keys,
    load_t8_run,
    make_eval_dataset,
    per_chip_confusions,
    summarize_confusions,
)

DEFAULT_MANIFEST = (
    "/geodata/rs-eval/data/manifests/T8/"
    "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--mode", choices=["draw64", "full"], required=True)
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
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/yzhong/rs-eval/audits/t8_oe128_v2_2026-12-17"),
    )
    ap.add_argument("--split", default="validation")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--expected-miou", type=float, default=None)
    ap.add_argument("--skip-audit-checks", action="store_true")
    args = ap.parse_args()

    manifest = args.manifest.expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if args.mode == "full" and args.split != "validation":
        raise ValueError("P0 full-grid mode is only for validation")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_t8_run(
        args.run_id,
        args.runs_root,
        manifest,
        REPO / "configs",
        device=args.device,
    )
    record = bundle["record"]
    tags = record.get("tags") or {}
    fingerprint = None
    if bundle["use_embedding"]:
        fingerprint = aef_extraction_fingerprint(
            manifest,
            bundle["embedding_root"],
            bundle["aef_year"],
            splits=("train", "validation"),
            aef_size=bundle["aef_size"],
            source=bundle["source"],
        )
        recorded = tags.get("aef_fingerprint")
        if not args.skip_audit_checks and recorded and recorded != fingerprint:
            raise RuntimeError(f"{args.run_id} embedding fingerprint mismatch")
    dataset = make_eval_dataset(
        bundle,
        manifest,
        args.split,
        args.scene_root.expanduser().resolve(),
        draw=args.mode == "draw64",
    )
    keys = chip_keys(dataset)
    print(
        f"{args.run_id} mode={args.mode} split={args.split} chips={len(dataset)} "
        f"arm={bundle['arm']} protocol={bundle['protocol_id']}",
        flush=True,
    )
    started = time.time()
    matrices = per_chip_confusions(
        bundle,
        dataset,
        device=args.device,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    elapsed = time.time() - started
    summary = summarize_confusions(matrices, keys, num_classes=bundle["num_classes"])
    summary.update(
        {
            "format": "t8-p0-perchip-v1",
            "run_id": args.run_id,
            "protocol_id": bundle["protocol_id"],
            "arm": bundle["arm"],
            "seed": record.get("seed"),
            "mode": args.mode,
            "split": args.split,
            "manifest": str(manifest),
            "manifest_sha256": bundle["manifest_sha256"],
            "checkpoint_sha256": bundle["checkpoint_sha256"],
            "git_commit": bundle["git_commit"],
            "embedding_source": bundle["source"] if bundle["use_embedding"] else None,
            "embedding_dims": bundle["dims"] if bundle["use_embedding"] else None,
            "embedding_root": str(bundle["embedding_root"]) if bundle["embedding_root"] else None,
            "embedding_fingerprint": fingerprint,
            "seconds": round(elapsed, 1),
            "n_chips": int(len(dataset)),
        }
    )
    npz_path = args.out_dir / f"p0_1_{args.run_id}__{args.mode}.npz"
    json_path = args.out_dir / f"p0_1_{args.run_id}__{args.mode}.json"
    np.savez_compressed(npz_path, matrix=matrices, **keys)
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"miou={summary['miou']:.6f} gid5={summary['gid5_merged_miou']:.6f} "
        f"chips={summary['chips']} seconds={elapsed:.1f} -> {json_path}",
        flush=True,
    )
    if args.expected_miou is not None and abs(summary["miou"] - args.expected_miou) > 2e-5:
        print(
            f"MISMATCH expected {args.expected_miou:.6f}, got {summary['miou']:.6f}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

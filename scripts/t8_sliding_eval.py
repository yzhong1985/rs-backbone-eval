#!/usr/bin/env python3
"""Full-image sliding-window evaluation for a trained T8 B0 checkpoint.

Used by the 224-vs-512 resolution probe: both arms are scored on the same
scenes, the same ``label>0`` pixels, and the same 50% overlap, with every pixel
scored exactly once (the dataset's ``score_box``). The formal locked test still
goes through ``rs-eval dispatch --action evaluate``; this script is for the
validation comparison and per-class IoU.

Run with the LIM worker environment::

    PYTHONPATH=src:workers/lim/src uv run --project workers/lim \
        --with rasterio python scripts/t8_sliding_eval.py \
        --run-id <run_id> --split validation --stride 112 \
        --out /tmp/opencode/ab224-val.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "workers" / "lim" / "src"))

import torch  # noqa: E402
from lim_worker.arms import ArmModel  # noqa: E402
from lim_worker.mit import mit_huge  # noqa: E402
from lim_worker.t8 import (  # noqa: E402
    CHANNELS,
    NUM_CLASSES,
    confusion,
    forward,
    mean_iou,
    normalise,
)
from torch.utils.data import DataLoader  # noqa: E402

from rs_backbone_eval.evaluation.confusion import ConfusionMatrix  # noqa: E402
from rs_backbone_eval.gf2_chips import Gf2Chips, load_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_RUNS_ROOT", "/geodata/rs-eval/runs")),
    )
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--scene-root", type=Path, default=None)
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    ap.add_argument("--stride", type=int, default=None, help="default chip // 2")
    ap.add_argument("--limit-scenes", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.runs_root / args.run_id
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if record.get("status") != "completed":
        raise SystemExit(f"{args.run_id} is {record.get('status')}, not completed")
    tags = record.get("tags") or {}
    if tags.get("arm") != "B0":
        raise SystemExit(f"{args.run_id} is arm {tags.get('arm')!r}; this script handles B0")
    chip = int(tags.get("chip_size") or 224)
    stride = args.stride or chip // 2
    if not 0 < stride <= chip:
        raise SystemExit(f"stride {stride} must be in (0, {chip}]")
    scene_root = (
        args.scene_root or Path(tags.get("scene_root") or "/geodata/Five-Billion-Pixels").resolve()
    )
    manifest = args.manifest or Path(
        __import__("os").environ.get(
            "RS_EVAL_MANIFEST",
            "/geodata/rs-eval/data/manifests/T8/"
            "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl",
        )
    )
    rows = load_split(manifest, args.split)
    if args.limit_scenes:
        rows = rows[: args.limit_scenes]
    dataset = Gf2Chips(scene_root, rows, bands=4, chip=chip, stride=stride)
    dataset.set_chips(dataset.full_grid())
    if len(dataset) == 0:
        raise SystemExit("no chips to score")
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.workers, shuffle=False
    )

    state = torch.load(run_dir / "t8" / "best.pt", map_location="cpu", weights_only=True)
    encoder = mit_huge(in_chans=4)
    encoder.load_state_dict(state["encoder"], strict=True)
    model = ArmModel("B0", CHANNELS, NUM_CLASSES)
    model.head.load_state_dict(state["head"], strict=True)
    device = "cuda"
    encoder, model = encoder.to(device), model.to(device)
    encoder.eval()
    model.head.eval()
    mean = torch.tensor(state["mean"], device=device).view(1, 4, 1, 1)
    std = torch.tensor(state["std"], device=device).view(1, 4, 1, 1)

    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    started = time.time()
    with torch.no_grad():
        for batch in loader:
            image = normalise(batch["image"].cuda().float(), mean, std)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = forward(encoder, model, image, None)
            pred = logits.argmax(dim=1).cpu()
            target = batch["label"]
            if "score_box" in batch:
                boxes = batch["score_box"]
                if isinstance(boxes, (list, tuple)):
                    boxes = torch.stack([torch.as_tensor(box) for box in boxes])
                for sample, (x0, y0, x1, y1) in enumerate(boxes.tolist()):
                    matrix += confusion(
                        pred[sample : sample + 1, y0:y1, x0:x1],
                        target[sample : sample + 1, y0:y1, x0:x1],
                    )
            else:
                matrix += confusion(pred, target)
    elapsed = time.time() - started
    if int(matrix.sum()) == 0:
        raise SystemExit("evaluation has no valid pixels")
    scorer = ConfusionMatrix.from_counts(matrix.numpy().astype("int64"))
    classes = scorer.present_classes(ground_truth_only=False)
    per_class = {int(c): round(float(scorer.iou(c)), 6) for c in classes}
    result = {
        "run_id": args.run_id,
        "split": args.split,
        "chip_size": chip,
        "stride": stride,
        "scenes": len(rows),
        "chips_scored": len(dataset),
        "pixels": int(matrix.sum()),
        "miou": round(float(mean_iou(matrix)), 6),
        "per_class_iou": per_class,
        "seconds": round(elapsed, 1),
        "checkpoint_sha256": hashlib.sha256((run_dir / "t8" / "best.pt").read_bytes()).hexdigest(),
    }
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

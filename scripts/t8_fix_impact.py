#!/usr/bin/env python3
"""Compare a post-fix T8 run with its pre-fix counterpart.

Prints validation/test mean IoU, selected epoch and wall time for both runs and
the deltas. The old run is a *combined* before/after: geometry, training order
and protocol changes can all contribute, so the delta is an impact estimate,
not a clean ablation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(run_id: str, runs_root: Path) -> dict:
    path = runs_root / run_id / "run.json"
    if not path.is_file():
        return {"run_id": run_id, "missing": True}
    record = json.loads(path.read_text(encoding="utf-8"))
    metrics = {}
    for metric in record.get("metrics") or []:
        if metric.get("name") == "mean_iou":
            metrics[metric.get("split")] = metric.get("value")
    training = record.get("training") or {}
    tags = record.get("tags") or {}
    return {
        "run_id": run_id,
        "status": record.get("status"),
        "commit": (record.get("git_commit") or "")[:8],
        "protocol": record.get("protocol_id"),
        "seed": record.get("seed"),
        "arm": tags.get("arm"),
        "aef": tags.get("aef_mode"),
        "inject": tags.get("inject_mode"),
        "filter": tags.get("train_label_filter"),
        "selected_epoch": tags.get("selected_epoch"),
        "val": metrics.get("validation"),
        "test": metrics.get("test"),
        "wall_h": None
        if training.get("wall_time_seconds") is None
        else round(training["wall_time_seconds"] / 3600, 2),
    }


def find_eval(train_run: str, runs_root: Path) -> dict | None:
    """Completed locked-test evaluate whose tags.train_run is this training run."""
    best = None
    for path in runs_root.glob("*/run.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        tags = record.get("tags") or {}
        if tags.get("train_run") != train_run or tags.get("test_evaluated") != "yes":
            continue
        if record.get("status") != "completed":
            continue
        for metric in record.get("metrics") or []:
            if metric.get("name") == "mean_iou" and metric.get("split") == "test":
                best = {
                    "run_id": record.get("run_id"),
                    "test": metric.get("value"),
                    "commit": (record.get("git_commit") or "")[:8],
                }
    return best


def delta(new, old):
    if new is None or old is None:
        return None
    return round((new - old) * 100, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--runs-root", type=Path, default=Path("/geodata/rs-eval/runs"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    new = load(args.new, args.runs_root)
    old = load(args.old, args.runs_root)
    if not args.json:
        new_eval = find_eval(args.new, args.runs_root)
        old_eval = find_eval(args.old, args.runs_root)
        if new_eval:
            new["test"] = new_eval["test"]
        if old_eval:
            old["test"] = old_eval["test"]
    out = {
        "new": new,
        "old": old,
        "delta_pp": {
            "val": delta(new.get("val"), old.get("val")),
            "test": delta(new.get("test"), old.get("test")),
        },
        "note": "old is pre-fix; delta mixes geometry/order/protocol changes",
    }
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    print(
        f"new {new['run_id']}  status={new.get('status')}  "
        f"epoch={new.get('selected_epoch')}  val={new.get('val')}  test={new.get('test')}  "
        f"wall={new.get('wall_h')}h  commit={new.get('commit')}"
    )
    print(
        f"old {old['run_id']}  status={old.get('status')}  "
        f"epoch={old.get('selected_epoch')}  val={old.get('val')}  test={old.get('test')}  "
        f"wall={old.get('wall_h')}h  commit={old.get('commit')}"
    )
    print(
        f"delta  val={out['delta_pp']['val']} pt  test={out['delta_pp']['test']} pt  "
        f"(old is pre-fix; combined impact)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Did the model actually use the AEF branch?  Gate / FiLM / adaLN statistics.

Loads a trained ``lim_t8_r_gate`` / ``_film`` / ``_adaln`` checkpoint and runs a
fixed validation draw through the encoder and the conditioning modules.  For
every deep stage it reports the residual branch's magnitude relative to the
feature it modifies, plus the gate or gamma/beta distribution:

* gate  -> mean sigmoid(gate), fraction below 0.1, ||gate*delta|| / ||feature||
* film  -> mean |gamma|, fraction |gamma| < 0.01, ||gamma*h+beta|| / ||h||
* adaln -> the same on the LayerNorm-ed feature

A branch ratio near zero means the optimiser kept the injector at its
zero-initialised identity: the AEF content was ignored, not "washed out" by
capacity.  This is the diagnostic that distinguishes the two explanations.

Usage (from a deployment directory):

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_inject_stats.py \
        --run-id lim_mit_huge-T8-lim_t8_r_gate-17-v2 \
        --manifest .../T8/<sha>.jsonl --out /tmp/gate17.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.arms import ArmModel, decode_aef  # noqa: E402
from lim_worker.mit import mit_huge  # noqa: E402
from lim_worker.t8 import CHANNELS, T8_ARM_SPECS, chips_for, normalise  # noqa: E402


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def add(stats: dict, key: str, value: float, weight: int = 1) -> None:
    item = stats.setdefault(key, {"sum": 0.0, "n": 0})
    item["sum"] += float(value) * weight
    item["n"] += weight


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path(os.environ.get("RS_EVAL_RUNS_ROOT", "/geodata/rs-eval/runs")),
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path(os.environ.get("RS_EVAL_MANIFEST", ""))
    )
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chips-per-scene", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    run_dir = args.runs_root / args.run_id
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    tags = record.get("tags") or {}
    protocol_id = record["protocol_id"]
    spec = T8_ARM_SPECS.get(protocol_id, {"arm": "B0", "aef": "real"})
    inject = spec.get("inject", "mlp")
    if spec.get("arm") != "R" or inject not in ("gate", "film", "adaln"):
        raise SystemExit(f"{protocol_id} is not a gate/film/adaln arm (inject={inject!r})")
    protocol = load_yaml(args.repo / "configs/protocols" / f"{protocol_id}.yaml")
    chip = int(protocol.get("chip_size") or 224)
    aef_root = Path(
        tags.get("aef_root") or "/home/yzhong/rs-eval-cache/t8-aef2017-v2/extract"
    ).resolve()
    aef_year = protocol.get("aef_year") or 2017

    state = torch.load(run_dir / "t8" / "best.pt", map_location="cpu", weights_only=True)
    encoder = mit_huge(in_chans=4)
    encoder.load_state_dict(state["encoder"], strict=True)
    model = ArmModel("R", CHANNELS, 25, inject_mode=inject)
    model.head.load_state_dict(state["head"], strict=True)
    model.injectors.load_state_dict(state["injectors"], strict=True)
    device = args.device
    encoder, model = encoder.to(device).eval(), model.to(device).eval()
    mean = torch.tensor(state["mean"], device=device).view(1, 4, 1, 1)
    std = torch.tensor(state["std"], device=device).view(1, 4, 1, 1)

    dataset = chips_for(
        args.manifest,
        "validation",
        Path(os.environ.get("RS_EVAL_FBP_ROOT", "/geodata/Five-Billion-Pixels")).resolve(),
        aef_root=aef_root,
        aef_mode="real",
        aef_year=aef_year,
        chip=chip,
    )
    dataset.set_chips(dataset.draw(args.chips_per_scene, 17))
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    stats: dict[str, dict[str, float]] = {}
    samples = 0
    with torch.no_grad():
        for batch in loader:
            image = normalise(batch["image"].to(device).float(), mean, std)
            aef, _ = decode_aef(batch["aef"].to(device))
            feats = encoder(image)
            for stage in model.deep_levels:
                feature = feats[stage]
                aef_i = F.interpolate(
                    aef, size=feature.shape[-2:], mode="bilinear", align_corners=False
                )
                injector = model.injectors[str(stage)]
                z = injector.trunk(aef_i)
                weight = int(feature.shape[0])
                scale = float(feature.abs().mean()) + 1e-12
                if injector.mode == "gate":
                    g = torch.sigmoid(injector.gate(z))
                    branch = g * injector.delta(z)
                    add(stats, f"s{stage}.gate_mean", g.mean(), weight)
                    add(stats, f"s{stage}.gate_std", g.std(), weight)
                    add(stats, f"s{stage}.gate_frac_lt_0.1", (g < 0.1).float().mean(), weight)
                    add(stats, f"s{stage}.branch_ratio", branch.abs().mean() / scale, weight)
                else:
                    gamma, beta = injector.mod(z).chunk(2, dim=1)
                    if injector.mode == "film":
                        branch = gamma * feature + beta
                    else:
                        channels = feature.shape[1]
                        normed = F.layer_norm(feature.permute(0, 2, 3, 1), (channels,)).permute(
                            0, 3, 1, 2
                        )
                        branch = gamma * normed + beta
                    add(stats, f"s{stage}.gamma_abs_mean", gamma.abs().mean(), weight)
                    add(stats, f"s{stage}.gamma_std", gamma.std(), weight)
                    add(
                        stats,
                        f"s{stage}.gamma_frac_lt_0.01",
                        (gamma.abs() < 0.01).float().mean(),
                        weight,
                    )
                    add(stats, f"s{stage}.beta_abs_mean", beta.abs().mean(), weight)
                    add(stats, f"s{stage}.branch_ratio", branch.abs().mean() / scale, weight)
            samples += int(image.shape[0])

    out = {
        "run_id": args.run_id,
        "protocol_id": protocol_id,
        "inject_mode": inject,
        "samples": samples,
        "chips_per_scene": args.chips_per_scene,
        "stages": {},
    }
    for key, value in sorted(stats.items()):
        stage, name = key.split(".", 1)
        out["stages"].setdefault(stage, {})[name] = round(value["sum"] / max(value["n"], 1), 6)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["stages"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

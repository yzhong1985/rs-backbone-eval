#!/usr/bin/env python3
"""Cache S0 (LIM) probabilities on a fixed subset of T8 windows.

Reads a windows CSV produced by ``scripts/t8_sam_lim_prep.py`` (or ``--all``
not supported here; use the 768 row file) and writes float16 probabilities.

Example:
    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_sam_lim_s0_cache.py --run-id ... \
        --manifest ... --windows /path/windows_768.csv --out /path/s0.npz
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.mit import mit_huge  # noqa: E402
from lim_worker.t8 import (  # noqa: E402
    CHANNELS,
    T8_ARM_SPECS,
    ArmModel,
    normalise,
)

from rs_backbone_eval.gf2_chips import Chip, Gf2Chips, load_split  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-root", type=Path, default=Path("/geodata/rs-eval/runs"))
    parser.add_argument("--config-root", type=Path, default=REPO / "configs")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    run_dir = args.runs_root / args.run_id
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if record.get("status") != "completed" or (record.get("tags") or {}).get("superseded"):
        raise RuntimeError(f"{args.run_id} is not a completed usable run")
    protocol_path = args.config_root / "protocols" / f"{record['protocol_id']}.yaml"
    import yaml

    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    protocol_id = record["protocol_id"]
    spec = T8_ARM_SPECS.get(protocol_id, {"arm": "B0", "aef": "real"})
    arm = spec["arm"]
    if arm != "B0":
        raise RuntimeError(f"S0 cache supports image-only B0 runs, got arm {arm!r}")
    scheme = protocol.get("label_scheme") or "fbp24"
    num_classes = 25 if scheme == "fbp24" else 6
    input_bands = int(protocol.get("input_bands") or 4)
    if int((record.get("tags") or {}).get("input_bands", "4")) != input_bands:
        raise RuntimeError("run input_bands tag disagrees with protocol")
    checkpoint = run_dir / "t8" / "best.pt"
    if sha256_file(checkpoint) != record.get("model_checkpoint_sha256"):
        raise RuntimeError("checkpoint SHA-256 mismatch")

    with args.windows.open(encoding="utf-8", newline="") as handle:
        windows = list(csv.DictReader(handle))
    split_rows = load_split(args.manifest, "validation")
    scene_index = {row["sample_id"]: index for index, row in enumerate(split_rows)}
    dataset = Gf2Chips(
        args.scene_root,
        split_rows,
        bands=input_bands,
        chip=224,
    )
    chips = [
        Chip(scene_index[win["sample_id"]], int(win["col"]), int(win["row"])) for win in windows
    ]
    dataset.set_chips(chips)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = mit_huge(in_chans=input_bands)
    encoder.load_state_dict(state["encoder"], strict=True)
    model = ArmModel("B0", CHANNELS, num_classes)
    model.head.load_state_dict(state["head"], strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, model = encoder.to(device).eval(), model.to(device).eval()
    mean = torch.tensor(state["mean"], device=device).view(1, input_bands, 1, 1)
    std = torch.tensor(state["std"], device=device).view(1, input_bands, 1, 1)

    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False
    )
    probs: dict[str, np.ndarray] = {}
    offset = 0
    with torch.no_grad():
        for batch in loader:
            image = normalise(batch["image"].to(device).float(), mean, std)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model.head(encoder(image), output_size=tuple(image.shape[-2:]))
            if not torch.isfinite(logits).all():
                raise RuntimeError("non-finite logits")
            p = torch.softmax(logits.float(), dim=1).cpu().numpy().astype(np.float16)
            labels = batch["label"].numpy().astype(np.int16)
            for j in range(p.shape[0]):
                window = windows[offset + j]
                probs[f"{window['window_id']}__probs"] = p[j]
                probs[f"{window['window_id']}__label"] = labels[j]
            offset += p.shape[0]
    if offset != len(windows):
        raise RuntimeError(f"scored {offset} windows, expected {len(windows)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **probs)
    meta = {
        "run_id": args.run_id,
        "protocol_id": protocol_id,
        "input_bands": input_bands,
        "num_classes": num_classes,
        "windows": str(args.windows),
        "manifest": str(args.manifest),
        "checkpoint_sha256": record["model_checkpoint_sha256"],
        "out": str(args.out),
        "n_windows": len(windows),
    }
    args.out.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out} ({len(windows)} windows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

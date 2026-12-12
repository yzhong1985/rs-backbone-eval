#!/usr/bin/env python3
"""T15 (b3 general change) first baseline: frozen LIM Siamese |f2-f1|.

The pre-cut b3 tiles are 512x512 JPEG pairs (A=pre, B=post) with binary
0/1 PNG masks. The model is the T14 change head (shared UPerNet over the
absolute feature difference of the frozen LIM encoder), so this is a direct
re-use of the repo's change-detection architecture on the new data.

This is a standalone diagnostic, not a ledger run: it writes metrics and the
best head to --out. It uses the T15 manifest built by
scripts/build_t15_manifest.py.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.mit import load_encoder, mit_huge  # noqa: E402
from lim_worker.t14 import (  # noqa: E402
    ChangeHead,
    Normalisation,
    change_loss,
    change_scores,
    encode,
)

from rs_backbone_eval.evaluation.confusion import ConfusionMatrix  # noqa: E402

TASK = "T15"
CLASSES = 2


def rows_by_split(manifest: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["task_id"] != TASK:
            raise ValueError(f"{row['sample_id']}: not a T15 row")
        out[row["split"]].append(row)
    return out


class ChangeTiles(Dataset):
    def __init__(self, rows: list[dict], root: Path, *, train: bool, seed: int = 0):
        self.rows = rows
        self.root = root
        self.train = train
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        a = np.asarray(Image.open(self.root / row["image_paths"][0]).convert("RGB"))
        b = np.asarray(Image.open(self.root / row["image_paths"][1]).convert("RGB"))
        mask = np.asarray(Image.open(self.root / row["label_path"]).convert("L"))
        if self.train:
            # Deterministic per (seed, epoch, tile): a wall-clock seed made the
            # same command produce a different baseline on every rerun.
            rng = random.Random(f"{self.seed}-{self.epoch}-{index}")
            if rng.random() < 0.5:
                a, b, mask = a[:, ::-1], b[:, ::-1], mask[:, ::-1]
            if rng.random() < 0.5:
                a, b, mask = a[::-1], b[::-1], mask[::-1]
            k = rng.randrange(4)
            if k:
                a = np.rot90(a, k)
                b = np.rot90(b, k)
                mask = np.rot90(mask, k)
        return {
            "t1": torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))),
            "t2": torch.from_numpy(np.ascontiguousarray(b.transpose(2, 0, 1))),
            "label": torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64))),
            "index": index,
        }


@torch.no_grad()
def score(encoder, head, norm, rows, root, batch: int, workers: int) -> dict:
    # Validation and test must run with dropout off.  Leaving the head in train
    # mode made two scores of the same weights disagree (review 2026-12-12 P1).
    head.eval()
    loader = DataLoader(ChangeTiles(rows, root, train=False), batch_size=batch, num_workers=workers)
    matrix = ConfusionMatrix(CLASSES)
    for batch_data in loader:
        t1 = batch_data["t1"]
        t2 = batch_data["t2"]
        logits = head(encode(encoder, t1, norm), encode(encoder, t2, norm), output_size=(512, 512))
        pred = logits.argmax(dim=1).cpu().numpy()
        truth = batch_data["label"].numpy()
        matrix.update(truth, pred)
    return change_scores(matrix)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/geodata/cd_dataset"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path(os.environ.get("LIM_CHECKPOINT", ""))
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--change-weight", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"LIM checkpoint not found: {args.checkpoint}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    splits = rows_by_split(args.manifest)
    for name in ("train", "validation", "test"):
        if not splits[name]:
            raise ValueError(f"manifest has no {name} rows")
        if args.limit:
            splits[name] = splits[name][: args.limit]

    device = args.device
    encoder = mit_huge(in_chans=3)
    counts = load_encoder(args.checkpoint, encoder)
    if counts["missing"] or counts["unexpected"]:
        raise RuntimeError(f"LIM encoder did not load cleanly: {counts}")
    encoder = encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    dtype = torch.float16 if device == "cuda" else torch.float32
    if device == "cuda":
        encoder = encoder.half()
    norm = Normalisation(device, dtype)

    head = ChangeHead().to(device)
    train_set = ChangeTiles(splits["train"], args.data_root, train=True, seed=args.seed)
    loader = DataLoader(
        train_set,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    best = {"change_f1": -1.0, "epoch": 0, "val": None}
    started = time.time()
    for epoch in range(args.epochs):
        head.train()
        train_set.epoch = epoch
        total = 0.0
        for batch_data in loader:
            t1 = batch_data["t1"]
            t2 = batch_data["t2"]
            target = batch_data["label"].to(device)
            logits = head(
                encode(encoder, t1, norm), encode(encoder, t2, norm), output_size=(512, 512)
            )
            loss = change_loss(logits, target, None, args.change_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
        val = score(
            encoder, head, norm, splits["validation"], args.data_root, args.batch, args.workers
        )
        print(
            f"epoch {epoch + 1}: loss {total / max(len(loader), 1):.4f} "
            f"val change_f1 {val['change_f1']:.4f} iou {val['change_iou']:.4f}",
            flush=True,
        )
        if val["change_f1"] > best["change_f1"]:
            best = {"change_f1": val["change_f1"], "epoch": epoch + 1, "val": val}
            torch.save(
                {"epoch": epoch + 1, "head": head.state_dict(), "val": val},
                args.out.with_suffix(".pt"),
            )

    # The protocol selects the validation-best head.  The old code saved it but
    # then scored the test split with the last epoch's (unselected) weights, so
    # best_epoch and the delivered checkpoint disagreed with the test score
    # (review 2026-12-12 P1).
    best_path = args.out.with_suffix(".pt")
    if not best_path.is_file():
        raise RuntimeError("training produced no validation-best checkpoint")
    selected = torch.load(best_path, map_location=device, weights_only=True)
    head.load_state_dict(selected["head"])
    test = score(encoder, head, norm, splits["test"], args.data_root, args.batch, args.workers)
    result = {
        "task": TASK,
        "manifest": str(args.manifest),
        "checkpoint": str(args.checkpoint),
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "change_weight": args.change_weight,
        "seed": args.seed,
        "train_tiles": len(splits["train"]),
        "val_tiles": len(splits["validation"]),
        "test_tiles": len(splits["test"]),
        "best_epoch": best["epoch"],
        "best_val": best["val"],
        "test_weights": "validation_best",
        "test": test,
        "seconds": round(time.time() - started, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build the T15 (b3 general change) manifest from the pre-cut 512 tiles.

b3-only: 71 scenes, 40/14/17; the tile manifest is otherwise shared with b2,
so filter by the scenes whose batch is b3 in raw/scenes.json. Paths are
relative to /geodata/cd_dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from rs_backbone_eval.contracts import ManifestSample
from rs_backbone_eval.data.manifest import (
    audit_task_manifest,
    publish_staged_manifest,
    staging_manifest_path,
    write_manifest,
)
from rs_backbone_eval.registry import Registry

ROOT = Path("/geodata/cd_dataset")
MANIFEST_DIR = Path("/geodata/rs-eval/data/manifests/T15")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=MANIFEST_DIR)
    args = parser.parse_args()

    scenes = json.loads((args.root / "raw/scenes.json").read_text(encoding="utf-8"))
    b3 = {row["scene"] for row in scenes if row["batch"] == "b3"}
    if not b3:
        raise SystemExit("no b3 scenes in raw/scenes.json")

    rows = list(csv.DictReader((args.root / "tiles/manifest.csv").open(encoding="utf-8")))
    samples: list[ManifestSample] = []
    for row in rows:
        if row["task"] != "gen" or row["scene"] not in b3:
            continue
        split_dir = row["split"]
        split = "validation" if split_dir == "val" else split_dir
        tile = row["tile"]
        base = f"tiles/gen/{split_dir}"
        image_a = args.root / base / "A" / f"{tile}.jpg"
        image_b = args.root / base / "B" / f"{tile}.jpg"
        label = args.root / base / "label" / f"{tile}.png"
        for path in (image_a, image_b, label):
            if not path.is_file():
                raise FileNotFoundError(path)
        samples.append(
            ManifestSample(
                task_id="T15",
                sample_id=tile,
                group_id=row["scene"],
                split=split,
                image_paths=[f"{base}/A/{tile}.jpg", f"{base}/B/{tile}.jpg"],
                label_path=f"{base}/label/{tile}.png",
                sensor="bing",
                bands=["RED", "GREEN", "BLUE"],
                timestamps=["pre", "post"],
                temporal_mask=[True, True],
                crs=None,
                transform=None,
                gsd_m=1.0,
                checksum=sha256(label),
                window=[0, 0, 512, 512],
                valid_fraction=1.0,
            )
        )
    if not samples:
        raise SystemExit("no b3 gen tiles selected")

    task = next(
        t
        for t in Registry(Path(__file__).resolve().parents[1] / "configs").tasks()
        if t.task_id == "T15"
    )
    # The staging name must not end in .jsonl: latest_manifest globs *.jsonl
    # and could select it while the audit is still running. Audit first, then
    # atomically rename inside the same directory.
    temp = staging_manifest_path(args.out_dir)
    try:
        digest = write_manifest(temp, samples)
        audit = audit_task_manifest(temp, task)
        print(f"scenes {len(b3)} tiles {len(samples)} sha {digest}")
        print("audit valid", audit.valid, "splits", dict(audit.split_counts))
        for error in audit.all_errors():
            print("ERROR", error)
        if not audit.valid:
            print("refusing to publish an invalid manifest")
            return 1
        final = args.out_dir / f"{digest}.jsonl"
        publish_staged_manifest(temp, final, digest)
        print(final)
        return 0
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())

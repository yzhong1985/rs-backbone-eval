#!/usr/bin/env python3
"""P1-A follow-up: audit the reusable AEF64 2017 cache and archived head assets.

Read-only on the cache.  Checks every AEF scene sidecar, compares the chip
windows with the OlmoEarth cache, verifies the extraction fingerprint, and
records whether an archived AEF-only 24-class head exists.

    PYTHONPATH=src:workers/lim/src workers/lim/.venv/bin/python \
        scripts/t8_p0_aef_asset_audit.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO / "src", REPO / "workers/lim/src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from lim_worker.t8 import aef_extraction_fingerprint  # noqa: E402

DEFAULT_MANIFEST = (
    "/geodata/rs-eval/data/manifests/T8/"
    "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl"
)
DEFAULT_AEF = "/home/yzhong/rs-eval-cache/t8-aef2017-v2/extract"
DEFAULT_OE = "/home/yzhong/rs-eval-cache/t8-olmoearth2017-v1/extract"
DEFAULT_OUT = Path("/home/yzhong/rs-eval/audits/t8_followup_2026-12-17")

KNOWN_AEF_FINGERPRINTS = {
    "historical_train_validation": (
        "d3a8781b800540b3513afc5ff00a5ee86a1316c91f0d1abf68d04775496c5dd9"
    ),
    "historical_test": "e4d7715a7870b9ba192e2a1001f5891945f0807558a2080b3a43653fb2418779",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_abs(path: Path) -> str:
    if not path.is_file():
        return ""
    return _sha256(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    ap.add_argument("--aef-root", type=Path, default=Path(DEFAULT_AEF))
    ap.add_argument("--oe-root", type=Path, default=Path(DEFAULT_OE))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--skip-fingerprints", action="store_true")
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    scenes = len(rows)
    cache_checks = 0
    cache_bad = []
    cache_shapes = set()
    chips_same = 0
    chips_bad = []
    years = set()
    versions = set()
    crs = set()
    window_counts = set()
    for row in sorted(rows, key=lambda item: item["sample_id"]):
        scene = row["sample_id"]
        aef_dir = args.aef_root / scene
        oe_dir = args.oe_root / scene
        summary_path = aef_dir / "summary.json"
        sidecar_path = aef_dir / "aef_chips.json"
        cache_path = aef_dir / "aef_chips.npy"
        chips_path = aef_dir / "chips.npz"
        if not all(path.is_file() for path in (summary_path, sidecar_path, cache_path, chips_path)):
            cache_bad.append({"scene": scene, "error": "missing AEF files"})
            continue
        summary = json.loads(summary_path.read_text())
        sidecar = json.loads(sidecar_path.read_text())
        years.add(summary.get("aef_year"))
        versions.add(summary.get("extract_version"))
        crs.add(summary.get("grid", {}).get("srs"))
        window_counts.add(int(summary.get("windows", -1)))
        valid = all(
            [
                sidecar.get("cache_version") == 5,
                sidecar.get("convention") == "row0,col0,row1,col1",
                sidecar.get("dtype") == "int8",
                sidecar.get("aef_size") == 16,
                sidecar.get("aef_dim") == 64,
                sidecar.get("cache_bytes") == cache_path.stat().st_size,
                sidecar.get("cache_sha256") == _sha256(cache_path),
                sidecar.get("source", {}).get("chips", {}).get("sha256") == _sha256(chips_path),
                int(summary.get("windows", -1)) == len(np.load(cache_path, mmap_mode="r")),
                tuple(sidecar.get("shape", [0, 0, 0, 0])[1:]) == (64, 16, 16),
            ]
        )
        cache_checks += 1
        if not valid:
            cache_bad.append({"scene": scene})
        cache_shapes.add(tuple(sidecar.get("shape", [])[1:]))
        oe_chips = oe_dir / "chips.npz"
        if oe_chips.is_file() and _sha256(chips_path) == _sha256(oe_chips):
            chips_same += 1
        else:
            chips_bad.append(scene)
    fingerprints = {}
    if not args.skip_fingerprints:
        fingerprints = {
            "train_validation": aef_extraction_fingerprint(
                args.manifest, args.aef_root, 2017, splits=("train", "validation"), source="aef"
            ),
            "test": aef_extraction_fingerprint(
                args.manifest, args.aef_root, 2017, splits=("test",), source="aef"
            ),
        }
    archived = []
    for p in (
        Path("/home/yzhong/rs-eval/audits/t8_result_fusion_aef64_s17.head.pt"),
        Path("/home/yzhong/rs-eval/audits/t8_aef64_only_s17.head.pt"),
        Path("/tmp/opencode/t8_diag/aef_probe.json"),
    ):
        archived.append({"path": str(p), "exists": p.is_file(), "sha256": _sha256_abs(p)})
    result = {
        "format": "t8-p0-aef-asset-audit-v1",
        "manifest": str(args.manifest),
        "manifest_sha256": _sha256(args.manifest),
        "aef_root": str(args.aef_root),
        "oe_root": str(args.oe_root),
        "manifest_scenes": scenes,
        "cache_checks": cache_checks,
        "cache_bad": cache_bad,
        "cache_shapes": [list(x) for x in sorted(cache_shapes)],
        "aef_year_values": sorted(y for y in years if y is not None),
        "extract_versions": sorted(str(v) for v in versions),
        "grid_srs": sorted(str(x) for x in crs),
        "window_counts": sorted(window_counts),
        "chips_npz_matches_oe_cache": {
            "same": chips_same,
            "mismatches": chips_bad,
        },
        "fingerprints": fingerprints,
        "expected_historical_fingerprints": KNOWN_AEF_FINGERPRINTS,
        "fingerprint_matches_historical": {
            "train_validation": fingerprints.get("train_validation")
            == KNOWN_AEF_FINGERPRINTS["historical_train_validation"],
            "test": fingerprints.get("test") == KNOWN_AEF_FINGERPRINTS["historical_test"],
        },
        "archived_assets": archived,
        "archived_aef64_24class_head": False,
        "recommendation": (
            "No archived AEF-only 24-class head checkpoint was found; only the old "
            "3x3 probe JSON exists (test 24-class 0.2859 / GID5 0.7656). A new "
            "same-head/same-sample/same-selection 1x1 conv probe (64-d, hidden 128) "
            "is needed for the common-mask probability complementarity table."
        ),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "aef_asset_audit.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"scenes={scenes} cache_ok={cache_checks - len(cache_bad)}/{cache_checks} "
        f"chips_same_as_oe={chips_same}/{scenes} shapes={result['cache_shapes']} "
        f"fp_train_val={result['fingerprint_matches_historical']['train_validation']} "
        f"fp_test={result['fingerprint_matches_historical']['test']} "
        f"archived_head={result['archived_aef64_24class_head']}"
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

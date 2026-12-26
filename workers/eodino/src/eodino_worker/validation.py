"""Manifest validation shared by EO-DINO probe and training entry points."""

from __future__ import annotations

import json
from pathlib import Path

from rs_backbone_eval.data.manifest import (
    TaskManifestAudit,
    audit_task_manifest,
    manifest_sha256,
)
from rs_backbone_eval.registry import TaskSpec

# Five-Billion-Pixels official 108/12/30 split used by all T8 runs (docs/design
# T8_EO-DINO and docs/reports/T8_完整说明). Its footprint groups leak between
# train and test; this is a documented property of the official split, not a
# green light for arbitrary leaked manifests (review 2026-12-26 P1).
T8_OFFICIAL_MANIFEST_SHA256 = "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85"
REQUIRED_EO_DINO_SPLITS = ("train", "validation", "test")


def audit_eodino_manifest(path: Path, task_spec: TaskSpec) -> TaskManifestAudit:
    """Validate a manifest before any checkpoint or backbone weights are loaded.

    Schema/band/sensor/time/split errors are always rejected. EO-DINO probe and
    training need all three train/validation/test splits even when the task
    registry only declares ``train`` as required. Group leakage is rejected for
    every task except the pinned official T8 manifest, whose documented
    train/test footprint overlap is retained and recorded in run tags instead
    of silently failing all T8 runs.
    """
    axis_path = Path(path)
    audit = audit_task_manifest(axis_path, task_spec)
    strict_errors = audit.error_count - len(audit.leakage)
    if strict_errors:
        raise ValueError(
            f"manifest audit failed with {strict_errors} errors: {audit.all_errors()[:3]}"
        )
    missing = [split for split in REQUIRED_EO_DINO_SPLITS if audit.split_counts.get(split, 0) == 0]
    if missing:
        raise ValueError(
            f"manifest audit failed: missing required split(s): {', '.join(missing)} "
            f"(got {dict(audit.split_counts)})"
        )
    if audit.leakage:
        digest = manifest_sha256(axis_path)
        official_t8 = task_spec.task_id == "T8" and digest == T8_OFFICIAL_MANIFEST_SHA256
        if not official_t8:
            first = next(iter(audit.leakage.items()))
            raise ValueError(
                f"manifest audit failed: {len(audit.leakage)} group(s) span several "
                f"splits (e.g. {first[0]} in {', '.join(first[1])}); refusing to "
                "use a leaked split"
            )
    if task_spec.task_id == "T11P":
        missing: list[str] = []
        invalid: list[str] = []
        with axis_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("task_id") != "T11P":
                    continue
                sample_id = str(row.get("sample_id", "?"))
                aux = row.get("aux_paths") or {}
                indices = aux.get("frame_indices")
                digest = aux.get("dates_s2_sha256")
                if not indices or not digest:
                    missing.append(sample_id)
                    continue
                try:
                    parsed = [int(value) for value in str(indices).split(",") if value.strip()]
                except ValueError:
                    parsed = []
                if len(parsed) != 4 or len(set(parsed)) != 4:
                    invalid.append(f"{sample_id}:frame_indices={indices!r}")
                if (
                    not isinstance(digest, str)
                    or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest.lower())
                ):
                    invalid.append(f"{sample_id}:dates_s2_sha256={digest!r}")
        if missing:
            raise ValueError(
                f"T11P manifest has {len(missing)} row(s) without pinned "
                f"frame_indices/dates_s2_sha256 (e.g. {missing[:3]}); rebuild it "
                "from verified sidecar dates and stack frames"
            )
        if invalid:
            raise ValueError(
                f"T11P manifest has malformed date pins (e.g. {invalid[:3]}); "
                "rebuild it from verified sidecar dates and stack frames"
            )
    return audit

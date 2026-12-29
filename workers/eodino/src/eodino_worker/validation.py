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
# Pinned manifests for the two PASTIS-HD tracks (T11 carries the date digest,
# 20-bin indices and S2 stack digest; T11P carries the 2019 frame indices and
# date digest; its ManifestSample.checksum is the S2 stack digest).
T11_OFFICIAL_MANIFEST_SHA256 = "6caa62c33a86e5bdf3fc8527b25f9fc131883963925994162e72dbab06b3daa6"
T11P_OFFICIAL_MANIFEST_SHA256 = "f5d10bed84e176e4f20e3b4a847683b8337493e9b0b15ae0869d637ad6d0f651"
FORMAL_PASTIS_SPLITS = {
    "T11": (T11_OFFICIAL_MANIFEST_SHA256, 1455, 482, 496),
    "T11P": (T11P_OFFICIAL_MANIFEST_SHA256, 1455, 482, 496),
}
REQUIRED_EO_DINO_SPLITS = ("train", "validation", "test")


def require_formal_pastis_manifest(
    path: Path,
    task_id: str,
    train_count: int,
    validation_count: int,
    test_count: int,
) -> None:
    """Refuse formal T11/T11P runs on anything other than the fixed manifest.

    Formal runs must cover exactly the pinned 1,455 / 482 / 496 members; a
    shrunken or regenerated manifest is only accepted when the caller marks
    the run as smoke with explicit limit env flags (review 2026-12-29 P2).
    """
    if task_id not in FORMAL_PASTIS_SPLITS:
        raise ValueError(f"no fixed formal manifest declared for task {task_id}")
    expected_sha, exp_train, exp_val, exp_test = FORMAL_PASTIS_SPLITS[task_id]
    got_counts = (train_count, validation_count, test_count)
    expected_counts = (exp_train, exp_val, exp_test)
    if got_counts != expected_counts:
        raise ValueError(
            f"{task_id} formal run requires the fixed manifest splits "
            f"{exp_train}/{exp_val}/{exp_test} (train/val/test), got "
            f"{train_count}/{validation_count}/{test_count}; run reduced data as a "
            "smoke with explicit limit env flags"
        )
    actual_sha = manifest_sha256(path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"{task_id} formal run requires the fixed manifest sha256 {expected_sha}; "
            f"got {actual_sha}; run reduced/diagnostic data as a smoke with explicit "
            "limit env flags"
        )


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
    if task_spec.task_id == "T11":
        missing: list[str] = []
        invalid: list[str] = []
        with axis_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("task_id") != "T11":
                    continue
                sample_id = str(row.get("sample_id", "?"))
                aux = row.get("aux_paths") or {}
                indices = aux.get("frame_indices")
                digest = aux.get("dates_s2_sha256")
                s2_digest = aux.get("s2_sha256")
                if not indices or not digest or not s2_digest:
                    missing.append(sample_id)
                    continue
                try:
                    parsed = [int(value) for value in str(indices).split(",") if value.strip()]
                except ValueError:
                    parsed = []
                if len(parsed) != 20 or len(set(parsed)) != 20 or parsed != sorted(parsed):
                    invalid.append(f"{sample_id}:frame_indices={indices!r}")
                for name, value in (("dates_s2_sha256", digest), ("s2_sha256", s2_digest)):
                    if (
                        not isinstance(value, str)
                        or len(value) != 64
                        or any(char not in "0123456789abcdef" for char in value.lower())
                    ):
                        invalid.append(f"{sample_id}:{name}={value!r}")
        if missing:
            raise ValueError(
                f"T11 manifest has {len(missing)} row(s) without pinned "
                f"frame_indices/dates_s2_sha256/s2_sha256 (e.g. {missing[:3]}); rebuild "
                "it from verified sidecar dates and S2 stacks"
            )
        if invalid:
            raise ValueError(
                f"T11 manifest has malformed date/stack pins (e.g. {invalid[:3]}); "
                "rebuild it from verified sidecar dates and S2 stacks"
            )
    return audit

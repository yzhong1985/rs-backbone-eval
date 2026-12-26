"""Review 2026-12-26 regressions: budget axes, LIM T8 provenance, T16 input identity."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from rs_backbone_eval.contracts import RunRecord
from rs_backbone_eval.matrix import condition_checkpoint, is_reduced_run, variant_key
from rs_backbone_eval.t16_aef import aef_input_identity

ROOT = Path(__file__).resolve().parents[1]
HOST_4090 = "nvidia-geforce-rtx-4090"
HOST_5090 = "nvidia-geforce-rtx-5090"
T8_MANIFEST = "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85"


def _lim_t8_record(
    run_id: str,
    *,
    init_sha: str | None = None,
    host: str = HOST_4090,
    checkpoint: str = "1" * 64,
    tags: dict | None = None,
) -> RunRecord:
    record_tags = {
        "host": host,
        "aef_year": "2017",
        "panel": "diagnostic",
        "checkpoint_identity": "trained_best_pt",
    }
    if init_sha is not None:
        record_tags["init_checkpoint_sha256"] = init_sha
    record_tags.update(tags or {})
    return RunRecord.model_validate(
        {
            "schema_version": "1.0",
            "run_id": run_id,
            "status": "completed",
            "task_id": "T8",
            "model_id": "lim_mit_huge",
            "protocol_id": "lim_t8_gid5_r",
            "seed": 17,
            "dataset": {
                "dataset_id": "FiveBillionPixels",
                "manifest_sha256": T8_MANIFEST,
                "split": "validation",
            },
            "input": {
                "sensor": "gf-2",
                "bands": ["RED", "GREEN", "BLUE"],
                "time_steps": 1,
                "preprocessing_id": "fbp-gf2-224",
            },
            "training": {
                "regime": "frozen_probe",
                "head_id": "lite_spatial_head",
                "trainable_parameters": 1000,
                "total_parameters": 10000,
                "epochs_completed": 50,
                "optimizer_steps": 100,
                "wall_time_seconds": 600.0,
                "peak_gpu_memory_mb": 4096.0,
            },
            "metrics": [
                {
                    "name": "mean_iou",
                    "value": 0.35,
                    "split": "validation",
                    "direction": "maximize",
                    "is_primary": True,
                }
            ],
            "tags": record_tags,
            "model_checkpoint_sha256": checkpoint,
        }
    )


def test_lim_t8_init_checkpoint_and_host_are_condition_axes() -> None:
    """LIM T8 best.pt is a run artifact; the initial weight and host still group."""
    upstream = "a" * 64
    seed17 = _lim_t8_record("lim-t8-s17", init_sha=upstream, checkpoint="1" * 64)
    seed42 = _lim_t8_record("lim-t8-s42", init_sha=upstream, checkpoint="2" * 64)
    assert condition_checkpoint(seed17) == upstream
    assert variant_key(seed17) == variant_key(seed42)

    other_weights = _lim_t8_record("lim-t8-other-w", init_sha="b" * 64)
    other_host = _lim_t8_record("lim-t8-other-host", init_sha=upstream, host=HOST_5090)
    assert variant_key(seed17) != variant_key(other_weights)
    assert variant_key(seed17) != variant_key(other_host)

    # Legacy LIM T8 records without an explicit initial-weight tag keep the old
    # grouping (per-seed best.pt ignored) rather than splitting every seed.
    legacy = _lim_t8_record("lim-t8-legacy", tags={"checkpoint_identity": "trained_best_pt"})
    assert condition_checkpoint(legacy) == "-"


def test_aef_input_identity_ignores_extraction_timing_and_bookkeeping() -> None:
    summary = {
        "task_id": "T16",
        "year": 2024,
        "source_year_verified": 2024,
        "grid_mode": "fixed64",
        "aef_size": 64,
        "tiles": 8582,
        "source_cog_ids": ["/cache/t16-aef2024/tiles/zone.tiff:10:20"],
        "total_bytes": 1333791986,
        "seconds": 44.7,
        "new_tiles": 8582,
    }
    same_input = dict(summary, seconds=45.7, new_tiles=0, total_bytes=1)
    assert aef_input_identity(summary) == aef_input_identity(same_input)
    assert aef_input_identity(summary) == aef_input_identity(
        summary, source_ids=["/cache/t16-aef2024/tiles/zone.tiff:10:20"]
    )

    assert aef_input_identity(summary) != aef_input_identity(
        dict(summary, source_cog_ids=["/cache/t16-aef2024/tiles/other.tiff:10:20"])
    )
    assert aef_input_identity(summary) != aef_input_identity(dict(summary, year=2017))
    assert aef_input_identity(summary) != aef_input_identity(dict(summary, tiles=8581))
    assert aef_input_identity(summary) != aef_input_identity(dict(summary, aef_size=32))
    assert aef_input_identity(summary) != aef_input_identity(dict(summary, grid_mode="native10m"))


def test_preprocessing_override_is_not_a_formal_run() -> None:
    record = _lim_t8_record(
        "preprocessing-override",
        tags={"preprocessing_override": "norm_scenes=1"},
    )
    assert is_reduced_run(record)
    default = _lim_t8_record("preprocessing-default")
    assert not is_reduced_run(default)


def test_lim_t8_worker_records_runtime_provenance_and_init_sha(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from lim_worker import t8

    provenance = t8.runtime_provenance()
    assert {"device", "host", "hostname", "torch"} <= set(provenance)
    assert provenance["device"] in {"cuda", "cpu"}

    checkpoint = tmp_path / "lim.pt"
    checkpoint.write_bytes(b"weights")
    expected = hashlib.sha256(b"weights").hexdigest()
    assert t8.initial_checkpoint_sha(SimpleNamespace(record=None), checkpoint) == expected
    attached = SimpleNamespace(
        record=SimpleNamespace(model_checkpoint_sha256="f" * 64),
    )
    assert t8.initial_checkpoint_sha(attached, checkpoint) == "f" * 64

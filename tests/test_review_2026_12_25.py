"""Review 2026-12-25 regressions: T8 checkpoint identity, T16 model/protocol pairing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rs_backbone_eval import report as report_module
from rs_backbone_eval.contracts import RunRecord, WorkerRequest
from rs_backbone_eval.dispatch import DispatchError, plan_dispatch
from rs_backbone_eval.matrix import condition_checkpoint, variant_key
from rs_backbone_eval.paths import RuntimePaths
from rs_backbone_eval.registry import Registry, validate_model_protocol_pairing

ROOT = Path(__file__).resolve().parents[1]
HOST_5090 = "nvidia-geforce-rtx-5090"
T8_MANIFEST = "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85"


def payload(
    run_id: str,
    *,
    task_id: str = "T8",
    protocol_id: str = "clay_rgbn_t8_a64",
    model_id: str = "clay_v1_5",
    seed: int = 17,
    value: float = 0.2,
    split: str = "validation",
    epochs: int = 50,
    tags: dict | None = None,
    checkpoint: str | None = None,
) -> dict:
    record = {
        "schema_version": "1.0",
        "run_id": run_id,
        "status": "completed",
        "task_id": task_id,
        "model_id": model_id,
        "protocol_id": protocol_id,
        "seed": seed,
        "dataset": {
            "dataset_id": "FiveBillionPixels",
            "manifest_sha256": T8_MANIFEST,
            "split": split,
        },
        "input": {
            "sensor": "gf-2",
            "bands": ["RED", "GREEN", "BLUE"],
            "time_steps": 1,
            "preprocessing_id": "gf2_train_stats_four_band",
        },
        "training": {
            "regime": "frozen_probe",
            "head_id": "lite_spatial_head",
            "trainable_parameters": 1000,
            "total_parameters": 10000,
            "epochs_completed": epochs,
            "optimizer_steps": 100,
            "wall_time_seconds": 600.0,
            "peak_gpu_memory_mb": 4096.0,
        },
        "metrics": [
            {
                "name": "mean_iou",
                "value": value,
                "split": split,
                "direction": "maximize",
                "is_primary": True,
            }
        ],
        "tags": tags or {},
    }
    if checkpoint is not None:
        record["model_checkpoint_sha256"] = checkpoint
    return record


def _write_runs(tmp_path: Path, records: list[dict]) -> Path:
    runs_root = tmp_path / "runs"
    for item in records:
        directory = runs_root / item["run_id"]
        directory.mkdir(parents=True)
        (directory / "run.json").write_text(json.dumps(item), encoding="utf-8")
    return runs_root


def _markdown(tmp_path: Path, monkeypatch, records: list[dict]) -> str:
    monkeypatch.setattr(report_module, "excluded_run_ids", lambda records, repo: set())
    monkeypatch.setattr(report_module, "stale_run_ids", lambda records, repo: set())
    runs_root = _write_runs(tmp_path, records)
    return report_module.build_markdown(runs_root, tmp_path / "data", ROOT / "configs", Path("."))


def test_t8_keeps_upstream_checkpoint_identity_but_ignores_run_artifact(tmp_path, monkeypatch):
    clay_records = [
        payload(
            f"clay-t8-seed-{seed}",
            seed=seed,
            value=value,
            checkpoint=checkpoint,
            tags={"host": HOST_5090, "aef_year": "2017", "panel": "primary"},
        )
        for seed, value, checkpoint in (
            (17, 0.2, "a" * 64),
            (42, 0.8, "b" * 64),
        )
    ]
    clay_runs = [RunRecord.model_validate(record) for record in clay_records]
    assert [condition_checkpoint(record) for record in clay_runs] == ["a" * 64, "b" * 64]
    assert variant_key(clay_runs[0]) != variant_key(clay_runs[1])

    text = _markdown(tmp_path, monkeypatch, clay_records)
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| T8 |") and "clay_rgbn_t8_a64" in line
    ]
    assert len(rows) == 2
    assert not any("0.5000" in row for row in rows)
    assert any("0.2000" in row for row in rows)
    assert any("0.8000" in row for row in rows)

    # Existing LIM T8 records (no explicit tag) group the three seeds despite
    # per-seed best.pt hashes; new records also carry the explicit identity tag.
    lim_records = [
        RunRecord.model_validate(
            payload(
                f"lim-t8-seed-{seed}",
                model_id="lim_mit_huge",
                protocol_id="lim_t8_gid5_r",
                seed=seed,
                value=0.35 + seed / 1000.0,
                checkpoint=f"{seed:064x}",
                tags={"host": HOST_5090, "aef_year": "2017", "panel": "diagnostic"},
            )
        )
        for seed in (17, 42)
    ]
    assert [condition_checkpoint(record) for record in lim_records] == ["-", "-"]
    assert variant_key(lim_records[0]) == variant_key(lim_records[1])

    tagged_lim = RunRecord.model_validate(
        payload(
            "lim-t8-tagged",
            model_id="lim_mit_huge",
            protocol_id="lim_t8_gid5_r",
            checkpoint="c" * 64,
            tags={"checkpoint_identity": "trained_best_pt"},
        )
    )
    assert condition_checkpoint(tagged_lim) == "-"
    tagged_clay = RunRecord.model_validate(
        payload(
            "clay-t8-tagged",
            checkpoint="d" * 64,
            tags={"checkpoint_identity": "upstream_pretrained"},
        )
    )
    assert condition_checkpoint(tagged_clay) == "d" * 64


def test_dispatch_rejects_mismatched_model_protocol_pairing(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests" / "T16"
    manifests.mkdir(parents=True)
    (manifests / "abc.jsonl").write_text("{}\n", encoding="utf-8")
    paths = RuntimePaths(
        data_root=tmp_path,
        weights_root=tmp_path / "weights",
        runs_root=tmp_path / "runs",
        cache_root=tmp_path / "cache",
        config_root=ROOT / "configs",
    )

    with pytest.raises(DispatchError, match="implemented only for models"):
        plan_dispatch(
            action="train",
            task_id="T16",
            model_id="lim_mit_huge",
            protocol_id="aef_t16_only_upernet",
            seed=17,
            paths=paths,
        )
    with pytest.raises(DispatchError, match="implemented only for models"):
        plan_dispatch(
            action="train",
            task_id="T16",
            model_id="aef_annual_2024",
            protocol_id="lim_t16_frozen",
            seed=17,
            paths=paths,
        )
    # The model allowlist is also enforced for protocols that do not restrict models.
    registry = Registry(ROOT / "configs")
    models = {spec.model_id: spec for spec in registry.models()}
    protocols = {spec.protocol_id: spec for spec in registry.protocols()}
    with pytest.raises(ValueError, match="configured only for protocols"):
        validate_model_protocol_pairing(models["aef_annual_2024"], protocols["lim_t8_gid5_r"])

    valid = plan_dispatch(
        action="train",
        task_id="T16",
        model_id="aef_annual_2024",
        protocol_id="aef_t16_only_upernet",
        seed=17,
        paths=paths,
    )
    assert valid.model.model_id == "aef_annual_2024"
    assert valid.protocol.protocol_id == "aef_t16_only_upernet"
    valid_lim = plan_dispatch(
        action="train",
        task_id="T16",
        model_id="lim_mit_huge",
        protocol_id="lim_t16_frozen",
        seed=17,
        paths=paths,
    )
    assert valid_lim.model.model_id == "lim_mit_huge"


def test_lim_worker_entry_rejects_the_aef_only_protocol_for_lim(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from lim_worker import runner

    registry = Registry(ROOT / "configs")
    request = WorkerRequest(
        action="train",
        run_id="review-wrong-model-protocol",
        task_config_path=registry.task_paths()["T16"].resolve().as_posix(),
        model_config_path=registry.model_paths()["lim_mit_huge"].resolve().as_posix(),
        protocol_config_path=(
            registry.protocol_paths()["aef_t16_only_upernet"].resolve().as_posix()
        ),
        manifest_path=(tmp_path / "missing.jsonl").as_posix(),
        data_root=tmp_path.as_posix(),
        weights_root=(tmp_path / "weights").as_posix(),
        cache_root=(tmp_path / "cache").as_posix(),
        runs_root=(tmp_path / "runs").as_posix(),
        seed=17,
    )

    class FakeWriter:
        def __init__(self) -> None:
            self.message: str | None = None

        def fail(self, message: str) -> None:
            self.message = message

    writer = FakeWriter()
    code = runner.train_action(request, writer, lambda *_args, **_kwargs: None)
    assert code == 1
    assert writer.message is not None
    assert "implemented only for models" in writer.message

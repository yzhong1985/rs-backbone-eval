"""Review 2026-12-24 regressions: host/AEF-year/split separation and evaluate admission.

The report and matrix must not average a 4090 T16 probe with the 5090 e40
decision seeds, must not average AEF 2017 with AEF 2024, and must list the T8
locked-test evaluate record next to its validation training record with the
split named (the evaluate record carries the source training budget).
"""

from __future__ import annotations

import json
from pathlib import Path

from rs_backbone_eval import report as report_module
from rs_backbone_eval.contracts import RunRecord
from rs_backbone_eval.matrix import (
    aef_year_of,
    decode_variant_tail,
    host_class,
    is_reduced_run,
    variant_key,
)

ROOT = Path(__file__).resolve().parents[1]
T16_MANIFEST = "4f57240654542020051eb4254a6fe4e426e9e45f6f15b55c2fe69bda46fc51ed"
HOST_5090 = "nvidia-geforce-rtx-5090"


def payload(
    run_id: str,
    *,
    task_id: str = "T16",
    protocol_id: str = "lim_t16_frozen_e40",
    model_id: str = "lim_mit_huge",
    seed: int = 17,
    value: float = 0.71,
    split: str = "test",
    epochs: int = 20,
    tags: dict | None = None,
    updated_at: str | None = None,
) -> dict:
    metric = "mean_iou"
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "status": "completed",
        "task_id": task_id,
        "model_id": model_id,
        "protocol_id": protocol_id,
        "seed": seed,
        "dataset": {
            "dataset_id": "HebeiForestry" if task_id == "T16" else "FiveBillionPixels",
            "manifest_sha256": T16_MANIFEST
            if task_id == "T16"
            else "56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85",
            "split": "test",
        },
        "input": {
            "sensor": "gf-2" if task_id == "T8" else "rgb",
            "bands": ["RED", "GREEN", "BLUE"],
            "time_steps": 1,
            "preprocessing_id": "t16-rgb-512" if task_id == "T16" else "fbp-gf2-224",
        },
        "training": {
            "regime": "frozen_probe",
            "head_id": "none",
            "trainable_parameters": 1000,
            "total_parameters": 10000,
            "epochs_completed": epochs,
            "optimizer_steps": 100,
            "wall_time_seconds": 600.0,
            "peak_gpu_memory_mb": 4096.0,
        },
        "metrics": [
            {
                "name": metric,
                "value": value,
                "split": split,
                "direction": "maximize",
                "is_primary": True,
            }
        ],
        "tags": tags or {},
        **({"updated_at": updated_at} if updated_at else {}),
    }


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


def test_variant_key_separates_host_aef_year_and_split() -> None:
    base = RunRecord.model_validate(
        payload(
            "base",
            tags={"host": HOST_5090, "aef_year": "2024"},
            epochs=40,
        )
    )
    other_host = RunRecord.model_validate(
        payload(
            "other-host", tags={"host": "nvidia-geforce-rtx-4090", "aef_year": "2024"}, epochs=40
        )
    )
    no_host = RunRecord.model_validate(payload("no-host", tags={"aef_year": "2024"}, epochs=40))
    other_year = RunRecord.model_validate(
        payload(
            "other-year", tags={"host": HOST_5090, "teacher_product": "AEF 2017 annual"}, epochs=40
        )
    )
    val = RunRecord.model_validate(
        payload(
            "val",
            protocol_id="lim_t8_gid5_r",
            tags={"host": HOST_5090, "aef_year": "2017"},
            split="validation",
            epochs=50,
        )
    )
    test = RunRecord.model_validate(
        payload(
            "test",
            protocol_id="lim_t8_gid5_r",
            tags={"host": HOST_5090, "aef_year": "2017"},
            split="test",
            epochs=50,
        )
    )
    assert host_class(base) == HOST_5090 and host_class(no_host) == "-"
    assert aef_year_of(base) == "2024" and aef_year_of(other_year) == "2017"
    assert len({variant_key(base), variant_key(other_host), variant_key(no_host)}) == 3
    assert variant_key(base) != variant_key(other_year)
    assert variant_key(val) != variant_key(test)


def test_decode_variant_tail_reads_new_axes_and_legacy_keys() -> None:
    record = RunRecord.model_validate(
        payload(
            "t8-eval",
            task_id="T8",
            protocol_id="lim_t8_gid5_r",
            tags={"host": HOST_5090, "aef_year": "2017"},
            split="validation",
            epochs=50,
        )
    )
    key = ("T8", "?", "lim_mit_huge", "lim_t8_gid5_r", "mean_iou（validation）") + variant_key(
        record
    )
    fields = decode_variant_tail(key, "lim_t8_gid5_r")
    assert fields["host"] == HOST_5090
    assert fields["aef_year"] == "2017"
    assert fields["metric_split"] == "validation"
    assert fields["epochs_budget"] == "-"

    legacy = ("T16", "H0E", "m", "p", "mean_iou") + (
        "head",
        "prep",
        "-",
        "-",
        "pretrained",
        "1.0",
        "m" * 64,
        "-",
        "-",
        "40",
    )
    old = decode_variant_tail(legacy, "lim_t16_frozen_e40")
    assert old["host"] == "-"
    assert old["aef_year"] == "-"
    assert old["metric_split"] == "-"
    assert old["epochs_budget"] == "40"


def test_report_keeps_4090_probe_separate_from_5090_e40_seeds(tmp_path, monkeypatch) -> None:
    text = _markdown(
        tmp_path,
        monkeypatch,
        [
            payload(
                "t16-e40-17-4090",
                seed=17,
                value=0.7111,
                epochs=40,
                updated_at="2026-12-24T01:00:00Z",
            ),
            payload(
                "t16-e40-17-5090",
                seed=17,
                value=0.7112,
                epochs=40,
                tags={"host": HOST_5090},
                updated_at="2026-12-24T04:31:00Z",
            ),
            payload(
                "t16-e40-42-5090",
                seed=42,
                value=0.7111,
                epochs=40,
                tags={"host": HOST_5090},
            ),
            payload(
                "t16-e40-73-5090",
                seed=73,
                value=0.7112,
                epochs=40,
                tags={"host": HOST_5090},
            ),
        ],
    )
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| T16 |") and "lim_t16_frozen_e40" in line
    ]
    assert len(rows) == 2
    host_row = next(row for row in rows if f"host={HOST_5090}" in row)
    probe_row = next(row for row in rows if f"host={HOST_5090}" not in row)
    # The 5090 row averages only its own three seeds (never the 4090 s17=0.7111).
    assert "s17=0.7112" in host_row and "s42=0.7111" in host_row and "s73=0.7112" in host_row
    assert "0.7112 ±" in host_row
    assert "s17=0.7111" in probe_row and "单次" in probe_row
    assert "s42" not in probe_row and "s73" not in probe_row


def test_report_does_not_average_aef_2017_with_aef_2024(tmp_path, monkeypatch) -> None:
    text = _markdown(
        tmp_path,
        monkeypatch,
        [
            payload(
                "t16-aef-2017",
                protocol_id="lim_t16_frozen_aef",
                seed=17,
                value=0.7000,
                epochs=20,
                tags={"host": HOST_5090, "aef_year": "2017"},
            ),
            payload(
                "t16-aef-2024",
                protocol_id="lim_t16_frozen_aef",
                seed=17,
                value=0.7229,
                epochs=20,
                # Legacy run: year comes from teacher_product, no explicit tag.
                tags={"host": HOST_5090, "teacher_product": "AEF 2024 annual (int8, 64x64)"},
            ),
        ],
    )
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| T16 |") and "lim_t16_frozen_aef" in line
    ]
    assert len(rows) == 2
    assert any("AEF 2017" in row and "0.7000" in row for row in rows)
    assert any("AEF 2024" in row and "0.7229" in row for row in rows)
    assert not any("0.711" in row for row in rows)


def test_t8_three_seeds_group_by_condition_not_per_seed_best_checkpoint(
    tmp_path, monkeypatch
) -> None:
    """Review 2026-12-24 P2: T8 best.pt hashes must not split the three seeds."""
    records: list[dict] = []
    base_values = {17: 0.35, 42: 0.36, 73: 0.37}
    for seed, value in base_values.items():
        checkpoint = f"{seed:064x}"
        train = payload(
            f"t8-gid5-r-train-{seed}",
            task_id="T8",
            protocol_id="lim_t8_gid5_r",
            seed=seed,
            value=value,
            split="validation",
            epochs=50,
            tags={
                "host": HOST_5090,
                "aef_year": "2017",
                "panel": "diagnostic",
                "test_evaluated": "no",
                "selection": "best_validation_mean_iou",
            },
        )
        train["model_checkpoint_sha256"] = checkpoint
        evaluate = payload(
            f"t8-gid5-r-eval-{seed}",
            task_id="T8",
            protocol_id="lim_t8_gid5_r",
            seed=seed,
            value=value + 0.02,
            split="test",
            epochs=50,
            tags={
                "host": HOST_5090,
                "aef_year": "2017",
                "panel": "diagnostic",
                "train_run": f"t8-gid5-r-train-{seed}",
                "test_evaluated": "yes",
            },
        )
        evaluate["model_checkpoint_sha256"] = checkpoint
        records.extend([train, evaluate])

    seeds_17_42 = [
        RunRecord.model_validate(record)
        for record in records
        if record["seed"] in (17, 42) and record["metrics"][0]["split"] == "validation"
    ]
    assert variant_key(seeds_17_42[0]) == variant_key(seeds_17_42[1])

    text = _markdown(tmp_path, monkeypatch, records)
    rows = [
        line for line in text.splitlines() if line.startswith("| T8 |") and "lim_t8_gid5_r" in line
    ]
    assert len(rows) == 2
    val_row = next(row for row in rows if "mean_iou（validation）" in row)
    test_row = next(row for row in rows if "mean_iou（test）" in row)
    assert "| 3 |" in val_row and "±" in val_row
    assert "| 3 |" in test_row and "±" in test_row
    assert "s17=0.3500" in val_row and "s42=0.3600" in val_row and "s73=0.3700" in val_row
    assert "s17=0.3700" in test_row and "s42=0.3800" in test_row and "s73=0.3900" in test_row


def test_report_lists_locked_test_next_to_validation_with_split_label(
    tmp_path, monkeypatch
) -> None:
    train = payload(
        "t8-gid5-r-train-17",
        task_id="T8",
        protocol_id="lim_t8_gid5_r",
        seed=17,
        value=0.3500,
        split="validation",
        epochs=50,
        tags={"host": HOST_5090, "aef_year": "2017", "panel": "diagnostic"},
    )
    evaluate = payload(
        "t8-gid5-r-eval-17",
        task_id="T8",
        protocol_id="lim_t8_gid5_r",
        seed=17,
        value=0.4200,
        split="test",
        epochs=50,
        tags={
            "host": HOST_5090,
            "aef_year": "2017",
            "panel": "diagnostic",
            "train_run": "t8-gid5-r-train-17",
            "test_evaluated": "yes",
        },
        updated_at="2026-12-24T05:00:00Z",
    )
    text = _markdown(tmp_path, monkeypatch, [train, evaluate])
    rows = [
        line for line in text.splitlines() if line.startswith("| T8 |") and "lim_t8_gid5_r" in line
    ]
    assert len(rows) == 2
    assert any("mean_iou（validation）" in row and "0.3500" in row for row in rows)
    assert any("mean_iou（test）" in row and "0.4200" in row for row in rows)
    assert all(f"host={HOST_5090}" in row and "AEF 2017" in row for row in rows)

    # A zero-epoch evaluate record is still filtered as a short run; copying the
    # source training budget is what makes it admissible.
    zero = RunRecord.model_validate(dict(evaluate, training=dict(evaluate["training"])))
    zero.training.epochs_completed = 0
    assert is_reduced_run(zero)
    zero.training.epochs_completed = 50
    assert not is_reduced_run(zero)

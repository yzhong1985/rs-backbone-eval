"""CPU checks for the T8 P0 evaluation tools (synthetic tensors only)."""

from __future__ import annotations

import json
from collections import namedtuple
from pathlib import Path

import pytest

pytest.importorskip("torch")
import numpy as np  # noqa: E402
from lim_worker.t8_eval_common import (  # noqa: E402
    chip_keys,
    load_t8_run,
    summarize_confusions,
)


def test_summarize_confusions_aggregates_groups_scenes_and_gid5():
    # Chip 0: class 1 -> 1 (correct). Chip 1: class 1 -> 2 (wrong).
    m0 = np.zeros((25, 25), dtype=np.int32)
    m0[1, 1] = 3
    m1 = np.zeros((25, 25), dtype=np.int32)
    m1[1, 2] = 5
    matrices = np.stack([m0, m1])
    keys = {
        "sample_id": np.array(["s1", "s2"]),
        "group_id": np.array(["g1", "g2"]),
        "col": np.array([0, 224], dtype=np.int32),
        "row": np.array([0, 0], dtype=np.int32),
        "scene": np.array([0, 1], dtype=np.int32),
    }
    summary = summarize_confusions(matrices, keys, num_classes=25)
    assert summary["chips"] == 2
    assert summary["confusion"][1][1] == 3
    assert summary["confusion"][1][2] == 5
    assert summary["per_class"]["1"]["support"] == 8
    assert summary["per_class"]["1"]["iou"] == pytest.approx(3 / 8)
    assert summary["per_group"]["g1"] == pytest.approx(1.0)
    assert summary["per_scene"]["s2"] == pytest.approx(0.0)
    # GID-5 merged: built-up IoU 3/8 and farmland (predicted only) IoU 0.
    assert summary["gid5_merged_miou"] == pytest.approx(0.1875)
    json.dumps(summary)


def test_chip_keys_reads_scene_metadata_and_chip_coordinates():
    Chip = namedtuple("Chip", ["scene", "col", "row"])
    Dataset = namedtuple("Dataset", ["rows", "chips"])
    dataset = Dataset(
        rows=[
            {"sample_id": "scene-a", "group_id": "g1"},
            {"sample_id": "scene-b", "group_id": "g2"},
        ],
        chips=[Chip(0, 0, 0), Chip(1, 224, 448)],
    )
    keys = chip_keys(dataset)
    assert keys["sample_id"].tolist() == ["scene-a", "scene-b"]
    assert keys["group_id"].tolist() == ["g1", "g2"]
    assert keys["col"].tolist() == [0, 224]
    assert keys["row"].tolist() == [0, 448]
    assert keys["scene"].tolist() == [0, 1]


def test_load_t8_run_rejects_superseded_smoke_and_manifest_mismatch(tmp_path):
    runs = tmp_path / "runs"
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("", encoding="utf-8")
    base = {
        "status": "completed",
        "task_id": "T8",
        "protocol_id": "lim_t8_finetune_cos",
        "model_id": "lim_mit_huge",
        "training": {"regime": "full_finetune"},
        "dataset": {"manifest_sha256": "wrong"},
        "tags": {"smoke": "no"},
    }
    for run_id, tag, needle in (
        ("run-smoke", {"smoke": "yes"}, "not a formal run"),
        ("run-superseded", {"superseded": "review"}, "superseded"),
    ):
        directory = runs / run_id
        directory.mkdir(parents=True)
        payload = json.loads(json.dumps(base))
        payload["tags"].update(tag)
        (directory / "run.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(RuntimeError, match=needle):
            load_t8_run(run_id, runs, manifest, tmp_path / "configs", device="cpu")

    directory = runs / "run-bad-manifest"
    directory.mkdir()
    (directory / "run.json").write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest mismatch"):
        load_t8_run("run-bad-manifest", runs, manifest, tmp_path / "configs", device="cpu")


def test_oe128_decode_audit_matches_reference_formula():
    """P0.2: quadratic dequantization, NoData mask and one-decode guard."""
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "t8_oe128_audit.py"
    spec = importlib.util.spec_from_file_location("t8_oe128_audit_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    report = module.numerical_audit()
    assert all(entry["matches_reference"] for entry in report["per_code"].values())
    assert report["per_code"]["-128"]["worker_valid_fraction"] == 0.0
    assert report["per_code"]["-128"]["worker_zero_where_invalid"] is True
    expected = (127 / 127.5) ** 2
    assert report["per_code"]["127"]["worker_value"] == pytest.approx(expected)
    assert report["per_code"]["-127"]["worker_value"] == pytest.approx(-expected)
    assert report["float_input_rejected_to_prevent_double_decode"] is True
    mixed = report["random_mixed"]
    assert mixed["worker_valid_cells"] == mixed["all_valid_cells"]
    assert mixed["full_valid_values_match_reference"] is True
    assert mixed["invalid_cells_zero"] is True

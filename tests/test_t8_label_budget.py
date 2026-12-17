"""CPU checks for the P1-B fixed 10% label-budget protocol and whitelist."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rs_backbone_eval.gf2_chips import CHIP, Chip, Gf2Chips


def test_label_budget_protocols_declare_matching_whitelist() -> None:
    from rs_backbone_eval.registry import Registry

    by_id = {p.protocol_id: p for p in Registry(Path("configs")).protocols()}
    for pid, arm in (
        ("lim_t8_l010_b0", "B0"),
        ("lim_t8_l010_decoder_olmo128", "Decoder"),
    ):
        p = by_id[pid]
        assert p.train_label_fraction == 0.1
        assert len(p.train_label_list_sha256 or "") == 64
        assert p.epochs == 50
        assert p.seeds == [17]
        if arm == "Decoder":
            assert p.embedding_source == "olmoearth"
            assert p.embedding_dims == 128
            assert p.embedding_pool == "spatial"
    assert (
        by_id["lim_t8_l010_b0"].train_label_list_sha256
        == by_id["lim_t8_l010_decoder_olmo128"].train_label_list_sha256
    )


def test_label_budget_protocol_validator_requires_both_fields(tmp_path) -> None:
    from rs_backbone_eval.registry import ProtocolSpec

    base = {
        "protocol_id": "x",
        "regime": "full_finetune",
        "train_backbone": True,
        "train_head": True,
        "train_input_adapter": True,
        "seeds": [17],
    }
    with pytest.raises(ValueError, match="declared together"):
        ProtocolSpec.model_validate({**base, "train_label_fraction": 0.1})
    with pytest.raises(ValueError, match="declared together"):
        ProtocolSpec.model_validate({**base, "train_label_list_sha256": "a" * 64})
    parsed = ProtocolSpec.model_validate(
        {
            **base,
            "train_label_fraction": 0.1,
            "train_label_list_sha256": "a" * 64,
        }
    )
    assert parsed.train_label_fraction == 0.1


def test_label_list_loader_verifies_sha_and_maps_train_scenes(tmp_path) -> None:
    pytest.importorskip("torch")
    from lim_worker.t8 import load_label_budget_list

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps({"sample_id": "s-train-a", "split": "train", "group_id": "g1"}),
                json.dumps({"sample_id": "s-train-b", "split": "train", "group_id": "g2"}),
                json.dumps({"sample_id": "s-val", "split": "validation", "group_id": "g3"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    label_list = tmp_path / "list.jsonl"
    rows = [
        {"sample_id": "s-train-a", "split": "train", "col": 0, "row": 0},
        {"sample_id": "s-train-b", "split": "train", "col": 224, "row": 448},
    ]
    label_list.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    allowed, stats = load_label_budget_list(
        label_list, __import__("hashlib").sha256(label_list.read_bytes()).hexdigest(), manifest
    )
    assert allowed == {0: {(0, 0)}, 1: {(224, 448)}}
    assert stats["selected_chips"] == 2 and stats["scenes"] == 2
    with pytest.raises(RuntimeError, match="sha256"):
        load_label_budget_list(label_list, "0" * 64, manifest)
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"sample_id": "s-val", "split": "train", "col": 0, "row": 0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown train sample_id"):
        load_label_budget_list(
            bad, __import__("hashlib").sha256(bad.read_bytes()).hexdigest(), manifest
        )
    dup = tmp_path / "dup.jsonl"
    dup.write_text("\n".join(json.dumps(row) for row in rows + [rows[0]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate chip"):
        load_label_budget_list(
            dup, __import__("hashlib").sha256(dup.read_bytes()).hexdigest(), manifest
        )


def test_gf2_chips_label_budget_restricts_draw_and_refuses_outside_reads(tmp_path) -> None:
    rows = [{"group_id": "g", "image_paths": ["missing.tif"], "label_path": "missing.tif"}]
    dataset = Gf2Chips(root=tmp_path, rows=rows, sizes=[(CHIP * 4, CHIP * 2)], chip=CHIP)
    dataset.set_label_budget({0: {(0, 0), (CHIP, CHIP)}})
    drawn = dataset.draw(8, 0)
    assert {(chip.col, chip.row) for chip in drawn} == {(0, 0), (CHIP, CHIP)}
    dataset._check_label_budget(Chip(0, 0, 0))
    with pytest.raises(PermissionError, match="outside the fixed label budget"):
        dataset._check_label_budget(Chip(0, CHIP, 0))
    dataset.set_chips([Chip(0, CHIP, 0)])
    with pytest.raises(PermissionError, match="outside the fixed label budget"):
        dataset.image_at(0)
    with pytest.raises(PermissionError, match="outside the fixed label budget"):
        _ = dataset[0]

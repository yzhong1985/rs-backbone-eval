"""CPU checks for the EO-DINO T11 S2-20bin worker (worker env with torch)."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402
from eodino_worker import t11  # noqa: E402
from torch import nn  # noqa: E402

from rs_backbone_eval.contracts import ManifestSample  # noqa: E402
from rs_backbone_eval.data.datasets.pastis_hd import (  # noqa: E402
    dates_s2_digest,
    t11_bin_indices,
)
from rs_backbone_eval.data.manifest import write_manifest  # noqa: E402
from rs_backbone_eval.registry import Registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _task():
    return next(t for t in Registry(ROOT / "configs").tasks() if t.task_id == "T11")


def _write_t11_row(
    tmp_path: Path,
    *,
    sample_id: str = "10000",
    split: str = "train",
    height: int = 16,
    width: int = 16,
) -> dict:
    root = tmp_path
    features_dir = root / "derived" / "aef-2019" / "features" / "2019"
    features_dir.mkdir(parents=True, exist_ok=True)
    stack_path = root / "derived" / "aef-2019" / "PASTIS-HD" / "DATA_S2" / f"S2_{sample_id}.npy"
    stack_path.parent.mkdir(parents=True, exist_ok=True)
    label_path = (
        root / "derived" / "aef-2019" / "PASTIS-HD" / "ANNOTATIONS" / f"TARGET_{sample_id}.npy"
    )
    label_path.parent.mkdir(parents=True, exist_ok=True)
    dates = [
        (date(2018, 9, 1) + timedelta(days=10 * index)).strftime("%Y%m%d") for index in range(43)
    ]
    sidecar = features_dir / f"{sample_id}.json"
    sidecar.write_text(json.dumps({"dates_s2": dates}), encoding="utf-8")
    npz = features_dir / f"{sample_id}.npz"
    np.savez(npz, features=np.zeros((64, 2, 2), dtype=np.float16))
    stack = np.zeros((43, 10, height, width), dtype=np.int16)
    for frame in range(43):
        stack[frame, 0] = (frame + 1) * 10
    np.save(stack_path, stack)
    labels = np.zeros((1, height, width), dtype=np.uint8)
    labels[0, : height // 2] = 1
    labels[0, height // 2 :] = t11.VOID_CLASS
    np.save(label_path, labels)
    indices = t11_bin_indices(len(dates))
    return {
        "task_id": "T11",
        "sample_id": sample_id,
        "group_id": sample_id,
        "split": split,
        "image_paths": [str(npz.relative_to(root))],
        "label_path": str(label_path.relative_to(root)),
        "aux_paths": {
            "s2_path": str(stack_path.relative_to(root)),
            "frame_indices": ",".join(str(index) for index in indices),
            "dates_s2_sha256": dates_s2_digest([int(value) for value in dates]),
            "s2_sha256": hashlib.sha256(stack_path.read_bytes()).hexdigest(),
        },
        "sensor": "aef",
        "bands": list(_task().bands),
        "timestamps": ["2019"],
        "temporal_mask": [True],
        "gsd_m": 10.0,
        "checksum": "a" * 64,
    }


def _write_t11_manifest(tmp_path: Path, rows: list[dict]) -> Path:
    manifest = tmp_path / "t11-manifest.jsonl"
    write_manifest(manifest, [ManifestSample.model_validate(row) for row in rows])
    return manifest


def test_bin_indices_are_twenty_linspace_frames() -> None:
    indices = t11._bin_indices(43)
    assert len(indices) == 20
    assert indices[0] == 0 and indices[-1] == 42
    assert indices == sorted(set(indices))
    assert t11._bin_indices(20) == list(range(20))


def test_decode_row_returns_twenty_raw_frames_labels_and_positions(tmp_path: Path) -> None:
    row = _write_t11_row(tmp_path)
    frames, labels, positions = t11._decode_row(row, tmp_path)
    assert frames.shape == (20, 10, 16, 16)
    assert frames.dtype == np.float32
    assert labels.shape == (16, 16)
    assert int(labels[0, 0]) == 1
    assert int(labels[-1, 0]) == t11.IGNORE_INDEX
    assert positions.shape == (20,)
    assert np.all(np.diff(positions) > 0)
    # The first selected frame is the first date; bin 0 carries 10 raw DN.
    assert float(frames[0, 0].mean()) == pytest.approx(10.0)


def test_channel_statistics_returns_ten_band_stats(tmp_path: Path) -> None:
    row = _write_t11_row(tmp_path)
    mean, std = t11.channel_statistics([row], tmp_path)
    assert len(mean) == len(std) == 10
    assert mean[0] > 0 and all(value > 0 for value in std)


class _TokenBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, images: torch.Tensor, wvs: torch.Tensor | None = None) -> torch.Tensor:
        batch = images.shape[0]
        tokens = torch.zeros(batch, 64, t11.FEATURE_DIM)
        tokens = tokens + images.mean(dim=(1, 2, 3)).view(batch, 1, 1)
        return tokens * self.scale


def test_t11_wrapper_shapes_frozen_and_ft_backprop() -> None:
    backbone = _TokenBackbone()
    frozen = t11.EODinoT11(backbone, freeze_backbone=True)
    assert all(not p.requires_grad for p in backbone.parameters())
    frozen.train()
    assert not frozen.backbone.training
    waves = torch.tensor(t11.WAVELENGTHS_NM, dtype=torch.float32)
    positions = torch.arange(20, dtype=torch.float32).unsqueeze(0)
    images = torch.randn(1, 20, 10, 128, 128)
    out = frozen(images, waves, positions)
    assert out.shape == (1, t11.NUM_CLASSES, 128, 128)
    assert torch.isfinite(out).all()
    out.mean().backward()
    assert any(p.grad is not None for p in frozen.head.parameters())
    assert backbone.scale.grad is None

    backbone2 = _TokenBackbone()
    full = t11.EODinoT11(backbone2, freeze_backbone=False)
    full.train()
    assert backbone2.training
    out2 = full(images[:1, :4], waves, positions[:, :4])
    assert out2.shape == (1, t11.NUM_CLASSES, 128, 128)
    out2.mean().backward()
    assert backbone2.scale.grad is not None


@pytest.mark.parametrize("name", ["frozen", "ft"])
def test_t11_worker_training_path_and_checkpoint(tmp_path: Path, monkeypatch, name: str) -> None:
    task = _task()
    rows = [_write_t11_row(tmp_path, sample_id=f"train-{i}", split="train") for i in range(16)]
    rows += [
        _write_t11_row(tmp_path, sample_id="val", split="validation"),
        _write_t11_row(tmp_path, sample_id="test", split="test"),
    ]
    manifest = _write_t11_manifest(tmp_path, rows)

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Linear(1, 1, bias=False)
            self.temporal = nn.Linear(1, 1, bias=False)
            self.head = nn.Linear(1, 1, bias=False)

        def forward(self, images, _waves, _positions):
            batch, _, _, height, width = images.shape
            value = (
                self.backbone.weight.sum() + self.temporal.weight.sum() + self.head.weight.sum()
            ) * 0.0
            return torch.zeros(batch, t11.NUM_CLASSES, height, width) + value

    def fake_decode(row, _data_root):
        frames = np.zeros((20, 10, 8, 8), dtype=np.float32)
        labels = np.ones((8, 8), dtype=np.int64)
        positions = np.arange(20, dtype=np.float32)
        return frames, labels, positions

    class Writer:
        def __init__(self, run_dir: Path) -> None:
            self.run_dir = run_dir
            self.tags: dict[str, str] = {}
            self.notes: str | None = None
            self.completed = False

        def update(self, **changes) -> None:
            if isinstance(changes.get("tags"), dict):
                self.tags.update(changes["tags"])

        def update_training(self, **_fields) -> None:
            return None

        def update_input(self, **_fields) -> None:
            return None

        def add_curve(self, *_args) -> None:
            return None

        def add_metrics(self, *_args, **_kwargs) -> None:
            return None

        def add_confusion(self, *_args, **_kwargs) -> None:
            return None

        def add_artifact(self, *_args, **_kwargs) -> None:
            return None

        def complete(self, notes: str | None = None) -> None:
            self.notes = notes
            self.completed = True

    model = FakeModel()
    monkeypatch.setattr(t11, "_decode_row", fake_decode)
    monkeypatch.setattr(t11, "channel_statistics", lambda *_a, **_k: ([1.0] * 10, [1.0] * 10))
    monkeypatch.setattr(t11, "build_backbone", lambda *_a, **_k: nn.Module())
    monkeypatch.setattr(t11, "EODinoT11", lambda *_a, **_k: model)
    monkeypatch.setenv("EODINO_WORKER_DEVICE", "cpu")
    monkeypatch.setenv("EODINO_WORKER_MICRO_BATCH", "2")
    monkeypatch.setenv("EODINO_WORKER_GRAD_ACCUM", "4")
    monkeypatch.setenv("EODINO_WORKER_GRAD_CHECKPOINT", "0")
    monkeypatch.setenv("EODINO_WORKER_LIMIT_BATCHES", "4")
    monkeypatch.setenv("EODINO_WORKER_TRAIN_LIMIT", "16")
    monkeypatch.setenv("EODINO_WORKER_EVAL_LIMIT", "1")
    run_id = f"t11-{name}"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    writer = Writer(run_dir)
    protocol = SimpleNamespace(
        protocol_id=f"eodino_t11_s2_20bin_{name}",
        regime="frozen_probe" if name == "frozen" else "full_finetune",
        train_backbone=name == "ft",
        backbone_learning_rate=None if name == "frozen" else 0.0001,
        epochs=1,
        learning_rate=0.001,
        lr_schedule=None,
    )
    request = SimpleNamespace(
        run_id=run_id,
        manifest_path=str(manifest),
        data_root=str(tmp_path),
        seed=17,
    )
    code = t11.train_t11(
        request,
        writer,
        lambda *_args, **_kwargs: None,
        protocol=protocol,
        task_spec=task,
        checkpoint=tmp_path / "dummy.pt",
        model_id="eodino_vitl16",
    )
    assert code == 0
    assert writer.completed is True
    assert writer.tags["backbone_frozen"] == ("True" if name == "frozen" else "False")
    assert "mean_iou=" in (writer.notes or "")
    checkpoint_name = "head.pt" if name == "frozen" else "model.pt"
    payload = torch.load(run_dir / checkpoint_name, map_location="cpu", weights_only=False)
    if name == "frozen":
        assert payload["checkpoint_scope"] == "temporal_head_only_frozen_backbone"
        assert not any(key.startswith("backbone.") for key in payload["state_dict"])
        assert any(key.startswith("temporal.") for key in payload["state_dict"])
    else:
        assert payload["checkpoint_scope"] == "full_model"
        assert any(key.startswith("backbone.") for key in payload["state_dict"])
        assert any(key.startswith("temporal.") for key in payload["state_dict"])


def test_t11_pins_reject_swapped_dates_and_s2_frames(tmp_path: Path) -> None:
    """Review 2026-12-29 P2: date digest + stack digest pins are verified."""
    row = _write_t11_row(tmp_path)
    frames, labels, positions = t11._decode_row(row, tmp_path)
    assert frames.shape == (20, 10, 16, 16)
    sidecar = (tmp_path / row["image_paths"][0]).with_suffix(".json")
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["dates_s2"][0], payload["dates_s2"][-1] = (
        payload["dates_s2"][-1],
        payload["dates_s2"][0],
    )
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="dates_source digest"):
        t11._decode_row(row, tmp_path)

    payload["dates_s2"][0], payload["dates_s2"][-1] = (
        payload["dates_s2"][-1],
        payload["dates_s2"][0],
    )
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    stack_path = tmp_path / row["aux_paths"]["s2_path"]
    stack = np.load(stack_path)
    stack[[0, 1]] = stack[[1, 0]]
    np.save(stack_path, stack)
    with pytest.raises(ValueError, match="S2 stack sha256"):
        t11._decode_row(row, tmp_path)


def test_t11_audit_rejects_unpinned_manifest(tmp_path: Path) -> None:
    row = _write_t11_row(tmp_path, sample_id="a", split="train")
    rows = [
        row,
        _write_t11_row(tmp_path, sample_id="b", split="validation"),
        _write_t11_row(tmp_path, sample_id="c", split="test"),
    ]
    manifest = _write_t11_manifest(tmp_path, rows)
    t11.audit_eodino_manifest(manifest, _task())
    del row["aux_paths"]["s2_sha256"]
    manifest = _write_t11_manifest(tmp_path, rows)
    with pytest.raises(ValueError, match="without pinned"):
        t11.audit_eodino_manifest(manifest, _task())


def test_formal_t11_manifest_requires_pinned_counts_and_hash(tmp_path: Path) -> None:
    from eodino_worker.validation import require_formal_pastis_manifest

    manifest = tmp_path / "fake-t11.jsonl"
    manifest.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fixed manifest splits"):
        require_formal_pastis_manifest(manifest, "T11", 1400, 482, 496)
    with pytest.raises(ValueError, match="fixed manifest sha256"):
        require_formal_pastis_manifest(manifest, "T11", 1455, 482, 496)
    with pytest.raises(ValueError, match="fixed manifest splits"):
        require_formal_pastis_manifest(manifest, "T11P", 1200, 482, 496)


def test_t11_verify_rehashes_replaced_file_with_same_size_and_mtime(tmp_path: Path) -> None:
    """Review 2026-12-29 P2 follow-up: cache key must include inode/ctime identity."""
    row = _write_t11_row(tmp_path)
    t11.verify_manifest_pins([row], tmp_path)  # prime the digest cache
    stack_path = tmp_path / row["aux_paths"]["s2_path"]
    stat = stack_path.stat()
    stack = np.load(stack_path)
    stack[[0, 1]] = stack[[1, 0]]
    tmp_stack = stack_path.with_name(stack_path.name + ".swap")
    with tmp_stack.open("wb") as handle:
        np.save(handle, stack)
    assert tmp_stack.stat().st_size == stat.st_size
    os.utime(tmp_stack, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(tmp_stack, stack_path)
    with pytest.raises(ValueError, match="S2 stack sha256"):
        t11._decode_row(row, tmp_path)

"""CPU checks for the EO-DINO T11P (PASTIS-HD six-band) frozen probe."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402
from eodino_worker import t11p  # noqa: E402
from torch import nn  # noqa: E402

from rs_backbone_eval.data.datasets.pastis_hd import (  # noqa: E402
    dates_s2_digest,
    select_2019_frames,
)


class FakeBackbone(nn.Module):
    def __init__(self, side: int = 8) -> None:
        super().__init__()
        self.side = side
        self.scale = nn.Parameter(torch.ones(1))
        self.last_waves: torch.Tensor | None = None
        self.batch_images = 0

    def forward(self, images: torch.Tensor, wvs: torch.Tensor | None = None) -> torch.Tensor:
        self.last_waves = None if wvs is None else wvs.detach().clone()
        self.batch_images = images.shape[0]
        batch = images.shape[0]
        tokens = torch.zeros(batch, self.side * self.side, t11p.FEATURE_DIM)
        tokens = tokens + images.mean(dim=(1, 2, 3)).view(batch, 1, 1)
        return tokens * self.scale


def _write_pastis_row(
    root: Path,
    *,
    sample_id: str = "10000",
    split: str = "train",
    all_void: bool = False,
) -> dict:
    stack_path = root / "derived" / "s2" / f"S2_{sample_id}.npy"
    label_path = root / "derived" / "labels" / f"TARGET_{sample_id}.npy"
    sidecar_path = root / "derived" / "features" / f"{sample_id}.json"
    stack_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    stack = np.zeros((5, 10, 128, 128), dtype=np.int16)
    for frame in range(1, 5):
        stack[frame, 0] = frame * 100
        stack[frame, 7] = frame * 10
    np.save(stack_path, stack)
    label = np.zeros((3, 128, 128), dtype=np.uint8)
    if all_void:
        label[0] = t11p.VOID_CLASS
    else:
        label[0, :64, :] = 1
        label[0, 64:, :] = t11p.VOID_CLASS
    np.save(label_path, label)
    dates = [
        "20180901",
        "20190117",
        "20190512",
        "20190810",
        "20191019",
    ]
    sidecar_path.write_text(json.dumps({"dates_s2": dates}), encoding="utf-8")
    date_values = [int(value) for value in dates]
    frames = select_2019_frames(date_values, 4)
    return {
        "task_id": "T11P",
        "sample_id": sample_id,
        "group_id": sample_id,
        "split": split,
        "image_paths": [str(stack_path.relative_to(root))],
        "label_path": str(label_path.relative_to(root)),
        "aux_paths": {
            "s2_path": str(stack_path.relative_to(root)),
            "dates_source": str(sidecar_path.relative_to(root)),
            "frame_indices": ",".join(str(index) for index in frames),
            "dates_s2_sha256": dates_s2_digest(date_values),
        },
        "sensor": "sentinel-2-l2a",
        "bands": ["B02", "B03", "B04", "B8A", "B11", "B12"],
        "timestamps": ["20190117", "20190512", "20190810", "20191019"],
        "temporal_mask": [True] * 4,
        "gsd_m": 10.0,
        "checksum": hashlib.sha256(stack_path.read_bytes()).hexdigest(),
    }


def test_frames_select_four_2019_frames_and_six_bands(tmp_path: Path) -> None:
    row = _write_pastis_row(tmp_path)
    frames = t11p._frames(row, tmp_path)
    assert frames.shape == (4, 6, 128, 128)
    assert frames.dtype == np.float32
    # Blue channel carries 100/200/300/400 in the four selected 2019 frames.
    assert [float(frames[i, 0].mean()) for i in range(4)] == [100.0, 200.0, 300.0, 400.0]
    assert [float(frames[i, 3].mean()) for i in range(4)] == [10.0, 20.0, 30.0, 40.0]
    labels = t11p._labels(row, tmp_path)
    assert labels.shape == (128, 128)
    assert set(np.unique(labels)) == {1, 19}
    mean, std = t11p.channel_statistics([row], tmp_path)
    assert len(mean) == 6 and len(std) == 6
    assert all(value > 0 for value in std)


def test_frames_reject_dates_file_drift_from_manifest(tmp_path: Path) -> None:
    """Review 2026-12-26 P2: dates_source must select the manifest timestamps."""
    row = _write_pastis_row(tmp_path)
    sidecar = tmp_path / row["aux_paths"]["dates_source"]
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["dates_s2"][-1] = "20191201"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest timestamps"):
        t11p._frames(row, tmp_path)


def test_frames_reject_dates_row_count_mismatch_with_stack(tmp_path: Path) -> None:
    """Review 2026-12-26 round 2 P2: dropping an unselected date row shifts frames."""
    row = _write_pastis_row(tmp_path)
    sidecar = tmp_path / row["aux_paths"]["dates_source"]
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    del payload["dates_s2"][0]
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="dates_source has 4 dates"):
        t11p._frames(row, tmp_path)


def test_frames_reject_pinned_dates_digest_even_if_selected_dates_match(
    tmp_path: Path,
) -> None:
    """Review 2026-12-26 round 3 P2: pin the full date sequence in the manifest."""
    row = _write_pastis_row(tmp_path)
    sidecar = tmp_path / row["aux_paths"]["dates_source"]
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    dates = [int(value) for value in payload["dates_s2"]]
    row["aux_paths"]["frame_indices"] = ",".join(
        str(index) for index in select_2019_frames(dates, 4)
    )
    row["aux_paths"]["dates_s2_sha256"] = dates_s2_digest(dates)
    # Baseline is accepted.
    assert float(t11p._frames(row, tmp_path)[0, 0].mean()) == 100.0

    # A strictly increasing edit of an unused 2018 date leaves selected dates
    # and count unchanged but changes the pinned full-sequence digest.
    payload["dates_s2"][0] = "20180801"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="dates_source digest"):
        t11p._frames(row, tmp_path)


def test_frames_reject_pinned_frame_indices_mismatch(tmp_path: Path) -> None:
    row = _write_pastis_row(tmp_path)
    sidecar = tmp_path / row["aux_paths"]["dates_source"]
    dates = [int(value) for value in json.loads(sidecar.read_text())["dates_s2"]]
    row["aux_paths"]["frame_indices"] = "0,1,2,3"
    row["aux_paths"]["dates_s2_sha256"] = dates_s2_digest(dates)
    with pytest.raises(ValueError, match="manifest pins"):
        t11p._frames(row, tmp_path)


def test_frames_reject_unpinned_legacy_manifest(tmp_path: Path) -> None:
    """Review 2026-12-26 round 4 P2: old unpinned rows are not trusted."""
    row = _write_pastis_row(tmp_path)
    del row["aux_paths"]["frame_indices"]
    del row["aux_paths"]["dates_s2_sha256"]
    with pytest.raises(ValueError, match="lacks frame_indices/dates_s2_sha256 pins"):
        t11p._frames(row, tmp_path)


def test_temporal_mean_wrapper_shapes_and_frozen_backbone() -> None:
    backbone = FakeBackbone(side=8)
    model = t11p.EODinoT11P(backbone, freeze_backbone=True)
    assert all(not p.requires_grad for p in backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    model.train()
    assert not model.backbone.training
    images = torch.randn(2, 4, 6, 128, 128)
    waves = torch.tensor(t11p.WAVELENGTHS_NM, dtype=torch.float32)
    features = model.encode(images, waves)
    assert features.shape == (2, t11p.FEATURE_DIM, 8, 8)
    assert backbone.batch_images == 8  # batch 2 patches * 4 frames
    assert backbone.last_waves is not None
    assert backbone.last_waves.shape == (8, 6)
    assert backbone.last_waves[0].tolist() == pytest.approx(list(t11p.WAVELENGTHS_NM))
    logits = model(images, waves)
    assert logits.shape == (2, t11p.NUM_CLASSES, 128, 128)
    assert torch.isfinite(logits).all()
    logits.mean().backward()
    assert any(p.grad is not None for p in model.head.parameters())
    assert backbone.scale.grad is None


def test_frames_reject_swapped_s2_stack_frames(tmp_path: Path) -> None:
    """Review 2026-12-29 P2: verify the manifest checksum before reading."""
    row = _write_pastis_row(tmp_path)
    stack_path = tmp_path / row["aux_paths"]["s2_path"]
    stack = np.load(stack_path)
    stack[[1, 2]] = stack[[2, 1]]
    np.save(stack_path, stack)
    with pytest.raises(ValueError, match="S2 stack sha256"):
        t11p._frames(row, tmp_path)


def test_verify_manifest_checksums_rejects_tampered_stack(tmp_path: Path) -> None:
    row = _write_pastis_row(tmp_path)
    t11p.verify_manifest_checksums([row], tmp_path)
    stack_path = tmp_path / row["aux_paths"]["s2_path"]
    stack = np.load(stack_path)
    stack[[1, 2]] = stack[[2, 1]]
    np.save(stack_path, stack)
    with pytest.raises(ValueError, match="S2 stack sha256"):
        t11p.verify_manifest_checksums([row], tmp_path)


def _t11p_training_fixture(tmp_path: Path, monkeypatch, *, all_void: bool):
    from types import SimpleNamespace

    from rs_backbone_eval.data.manifest import ManifestSample, write_manifest
    from rs_backbone_eval.registry import Registry

    task = next(
        t
        for t in Registry(Path(__file__).resolve().parents[1] / "configs").tasks()
        if t.task_id == "T11P"
    )
    rows = []
    if all_void:
        rows += [
            _write_pastis_row(tmp_path, sample_id="train-0", all_void=True),
            _write_pastis_row(tmp_path, sample_id="train-1", all_void=True),
        ]
    else:
        rows += [
            _write_pastis_row(tmp_path, sample_id="train-0", all_void=True),
            _write_pastis_row(tmp_path, sample_id="train-1", all_void=True),
            _write_pastis_row(tmp_path, sample_id="train-2"),
            _write_pastis_row(tmp_path, sample_id="train-3"),
        ]
    rows += [
        _write_pastis_row(tmp_path, sample_id="val", split="validation"),
        _write_pastis_row(tmp_path, sample_id="test", split="test"),
    ]
    manifest = tmp_path / "t11p-train.jsonl"
    write_manifest(manifest, [ManifestSample.model_validate(row) for row in rows])

    class FakeHeadModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Conv2d(1, t11p.NUM_CLASSES, 1)

        def forward(self, images: torch.Tensor, _waves: torch.Tensor) -> torch.Tensor:
            batch = images.shape[0]
            value = self.head.weight.sum() * 0.0
            return torch.zeros(batch, t11p.NUM_CLASSES, t11p.CHIP, t11p.CHIP) + value

    model = FakeHeadModel()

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

    run_id = "t11p-all-void" if all_void else "t11p-mixed-void"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    writer = Writer(run_dir)
    monkeypatch.setattr(t11p, "build_backbone", lambda *_a, **_k: nn.Module())
    monkeypatch.setattr(t11p, "EODinoT11P", lambda *_a, **_k: model)
    monkeypatch.setenv("EODINO_WORKER_DEVICE", "cpu")
    monkeypatch.setenv("EODINO_WORKER_BATCH_SIZE", "2")
    monkeypatch.setenv("EODINO_WORKER_TRAIN_LIMIT", "4" if not all_void else "2")
    monkeypatch.setenv("EODINO_WORKER_EVAL_LIMIT", "1")
    monkeypatch.delenv("EODINO_WORKER_LIMIT_BATCHES", raising=False)
    monkeypatch.delenv("EODINO_WORKER_GRAD_ACCUM", raising=False)
    protocol = SimpleNamespace(
        protocol_id="eodino_t11p_msi6_frozen",
        regime="frozen_probe",
        train_backbone=False,
        epochs=1,
        learning_rate=0.003,
        lr_schedule=None,
    )
    request = SimpleNamespace(
        run_id=run_id,
        manifest_path=str(manifest),
        data_root=str(tmp_path),
        seed=17,
    )
    return t11p, task, protocol, request, writer, model


def test_t11p_all_ignore_batches_fail_without_nan(tmp_path: Path, monkeypatch) -> None:
    t11p, task, protocol, request, writer, _model = _t11p_training_fixture(
        tmp_path, monkeypatch, all_void=True
    )
    with pytest.raises(RuntimeError, match="no valid optimizer updates"):
        t11p.train_t11p(
            request,
            writer,
            lambda *_a, **_k: None,
            protocol=protocol,
            task_spec=task,
            checkpoint=tmp_path / "dummy.pt",
            model_id="eodino_vitl16",
        )


def test_t11p_skips_all_ignore_batch_and_completes_with_valid_rows(
    tmp_path: Path, monkeypatch
) -> None:
    t11p, task, protocol, request, writer, _model = _t11p_training_fixture(
        tmp_path, monkeypatch, all_void=False
    )
    code = t11p.train_t11p(
        request,
        writer,
        lambda *_a, **_k: None,
        protocol=protocol,
        task_spec=task,
        checkpoint=tmp_path / "dummy.pt",
        model_id="eodino_vitl16",
    )
    assert code == 0
    assert writer.completed is True
    assert "full" not in (writer.notes or "").lower() or "frozen" in (writer.notes or "").lower()
    assert writer.tags["temporal_aggregation"].startswith("mean of frozen")


def _replace_stack_preserving_mtime(path: Path, stack: np.ndarray) -> None:
    stat = path.stat()
    tmp = path.with_name(path.name + ".swap")
    with tmp.open("wb") as handle:
        np.save(handle, stack)
    assert tmp.stat().st_size == stat.st_size
    os.utime(tmp, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(tmp, path)


def test_t11p_verify_rehashes_replaced_file_with_same_size_and_mtime(
    tmp_path: Path,
) -> None:
    """Review 2026-12-29 P2 follow-up: cache key must include inode/ctime identity."""
    row = _write_pastis_row(tmp_path)
    t11p.verify_manifest_checksums([row], tmp_path)  # prime the digest cache
    stack_path = tmp_path / row["aux_paths"]["s2_path"]
    stack = np.load(stack_path)
    stack[[1, 2]] = stack[[2, 1]]
    _replace_stack_preserving_mtime(stack_path, stack)
    with pytest.raises(ValueError, match="S2 stack sha256"):
        t11p._frames(row, tmp_path)

"""EO-DINO review 2026-12-26 regressions (worker env with torch)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402
from eodino_worker import runner, t8, t13  # noqa: E402
from eodino_worker import validation as eodino_validation  # noqa: E402
from torch import nn  # noqa: E402

from rs_backbone_eval.contracts import ManifestSample, WorkerRequest  # noqa: E402
from rs_backbone_eval.data.manifest import write_manifest  # noqa: E402
from rs_backbone_eval.registry import Registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _task(task_id: str):
    return next(t for t in Registry(ROOT / "configs").tasks() if t.task_id == task_id)


def _row(
    task,
    sample_id: str,
    group_id: str,
    split: str,
    *,
    image_paths: list[str] | None = None,
) -> ManifestSample:
    return ManifestSample.model_validate(
        {
            "task_id": task.task_id,
            "sample_id": sample_id,
            "group_id": group_id,
            "split": split,
            "image_paths": image_paths or ["image.tif"],
            "label_path": "label.tif",
            "sensor": task.sensor,
            "bands": list(task.bands),
            "timestamps": ["2020-01-01"] * task.time_steps,
            "temporal_mask": [True] * task.time_steps,
            "gsd_m": 4.0,
            "checksum": "a" * 64,
        }
    )


def _valid_t8_manifest(tmp_path: Path) -> Path:
    task = _task("T8")
    manifest = tmp_path / "t8-valid.jsonl"
    write_manifest(
        manifest,
        [
            _row(task, "a", "scene-a", "train"),
            _row(task, "b", "scene-b", "validation"),
            _row(task, "c", "scene-c", "test"),
        ],
    )
    return manifest


def _leaked_manifest(tmp_path: Path, task_id: str) -> Path:
    task = _task(task_id)
    manifest = tmp_path / f"{task_id}-leaked.jsonl"
    write_manifest(
        manifest,
        [
            _row(task, "a", "scene-leak", "train"),
            _row(task, "b", "scene-leak", "validation"),
            _row(task, "c", "scene-leak", "test"),
        ],
    )
    return manifest


def _request(
    tmp_path: Path,
    *,
    task_id: str,
    protocol_id: str,
    manifest: Path,
    action: str = "train",
) -> WorkerRequest:
    registry = Registry(ROOT / "configs")
    return WorkerRequest(
        action=action,
        run_id=f"review-{task_id}-{action}",
        task_config_path=registry.task_paths()[task_id].resolve().as_posix(),
        model_config_path=registry.model_paths()["eodino_vitl16"].resolve().as_posix(),
        protocol_config_path=registry.protocol_paths()[protocol_id].resolve().as_posix(),
        manifest_path=manifest.as_posix(),
        data_root=tmp_path.as_posix(),
        weights_root=(tmp_path / "weights").as_posix(),
        cache_root=(tmp_path / "cache").as_posix(),
        runs_root=(tmp_path / "runs").as_posix(),
        seed=17,
    )


class _AuditWriter:
    def __init__(self) -> None:
        self.message: str | None = None
        self.tags: dict[str, str] = {}
        self.notes: str | None = None

    def update(self, **changes) -> None:
        if isinstance(changes.get("tags"), dict):
            self.tags.update(changes["tags"])

    def fail(self, message: str) -> None:
        self.message = message

    def complete(self, notes: str | None = None) -> None:
        self.notes = notes

    def add_artifact(self, *_args, **_kwargs) -> None:
        return None


@pytest.mark.parametrize(
    ("task_id", "protocol_id"),
    [
        ("T8", "eodino_t8_msi_frozen"),
        ("T13", "eodino_t13_msi_frozen"),
        ("T11P", "eodino_t11p_msi6_frozen"),
    ],
)
def test_training_rejects_leaked_manifest_before_loading_weights(
    tmp_path: Path, monkeypatch, task_id: str, protocol_id: str
) -> None:
    manifest = _leaked_manifest(tmp_path, task_id)
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setenv("EODINO_CHECKPOINT", str(checkpoint))
    request = _request(tmp_path, task_id=task_id, protocol_id=protocol_id, manifest=manifest)
    writer = _AuditWriter()
    code = runner.train_action(request, writer, lambda *_args, **_kwargs: None)
    assert code == 1
    assert writer.message is not None
    assert "manifest audit failed" in writer.message
    assert "leaked split" in writer.message


def test_probe_rejects_leaked_manifest_before_loading_weights(tmp_path: Path, monkeypatch) -> None:
    manifest = _leaked_manifest(tmp_path, "T8")
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setenv("EODINO_CHECKPOINT", str(checkpoint))
    request = _request(
        tmp_path,
        task_id="T8",
        protocol_id="eodino_t8_msi_frozen",
        manifest=manifest,
        action="probe",
    )

    def _loaded(*_args, **_kwargs):
        raise AssertionError("weights must not be loaded before the manifest audit")

    monkeypatch.setattr(t8, "build_backbone", _loaded)
    writer = _AuditWriter()
    code = runner.probe(request, writer, lambda *_args, **_kwargs: None)
    assert code == 1
    assert writer.message is not None
    assert "manifest audit failed" in writer.message


def test_probe_rejects_non_finite_logits(tmp_path: Path, monkeypatch) -> None:
    manifest = _valid_t8_manifest(tmp_path)
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setenv("EODINO_CHECKPOINT", str(checkpoint))
    request = _request(
        tmp_path,
        task_id="T8",
        protocol_id="eodino_t8_msi_frozen",
        manifest=manifest,
        action="probe",
    )
    run_dir = Path(request.runs_root) / request.run_id
    run_dir.mkdir(parents=True)
    fake_t8 = SimpleNamespace(
        BANDS=t8.BANDS,
        WAVELENGTHS_NM=t8.WAVELENGTHS_NM,
        build_backbone=lambda *_a, **_k: object(),
        build_model=lambda *_a, **_k: SimpleNamespace(to=lambda _device: object()),
        read_probe_chip=lambda _manifest: ("sample", np.zeros((4, 224, 224), dtype=np.float32)),
        run_probe=lambda *_a, **_k: {
            "sample_id": "sample",
            "bands": t8.BANDS,
            "wavelengths_nm": list(t8.WAVELENGTHS_NM),
            "chip_shape": [1, 4, 224, 224],
            "logits_shape": [1, 25, 224, 224],
            "finite": False,
            "logits_min": float("nan"),
            "logits_max": float("nan"),
        },
    )
    monkeypatch.setattr(runner, "_load_t8", lambda: fake_t8)
    writer = _AuditWriter()
    code = runner.probe(request, writer, lambda *_args, **_kwargs: None)
    assert code == 1
    assert writer.message is not None
    assert "non-finite" in writer.message
    assert writer.notes is None


class _FakeT8Dataset:
    def __init__(self, label_value: int) -> None:
        self.rows = [{"sample_id": "a"}]
        self.label_value = label_value

    def set_chips(self, _chips) -> None:
        return None

    def draw(self, count: int, _seed: int):
        return [SimpleNamespace(scene=i) for i in range(count)]

    def full_grid(self):
        return [SimpleNamespace(scene=0)]

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict:
        return {
            "image": torch.zeros(4, 224, 224),
            "label": torch.full((224, 224), self.label_value, dtype=torch.long),
            "group": f"scene-{index}",
        }


class _FakeT8Model(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.head = nn.Linear(1, 1, bias=False)

    def forward(self, images: torch.Tensor, _waves: torch.Tensor) -> torch.Tensor:
        shape = (images.shape[0], 25, 224, 224)
        value = float("nan") if self.mode == "nan" else 0.0
        return torch.full(shape, value) + self.head.weight.sum() * 0.0


class _TaskWriter:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.tags: dict[str, str] = {}
        self.notes: str | None = None
        self.completed = False
        self.training: dict = {}
        self.input_fields: dict = {}
        self.curves: list[tuple] = []

    def update(self, **changes) -> None:
        if isinstance(changes.get("tags"), dict):
            self.tags.update(changes["tags"])

    def update_training(self, **fields) -> None:
        self.training.update(fields)

    def update_input(self, **fields) -> None:
        self.input_fields.update(fields)

    def add_curve(self, *args) -> None:
        self.curves.append(args)

    def add_metrics(self, *_args, **_kwargs) -> None:
        return None

    def add_confusion(self, *_args, **_kwargs) -> None:
        return None

    def add_artifact(self, *_args, **_kwargs) -> None:
        return None

    def complete(self, notes: str | None = None) -> None:
        self.notes = notes
        self.completed = True


def _train_t8_for_test(
    tmp_path: Path,
    monkeypatch,
    *,
    mode: str,
    train_label: int,
    batch: int = 2,
    norm_scenes: int | None = None,
):
    manifest = _valid_t8_manifest(tmp_path)
    task_spec = _task("T8")
    run_id = "review-t8"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = _TaskWriter(run_dir)
    request = SimpleNamespace(run_id=run_id, manifest_path=str(manifest), seed=17)
    protocol = SimpleNamespace(
        protocol_id="eodino_t8_msi_frozen",
        train_backbone=False,
        epochs=1,
        learning_rate=0.001,
        lr_schedule=None,
    )
    train_ds = _FakeT8Dataset(train_label)
    val_ds = _FakeT8Dataset(1)
    eval_ds = _FakeT8Dataset(1)
    monkeypatch.setattr(
        t8,
        "split_chips",
        lambda _manifest, split: {"train": train_ds, "validation": val_ds, "test": eval_ds}[split],
    )
    monkeypatch.setattr(
        t8,
        "channel_statistics",
        lambda *_a, **_k: (np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32)),
    )
    monkeypatch.setattr(t8, "build_backbone", lambda *_a, **_k: nn.Module())
    monkeypatch.setattr(t8, "build_model", lambda *_a, **k: _FakeT8Model(mode).to("cpu"))
    monkeypatch.setenv("EODINO_WORKER_DEVICE", "cpu")
    monkeypatch.setenv("EODINO_WORKER_NUM_WORKERS", "0")
    monkeypatch.setenv("EODINO_WORKER_BATCH_SIZE", str(batch))
    if norm_scenes is None:
        monkeypatch.delenv("EODINO_WORKER_NORM_SCENES", raising=False)
    else:
        monkeypatch.setenv("EODINO_WORKER_NORM_SCENES", str(norm_scenes))
    monkeypatch.delenv("EODINO_WORKER_LIMIT_BATCHES", raising=False)
    monkeypatch.delenv("EODINO_WORKER_EVAL_LIMIT", raising=False)
    code = t8.train_t8(
        request,
        writer,
        lambda *_a, **_k: None,
        protocol=protocol,
        task_spec=task_spec,
        checkpoint=tmp_path / "dummy.pt",
        model_id="eodino_vitl16",
    )
    return code, writer


def test_t8_training_rejects_non_finite_logits(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="non-finite training logits"):
        _train_t8_for_test(tmp_path, monkeypatch, mode="nan", train_label=1)


def test_t8_training_rejects_zero_optimizer_updates(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="no valid optimizer updates"):
        _train_t8_for_test(tmp_path, monkeypatch, mode="zeros", train_label=t8.IGNORE_INDEX)


def test_t8_batch_override_is_tagged_non_formal(tmp_path: Path, monkeypatch) -> None:
    code, writer = _train_t8_for_test(tmp_path, monkeypatch, mode="zeros", train_label=1, batch=8)
    assert code == 0
    assert writer.tags["batch_override"] == "8"
    assert writer.completed is True
    assert writer.notes and "REDUCED-BUDGET" in writer.notes


def test_t8_norm_scenes_override_is_tagged_and_changes_preprocessing(
    tmp_path: Path, monkeypatch
) -> None:
    code, writer = _train_t8_for_test(
        tmp_path, monkeypatch, mode="zeros", train_label=1, norm_scenes=1
    )
    assert code == 0
    assert writer.tags["normalization_scenes"] == "1"
    assert writer.tags["preprocessing_override"] == "norm_scenes=1"
    assert writer.input_fields["preprocessing_id"] == ("gf2_train_stats_four_band_eodino_msi_norm1")
    assert writer.completed is True
    assert writer.notes and "REDUCED-BUDGET" in writer.notes

    default_code, default_writer = _train_t8_for_test(
        tmp_path, monkeypatch, mode="zeros", train_label=1
    )
    assert default_code == 0
    assert default_writer.tags["normalization_scenes"] == "20"
    assert "preprocessing_override" not in default_writer.tags
    assert default_writer.input_fields["preprocessing_id"] == (
        "gf2_train_stats_four_band_eodino_msi"
    )


@pytest.mark.parametrize("missing", ["validation", "test"])
def test_t8_probe_rejects_missing_split_before_loading_weights(
    tmp_path: Path, monkeypatch, missing: str
) -> None:
    task = _task("T8")
    splits = [split for split in ("train", "validation", "test") if split != missing]
    manifest = tmp_path / f"t8-missing-{missing}.jsonl"
    write_manifest(
        manifest,
        [_row(task, f"s-{split}", f"scene-{split}", split) for split in splits],
    )
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setenv("EODINO_CHECKPOINT", str(checkpoint))
    request = _request(
        tmp_path,
        task_id="T8",
        protocol_id="eodino_t8_msi_frozen",
        manifest=manifest,
        action="probe",
    )

    def _loaded(*_args, **_kwargs):
        raise AssertionError("weights must not be loaded before split validation")

    monkeypatch.setattr(t8, "build_backbone", _loaded)
    writer = _AuditWriter()
    code = runner.probe(request, writer, lambda *_args, **_kwargs: None)
    assert code == 1
    assert writer.message is not None
    assert "missing required split" in writer.message
    assert missing in writer.message


def _write_t13_manifest(tmp_path: Path) -> Path:
    task = _task("T13")
    rows = [_row(task, f"train-{index}", "sheet-train", "train") for index in range(8)]
    rows.append(_row(task, "val-0", "sheet-val", "validation"))
    rows.append(_row(task, "test-0", "sheet-test", "test"))
    manifest = tmp_path / "t13-valid.jsonl"
    write_manifest(manifest, rows)
    return manifest


class _FakeT13Tiles:
    def __init__(self, rows, _data_root, *, augment: bool, seed: int) -> None:
        self.rows = rows

    def set_epoch(self, _epoch: int) -> None:
        return None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, _index: int) -> dict:
        return {
            "image": torch.zeros(4, 512, 512, dtype=torch.uint8),
            "label": torch.ones(512, 512, dtype=torch.long),
        }


class _FakeT13Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(1, 1, bias=False)

    def forward(self, images: torch.Tensor, _waves: torch.Tensor) -> torch.Tensor:
        batch = images.shape[0]
        shape = (batch, t13.NUM_CLASSES, t13.TILE, t13.TILE)
        return torch.zeros(shape) + self.head.weight.sum() * 0.0


def test_t13_gradient_accumulation_logs_per_epoch_loss(tmp_path: Path, monkeypatch) -> None:
    manifest = _write_t13_manifest(tmp_path)
    task_spec = _task("T13")
    run_id = "review-t13"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    writer = _TaskWriter(run_dir)
    request = SimpleNamespace(
        run_id=run_id, manifest_path=str(manifest), data_root=str(tmp_path), seed=17
    )
    protocol = SimpleNamespace(
        protocol_id="eodino_t13_msi_frozen",
        train_backbone=False,
        epochs=3,
        learning_rate=0.001,
        lr_schedule=None,
    )
    monkeypatch.setattr(t13, "T13Tiles", _FakeT13Tiles)
    monkeypatch.setattr(
        t13,
        "band_statistics",
        lambda *_a, **_k: (np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32)),
    )
    monkeypatch.setattr(t13, "build_backbone", lambda *_a, **_k: nn.Module())
    monkeypatch.setattr(t13, "EOdinot13", lambda *_a, **_k: _FakeT13Model().to("cpu"))
    monkeypatch.setattr(
        t13,
        "score_sheets",
        lambda *_a, **_k: ({"mean_iou": 0.5, "macro_f1": 0.5}, {"sheet": []}),
    )
    monkeypatch.setenv("EODINO_WORKER_DEVICE", "cpu")
    monkeypatch.setenv("EODINO_WORKER_MICRO_BATCH", "2")
    monkeypatch.setenv("EODINO_WORKER_GRAD_ACCUM", "4")
    monkeypatch.setenv("EODINO_WORKER_LIMIT_BATCHES", "8")
    monkeypatch.setenv("EODINO_WORKER_NUM_WORKERS", "0")
    code = t13.train_t13(
        request,
        writer,
        lambda *_a, **_k: None,
        protocol=protocol,
        task_spec=task_spec,
        checkpoint=tmp_path / "dummy.pt",
        model_id="eodino_vitl16",
    )
    assert code == 0
    losses = [value for name, _split, _step, value in writer.curves if name == "loss"]
    assert len(losses) == 3
    expected = math.log(t13.NUM_CLASSES)
    assert all(value == pytest.approx(expected, rel=1e-3) for value in losses)


def test_t8_training_rejects_missing_test_split_before_loading_weights(
    tmp_path: Path, monkeypatch
) -> None:
    task = _task("T8")
    manifest = tmp_path / "t8-missing-test.jsonl"
    write_manifest(
        manifest,
        [
            _row(task, "s-train", "scene-train", "train"),
            _row(task, "s-val", "scene-val", "validation"),
        ],
    )
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setenv("EODINO_CHECKPOINT", str(checkpoint))
    request = _request(
        tmp_path,
        task_id="T8",
        protocol_id="eodino_t8_msi_frozen",
        manifest=manifest,
        action="train",
    )

    def _loaded(*_args, **_kwargs):
        raise AssertionError("weights must not be loaded before split validation")

    monkeypatch.setattr(t8, "build_backbone", _loaded)
    writer = _AuditWriter()
    code = runner.train_action(request, writer, lambda *_args, **_kwargs: None)
    assert code == 1
    assert writer.message is not None
    assert "missing required split" in writer.message
    assert "test" in writer.message


def _write_t8_scene(path: Path, width: int, height: int) -> None:
    rasterio = pytest.importorskip("rasterio")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=4,
        dtype="uint8",
    ) as dst:
        dst.write(np.zeros((4, height, width), dtype=np.uint8))


def _t8_scene_manifest(tmp_path: Path, *, test_width: int, test_height: int) -> Path:
    task = _task("T8")
    scenes = [
        ("train", "scene-train", 224, 224),
        ("validation", "scene-val", 224, 224),
        ("test", "scene-test", test_width, test_height),
    ]
    rows = []
    for split, group, width, height in scenes:
        name = f"{split}.tif"
        _write_t8_scene(tmp_path / name, width, height)
        rows.append(_row(task, f"sample-{split}", group, split, image_paths=[name]))
    manifest = tmp_path / "t8-scenes.jsonl"
    write_manifest(manifest, rows)
    return manifest


def test_t8_probe_rejects_split_with_no_224_chip(tmp_path: Path, monkeypatch) -> None:
    manifest = _t8_scene_manifest(tmp_path, test_width=223, test_height=224)
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setenv("EODINO_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("RS_EVAL_FBP_ROOT", str(tmp_path))
    request = _request(
        tmp_path,
        task_id="T8",
        protocol_id="eodino_t8_msi_frozen",
        manifest=manifest,
        action="probe",
    )

    def _loaded(*_args, **_kwargs):
        raise AssertionError("weights must not load when a split has no 224x224 chip")

    monkeypatch.setattr(t8, "build_backbone", _loaded)
    writer = _AuditWriter()
    code = runner.probe(request, writer, lambda *_args, **_kwargs: None)
    assert code == 1
    assert writer.message is not None
    assert "test split has no 224x224 chip" in writer.message


def test_t8_training_rejects_split_with_no_224_chip_before_weights(
    tmp_path: Path, monkeypatch
) -> None:
    manifest = _t8_scene_manifest(tmp_path, test_width=223, test_height=224)
    task_spec = _task("T8")
    run_dir = tmp_path / "runs" / "review-t8-no-chip"
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = _TaskWriter(run_dir)
    request = SimpleNamespace(run_id="review-t8-no-chip", manifest_path=str(manifest), seed=17)
    protocol = SimpleNamespace(
        protocol_id="eodino_t8_msi_frozen",
        train_backbone=False,
        epochs=1,
        learning_rate=0.001,
        lr_schedule=None,
    )
    monkeypatch.setenv("EODINO_WORKER_DEVICE", "cpu")
    monkeypatch.setenv("RS_EVAL_FBP_ROOT", str(tmp_path))

    def _loaded(*_args, **_kwargs):
        raise AssertionError("weights must not load when a split has no 224x224 chip")

    monkeypatch.setattr(t8, "build_backbone", _loaded)
    with pytest.raises(ValueError, match="test split has no 224x224 chip"):
        t8.train_t8(
            request,
            writer,
            lambda *_args, **_kwargs: None,
            protocol=protocol,
            task_spec=task_spec,
            checkpoint=tmp_path / "dummy.pt",
            model_id="eodino_vitl16",
        )


def test_t8_probe_uses_first_valid_train_scene_when_first_too_small(
    tmp_path: Path, monkeypatch
) -> None:
    """Review 2026-12-26 round 3 P3: probe must not read only the first train row."""
    task = _task("T8")
    scenes = [
        ("train", "scene-small", "sample-train-small", "train-small.tif", 223, 224),
        ("train", "scene-ok", "sample-train-ok", "train-ok.tif", 224, 224),
        ("validation", "scene-val", "sample-val", "val.tif", 224, 224),
        ("test", "scene-test", "sample-test", "test.tif", 224, 224),
    ]
    rows = []
    for split, group, sample_id, name, width, height in scenes:
        _write_t8_scene(tmp_path / name, width, height)
        rows.append(_row(task, sample_id, group, split, image_paths=[name]))
    manifest = tmp_path / "t8-first-small.jsonl"
    write_manifest(manifest, rows)
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setenv("EODINO_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("RS_EVAL_FBP_ROOT", str(tmp_path))
    request = _request(
        tmp_path,
        task_id="T8",
        protocol_id="eodino_t8_msi_frozen",
        manifest=manifest,
        action="probe",
    )
    (Path(request.runs_root) / request.run_id).mkdir(parents=True)
    seen: list[str] = []

    def fake_run_probe(_model, chip, _bands, _waves, _device, sample_id):
        seen.append(sample_id)
        assert chip.shape == (4, 224, 224)
        return {
            "sample_id": sample_id,
            "bands": t8.BANDS,
            "wavelengths_nm": list(t8.WAVELENGTHS_NM),
            "chip_shape": [1, 4, 224, 224],
            "logits_shape": [1, 25, 224, 224],
            "finite": True,
            "logits_min": 0.0,
            "logits_max": 0.0,
        }

    monkeypatch.setattr(t8, "build_backbone", lambda *_a, **_k: nn.Module())
    monkeypatch.setattr(
        t8,
        "build_model",
        lambda *_a, **_k: SimpleNamespace(to=lambda _device: object()),
    )
    monkeypatch.setattr(t8, "run_probe", fake_run_probe)
    writer = _AuditWriter()
    code = runner.probe(request, writer, lambda *_args, **_kwargs: None)
    assert code == 0, writer.message
    assert seen == ["sample-train-ok"]
    assert writer.notes and "probe passed" in writer.notes


def test_t11p_audit_rejects_unpinned_manifest(tmp_path: Path) -> None:
    """Review 2026-12-26 round 4 P2: legacy T11P manifests must be rebuilt."""
    task = _task("T11P")
    rows = [
        _row(task, "a", "patch-a", "train"),
        _row(task, "b", "patch-b", "validation"),
        _row(task, "c", "patch-c", "test"),
    ]
    manifest = tmp_path / "t11p-unpinned.jsonl"
    write_manifest(manifest, rows)
    with pytest.raises(ValueError, match="without pinned"):
        eodino_validation.audit_eodino_manifest(manifest, task)

    pinned = []
    for row in rows:
        payload = row.model_dump(mode="json")
        payload["aux_paths"] = {
            "frame_indices": "1,2,3,4",
            "dates_s2_sha256": "a" * 64,
        }
        pinned.append(ManifestSample.model_validate(payload))
    write_manifest(manifest, pinned)
    audit = eodino_validation.audit_eodino_manifest(manifest, task)
    assert audit.sample_count == 3


class _AccumTileDataset:
    first_two_background = False

    def __init__(self, rows, _data_root, *, augment: bool, seed: int) -> None:
        self.rows = rows

    def set_epoch(self, _epoch: int) -> None:
        return None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        image = torch.full((4, 4, 4), float(index + 1), dtype=torch.float32)
        label = torch.zeros((4, 4), dtype=torch.long)
        valid = [1, 16, 2, 15, 3, 14, 4, 13][index % 8]
        if self.first_two_background and index < 2:
            valid = 0
        label.view(-1)[:valid] = 1
        return {"image": image, "label": label}


class _AccumT13Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.head.weight.fill_(0.5)

    def forward(self, images: torch.Tensor, _waves: torch.Tensor) -> torch.Tensor:
        batch = images.shape[0]
        weight = self.head.weight.reshape(())
        feature = images.float().mean(dim=(1, 2, 3))
        logits = torch.zeros(batch, t13.NUM_CLASSES, 4, 4)
        logits[:, 1, :, :] = (weight * feature).view(batch, 1, 1)
        return logits


def _run_t13_accumulation(
    tmp_path: Path, monkeypatch, *, micro: int, accum: int, first_empty: bool = False
):
    manifest = _write_t13_manifest(tmp_path)
    task_spec = _task("T13")
    run_id = f"accum-{micro}x{accum}"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    writer = _TaskWriter(run_dir)
    model = _AccumT13Model()
    dataset_cls = type(
        "Dataset",
        (_AccumTileDataset,),
        {"first_two_background": first_empty},
    )
    monkeypatch.setattr(t13, "T13Tiles", dataset_cls)
    monkeypatch.setattr(
        t13,
        "band_statistics",
        lambda *_a, **_k: (np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32)),
    )
    monkeypatch.setattr(t13, "build_backbone", lambda *_a, **_k: nn.Module())
    monkeypatch.setattr(t13, "EOdinot13", lambda *_a, **_k: model)
    monkeypatch.setattr(
        t13,
        "score_sheets",
        lambda *_a, **_k: ({"mean_iou": 0.5, "macro_f1": 0.5}, {"sheet": []}),
    )
    monkeypatch.setenv("EODINO_WORKER_DEVICE", "cpu")
    monkeypatch.setenv("EODINO_WORKER_MICRO_BATCH", str(micro))
    monkeypatch.setenv("EODINO_WORKER_GRAD_ACCUM", str(accum))
    monkeypatch.setenv("EODINO_WORKER_GRAD_CHECKPOINT", "0")
    monkeypatch.setenv("EODINO_WORKER_NUM_WORKERS", "0")
    monkeypatch.delenv("EODINO_WORKER_LIMIT_BATCHES", raising=False)
    monkeypatch.delenv("EODINO_WORKER_EVAL_SHEETS", raising=False)
    protocol = SimpleNamespace(
        protocol_id="eodino_t13_msi_frozen",
        regime="frozen_probe",
        train_backbone=False,
        epochs=1,
        learning_rate=0.001,
        lr_schedule=None,
    )
    request = SimpleNamespace(
        run_id=run_id, manifest_path=str(manifest), data_root=str(tmp_path), seed=17
    )
    code = t13.train_t13(
        request,
        writer,
        lambda *_a, **_k: None,
        protocol=protocol,
        task_spec=task_spec,
        checkpoint=tmp_path / "dummy.pt",
        model_id="eodino_vitl16",
    )
    assert code == 0
    payload = torch.load(run_dir / "best_checkpoint.pt", map_location="cpu", weights_only=True)
    return payload["state_dict"]["weight"].clone()


def test_t13_gradient_accumulation_matches_full_batch_with_varied_valid_pixels(
    tmp_path: Path, monkeypatch
) -> None:
    """Review 2026-12-29 P1: 2x4 must match 8x1 when valid-pixel counts differ."""
    full = _run_t13_accumulation(tmp_path, monkeypatch, micro=8, accum=1)
    split = _run_t13_accumulation(tmp_path, monkeypatch, micro=2, accum=4)
    assert torch.allclose(full, split, atol=1e-6), (full, split)


def test_t13_accumulation_counts_empty_microbatch_in_window(tmp_path: Path, monkeypatch) -> None:
    """Review 2026-12-29 P1 follow-up: first background batch must not drop the window."""
    full = _run_t13_accumulation(tmp_path, monkeypatch, micro=8, accum=1, first_empty=True)
    split = _run_t13_accumulation(tmp_path, monkeypatch, micro=2, accum=4, first_empty=True)
    assert torch.allclose(full, split, atol=1e-6), (full, split)

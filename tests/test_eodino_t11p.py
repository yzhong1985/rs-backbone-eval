"""CPU checks for the EO-DINO T11P (PASTIS-HD six-band) frozen probe."""

from __future__ import annotations

import json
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


def _write_pastis_row(root: Path, *, sample_id: str = "10000", split: str = "train") -> dict:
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
    label[0, :64, :] = 1
    label[0, 64:, :] = t11p.VOID_CLASS
    np.save(label_path, label)
    sidecar_path.write_text(
        json.dumps(
            {
                "dates_s2": [
                    "20180901",
                    "20190117",
                    "20190512",
                    "20190810",
                    "20191019",
                ]
            }
        ),
        encoding="utf-8",
    )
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
        },
        "bands": t11p.BANDS,
        "timestamps": ["20190117", "20190512", "20190810", "20191019"],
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


def test_legacy_unpinned_frames_reject_non_increasing_date_shift(tmp_path: Path) -> None:
    """Legacy rows without pins still reject the 2018->2019 out-of-order shift."""
    row = _write_pastis_row(tmp_path)
    sidecar = tmp_path / row["aux_paths"]["dates_source"]
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["dates_s2"][0] = "20190701"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="not strictly increasing"):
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

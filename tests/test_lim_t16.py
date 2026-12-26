"""CPU tests for T16 data layer, AEF alignment and arm wiring (LIM worker env).

uv run --project workers/lim --with pytest python -m pytest tests/test_lim_t16.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("rasterio")
import rasterio  # noqa: E402
import torch  # noqa: E402
from lim_worker import runner, t16  # noqa: E402
from lim_worker.arms import ArmModel  # noqa: E402
from lim_worker.runner import TASK_IDS, TASK_PROTOCOLS  # noqa: E402
from PIL import Image  # noqa: E402

from rs_backbone_eval.contracts import ManifestSample, WorkerRequest  # noqa: E402
from rs_backbone_eval.data.manifest import write_manifest  # noqa: E402
from rs_backbone_eval.registry import Registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TILE_TRANSFORM = [4.492e-6, 0.0, 114.0, 0.0, -4.492e-6, 37.0]
TILE_WINDOW = [0, 0, 1024, 1024]


def _task():
    return next(t for t in Registry(ROOT / "configs").tasks() if t.task_id == "T16")


def _write_tile(root: Path, sample_id: str = "neiqiu_00000001") -> dict:
    image_path = root / "raw" / "hebei-forestry" / "neiqiu" / "Images" / "00000001.tif"
    label_path = root / "raw" / "hebei-forestry" / "neiqiu" / "Masks" / "00000001.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((3, 1024, 1024), dtype=np.uint8)
    image[0] = np.arange(1024, dtype=np.uint8)[None, :]
    image[1] = np.arange(1024, dtype=np.uint8)[:, None]
    with rasterio.open(
        image_path,
        "w",
        driver="GTiff",
        width=1024,
        height=1024,
        count=3,
        dtype="uint8",
    ) as dst:
        dst.write(image)
    label = np.zeros((1024, 1024), dtype=np.uint8)
    label[0:512, 0:512] = 1
    label[512:1024, 0:1024] = 2
    Image.fromarray(label, mode="L").save(label_path)
    aef_dir = root / "derived" / "t16-aef2024"
    aef_dir.mkdir(parents=True, exist_ok=True)
    codes = np.zeros((64, 64, 64), dtype=np.int8)
    for row in range(64):
        codes[0, row, :] = row
    for col in range(64):
        codes[1, :, col] = col
    codes[2] = 7
    np.savez_compressed(
        aef_dir / f"{sample_id}.npz",
        codes=codes,
        valid_share=np.float32(1.0),
        year=np.int16(2024),
        aef_size=np.int16(64),
        cog_ids=np.asarray(["/cache/t16-aef2024/tiles/source.tiff:1:1"], dtype=str),
        transform=np.asarray(TILE_TRANSFORM, dtype=np.float64),
        window=np.asarray(TILE_WINDOW, dtype=np.int64),
    )
    return {
        "task_id": "T16",
        "sample_id": sample_id,
        "group_id": "neiqiu_b00_00",
        "split": "train",
        "image_paths": ["raw/hebei-forestry/neiqiu/Images/00000001.tif"],
        "label_path": "raw/hebei-forestry/neiqiu/Masks/00000001.png",
        "window": list(TILE_WINDOW),
        "transform": list(TILE_TRANSFORM),
        "crs": "EPSG:4326",
    }


def test_protocols_registered_and_mapped() -> None:
    registry = Registry(ROOT / "configs")
    protocols = {p.protocol_id: p for p in registry.protocols()}
    assert set(t16.PROTOCOLS) == {
        "lim_t16_frozen",
        "lim_t16_frozen_e40",
        "lim_t16_frozen_aef",
        "lim_t16_frozen_aef_zero",
        "lim_t16_frozen_aef_mlp",
        "lim_t16_frozen_aef_mlp_zero",
        "lim_t16_frozen_aef_s3",
        "lim_t16_frozen_aef_gate",
        "lim_t16_frozen_aef_residual",
        "lim_t16_frozen_aef_concat",
        "lim_t16_frozen_aef10m",
        "lim_t16_finetune",
        "lim_t16_finetune_aef",
        "lim_t16_finetune_aef_gate",
        "lim_t16_finetune_aef_residual",
        "lim_t16_finetune_aef_concat",
        "lim_t16_finetune_aef10m",
        "lim_t16_frozen_lr1e4",
        "lim_t16_frozen_lr3e3",
        "lim_t16_finetune_lr1e5",
        "lim_t16_finetune_lr1e4",
        "lim_t16_finetune_lr2e4",
        "aef_t16_only_upernet",
        "aef_t16_only_upernet_e40",
    }
    for name in t16.PROTOCOLS:
        assert name in protocols
        assert protocols[name].tasks == ["T16"]
        assert protocols[name].workers == ["lim"]
        assert protocols[name].panel == "diagnostic"
        if name == "lim_t16_frozen_e40":
            assert protocols[name].seeds == [17, 42, 73]
            assert protocols[name].epochs == 40
            assert protocols[name].learning_rate == pytest.approx(0.001)
        elif name in {
            "lim_t16_frozen_lr1e4",
            "lim_t16_frozen_lr3e3",
            "lim_t16_finetune_lr1e5",
            "lim_t16_finetune_lr1e4",
            "lim_t16_finetune_lr2e4",
            # Seed-17 injection mechanism diagnostics (2026-12-25).
            "lim_t16_frozen_aef_gate",
            "lim_t16_frozen_aef_residual",
            "lim_t16_frozen_aef_concat",
            "lim_t16_finetune_aef_gate",
            "lim_t16_finetune_aef_residual",
            "lim_t16_finetune_aef_concat",
            "lim_t16_frozen_aef10m",
            "lim_t16_finetune_aef10m",
            "aef_t16_only_upernet",
            "aef_t16_only_upernet_e40",
        }:
            assert protocols[name].seeds == [17]
        else:
            assert protocols[name].seeds == [17, 42, 73]
    assert "T16" in TASK_IDS and TASK_PROTOCOLS["T16"] == set(t16.PROTOCOLS)
    assert protocols["lim_t16_frozen_aef"].aef_year == 2024
    assert protocols["lim_t16_finetune_aef"].aef_year == 2024
    assert protocols["lim_t16_finetune_aef"].train_backbone is True
    for name in (
        "lim_t16_frozen_aef_zero",
        "lim_t16_frozen_aef_mlp",
        "lim_t16_frozen_aef_mlp_zero",
        "lim_t16_frozen_aef_s3",
    ):
        assert protocols[name].aef_year == 2024
        assert protocols[name].train_backbone is False
        assert protocols[name].epochs == 20
    assert protocols["lim_t16_frozen_aef_s3"].aef_levels == [2]
    assert t16.PROTOCOLS["lim_t16_frozen_aef_zero"]["aef"] == "zero"
    assert t16.PROTOCOLS["lim_t16_frozen_aef_mlp"]["inject"] == "mlp"
    assert t16.PROTOCOLS["lim_t16_frozen_aef_mlp_zero"]["aef"] == "zero"
    for name, mode in (
        ("lim_t16_frozen_aef_gate", "gate"),
        ("lim_t16_frozen_aef_residual", "residual"),
        ("lim_t16_frozen_aef_concat", "concat"),
        ("lim_t16_finetune_aef_gate", "gate"),
        ("lim_t16_finetune_aef_residual", "residual"),
        ("lim_t16_finetune_aef_concat", "concat"),
    ):
        assert protocols[name].aef_year == 2024
        assert protocols[name].epochs == 20
        assert protocols[name].seeds == [17]
        assert t16.PROTOCOLS[name]["inject"] == mode
        assert t16.PROTOCOLS[name]["arm"] == "R"
    for name in (
        "lim_t16_frozen_aef_gate",
        "lim_t16_frozen_aef_residual",
        "lim_t16_frozen_aef_concat",
    ):
        assert protocols[name].train_backbone is False
    for name in (
        "lim_t16_finetune_aef_gate",
        "lim_t16_finetune_aef_residual",
        "lim_t16_finetune_aef_concat",
    ):
        assert protocols[name].train_backbone is True
        assert protocols[name].learning_rate == pytest.approx(0.001)
        assert protocols[name].backbone_learning_rate == pytest.approx(0.00005)
    for name, train_backbone in (
        ("lim_t16_frozen_aef10m", False),
        ("lim_t16_finetune_aef10m", True),
    ):
        assert protocols[name].aef_year == 2024
        assert protocols[name].aef_grid == "native10m"
        assert protocols[name].seeds == [17]
        assert protocols[name].epochs == 20
        assert protocols[name].learning_rate == pytest.approx(0.001)
        assert protocols[name].train_backbone is train_backbone
        assert t16.PROTOCOLS[name]["arm"] == "R"
        assert t16.PROTOCOLS[name]["inject"] == "adaln"
    assert protocols["lim_t16_finetune_aef10m"].backbone_learning_rate == pytest.approx(0.00005)
    assert protocols["aef_t16_only_upernet"].aef_year == 2024
    assert protocols["aef_t16_only_upernet"].aef_grid == "fixed64"
    assert protocols["aef_t16_only_upernet"].train_backbone is False
    assert protocols["aef_t16_only_upernet"].train_head is True
    assert protocols["aef_t16_only_upernet"].epochs == 20
    assert protocols["aef_t16_only_upernet"].learning_rate == pytest.approx(0.001)
    assert t16.PROTOCOLS["aef_t16_only_upernet"]["arm"] == "AEF"
    assert t16.PROTOCOLS["aef_t16_only_upernet"]["head"] == "upernet"
    assert protocols["aef_t16_only_upernet_e40"].aef_year == 2024
    assert protocols["aef_t16_only_upernet_e40"].aef_grid == "fixed64"
    assert protocols["aef_t16_only_upernet_e40"].train_backbone is False
    assert protocols["aef_t16_only_upernet_e40"].train_head is True
    assert protocols["aef_t16_only_upernet_e40"].epochs == 40
    assert protocols["aef_t16_only_upernet_e40"].learning_rate == pytest.approx(0.001)
    assert t16.PROTOCOLS["aef_t16_only_upernet_e40"]["arm"] == "AEF"
    assert t16.PROTOCOLS["aef_t16_only_upernet_e40"]["head"] == "upernet"
    # Seed-17 LR sweep arms keep the base recipe, changing one LR axis only,
    # and expose only the predeclared seed 17 (review 2026-12-24 P3).
    assert protocols["lim_t16_frozen_lr1e4"].learning_rate == pytest.approx(0.0001)
    assert protocols["lim_t16_frozen_lr3e3"].learning_rate == pytest.approx(0.003)
    assert protocols["lim_t16_frozen_lr1e4"].train_backbone is False
    assert protocols["lim_t16_frozen_lr1e4"].seeds == [17]
    assert protocols["lim_t16_frozen_lr3e3"].seeds == [17]
    for name, backbone_lr in (
        ("lim_t16_finetune_lr1e5", 0.00001),
        ("lim_t16_finetune_lr1e4", 0.0001),
        ("lim_t16_finetune_lr2e4", 0.0002),
    ):
        assert protocols[name].train_backbone is True
        assert protocols[name].learning_rate == pytest.approx(0.001)
        assert protocols[name].backbone_learning_rate == pytest.approx(backbone_lr)
        assert protocols[name].seeds == [17]


def test_dataset_reads_crop_and_aligned_aef(tmp_path: Path) -> None:
    row = _write_tile(tmp_path)
    ds = t16.T16Tiles([row], tmp_path, with_aef=True, augment=False, seed=17)
    item = ds[0]
    assert item["image"].shape == (3, 512, 512)
    assert item["label"].shape == (512, 512)
    assert item["aef"].shape == (64, 32, 32)
    # top-left crop: AEF rows 0..31, cols 0..31; class labels 1 in top half, 2 below
    assert int(item["aef"][0, 5, 0]) == 5
    assert int(item["aef"][1, 0, 7]) == 7
    assert torch.all(item["aef"][2] == 7)
    assert int(item["label"][0, 0]) == 1
    assert int(item["label"][511, 0]) == 1
    assert int(item["label"][511, 511]) == 1  # top-left 512 crop is all class 1


def test_augmented_crop_stays_on_aef_grid(tmp_path: Path) -> None:
    row = _write_tile(tmp_path)
    ds = t16.T16Tiles([row], tmp_path, with_aef=True, augment=True, seed=17)
    for epoch in range(5):
        ds.set_epoch(epoch)
        item = ds[0]
        # AEF row codes are 0..63; any 32-wide crop (possibly vertically
        # flipped) must be 32 consecutive values, monotone.
        rows = item["aef"][0, :, 0].numpy()
        ordered = rows if rows[0] <= rows[-1] else rows[::-1]
        assert np.all(np.diff(ordered) == 1)
        assert ordered[0] >= 0 and ordered[-1] < 64
        assert item["aef"].shape == (64, 32, 32)


def test_flips_keep_image_label_and_aef_aligned() -> None:
    image = np.arange(3 * 4 * 4).reshape(3, 4, 4)
    label = np.arange(16).reshape(4, 4)
    aef = np.arange(2 * 4 * 4).reshape(2, 4, 4)
    im2, la2, ae2 = t16.flip_arrays(image, label, aef, (True, True))
    assert np.array_equal(im2, image[:, ::-1, ::-1])
    assert np.array_equal(la2, label[::-1, ::-1])
    assert np.array_equal(ae2, aef[:, ::-1, ::-1])


def test_adaln_injector_is_identity_at_init_and_changes_logits() -> None:
    torch.manual_seed(0)
    b0 = ArmModel("B0", t16.CHANNELS, 3)
    r = ArmModel("R", t16.CHANNELS, 3, inject_mode="adaln", deep_levels=(2, 3))
    r.head.load_state_dict(b0.head.state_dict())
    feats = [
        torch.randn(1, 256, 16, 16),
        torch.randn(1, 512, 8, 8),
        torch.randn(1, 1024, 4, 4),
        torch.randn(1, 2048, 2, 2),
    ]
    aef = torch.randn(1, 64, 4, 4)
    b0.eval()
    r.eval()
    with torch.no_grad():
        logits_b0 = b0(feats, torch.zeros(1, 3, 64, 64))["logits"]
        logits_r = r(feats, torch.zeros(1, 3, 64, 64), aef)["logits"]
    assert torch.allclose(logits_b0, logits_r, atol=1e-5)
    with torch.no_grad():
        r.injectors["2"].mod.weight.add_(0.1)
        changed = r(feats, torch.zeros(1, 3, 64, 64), aef)["logits"]
    assert not torch.allclose(logits_b0, changed)


@pytest.mark.parametrize(
    ("mode", "param"),
    [
        ("gate", lambda injector: injector.delta.weight),
        ("residual", lambda injector: injector.net[0].weight),
        ("concat", lambda injector: injector.net[-1].weight),
    ],
)
def test_new_injection_modes_are_identity_at_init_and_change_logits(mode, param) -> None:
    """gate / residual / concat must start as EXACT B0 and have live injector params."""
    torch.manual_seed(0)
    b0 = ArmModel("B0", t16.CHANNELS, 3)
    r = ArmModel("R", t16.CHANNELS, 3, inject_mode=mode, deep_levels=(2, 3))
    r.head.load_state_dict(b0.head.state_dict())
    feats = [
        torch.randn(1, 256, 16, 16),
        torch.randn(1, 512, 8, 8),
        torch.randn(1, 1024, 4, 4),
        torch.randn(1, 2048, 2, 2),
    ]
    aef = torch.randn(1, 64, 4, 4)
    b0.eval()
    r.eval()
    assert any(p.requires_grad for p in r.injectors.parameters())
    with torch.no_grad():
        logits_b0 = b0(feats, torch.zeros(1, 3, 64, 64))["logits"]
        logits_r = r(feats, torch.zeros(1, 3, 64, 64), aef)["logits"]
    assert torch.allclose(logits_b0, logits_r, atol=1e-5)
    with torch.no_grad():
        param(r.injectors["2"]).add_(0.1)
        changed = r(feats, torch.zeros(1, 3, 64, 64), aef)["logits"]
    assert not torch.allclose(logits_b0, changed)


def test_score_tiles_reports_three_class_and_region_metrics(tmp_path: Path) -> None:
    row = _write_tile(tmp_path)

    def predict(image: torch.Tensor, aef: torch.Tensor | None) -> torch.Tensor:
        logits = torch.zeros((image.shape[0], 3, image.shape[2], image.shape[3]))
        logits[:, 0] = 5.0  # always predict background
        return logits

    metrics, groups = t16.score_tiles(
        [row], tmp_path, predict, with_aef=False, batch=2, aef_year=2024
    )
    # label: top-left 512x512 = class 1, bottom half = class 2, top-right = class 0;
    # predicting background everywhere gives IoU 0.25 (class 0) + 0 + 0.
    assert metrics["mean_iou"] == pytest.approx(0.25 / 3)
    assert metrics["mean_iou_foreground"] == pytest.approx(0.0)
    assert metrics["mean_iou_neiqiu"] == pytest.approx(0.25 / 3)
    assert "neiqiu_b00_00" in groups
    assert _task().task_id == "T16"


def test_aef_read_and_preflight_reject_stale_or_legacy_cache(tmp_path: Path) -> None:
    row = _write_tile(tmp_path)
    assert t16.read_aef(tmp_path, row, 2024).shape == (64, 64, 64)
    t16.preflight_aef_grids([row], tmp_path, 2024)

    # Same sample_id, tile longitude origin moved by 0.05 degrees: the
    # extractor invalidates the cache and training must reject it too.
    shifted = dict(row)
    shifted["transform"] = [TILE_TRANSFORM[0], 0.0, 114.05, 0.0, TILE_TRANSFORM[4], 37.0]
    with pytest.raises(ValueError, match="affine mismatch"):
        t16.read_aef(tmp_path, shifted, 2024)
    with pytest.raises(ValueError, match="affine mismatch"):
        t16.preflight_aef_grids([shifted], tmp_path, 2024)

    cropped = dict(row, window=[0, 0, 512, 512])
    with pytest.raises(ValueError, match="window"):
        t16.read_aef(tmp_path, cropped, 2024)

    # Legacy 2017-era caches without affine/window identity must fail closed.
    path = tmp_path / "derived" / "t16-aef2024" / f"{row['sample_id']}.npz"
    with np.load(path) as payload:
        data = {key: payload[key] for key in payload.files if key not in ("transform", "window")}
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="identity metadata"):
        t16.read_aef(tmp_path, row, 2024)

    # A metadata-only cache missing ``codes`` must fail preflight/read, rather
    # than pass both checks and crash only at the first tile read (review 2026-12-24).
    _write_tile(tmp_path)
    with np.load(path) as payload:
        data = {key: payload[key] for key in payload.files if key != "codes"}
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="lacks a valid int8 codes"):
        t16.preflight_aef_grids([row], tmp_path, 2024)
    with pytest.raises(ValueError, match="lacks a valid int8 codes"):
        t16.read_aef(tmp_path, row, 2024)


def test_aef_summary_year_and_source_provenance_are_enforced(tmp_path: Path) -> None:
    """Review 2026-12-24: a mislabeled 2017 summary must never drive AEF 2024 training."""
    path = tmp_path / "summary.json"
    good = {
        "year": 2024,
        "aef_size": 64,
        "source_year_verified": 2024,
        "source_cogs": ["/cache/t16-aef2024/tiles/zone.tiff"],
    }
    t16.validate_aef_summary(good, path, 2024)
    with pytest.raises(ValueError, match="expected AEF 2024"):
        t16.validate_aef_summary(dict(good, year=2017), path, 2024)
    with pytest.raises(ValueError, match="source_year_verified"):
        t16.validate_aef_summary(dict(good, source_year_verified=2017), path, 2024)
    with pytest.raises(ValueError, match="not from AEF 2024"):
        t16.validate_aef_summary(
            dict(good, source_cogs=["/cache/t16-aef2017/tiles/zone.tiff"]), path, 2024
        )
    # No-marker directory explicitly attested with --source-year 2024 (review
    # 2026-12-24 P2): extractor accepted it and wrote source_year_verified, so
    # training must accept the same summary; without the attestation fail closed.
    no_marker = dict(good, source_cogs=["/cache/mystery/tiles/zone.tiff"])
    t16.validate_aef_summary(no_marker, path, 2024)
    without_verified = dict(no_marker)
    without_verified.pop("source_year_verified")
    with pytest.raises(ValueError, match="source_year_verified"):
        t16.validate_aef_summary(without_verified, path, 2024)
    with pytest.raises(ValueError, match="malformed source_cog_ids"):
        t16.validate_aef_summary(dict(good, source_cog_ids=[]), path, 2024)


def test_preflight_rejects_tiles_from_different_aef_sources(tmp_path: Path) -> None:
    """Review 2026-12-24 P1: --limit re-extraction from source B must not mix with A."""
    row_a = dict(_write_tile(tmp_path, "neiqiu_00000001"))
    row_b = dict(_write_tile(tmp_path, "neiqiu_00000002"))
    t16.preflight_aef_grids([row_a, row_b], tmp_path, 2024)
    path_b = tmp_path / "derived" / "t16-aef2024" / "neiqiu_00000002.npz"
    with np.load(path_b) as payload:
        data = {key: payload[key] for key in payload.files}
    data["cog_ids"] = np.asarray(["/cache/t16-aef2024/tiles/source-b.tiff:2:2"], dtype=str)
    np.savez_compressed(path_b, **data)
    # Legacy summary without explicit ids: the two tiles now disagree.
    with pytest.raises(ValueError, match="different sources"):
        t16.preflight_aef_grids([row_a, row_b], tmp_path, 2024)
    # New summary source ids: every tile must match the batch source exactly.
    with pytest.raises(ValueError, match="do not match this batch"):
        t16.preflight_aef_grids(
            [row_a, row_b],
            tmp_path,
            2024,
            source_ids=["/cache/t16-aef2024/tiles/source-a.tiff:1:1"],
        )
    # Missing cog_ids fail closed as well.
    data.pop("cog_ids")
    np.savez_compressed(path_b, **data)
    with pytest.raises(ValueError, match="source cog_ids"):
        t16.preflight_aef_grids([row_a, row_b], tmp_path, 2024)


def test_native10m_grid_shape_and_crop_alignment(tmp_path: Path) -> None:
    """Native ~10m grid shape/crop/flip path (review plan 2026-12-25)."""
    from rs_backbone_eval.t16_aef import native10m_grid_shape

    row = _write_tile(tmp_path)
    height, width = native10m_grid_shape(row)
    assert (height, width) == (51, 41)
    codes = np.zeros((64, height, width), dtype=np.int8)
    for i in range(height):
        codes[0, i, :] = i
    for j in range(width):
        codes[1, :, j] = j
    codes[2] = 7
    out_dir = tmp_path / "derived" / "t16-aef2024-native10m"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{row['sample_id']}.npz",
        codes=codes,
        valid_share=np.float32(1.0),
        year=np.int16(2024),
        grid_mode=np.asarray("native10m"),
        grid_h=np.int16(height),
        grid_w=np.int16(width),
        cog_ids=np.asarray(["/cache/t16-aef2024/tiles/source.tiff:1:1"], dtype=str),
        transform=np.asarray(TILE_TRANSFORM, dtype=np.float64),
        window=np.asarray(TILE_WINDOW, dtype=np.int64),
    )
    assert t16.read_aef(tmp_path, row, 2024, "native10m").shape == (64, height, width)
    assert t16.read_aef(tmp_path, row, 2024).shape == (64, 64, 64)
    t16.preflight_aef_grids([row], tmp_path, 2024, grid_mode="native10m")
    with (
        np.load(out_dir / f"{row['sample_id']}.npz") as payload,
        pytest.raises(ValueError, match="identity metadata"),
    ):
        t16.validate_t16_aef_grid(payload, row, 2024, 64, grid_mode="fixed64")

    crop = t16.crop_aef(codes, row, x=512, y=0, w=512, h=512, grid_mode="native10m")
    assert crop.shape == (64, 64, 64)
    assert int(crop[0, 0, 0]) == 0 and int(crop[0, -1, 0]) == 25
    assert int(crop[1, 0, 0]) == 20 and int(crop[1, 0, -1]) == 40
    assert np.all(crop[2] == 7)

    ds = t16.T16Tiles(
        [row],
        tmp_path,
        with_aef=True,
        augment=False,
        seed=17,
        aef_year=2024,
        aef_grid="native10m",
    )
    item = ds[0]
    assert item["aef"].shape == (64, 64, 64)
    assert int(item["aef"][0, 0, 0]) == 0 and int(item["aef"][0, -1, 0]) == 25
    assert int(item["aef"][1, 0, 0]) == 0 and int(item["aef"][1, 0, -1]) == 20
    assert torch.all(item["aef"][2] == 7)

    # Flips stay synchronized for the fixed 64x64 native crop tensor.
    image = np.arange(3 * 8 * 8).reshape(3, 8, 8)
    label = np.arange(64).reshape(8, 8)
    aef = np.arange(2 * 8 * 8).reshape(2, 8, 8)
    im2, la2, ae2 = t16.flip_arrays(image, label, aef, (True, True))
    assert np.array_equal(im2, image[:, ::-1, ::-1])
    assert np.array_equal(la2, label[::-1, ::-1])
    assert np.array_equal(ae2, aef[:, ::-1, ::-1])


def test_aef_only_dataset_and_upernet_head_shapes(tmp_path: Path) -> None:
    """AEF-only direct UPerNet input: no RGB read, codes/label flips aligned."""
    from rs_backbone_eval.heads import UPerNetHead

    row = _write_tile(tmp_path)
    ds = t16.T16Tiles([row], tmp_path, with_aef=True, with_image=False, augment=False, seed=17)
    item = ds[0]
    assert "image" not in item
    assert item["label"].shape == (512, 512)
    assert item["aef"].shape == (64, 32, 32)
    assert int(item["aef"][0, 5, 0]) == 5
    assert int(item["aef"][1, 0, 7]) == 7

    ds_aug = t16.T16Tiles([row], tmp_path, with_aef=True, with_image=False, augment=True, seed=17)
    ds_aug.set_epoch(1)
    aug = ds_aug[0]
    assert "image" not in aug and aug["aef"].shape == (64, 32, 32)
    rows = aug["aef"][0, :, 0].numpy()
    ordered = rows if rows[0] <= rows[-1] else rows[::-1]
    assert np.all(np.diff(ordered) == 1)

    model = UPerNetHead([64], 3)
    assert sum(p.numel() for p in model.parameters()) == 2_444_803
    logits = t16.aef_only_logits(model, item["aef"].unsqueeze(0))
    assert logits.shape == (1, 3, 512, 512)
    assert torch.isfinite(logits).all()
    loss = torch.nn.functional.cross_entropy(logits, item["label"].long().unsqueeze(0))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_score_tiles_without_image_uses_aef_only(tmp_path: Path) -> None:
    row = _write_tile(tmp_path)
    seen: list[tuple[tuple[int, ...], str]] = []

    def predict(image: torch.Tensor | None, codes: torch.Tensor | None) -> torch.Tensor:
        assert image is None and codes is not None
        seen.append((tuple(codes.shape), str(codes.dtype)))
        logits = torch.zeros((codes.shape[0], 3, 512, 512))
        logits[:, 0] = 5.0
        return logits

    metrics, groups = t16.score_tiles(
        [row],
        tmp_path,
        predict,
        with_aef=True,
        with_image=False,
        batch=4,
        aef_year=2024,
    )
    assert seen == [((4, 64, 32, 32), "torch.int8")]
    assert metrics["mean_iou"] == pytest.approx(0.25 / 3)
    assert metrics["mean_iou_foreground"] == pytest.approx(0.0)
    assert "neiqiu_b00_00" in groups


def test_legacy_summary_source_ids_keep_symlink_alias(tmp_path: Path) -> None:
    """A legacy summary's source_cogs alias must match cache cog_ids on a host
    whose symlink points to the same data at another real path."""
    real = tmp_path / "rs-eval" / "cache" / "t16-aef2024" / "tiles"
    real.mkdir(parents=True)
    source = real / "zone.tiff"
    source.write_bytes(b"cog-bytes")
    alias_root = tmp_path / "rs-eval-cache"
    alias_root.symlink_to(tmp_path / "rs-eval" / "cache", target_is_directory=True)
    alias = alias_root / "t16-aef2024" / "tiles" / "zone.tiff"
    summary = {"year": 2024, "aef_size": 64, "source_cogs": [str(alias)]}
    ids = t16.validate_aef_summary(summary, tmp_path / "summary.json", 2024)
    assert ids == [f"{alias}:{source.stat().st_size}:{source.stat().st_mtime_ns}"]


def test_aef_summary_rejects_source_identity_year_conflict(tmp_path: Path) -> None:
    """Review 2026-12-25 P2: logical 2024 paths cannot hide resolved 2017 identities."""
    path = tmp_path / "summary.json"
    summary = {
        "year": 2024,
        "aef_size": 64,
        "source_year_verified": 2024,
        "source_cogs": ["/cache/t16-aef2024/tiles/zone.tiff"],
        "source_cog_ids": ["/cache/t16-aef2017/tiles/zone.tiff:1:1"],
    }
    with pytest.raises(ValueError, match="not requested AEF 2024"):
        t16.validate_aef_summary(summary, path, 2024)

    real_2017 = tmp_path / "t16-aef2017" / "tiles"
    real_2017.mkdir(parents=True)
    source = real_2017 / "zone.tiff"
    source.write_bytes(b"cog")
    logical_2024 = tmp_path / "t16-aef2024" / "tiles"
    logical_2024.mkdir(parents=True)
    alias = logical_2024 / "zone.tiff"
    alias.symlink_to(source)
    legacy = {
        "year": 2024,
        "aef_size": 64,
        "source_year_verified": 2024,
        "source_cogs": [str(alias)],
    }
    with pytest.raises(ValueError, match="resolves to AEF year"):
        t16.validate_aef_summary(legacy, path, 2024)


def test_aef_source_cog_ids_year_conflict_rejected(tmp_path: Path) -> None:
    row = _write_tile(tmp_path)
    path = tmp_path / "derived" / "t16-aef2024" / f"{row['sample_id']}.npz"
    with np.load(path) as payload:
        data = {key: payload[key] for key in payload.files}
    data["cog_ids"] = np.asarray(["/cache/t16-aef2017/tiles/zone.tiff:1:1"], dtype=str)
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="is from AEF year"):
        t16.read_aef(tmp_path, row, 2024)
    with pytest.raises(ValueError, match="is from AEF year"):
        t16.preflight_aef_grids([row], tmp_path, 2024)


def test_preflight_source_lock_rejects_cache_swap_after_preflight(tmp_path: Path) -> None:
    """Review 2026-12-25 P2: the locked source IDs must govern every later read."""
    row = _write_tile(tmp_path)
    path = tmp_path / "derived" / "t16-aef2024" / f"{row['sample_id']}.npz"
    locked = t16.preflight_aef_grids([row], tmp_path, 2024)
    assert locked == ["/cache/t16-aef2024/tiles/source.tiff:1:1"]

    # Swap in a same-geometry/year/grid cache extracted from another source and
    # with a new value 44, after preflight has passed.
    with np.load(path) as payload:
        data = {key: payload[key] for key in payload.files}
    codes = data["codes"].copy()
    codes[2] = 44
    data["codes"] = codes
    data["cog_ids"] = np.asarray(["/cache/t16-aef2024/tiles/source-b.tiff:2:2"], dtype=str)
    np.savez_compressed(path, **data)

    with pytest.raises(ValueError, match="do not match this batch's source"):
        t16.preflight_aef_grids([row], tmp_path, 2024, source_ids=locked)
    with pytest.raises(ValueError, match="do not match this batch's source"):
        t16.read_aef(tmp_path, row, 2024, source_ids=locked)

    ds = t16.T16Tiles(
        [row],
        tmp_path,
        with_aef=True,
        with_image=False,
        augment=False,
        seed=17,
        source_ids=locked,
    )
    with pytest.raises(ValueError, match="do not match this batch's source"):
        _ = ds[0]

    def predict(image: torch.Tensor | None, codes: torch.Tensor | None) -> torch.Tensor:
        raise AssertionError("predict must not run after a source lock failure")

    with pytest.raises(ValueError, match="do not match this batch's source"):
        t16.score_tiles(
            [row],
            tmp_path,
            predict,
            with_aef=True,
            with_image=False,
            batch=2,
            aef_year=2024,
            source_ids=locked,
        )


def test_aef_summary_requires_source_year_evidence(tmp_path: Path) -> None:
    """Review 2026-12-26 P2: year+grid alone cannot prove the source year."""
    path = tmp_path / "summary.json"
    with pytest.raises(ValueError, match="source year evidence"):
        t16.validate_aef_summary({"year": 2024, "aef_size": 64}, path, 2024)
    with pytest.raises(ValueError, match="source_year_verified"):
        t16.validate_aef_summary(
            {
                "year": 2024,
                "aef_size": 64,
                "source_cog_ids": ["/cache/zone.tiff:1:1"],
            },
            path,
            2024,
        )
    # An explicit verified year attestation remains valid without path markers.
    t16.validate_aef_summary(
        {"year": 2024, "aef_size": 64, "source_year_verified": 2024}, path, 2024
    )


def test_preflight_rejects_unmarked_tile_without_source_lock(tmp_path: Path) -> None:
    """Review 2026-12-26 P2: unmarked cog ids need a validated source lock."""
    row = _write_tile(tmp_path)
    path = tmp_path / "derived" / "t16-aef2024" / f"{row['sample_id']}.npz"
    with np.load(path) as payload:
        data = {key: payload[key] for key in payload.files}
    data["cog_ids"] = np.asarray(["/cache/zone.tiff:1:1"], dtype=str)
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="no t16-aef<year> marker"):
        t16.preflight_aef_grids([row], tmp_path, 2024)
    with pytest.raises(ValueError, match="no t16-aef<year> marker"):
        t16.read_aef(tmp_path, row, 2024)
    # A locked set coming from a validated summary (which may be attested by
    # source_year_verified) is allowed to carry unmarked paths.
    locked = t16.preflight_aef_grids([row], tmp_path, 2024, source_ids=["/cache/zone.tiff:1:1"])
    assert locked == ["/cache/zone.tiff:1:1"]


def _t16_manifest_row(tmp_path: Path, sample_id: str, group_id: str, split: str) -> dict:
    task = _task()
    row = _write_tile(tmp_path, sample_id)
    row.update(
        {
            "task_id": "T16",
            "sample_id": sample_id,
            "group_id": group_id,
            "split": split,
            "sensor": task.sensor,
            "bands": list(task.bands),
            "timestamps": ["2024-01-01"],
            "temporal_mask": [True],
            "gsd_m": 5.0,
            "checksum": "a" * 64,
        }
    )
    return ManifestSample.model_validate(row).model_dump(mode="json")


class _T16ProbeWriter:
    def __init__(self) -> None:
        self.tags: dict[str, str] = {}
        self.message: str | None = None
        self.notes: str | None = None
        self.checkpoint_sha: str | None = None

    def update(self, **changes) -> None:
        if isinstance(changes.get("tags"), dict):
            self.tags.update(changes["tags"])
        if "model_checkpoint_sha256" in changes:
            self.checkpoint_sha = changes["model_checkpoint_sha256"]

    def fail(self, message: str) -> None:
        self.message = message

    def complete(self, notes: str | None = None) -> None:
        self.notes = notes

    def add_artifact(self, *_args, **_kwargs) -> None:
        return None


def test_t16_aef_only_probe_needs_no_lim_checkpoint(tmp_path: Path, monkeypatch) -> None:
    """Review 2026-12-26 P3: AEF-only probe must not load/require LIM weights."""
    rows = [
        _t16_manifest_row(tmp_path, "neiqiu_00000001", "neiqiu_b00_01", "train"),
        _t16_manifest_row(tmp_path, "neiqiu_00000002", "neiqiu_b00_02", "validation"),
        _t16_manifest_row(tmp_path, "neiqiu_00000003", "neiqiu_b00_03", "test"),
    ]
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, [ManifestSample.model_validate(row) for row in rows])
    summary_path = tmp_path / "derived" / "t16-aef2024" / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "task_id": "T16",
                "year": 2024,
                "source_year_verified": 2024,
                "grid_mode": "fixed64",
                "aef_size": 64,
                "tiles": 3,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("AEF_T16_CHECKPOINT", raising=False)
    monkeypatch.delenv("LIM_CHECKPOINT", raising=False)
    registry = Registry(ROOT / "configs")
    request = WorkerRequest(
        action="probe",
        run_id="t16-aef-only-probe",
        task_config_path=registry.task_paths()["T16"].resolve().as_posix(),
        model_config_path=registry.model_paths()["aef_annual_2024"].resolve().as_posix(),
        protocol_config_path=(
            registry.protocol_paths()["aef_t16_only_upernet"].resolve().as_posix()
        ),
        manifest_path=manifest.as_posix(),
        data_root=tmp_path.as_posix(),
        weights_root=(tmp_path / "weights").as_posix(),
        cache_root=(tmp_path / "cache").as_posix(),
        runs_root=(tmp_path / "runs").as_posix(),
        seed=17,
    )
    writer = _T16ProbeWriter()
    code = runner.probe(request, writer, lambda *_args, **_kwargs: None)
    assert code == 0, writer.message
    assert writer.message is None
    assert writer.notes and "probe passed" in writer.notes
    assert writer.tags["checkpoint_identity"] == "aef2024_input_identity"
    assert writer.tags["aef_grid"] == "fixed64"
    assert writer.checkpoint_sha is not None and len(writer.checkpoint_sha) == 64
    report = json.loads(
        (tmp_path / "runs" / request.run_id / "probe_report.json").read_text(encoding="utf-8")
    )
    assert report["finite"] is True
    assert report["logits_shape"][-2:] == [t16.CROP, t16.CROP]

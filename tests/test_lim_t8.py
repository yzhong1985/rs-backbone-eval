"""CPU checks for the LIM T8 (Five-Billion-Pixels) helpers. Synthetic tensors only."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
import torch  # noqa: E402
from lim_worker.t8 import NUM_CLASSES, confusion, mean_iou, normalise  # noqa: E402


def test_normalise_standardises_in_release_order_then_reorders_to_rgbn():
    # Band i holds the constant i, so the output channel order shows the reordering.
    image = torch.arange(4, dtype=torch.float32).view(1, 4, 1, 1).expand(1, 4, 2, 2).clone()
    mean = torch.zeros(1, 4, 1, 1)
    std = torch.ones(1, 4, 1, 1)
    out = normalise(image, mean, std)
    # BLUE, GREEN, RED, NIR -> RED, GREEN, BLUE, NIR
    assert out[0, :, 0, 0].tolist() == [2.0, 1.0, 0.0, 3.0]


def test_normalise_uses_release_order_statistics():
    image = torch.zeros(1, 4, 1, 1)
    image[0, 0] = 10.0  # BLUE
    mean = torch.tensor([10.0, 0.0, 0.0, 0.0]).view(1, 4, 1, 1)
    std = torch.ones(1, 4, 1, 1)
    out = normalise(image, mean, std)
    assert float(out[0, 2, 0, 0]) == 0.0  # BLUE lands in output channel 2 and is centred


def test_normalise_supports_three_band_rgb_release_order():
    # BLUE, GREEN, RED -> RED, GREEN, BLUE with release-order statistics.
    image = torch.arange(3, dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, 2, 2).clone()
    mean = torch.zeros(1, 3, 1, 1)
    std = torch.ones(1, 3, 1, 1)
    out = normalise(image, mean, std)
    assert out[0, :, 0, 0].tolist() == [2.0, 1.0, 0.0]


def test_three_band_t8_input_is_restricted_to_the_image_only_b0_arm():
    from pathlib import Path

    from lim_worker.t8 import build_model

    with pytest.raises(ValueError, match="B0"):
        build_model(Path("unused.pt"), arm="R", in_chans=3)
    with pytest.raises(ValueError, match="3- or 4-band"):
        build_model(Path("unused.pt"), in_chans=5)


def test_confusion_skips_ignored_pixels_and_mean_iou_skips_class_zero():
    target = torch.tensor([[-1, 1], [2, 2]])
    pred = torch.tensor([[5, 1], [2, 7]])
    matrix = confusion(pred, target)
    assert matrix.shape == (NUM_CLASSES, NUM_CLASSES)
    assert int(matrix.sum()) == 3
    # class 1: IoU 1; class 2: inter 1, union 2 -> 0.5; class 7 is predicted but never true,
    # so its IoU is 0 and it counts; class 0 never appears and is skipped.
    assert mean_iou(matrix) == pytest.approx((1.0 + 0.5 + 0.0) / 3)


def test_mean_iou_is_zero_without_any_labelled_pixel():
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    assert mean_iou(matrix) == 0.0


def test_predicted_class_zero_counts_in_the_mean_like_the_public_scorer():
    target = torch.tensor([1, 1])
    pred = torch.tensor([0, 1])
    matrix = confusion(pred, target)
    # class 1: inter 1, union 2 -> 0.5; class 0 is predicted but never true -> IoU 0 and counted.
    assert mean_iou(matrix) == pytest.approx((0.5 + 0.0) / 2)


def test_r_injectors_start_as_an_exact_b0_model():
    """Zero-initialised AEF injectors must leave the initial logits identical to B0."""
    from lim_worker.arms import ArmModel
    from lim_worker.t8 import CHANNELS, NUM_CLASSES

    model = ArmModel("R", CHANNELS, NUM_CLASSES).eval()
    feats = [
        torch.randn(1, channels, 224 // stride, 224 // stride)
        for channels, stride in zip(CHANNELS, (4, 8, 16, 32), strict=True)
    ]
    image = torch.zeros(1, 4, 224, 224)
    aef = torch.randn(1, 64, 16, 16)
    with torch.no_grad():
        out = model(feats, image, aef)["logits"]
        base = model.head(feats, output_size=(224, 224))
    assert torch.allclose(out, base, atol=1e-6)


def test_r_requires_aef():
    from lim_worker.arms import ArmModel
    from lim_worker.t8 import CHANNELS, NUM_CLASSES

    model = ArmModel("R", CHANNELS, NUM_CLASSES).eval()
    feats = [
        torch.zeros(1, c, 224 // s, 224 // s) for c, s in zip(CHANNELS, (4, 8, 16, 32), strict=True)
    ]
    with pytest.raises(RuntimeError, match="AEF"):
        model(feats, torch.zeros(1, 4, 224, 224), None)


def test_aef_chips_read_windows_and_build_the_null_modes(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from lim_worker.t8 import AEF_DIM, AEF_SIZE, T8AefChips

    def make_scene(name, value):
        directory = tmp_path / name
        directory.mkdir()
        with rasterio.open(
            directory / "image.tif",
            "w",
            driver="GTiff",
            width=224,
            height=224,
            count=4,
            dtype="uint8",
        ) as dst:
            dst.write(np.full((4, 224, 224), value, dtype=np.uint8))
        with rasterio.open(
            directory / "label.tif",
            "w",
            driver="GTiff",
            width=224,
            height=224,
            count=1,
            dtype="uint8",
        ) as dst:
            dst.write(np.ones((1, 224, 224), dtype=np.uint8))
        codes = np.full((AEF_DIM, 8, 8), value, dtype=np.int8)
        with rasterio.open(
            directory / "aef10.tif",
            "w",
            driver="GTiff",
            width=8,
            height=8,
            count=AEF_DIM,
            dtype="int8",
            transform=rasterio.Affine(1, 0, 0, 0, -1, 8),
        ) as dst:
            dst.write(codes)
        np.savez(
            directory / "chips.npz",
            origins=np.array([[0, 0]], dtype=np.int32),
            windows_raw=np.array([[0, 0, 8, 8]], dtype=np.int32),
            corners=np.array([[[0, 8], [8, 8], [0, 0], [8, 0]]], dtype=np.float64),
        )
        return {
            "sample_id": name,
            "image_paths": [f"{name}/image.tif"],
            "label_path": f"{name}/label.tif",
            "group_id": f"g-{name}",
        }

    rows = [make_scene("SCENE_A", 3), make_scene("SCENE_B", 7)]
    # A bare aef_chips.npy has no sidecar, so it must be ignored: an old cache
    # built with the pre-2026-12-08 window convention looks identical by shape
    # (review 2026-12-08 P2). Both scenes read aef10.tif instead.
    np.save(
        tmp_path / "SCENE_A" / "aef_chips.npy",
        np.full((1, AEF_DIM, AEF_SIZE, AEF_SIZE), 9, dtype=np.int8),
    )
    real = T8AefChips(
        tmp_path, rows, sizes=[(224, 224), (224, 224)], aef_root=tmp_path, mode="real"
    )
    real.set_chips(real.full_grid())
    item = real[0]
    assert item["aef"].shape == (AEF_DIM, AEF_SIZE, AEF_SIZE)
    assert int(item["aef"].max()) == 3  # sourceless cache ignored -> aef10.tif
    assert int(real[1]["aef"].max()) == 7

    zero = T8AefChips(
        tmp_path, rows, sizes=[(224, 224), (224, 224)], aef_root=tmp_path, mode="zero"
    )
    zero.set_chips(zero.full_grid())
    assert not zero[0]["aef"].any()

    shuffled = T8AefChips(
        tmp_path, rows, sizes=[(224, 224), (224, 224)], aef_root=tmp_path, mode="shuffle"
    )
    shuffled.set_chips(shuffled.full_grid())
    assert int(shuffled[0]["aef"].min()) == 7
    assert int(shuffled[0]["aef"].max()) == 7


def test_locked_evaluate_covers_the_t8_aef_arms():
    # The runner gate used to hardcode only the frozen/fine-tune protocols, so the
    # three R arms were refused with "only T13 fusion ...". Keep one source of truth.
    from lim_worker.runner import supports_locked_evaluate

    for protocol_id in (
        "lim_t8_frozen",
        "lim_t8_gid5_frozen",
        "lim_t8_gid5_r",
        "lim_t8_gid5_r_null_zero",
        "lim_t8_finetune",
        "lim_t8_finetune_cos",
        "lim_t8_finetune_cos_rgb",
        "lim_t8_r",
        "lim_t8_r_film",
        "lim_t8_r_null_zero",
        "lim_t8_r_null_shuffle",
        "lim_t8_finetune_r",
        "lim_t8_finetune_film",
        "lim_t8_finetune_zero",
        "lim_t8_finetune_cos_512",
        "lim_t8_finetune_r_512",
        "lim_t8_ab224_ft",
        "lim_t8_ab512_ft",
        "lim_t8_finetune_olmo128_adaln",
        "lim_t8_decoder_olmo128",
        "lim_t8_decoder_olmo128_zero",
        "lim_t8_decoder_olmo128_shuffle",
        "lim_t8_residual_aef64",
        "lim_t8_residual_aef64_zero",
        "lim_t8_residual_aef64_global",
    ):
        assert supports_locked_evaluate("T8", protocol_id), protocol_id
    assert not supports_locked_evaluate("T8", "lim_t8_sweep_bb1e5_e20")
    assert not supports_locked_evaluate("T3", "lim_t8_frozen")


@pytest.mark.parametrize("mode", ["gate", "film", "adaln"])
def test_condition_injectors_start_as_an_exact_b0_model(mode):
    """gate / FiLM / adaLN must also leave the initial logits identical to B0."""
    from lim_worker.arms import ArmModel
    from lim_worker.t8 import CHANNELS, NUM_CLASSES

    model = ArmModel("R", CHANNELS, NUM_CLASSES, inject_mode=mode).eval()
    feats = [
        torch.randn(1, channels, 224 // stride, 224 // stride)
        for channels, stride in zip(CHANNELS, (4, 8, 16, 32), strict=True)
    ]
    image = torch.zeros(1, 4, 224, 224)
    aef = torch.randn(1, 64, 16, 16)
    with torch.no_grad():
        out = model(feats, image, aef)["logits"]
        base = model.head(feats, output_size=(224, 224))
    assert torch.allclose(out, base, atol=1e-6)
    assert any(p.requires_grad for p in model.injectors.parameters())


def test_inject_mode_is_part_of_the_arm_identity():
    from lim_worker.arms import ArmModel
    from lim_worker.t8 import CHANNELS, NUM_CLASSES

    with pytest.raises(ValueError, match="inject_mode"):
        ArmModel("R", CHANNELS, NUM_CLASSES, inject_mode="bogus")


def test_runner_t8_allowlist_is_single_sourced():
    """The runner used to keep its own hardcoded T8 allowlist and drifted behind
    t8.T8_TRAIN_PROTOCOLS; gate/FiLM/adaLN and the fine-tune pair were refused
    with "runs under [...]" (2026-12-09). It must be the same set."""
    from lim_worker import runner, t8

    assert set(runner.TASK_PROTOCOLS["T8"]) == set(t8.T8_TRAIN_PROTOCOLS)
    for protocol_id in (
        "lim_t8_r_gate",
        "lim_t8_r_film",
        "lim_t8_r_adaln",
        "lim_t8_finetune_r",
        "lim_t8_finetune_zero",
        "lim_t8_r_e100",
        "lim_t8_finetune_olmo64_adaln",
        "lim_t8_finetune_olmo128_adaln",
        "lim_t8_decoder_olmo128",
        "lim_t8_decoder_olmo128_zero",
        "lim_t8_decoder_olmo128_shuffle",
        "lim_t8_residual_aef64",
        "lim_t8_residual_image",
    ):
        assert protocol_id in runner.TASK_PROTOCOLS["T8"], protocol_id


def test_training_shuffle_is_independent_of_module_init():
    """review 2026-12-09 P2: injector init consumed the global RNG, so different
    inject modes saw different batch orders at the same seed. The training
    loader must use a dedicated generator keyed by (seed, epoch)."""
    from lim_worker.arms import ArmModel
    from lim_worker.t8 import CHANNELS, NUM_CLASSES, epoch_seed
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(17)
    ArmModel("R", CHANNELS, NUM_CLASSES, inject_mode="mlp")
    mlp_state = torch.get_rng_state()
    torch.manual_seed(17)
    ArmModel("R", CHANNELS, NUM_CLASSES, inject_mode="gate")
    # The confound itself: init consumes different amounts of RNG per mode.
    assert not torch.equal(mlp_state, torch.get_rng_state())

    dataset = TensorDataset(torch.arange(20))

    def order(gen):
        return [b[0].item() for b in DataLoader(dataset, batch_size=1, shuffle=True, generator=gen)]

    assert order(torch.Generator().manual_seed(epoch_seed(17, 0))) == order(
        torch.Generator().manual_seed(epoch_seed(17, 0))
    )
    assert epoch_seed(17, 0) != epoch_seed(17, 1)
    # Any amount of prior RNG consumption cannot move the order.
    torch.manual_seed(1234)
    _ = torch.randn(5)
    assert order(torch.Generator().manual_seed(epoch_seed(17, 0))) == order(
        torch.Generator().manual_seed(epoch_seed(17, 0))
    )


def test_t8_aef_chips_validate_the_chip_grid_against_the_extraction(tmp_path):
    """A 512 protocol behind a 224 extraction tree must fail at construction,
    not as a per-chip KeyError inside the first epoch."""
    import json

    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from lim_worker.t8 import AEF_DIM, T8AefChips

    directory = tmp_path / "SCENE_A"
    directory.mkdir()
    for name, count, dtype, fill in (
        ("image.tif", 4, "uint8", 0),
        ("label.tif", 1, "uint8", 1),
    ):
        with rasterio.open(
            directory / name, "w", driver="GTiff", width=1024, height=1024,
            count=count, dtype=dtype,
        ) as dst:  # fmt: skip
            dst.write(np.full((count, 1024, 1024), fill, dtype=dtype))
    with rasterio.open(
        directory / "aef10.tif", "w", driver="GTiff", width=10, height=10,
        count=AEF_DIM, dtype="int8",
    ) as dst:  # fmt: skip
        dst.write(np.zeros((AEF_DIM, 10, 10), dtype=np.int8))
    (directory / "summary.json").write_text(json.dumps({"aef_year": 2017}), encoding="utf-8")
    row = {
        "sample_id": "SCENE_A",
        "image_paths": ["SCENE_A/image.tif"],
        "label_path": "SCENE_A/label.tif",
        "group_id": "g-a",
    }

    def save_origins(pairs):
        np.savez(
            directory / "chips.npz",
            origins=np.array(pairs, dtype=np.int32),
            windows_raw=np.zeros((len(pairs), 4), dtype=np.int32),
        )

    # a matching 512 re-chip tree covers every corner of the 512 grid
    save_origins([(0, 0), (512, 0), (0, 512), (512, 512)])
    dataset = T8AefChips(
        tmp_path, [row], sizes=[(1024, 1024)], aef_root=tmp_path, mode="real", chip=512
    )
    dataset.set_chips(dataset.full_grid())
    assert len(dataset) == 4

    # a 224 tree misses most 512-grid origins: refuse before training starts
    save_origins([(c * 224, r * 224) for r in range(4) for c in range(4)])
    with pytest.raises(ValueError, match="does not cover the 512-chip grid"):
        T8AefChips(tmp_path, [row], sizes=[(1024, 1024)], aef_root=tmp_path, mode="real", chip=512)

    # A non-overlap 512 tree also lacks the 256-step positions the overlap
    # evaluation reads; construction must refuse it (review 2026-12-10 P1).
    save_origins([(0, 0), (512, 0), (0, 512), (512, 512)])
    with pytest.raises(ValueError, match="stride 256"):
        T8AefChips(
            tmp_path,
            [row],
            sizes=[(1024, 1024)],
            aef_root=tmp_path,
            mode="real",
            chip=512,
            stride=256,
        )


def test_label_filter_keeps_only_annotated_multiclass_chips(tmp_path):
    import json

    import numpy as np
    from lim_worker.t8 import label_chip_filter

    scene = tmp_path / "SCENE"
    scene.mkdir()
    np.savez(
        scene / "chips.npz",
        origins=np.array([[0, 0], [224, 0]], dtype=np.int32),
        windows_raw=np.zeros((2, 4), dtype=np.int32),
        corners=np.zeros((2, 4, 2), dtype=np.float64),
        label_fraction=np.array([0.9, 0.3], dtype=np.float32),
        label_classes=np.array([3, 1], dtype=np.uint8),
        label_filter_version=np.array(2, dtype=np.int16),
        chip_size=np.array(224, dtype=np.int16),
    )
    (scene / "summary.json").write_text(json.dumps({"aef_year": 2017}), encoding="utf-8")
    valid = label_chip_filter(tmp_path, [{"sample_id": "SCENE"}], 224, sizes=[(448, 224)])
    assert valid == {0: {(0, 0)}}


def test_empty_evaluation_matrix_is_refused():
    from lim_worker.t8 import NUM_CLASSES, _matrix_mean_iou

    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    with pytest.raises(RuntimeError, match="no valid pixels"):
        _matrix_mean_iou(matrix)


def test_overlap_score_box_collates_to_b_by_4(tmp_path):
    """Review 2026-12-10 P1: a tuple score_box became a list of four tensors
    under default_collate; the dataset must return a 1-D array instead."""
    import numpy as np
    from torch.utils.data import default_collate

    from rs_backbone_eval.gf2_chips import Gf2Chips

    image = tmp_path / "image.tif"
    label = tmp_path / "label.tif"
    import rasterio

    with rasterio.open(
        image, "w", driver="GTiff", width=1024, height=1024, count=4, dtype="uint8"
    ) as dst:
        dst.write(np.zeros((4, 1024, 1024), dtype=np.uint8))
    with rasterio.open(
        label, "w", driver="GTiff", width=1024, height=1024, count=1, dtype="uint8"
    ) as dst:
        dst.write(np.ones((1, 1024, 1024), dtype=np.uint8))
    rows = [
        {
            "sample_id": "S",
            "image_paths": ["image.tif"],
            "label_path": "label.tif",
            "group_id": "g",
        }
    ]
    dataset = Gf2Chips(tmp_path, rows, sizes=[(1024, 1024)], chip=512, stride=256)
    dataset.set_chips(dataset.full_grid())
    batch = default_collate([dataset[0], dataset[1]])
    assert batch["score_box"].shape == (2, 4)
    assert batch["score_box"].dtype == torch.long


def test_training_filter_tag_must_match_the_protocol():
    from lim_worker.t8 import _filter_tag_matches

    assert _filter_tag_matches({"train_label_filter": "yes"}, True)
    assert _filter_tag_matches({"train_label_filter": "no"}, False)
    # Old records predate the tag and were unfiltered.
    assert _filter_tag_matches({}, False)
    assert not _filter_tag_matches({}, True)
    assert not _filter_tag_matches({"train_label_filter": "yes"}, False)


def test_label_filter_refuses_old_bbox_statistics(tmp_path):
    """Review 2026-12-10 round 4 P2: a chips.npz with only the old bbox
    arrays must not be accepted by a filter-enabled protocol."""
    import numpy as np
    from lim_worker.t8 import label_chip_filter

    scene = tmp_path / "SCENE"
    scene.mkdir()
    np.savez(
        scene / "chips.npz",
        origins=np.array([[0, 0]], dtype=np.int32),
        windows_raw=np.zeros((1, 4), dtype=np.int32),
        corners=np.zeros((1, 4, 2), dtype=np.float64),
        label_fraction=np.array([0.9], dtype=np.float32),
        label_classes=np.array([3], dtype=np.uint8),
        chip_size=np.array(224, dtype=np.int16),
    )
    with pytest.raises(ValueError, match="bbox convention"):
        label_chip_filter(tmp_path, [{"sample_id": "SCENE"}], 224)


def test_label_filter_refuses_a_tree_of_another_chip_size(tmp_path):
    """Review 2026-12-10 round 5 P2: a 224 tree must not filter a 512 run."""
    import numpy as np
    from lim_worker.t8 import label_chip_filter

    scene = tmp_path / "SCENE"
    scene.mkdir()
    np.savez(
        scene / "chips.npz",
        origins=np.array([[0, 0]], dtype=np.int32),
        windows_raw=np.zeros((1, 4), dtype=np.int32),
        corners=np.zeros((1, 4, 2), dtype=np.float64),
        label_fraction=np.array([0.9], dtype=np.float32),
        label_classes=np.array([3], dtype=np.uint8),
        label_filter_version=np.array(2, dtype=np.int16),
        chip_size=np.array(224, dtype=np.int16),
    )
    with pytest.raises(ValueError, match="224-chip tree, protocol expects 512"):
        label_chip_filter(tmp_path, [{"sample_id": "SCENE"}], 512, sizes=[(1024, 1024)])


def test_label_filter_refuses_a_partial_training_grid(tmp_path):
    import numpy as np
    from lim_worker.t8 import label_chip_filter

    scene = tmp_path / "SCENE"
    scene.mkdir()
    np.savez(
        scene / "chips.npz",
        origins=np.array([[0, 0]], dtype=np.int32),
        windows_raw=np.zeros((1, 4), dtype=np.int32),
        corners=np.zeros((1, 4, 2), dtype=np.float64),
        label_fraction=np.array([0.9], dtype=np.float32),
        label_classes=np.array([3], dtype=np.uint8),
        label_filter_version=np.array(2, dtype=np.int16),
        chip_size=np.array(224, dtype=np.int16),
    )
    with pytest.raises(ValueError, match="training origins"):
        label_chip_filter(tmp_path, [{"sample_id": "SCENE"}], 224, sizes=[(448, 224)])


def test_label_filter_refuses_misaligned_statistics(tmp_path):
    """Review 2026-12-10 P3: zip(strict=False) silently dropped the trailing
    origin when the statistics arrays had different lengths."""
    import numpy as np
    from lim_worker.t8 import label_chip_filter

    scene = tmp_path / "SCENE"
    scene.mkdir()
    np.savez(
        scene / "chips.npz",
        origins=np.array([[0, 0], [224, 0], [448, 0], [672, 0]], dtype=np.int32),
        windows_raw=np.zeros((4, 4), dtype=np.int32),
        corners=np.zeros((4, 4, 2), dtype=np.float64),
        label_fraction=np.array([0.9, 0.9, 0.9], dtype=np.float32),
        label_classes=np.array([3, 3, 3], dtype=np.uint8),
        label_filter_version=np.array(2, dtype=np.int16),
        chip_size=np.array(224, dtype=np.int16),
    )
    with pytest.raises(ValueError, match="statistics are misaligned"):
        label_chip_filter(tmp_path, [{"sample_id": "SCENE"}], 224, sizes=[(896, 224)])


def test_gid5_label_lut_merges_to_five_classes_and_ignores_fbp_only_classes():
    from lim_worker.t8 import GID5_LABEL_LUT, LABEL_SCHEMES

    assert LABEL_SCHEMES["fbp24"] == (NUM_CLASSES, None)
    classes, lut = LABEL_SCHEMES["gid5"]
    assert classes == 6
    assert lut is GID5_LABEL_LUT
    # 0 stays ignore; snow (16) and bareland (17) were unlabelled in GID-5/15.
    assert lut[0] == 0
    assert lut[16] == 0 and lut[17] == 0
    assert set(lut.tolist()) == {0, 1, 2, 3, 4, 5}
    for code in (1, 12, 18, 19, 20, 21, 22, 23, 24):
        assert lut[code] == 1  # built-up
    for code in (2, 3, 4, 5):
        assert lut[code] == 2  # farmland
    for code in (6, 7):
        assert lut[code] == 3  # forest
    for code in (8, 9, 10):
        assert lut[code] == 4  # meadow
    for code in (11, 13, 14, 15):
        assert lut[code] == 5  # water


def test_confusion_respects_the_declared_class_count():
    pred = torch.tensor([[1, 2], [5, 2]])
    target = torch.tensor([[1, 2], [-1, 5]])
    matrix = confusion(pred, target, num_classes=6)
    assert matrix.shape == (6, 6)
    assert int(matrix.sum()) == 3


def test_merge_confusion_keeps_ignore_bucket_predictions_as_false_negatives():
    """Review P1: a valid industrial pixel predicted as snow must stay a false
    negative (IoU 0.40), not be dropped (which gave IoU 1.00). Ignore *truth*
    rows are dropped."""
    import numpy as np

    from rs_backbone_eval.evaluation.label_groups import GID5_LABEL_LUT, merge_confusion

    matrix = np.zeros((25, 25), dtype=np.int64)
    matrix[1, 1] = 40  # industrial -> built-up (correct)
    matrix[1, 16] = 60  # industrial -> snow (false negative)
    matrix[16, 1] = 10  # snow truth -> ignored
    grouped = merge_confusion(matrix, GID5_LABEL_LUT, 6)
    assert grouped.sum() == 100  # the snow-truth row is dropped, the rest kept
    assert grouped[1, 1] == 40
    assert grouped[1, 0] == 60  # predicted-ignore bucket
    rows, cols = grouped.sum(axis=1), grouped.sum(axis=0)
    diag = np.diag(grouped)
    assert abs(diag[1] / (rows[1] + cols[1] - diag[1]) - 0.4) < 1e-9


def test_mean_iou_can_exclude_the_predicted_ignore_bucket():
    """Review 2026-12-11 P1: five foreground classes each at IoU 0.90 plus a
    predicted class-0 bucket must average to 0.90, not 0.75. The bucket column
    still counts as false negatives for the true classes."""
    matrix = torch.zeros(6, 6)
    for index in range(1, 6):
        matrix[index, index] = 9  # 9 correct
        matrix[index, 0] = 1  # 1 false negative into the ignore bucket
    assert float(mean_iou(matrix, min_class=1)) == pytest.approx(0.9)
    assert float(mean_iou(matrix, 0)) == pytest.approx(0.75)


def test_arm_model_accepts_shallow_aef_levels_and_a_56_input():
    """The 2x2 screen injects at s1/s2 with a 56-wide AEF tensor."""
    import torch
    from lim_worker.arms import AEF_DIM, ArmModel
    from lim_worker.t8 import CHANNELS

    model = ArmModel("R", CHANNELS, 6, inject_mode="adaln", deep_levels=(0, 1)).eval()
    assert sorted(model.injectors.keys()) == ["0", "1"]
    feats = [
        torch.randn(1, c, 224 // s, 224 // s) for c, s in zip(CHANNELS, (4, 8, 16, 32), strict=True)
    ]
    aef = torch.randn(1, AEF_DIM, 56, 56)
    out = model(feats, torch.zeros(1, 4, 224, 224), aef)
    assert out["logits"].shape == (1, 6, 224, 224)


def test_arm_model_supports_128d_embedding_and_global_pool():
    """OlmoEarth 128-d and the masked chip-level pooling control start as exact B0."""
    from lim_worker.arms import ArmModel
    from lim_worker.t8 import CHANNELS, NUM_CLASSES

    model = ArmModel(
        "R",
        CHANNELS,
        NUM_CLASSES,
        inject_mode="adaln",
        embedding_dims=128,
        embedding_pool="global",
    ).eval()
    assert model.injectors["2"].trunk[0].in_channels == 128
    feats = [
        torch.randn(1, channels, 224 // stride, 224 // stride)
        for channels, stride in zip(CHANNELS, (4, 8, 16, 32), strict=True)
    ]
    image = torch.zeros(1, 4, 224, 224)
    aef = torch.randn(1, 128, 16, 16)
    valid = torch.zeros(1, 1, 16, 16)
    valid[:, :, :8, :] = 1.0
    with torch.no_grad():
        out = model(feats, image, aef, aef_valid=valid)["logits"]
        base = model.head(feats, output_size=(224, 224))
    assert out.shape == (1, NUM_CLASSES, 224, 224)
    assert torch.allclose(out, base, atol=1e-6)


def test_olmoearth_cache_reader_slices_prefix_and_controls(tmp_path):
    import hashlib
    import json

    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from lim_worker.t8 import AEF_SIZE, T8AefChips

    def make_scene(name: str, value: int) -> dict:
        directory = tmp_path / name
        directory.mkdir()
        for fname, count, dtype, fill in (
            ("image.tif", 4, "uint8", 0),
            ("label.tif", 1, "uint8", 1),
        ):
            with rasterio.open(
                directory / fname, "w", driver="GTiff", width=224, height=224,
                count=count, dtype=dtype,
            ) as dst:  # fmt: skip
                dst.write(np.full((count, 224, 224), fill, dtype=dtype))
        np.savez(
            directory / "chips.npz",
            origins=np.array([[0, 0]], dtype=np.int32),
            windows_raw=np.array([[0, 0, 8, 8]], dtype=np.int32),
            corners=np.array([[[0, 8], [8, 8], [0, 0], [8, 0]]], dtype=np.float64),
        )
        codes = np.full((1, 128, AEF_SIZE, AEF_SIZE), value, dtype=np.int8)
        cache_path = directory / "olmoearth_chips.npy"
        np.save(cache_path, codes)
        stat = cache_path.stat()
        chips_sha = hashlib.sha256((directory / "chips.npz").read_bytes()).hexdigest()
        sidecar = {
            "cache_version": 5,
            "convention": "row0,col0,row1,col1",
            "aef_size": AEF_SIZE,
            "shape": list(codes.shape),
            "dtype": "int8",
            "embedding_source": "olmoearth",
            "embedding_dim": 128,
            "cache_bytes": stat.st_size,
            "cache_mtime_ns": stat.st_mtime_ns,
            "cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
            "source": {
                "chips": {"name": "chips.npz", "sha256": chips_sha},
                "olmoearth": {
                    "zarr_uri": "s3://olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr",
                    "year": 2017,
                },
            },
        }
        (directory / "olmoearth_chips.json").write_text(json.dumps(sidecar), encoding="utf-8")
        (directory / "summary.json").write_text(
            json.dumps(
                {
                    "aef_year": 2017,
                    "embedding_source": "olmoearth",
                    "embedding_dim": 128,
                }
            ),
            encoding="utf-8",
        )
        return {
            "sample_id": name,
            "image_paths": [f"{name}/image.tif"],
            "label_path": f"{name}/label.tif",
            "group_id": f"g-{name}",
        }

    rows = [make_scene("SCENE_A", 3), make_scene("SCENE_B", 7)]
    oe64 = T8AefChips(
        tmp_path,
        rows,
        sizes=[(224, 224), (224, 224)],
        aef_root=tmp_path,
        mode="real",
        source="olmoearth",
        dims=64,
    )
    oe64.set_chips(oe64.full_grid())
    assert oe64[0]["aef"].shape == (64, AEF_SIZE, AEF_SIZE)
    assert int(oe64[0]["aef"].max()) == 3
    oe128 = T8AefChips(
        tmp_path,
        rows,
        sizes=[(224, 224), (224, 224)],
        aef_root=tmp_path,
        mode="real",
        source="olmoearth",
        dims=128,
    )
    oe128.set_chips(oe128.full_grid())
    assert oe128[0]["aef"].shape == (128, AEF_SIZE, AEF_SIZE)
    assert int(oe128[1]["aef"].max()) == 7
    zero = T8AefChips(
        tmp_path,
        rows,
        sizes=[(224, 224), (224, 224)],
        aef_root=tmp_path,
        mode="zero",
        source="olmoearth",
        dims=64,
    )
    zero.set_chips(zero.full_grid())
    assert zero[0]["aef"].shape == (64, AEF_SIZE, AEF_SIZE)
    assert not zero[0]["aef"].any()
    shuffled = T8AefChips(
        tmp_path,
        rows,
        sizes=[(224, 224), (224, 224)],
        aef_root=tmp_path,
        mode="shuffle",
        source="olmoearth",
        dims=64,
    )
    shuffled.set_chips(shuffled.full_grid())
    assert int(shuffled[0]["aef"].min()) == 7


def test_residual_fusion_head_starts_as_exact_zero_correction():
    """The post-hoc residual head must leave FT-B0 logits bit-identical at step 0."""
    from lim_worker.t8_residual import ResidualFusionHead

    fused = torch.randn(1, 256, 56, 56)
    emb = torch.randn(1, 64, 16, 16)
    valid = torch.ones(1, 1, 16, 16)
    for head in (
        ResidualFusionHead(fused_dim=256, embedding_dim=64, pool="spatial"),
        ResidualFusionHead(fused_dim=256, embedding_dim=64, pool="global"),
        ResidualFusionHead(fused_dim=256, embedding_dim=64, use_embedding=False),
    ):
        head.eval()
        with torch.no_grad():
            out = head(fused, emb, valid)
        assert out.shape == (1, 25, 56, 56)
        assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)
        assert any(p.requires_grad for p in head.parameters())


def test_residual_base_loader_rejects_wrong_protocol_seed_manifest_and_status(tmp_path):
    """Review 2026-12-16 P1: only the same-seed, same-manifest, audited FT-B0 is a valid base."""
    import hashlib
    import json
    from pathlib import Path

    from lim_worker import t8_residual

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("", encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    run_id = "base-run"
    run_dir = tmp_path / run_id
    (run_dir / "t8").mkdir(parents=True)
    checkpoint = run_dir / "t8" / "best.pt"
    torch.save({"encoder": {}, "head": {}, "mean": [0] * 4, "std": [1] * 4}, checkpoint)
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    record = {
        "status": "completed",
        "task_id": "T8",
        "model_id": "lim_mit_huge",
        "protocol_id": "lim_t8_finetune_cos",
        "seed": 17,
        "git_commit": "0" * 40,
        "model_checkpoint_sha256": checkpoint_sha,
        "dataset": {"manifest_sha256": manifest_sha},
        "training": {"regime": "full_finetune", "epochs_completed": 50},
        "tags": {
            "arm": "B0",
            "aef_mode": "none",
            "inject_mode": "none",
            "smoke": "no",
            "chip_size": "224",
            "label_scheme": "fbp24",
            "train_label_filter": "no",
        },
    }

    def write(payload: dict) -> None:
        (run_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")

    def load() -> None:
        t8_residual._load_base(
            run_id,
            tmp_path,
            "lim_mit_huge",
            seed=17,
            manifest_path=manifest,
            config_root=Path("configs"),
        )

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(t8_residual, "_audit_base_record", lambda _record: None)
    try:
        write(record)
        load()  # valid base passes
        for key, value in (
            ("seed", 42),
            ("protocol_id", "lim_t8_finetune_adaln"),
            ("dataset", {"manifest_sha256": "f" * 64}),
            ("training", {"regime": "full_finetune", "epochs_completed": 49}),
        ):
            bad = json.loads(json.dumps(record))
            bad[key] = value
            write(bad)
            with pytest.raises(RuntimeError):
                load()
        for tag, value in (
            ("smoke", "yes"),
            ("superseded", "review"),
            ("arm", "R"),
            ("aef_mode", "real"),
            ("embedding_source", "aef"),
        ):
            bad = json.loads(json.dumps(record))
            bad["tags"][tag] = value
            write(bad)
            with pytest.raises(RuntimeError):
                load()
    finally:
        monkeypatch.undo()


def test_t8_evaluate_record_copies_training_budget() -> None:
    """Review 2026-12-24 P2: locked evaluate recursion must not look like a zero-epoch run."""
    from lim_worker import t8

    class Writer:
        fields: dict | None = None

        def update_training(self, **fields) -> None:
            self.fields = fields

    writer = Writer()
    t8._copy_training_budget(
        writer,
        {
            "training": {
                "epochs_completed": 50,
                "optimizer_steps": 12345,
                "trainable_parameters": 100,
                "total_parameters": 200,
            }
        },
    )
    assert writer.fields == {
        "epochs_completed": 50,
        "optimizer_steps": 12345,
        "trainable_parameters": 100,
        "total_parameters": 200,
    }


def test_t8_embedding_probe_accepts_64_and_128_channel_codes():
    """The same probe script can score AEF64 and OlmoEarth128 caches."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "t8_aef_probe.py"
    spec = importlib.util.spec_from_file_location("t8_aef_probe_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    for dims in (64, 128):
        model = module.AefProbe(embedding_dims=dims)
        assert model.net[0].in_channels == dims + 1
        codes = torch.zeros(2, dims, 16, 16, dtype=torch.int8)
        logits = model(codes, (224, 224))
        assert logits.shape == (2, 25, 224, 224)


def test_residual_evaluate_rejects_superseded_stale_and_missing_base(tmp_path, monkeypatch):
    """Review 2026-12-16 P1: locked evaluate must gate on the training record too."""
    import json
    from types import SimpleNamespace

    from lim_worker import t8_residual

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("", encoding="utf-8")
    train_run = "residual-run"
    train_dir = tmp_path / train_run
    train_dir.mkdir()
    record = {
        "status": "completed",
        "protocol_id": "lim_t8_residual_aef64",
        "seed": 17,
        "git_commit": "0" * 40,
        "dataset": {"manifest_sha256": ""},
        "training": {"regime": "frozen_probe", "epochs_completed": 20},
        "tags": {
            "smoke": "no",
            "residual_base_run": "base-run",
            "residual_base_checkpoint_sha256": "x",
        },
    }
    from rs_backbone_eval.data.manifest import manifest_sha256

    record["dataset"]["manifest_sha256"] = manifest_sha256(manifest)
    base_dir = tmp_path / "base-run"
    base_dir.mkdir()
    (base_dir / "run.json").write_text("{}", encoding="utf-8")

    def write(payload: dict) -> None:
        (train_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")

    request = SimpleNamespace(runs_root=tmp_path, seed=17, manifest_path=manifest, run_id="eval")
    protocol = SimpleNamespace(protocol_id="lim_t8_residual_aef64", epochs=20)
    monkeypatch.setenv("LIM_WORKER_TRAIN_RUN", train_run)
    monkeypatch.setattr(t8_residual, "_audit_base_record", lambda _record: None)

    write(record)
    # Without a checkpoint the valid-looking record reaches the checkpoint check;
    # proving the new gates run before model construction is enough for these cases.
    stale = json.loads(json.dumps(record))
    stale["tags"]["superseded"] = "review"
    write(stale)
    with pytest.raises(RuntimeError, match="superseded"):
        t8_residual.evaluate_t8_residual_run(
            request, None, None, protocol=protocol, task_spec=None, model_id="lim_mit_huge"
        )

    missing_base = json.loads(json.dumps(record))
    missing_base["tags"]["residual_base_run"] = "does-not-exist"
    write(missing_base)
    with pytest.raises(RuntimeError, match="missing base run"):
        t8_residual.evaluate_t8_residual_run(
            request, None, None, protocol=protocol, task_spec=None, model_id="lim_mit_huge"
        )

    def stale_audit(_record):
        raise RuntimeError("audit-called")

    monkeypatch.setattr(t8_residual, "_audit_base_record", stale_audit)
    write(record)
    with pytest.raises(RuntimeError, match="audit-called"):
        t8_residual.evaluate_t8_residual_run(
            request, None, None, protocol=protocol, task_spec=None, model_id="lim_mit_huge"
        )


def test_decoder_concat_fusion_starts_as_exact_b0_and_masks_nodata():
    """Plan 2026-12-16 scheme 2: zero-init concat residual starts at FT-B0/B0."""
    from lim_worker.arms import ArmModel, DecoderConcatFusion
    from lim_worker.t8 import CHANNELS, NUM_CLASSES

    torch.manual_seed(7)
    b0 = ArmModel("B0", CHANNELS, NUM_CLASSES).eval()
    torch.manual_seed(99)
    decoder = ArmModel(
        "Decoder", CHANNELS, NUM_CLASSES, embedding_dims=128, inject_mode="concat"
    ).eval()
    decoder.head.load_state_dict(b0.head.state_dict())
    feats = [
        torch.randn(1, channels, 224 // stride, 224 // stride)
        for channels, stride in zip(CHANNELS, (4, 8, 16, 32), strict=True)
    ]
    image = torch.zeros(1, 4, 224, 224)
    aef = torch.randn(1, 128, 16, 16)
    valid = torch.ones(1, 1, 16, 16)
    with torch.no_grad():
        base_logits = b0.head(feats, output_size=(224, 224))
        fused_logits = decoder(feats, image, aef, aef_valid=valid)["logits"]
    assert torch.allclose(fused_logits, base_logits, atol=1e-6)

    # Invalid embedding cells stay masked even after the residual becomes non-zero.
    fusion = DecoderConcatFusion(fused_dim=256, embedding_dim=128)
    with torch.no_grad():
        fusion.fuse[-1].weight.fill_(0.01)
        fused = torch.randn(1, 256, 7, 7)
        masked = fusion(fused, aef, torch.zeros(1, 1, 16, 16))
    assert torch.allclose(masked, torch.zeros_like(masked), atol=1e-6)
    with pytest.raises(RuntimeError, match="embedding"):
        decoder(feats, image, None)


def test_t8_result_fusion_head_accepts_olmoearth128_codes():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "t8_result_fusion.py"
    spec = importlib.util.spec_from_file_location("t8_result_fusion_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    head = module.EmbeddingMLPHead(embedding_dims=128, hidden=128, num_classes=25)
    codes = torch.zeros(2, 128, 16, 16, dtype=torch.int8)
    logits, valid = module._head_logits(head, codes, (224, 224), "cpu")
    assert logits.shape == (2, 25, 224, 224)
    assert valid.shape == (2, 224, 224)
    assert bool(valid.all())


def test_t8_result_fusion_head_training_keeps_gradients():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "t8_result_fusion.py"
    spec = importlib.util.spec_from_file_location("t8_result_fusion_grad_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    head = module.EmbeddingMLPHead(embedding_dims=128, hidden=128, num_classes=25)
    logits = head(torch.randn(1, 128, 16, 16))
    loss = logits.square().mean()
    loss.backward()
    assert head.net[0].weight.grad is not None


def test_t8_alpha_grid_stays_convex_when_step_does_not_divide_one():
    """Review 2026-12-17 P2: --alpha-step 0.6 must not emit 1.2."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "t8_result_fusion.py"
    spec = importlib.util.spec_from_file_location("t8_result_fusion_grid_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module.alpha_grid(0.6) == [0.0, 0.6, 1.0]
    assert all(0.0 <= alpha <= 1.0 for alpha in module.alpha_grid(0.05))
    assert module.alpha_grid(0.05)[0] == 0.0
    assert module.alpha_grid(0.05)[-1] == 1.0
    for bad in (0.0, -0.1, 1.01):
        with pytest.raises(ValueError):
            module.alpha_grid(bad)


def test_t8_residual_protocols_have_an_audit_boundary():
    """Review 2026-12-17 P1: old residual runs trained before strict base checks are stale."""
    from rs_backbone_eval import audit

    fixes = audit.required_fixes("T8", "lim_mit_huge", "frozen_probe", "lim_t8_residual_aef64")
    assert audit.T8_RESIDUAL_BASE in fixes
    other = audit.required_fixes("T8", "lim_mit_huge", "full_finetune", "lim_t8_decoder_olmo128")
    assert audit.T8_RESIDUAL_BASE not in other


def test_residual_evaluate_refuses_invalid_base_records(tmp_path, monkeypatch):
    """Review 2026-12-17 P1: evaluate validates the base record, not just existence."""
    import hashlib
    import json
    from types import SimpleNamespace

    from lim_worker import t8_residual

    from rs_backbone_eval.data.manifest import manifest_sha256

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("", encoding="utf-8")
    train_run = "residual-run"
    train_dir = tmp_path / train_run
    train_dir.mkdir()
    base_dir = tmp_path / "base-run"
    (base_dir / "t8").mkdir(parents=True)
    base_ckpt = base_dir / "t8" / "best.pt"
    base_ckpt.write_bytes(b"base-checkpoint")
    base_sha = hashlib.sha256(base_ckpt.read_bytes()).hexdigest()
    (train_dir / "run.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "protocol_id": "lim_t8_residual_aef64",
                "seed": 17,
                "git_commit": "0" * 40,
                "dataset": {"manifest_sha256": manifest_sha256(manifest)},
                "training": {"regime": "frozen_probe", "epochs_completed": 20},
                "tags": {
                    "smoke": "no",
                    "residual_base_run": "base-run",
                    "residual_base_checkpoint_sha256": base_sha,
                    "embedding_source": "aef",
                    "embedding_dims": "64",
                    "embedding_pool": "spatial",
                    "aef_mode": "real",
                    "chip_size": "224",
                    "label_scheme": "fbp24",
                },
            }
        ),
        encoding="utf-8",
    )
    base_record = {
        "status": "completed",
        "task_id": "T8",
        "model_id": "lim_mit_huge",
        "protocol_id": "lim_t8_finetune_cos",
        "seed": 17,
        "git_commit": "0" * 40,
        "model_checkpoint_sha256": base_sha,
        "dataset": {"manifest_sha256": manifest_sha256(manifest)},
        "training": {"regime": "full_finetune", "epochs_completed": 50},
        "tags": {
            "arm": "B0",
            "aef_mode": "none",
            "inject_mode": "none",
            "smoke": "no",
            "chip_size": "224",
            "label_scheme": "fbp24",
            "train_label_filter": "no",
        },
    }

    def write_base(payload: dict) -> None:
        (base_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")

    request = SimpleNamespace(runs_root=tmp_path, seed=17, manifest_path=manifest, run_id="eval")
    protocol = SimpleNamespace(protocol_id="lim_t8_residual_aef64", epochs=20)
    monkeypatch.setenv("LIM_WORKER_TRAIN_RUN", train_run)
    monkeypatch.setattr(t8_residual, "_audit_base_record", lambda _record: None)

    write_base(base_record)
    # The train checkpoint is missing, so a fully valid base must reach that error.
    with pytest.raises(FileNotFoundError, match="best.pt"):
        t8_residual.evaluate_t8_residual_run(
            request, None, None, protocol=protocol, task_spec=None, model_id="lim_mit_huge"
        )
    for key, value in (
        ("status", "failed"),
        ("protocol_id", "lim_t8_finetune_adaln"),
        ("seed", 42),
        ("model_checkpoint_sha256", "0" * 64),
    ):
        bad = json.loads(json.dumps(base_record))
        bad[key] = value
        write_base(bad)
        with pytest.raises((RuntimeError, FileNotFoundError)):
            t8_residual.evaluate_t8_residual_run(
                request, None, None, protocol=protocol, task_spec=None, model_id="lim_mit_huge"
            )
    bad = json.loads(json.dumps(base_record))
    bad["tags"]["superseded"] = "review"
    write_base(bad)
    with pytest.raises(RuntimeError, match="superseded"):
        t8_residual.evaluate_t8_residual_run(
            request, None, None, protocol=protocol, task_spec=None, model_id="lim_mit_huge"
        )


def test_residual_evaluate_copies_training_budget_before_complete(tmp_path, monkeypatch):
    """Review 2026-12-24 P2: residual evaluate must not remain a zero-epoch record."""
    import hashlib
    import json
    from types import SimpleNamespace

    from lim_worker import t8_residual

    from rs_backbone_eval.data.manifest import manifest_sha256

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("", encoding="utf-8")
    base_dir = tmp_path / "base-run"
    (base_dir / "t8").mkdir(parents=True)
    base_ckpt = base_dir / "t8" / "best.pt"
    base_ckpt.write_bytes(b"base")
    (base_dir / "run.json").write_text("{}", encoding="utf-8")
    base_sha = hashlib.sha256(base_ckpt.read_bytes()).hexdigest()

    train_run = "residual-run"
    train_dir = tmp_path / train_run
    (train_dir / "t8").mkdir(parents=True)
    state = {
        "epoch": 20,
        "encoder": {},
        "head": {},
        "residual": {},
        "mean": [0.0, 0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0, 1.0],
        "base_run": "base-run",
        "base_checkpoint_sha256": base_sha,
    }
    best = train_dir / "t8" / "best.pt"
    torch.save(state, best)
    blob_sha = hashlib.sha256(best.read_bytes()).hexdigest()
    record = {
        "status": "completed",
        "protocol_id": "lim_t8_residual_image",
        "seed": 17,
        "dataset": {"manifest_sha256": manifest_sha256(manifest)},
        "training": {
            "regime": "frozen_probe",
            "epochs_completed": 20,
            "optimizer_steps": 4321,
            "trainable_parameters": 111,
            "total_parameters": 222,
        },
        "model_checkpoint_sha256": blob_sha,
        "tags": {
            "smoke": "no",
            "residual_base_run": "base-run",
            "residual_base_checkpoint_sha256": base_sha,
            "embedding_source": "",
            "embedding_dims": "",
            "embedding_pool": "",
            "aef_mode": "none",
            "chip_size": "224",
            "label_scheme": "fbp24",
        },
    }
    (train_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")

    class DummyModule(torch.nn.Module):
        def __init__(self, *, has_classifier: bool = False):
            super().__init__()
            if has_classifier:
                self.classifier = SimpleNamespace(in_channels=256)

        def to(self, *_args, **_kwargs):
            return self

        def load_state_dict(self, *_args, **_kwargs):
            return None

    class FakeChips:
        def full_grid(self):
            return [0, 1]

        def set_chips(self, _chips):
            return None

        def __len__(self):
            return 2

        def __getitem__(self, _index):
            raise AssertionError("loader is never iterated")

    original_tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(t8_residual.torch, "tensor", cpu_tensor)
    monkeypatch.setattr(
        t8_residual,
        "_build_base",
        lambda *_args, **_kwargs: (DummyModule(), DummyModule(has_classifier=True)),
    )
    monkeypatch.setattr(t8_residual, "ResidualFusionHead", lambda *_args, **_kwargs: DummyModule())
    monkeypatch.setattr(t8_residual, "chips_for", lambda *_args, **_kwargs: FakeChips())
    monkeypatch.setattr(t8_residual, "_evaluate_residual", lambda *_a, **_k: 0.5)
    monkeypatch.setattr(t8_residual, "_audit_base_record", lambda _record: None)
    monkeypatch.setattr(
        t8_residual,
        "_validate_base_record",
        lambda *_args, **_kwargs: ({}, base_ckpt, base_sha),
    )
    monkeypatch.setenv("LIM_WORKER_TRAIN_RUN", train_run)
    monkeypatch.setenv("LIM_WORKER_LIMIT_SCENES", "0")
    monkeypatch.setenv("LIM_WORKER_MICRO_BATCH", "2")
    monkeypatch.setenv("LIM_WORKER_NUM_WORKERS", "0")
    monkeypatch.setenv("RS_EVAL_FBP_ROOT", str(tmp_path))

    class Writer:
        def __init__(self):
            self.training: dict = {}
            self.tags: dict = {}
            self.metrics: list = []
            self.notes = None

        def attach_checkpoint_digest(self, digest):
            self.digest = digest

        def add_metrics(self, metrics):
            self.metrics.extend(metrics)

        def update(self, **fields):
            if isinstance(fields.get("tags"), dict):
                self.tags.update(fields["tags"])

        def update_training(self, **fields):
            self.training.update(fields)

        def complete(self, notes=None):
            assert self.training.get("epochs_completed") == 20
            self.notes = notes

    writer = Writer()
    request = SimpleNamespace(
        runs_root=tmp_path, seed=17, manifest_path=manifest, run_id="eval-residual"
    )
    protocol = SimpleNamespace(
        protocol_id="lim_t8_residual_image",
        epochs=20,
        aef_year=2017,
        aef_size=16,
        chip_size=None,
        label_scheme="fbp24",
    )
    rc = t8_residual.evaluate_t8_residual_run(
        request,
        writer,
        lambda *_args, **_kwargs: None,
        protocol=protocol,
        task_spec=None,
        model_id="lim_mit_huge",
    )
    assert rc == 0
    assert writer.training == {
        "epochs_completed": 20,
        "optimizer_steps": 4321,
        "trainable_parameters": 111,
        "total_parameters": 222,
    }
    assert writer.notes and "test mean_iou=0.5000" in writer.notes

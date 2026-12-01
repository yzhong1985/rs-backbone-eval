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

"""CPU checks of the group Dice and the mean-logit stitching. Scripted outputs, no data."""

import pytest
import torch
from m2caps_worker.data import CE_IGNORE
from m2caps_worker.objective import dice_loss, group_dice_loss
from m2caps_worker.train import evaluate
from torch import nn


class Scripted(nn.Module):
    """Returns the given logits, one batch per call, in order."""

    def __init__(self, outputs):
        super().__init__()
        self.outputs = list(outputs)

    def forward(self, rgb, sar):
        return self.outputs.pop(0)


def _tile(window, label=1):
    x, y, w, h = window
    return {
        "rgb": torch.zeros(1, 3, h, w, dtype=torch.uint8),
        "sar": torch.zeros(1, 3, h, w, dtype=torch.uint8),
        "target": torch.full((1, h, w), label, dtype=torch.long),
        "window": torch.tensor([window]),
        "group": ["A"],
    }


def test_group_dice_equals_dice_on_the_concatenated_batch():
    torch.manual_seed(0)
    l1, l2 = torch.randn(2, 7, 4, 4), torch.randn(2, 7, 4, 4)
    t1 = torch.randint(0, 7, (2, 4, 4))
    t2 = torch.randint(0, 7, (2, 4, 4))
    t1[0, 0, 0] = CE_IGNORE
    t2[1, 2, 2] = CE_IGNORE
    grouped = group_dice_loss([l1, l2], [t1, t2])
    whole = dice_loss(torch.cat([l1, l2]), torch.cat([t1, t2]))
    assert float(grouped) == pytest.approx(float(whole), abs=1e-6)


def test_overlap_takes_the_mean_logits_not_the_later_tile():
    a = torch.zeros(1, 7, 2, 2)
    a[:, 1] = 3.0  # tile A: class 1 everywhere
    b = torch.zeros(1, 7, 2, 2)
    b[:, 0, :, 0] = 1.2  # tile B, left column (the overlap): class 0 leads on its own
    b[:, 1, :, 0] = 1.0
    b[:, 1, :, 1] = 3.0  # tile B, right column: class 1
    loader = [_tile((0, 0, 2, 2)), _tile((1, 0, 2, 2))]
    # Mean logits over the overlap favour class 1 (4.0 vs 1.2). The later tile alone would
    # predict class 0 there and lower the mean IoU, so the value discriminates the two rules.
    miou = evaluate(Scripted([a, b]), loader, (0.0, 1.0), {"A": (2, 3)}, "cpu")
    assert miou == pytest.approx(1.0)

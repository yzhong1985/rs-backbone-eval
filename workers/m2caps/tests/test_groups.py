"""CPU checks of the group step and sheet canvases. A tiny conv stands in for M2Caps."""

import torch
from m2caps_worker.data import CE_IGNORE
from m2caps_worker.train import _step_group, sheet_sizes
from torch import nn


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 7, 1)

    def forward(self, rgb, sar):
        return self.conv(rgb)


def _batch(target):
    n, h, w = target.shape
    return {
        "rgb": torch.randint(0, 255, (n, 3, h, w), dtype=torch.uint8),
        "sar": torch.zeros(n, 3, h, w, dtype=torch.uint8),
        "target": target,
    }


def _optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)


def test_group_without_labels_takes_no_step():
    torch.manual_seed(0)
    model = Tiny()
    optimizer = _optimizer(model)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)
    before = [p.detach().clone() for p in model.parameters()]
    group = [_batch(torch.full((2, 8, 8), CE_IGNORE)) for _ in range(2)]
    _, stepped = _step_group(model, group, optimizer, scheduler, (0.0, 1.0), "cpu")
    assert stepped is False
    assert all(torch.equal(b, p) for b, p in zip(before, model.parameters(), strict=True))


def test_group_with_labels_steps_and_moves_weights():
    torch.manual_seed(0)
    model = Tiny()
    optimizer = _optimizer(model)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)
    before = [p.detach().clone() for p in model.parameters()]
    target = torch.randint(0, 7, (2, 8, 8))
    group = [_batch(target), _batch(torch.full((2, 8, 8), CE_IGNORE))]
    value, stepped = _step_group(model, group, optimizer, scheduler, (0.0, 1.0), "cpu")
    assert stepped is True and value is not None
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters(), strict=True))


def test_sheet_sizes_take_the_window_extent_per_sheet():
    rows = [
        {"group_id": "A", "window": [0, 0, 512, 512]},
        {"group_id": "A", "window": [400, 300, 512, 512]},
        {"group_id": "B", "window": [10, 20, 100, 50]},
    ]
    assert sheet_sizes(rows) == {"A": (812, 912), "B": (70, 110)}

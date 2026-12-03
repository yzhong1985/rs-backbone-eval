"""CPU check for the T8 warm-up + cosine schedule wiring. Synthetic parameters only."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

from rs_backbone_eval.schedule import build_scheduler  # noqa: E402


def test_warmup1_cosine_rate_path_over_a_50_epoch_budget():
    steps_per_epoch = 10
    epochs = 50
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=5e-5)
    scheduler = build_scheduler(optimizer, epochs * steps_per_epoch, steps_per_epoch)
    rates = []
    for _ in range(epochs * steps_per_epoch):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    # Step 0 starts at zero, the peak comes at the end of the warm-up epoch, and the rate
    # decays to zero at the end of the budget.
    assert rates[0] == 0.0
    assert rates[steps_per_epoch] == pytest.approx(5e-5)
    assert rates[-1] < 5e-5 * 1e-3
    decay = zip(rates[steps_per_epoch:-1], rates[steps_per_epoch + 1 :], strict=True)
    assert all(a >= b for a, b in decay)

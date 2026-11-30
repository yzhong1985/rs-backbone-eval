"""CPU check of the learning-rate schedule shape. No data, no GPU."""

import pytest
from m2caps_worker.train import lr_factor


def test_warmup_rises_linearly_then_cosine_decays_to_zero():
    warmup, total = 10, 100
    assert lr_factor(0, warmup, total) == pytest.approx(0.1)
    assert lr_factor(9, warmup, total) == pytest.approx(1.0)
    assert lr_factor(10, warmup, total) == pytest.approx(1.0)
    assert lr_factor(55, warmup, total) == pytest.approx(0.5, abs=0.01)
    assert lr_factor(100, warmup, total) == pytest.approx(0.0, abs=1e-9)

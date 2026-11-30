"""CPU checks for routing iterations and the input-size contract. Random weights only."""

import pytest
import torch
from m2caps_worker.model import CapsuleRouting, M2Caps


def test_routing_output_depends_on_the_number_of_rounds():
    torch.manual_seed(0)
    x = torch.randn(2, 2048, 4, 4)
    one_round = CapsuleRouting(groups=8, iterations=1)(x)
    two_rounds = CapsuleRouting(groups=8, iterations=2)(x)
    assert one_round.shape == two_rounds.shape == (2, 256, 4, 4)
    assert not torch.allclose(one_round, two_rounds)


def test_input_size_must_be_a_multiple_of_the_f4_stride():
    with pytest.raises(ValueError, match="multiple of 32"):
        M2Caps(input_size=130)


def test_mismatched_sar_size_is_rejected_before_the_encoders_run():
    model = M2Caps(input_size=128).eval()
    rgb = torch.zeros(1, 3, 128, 128)
    sar = torch.zeros(1, 3, 127, 127)
    with pytest.raises(ValueError, match="must both be"):
        model(rgb, sar)


def test_size_different_from_input_size_is_rejected():
    model = M2Caps(input_size=128).eval()
    x = torch.zeros(1, 3, 130, 130)
    with pytest.raises(ValueError, match="must both be"):
        model(x, x)

"""CPU check that a local timm state dict loads into both M2Caps encoders. Written to tmp_path."""

import timm
import torch
from m2caps_worker.model import ENCODER, M2Caps
from safetensors.torch import load, save_file


def test_state_dict_loads_into_both_encoders(tmp_path):
    torch.manual_seed(1)
    full = timm.create_model(ENCODER, pretrained=False)
    state = {k: v.contiguous() for k, v in full.state_dict().items()}
    path = tmp_path / "model.safetensors"
    save_file(state, str(path))
    raw = path.read_bytes()

    model = M2Caps(input_size=128, weights=load(raw))
    expected = state["conv1.weight"]
    assert torch.equal(model.rgb_encoder.conv1.weight, expected)
    assert torch.equal(model.sar_encoder.conv1.weight, expected)


def test_mismatched_state_dict_is_refused():
    with_wrong_keys = {"not.a.resnext": torch.zeros(1)}
    try:
        M2Caps(input_size=128, weights=with_wrong_keys)
    except ValueError as exc:
        assert "not ResNeXt-50" in str(exc)
    else:
        raise AssertionError("a state dict that is not ResNeXt-50 must be refused")

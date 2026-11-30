"""CPU check that a local timm state dict loads into both M2Caps encoders. Written to tmp_path."""

import timm
import torch
from m2caps_worker.model import ENCODER, M2Caps
from safetensors.torch import save_file


def test_local_state_dict_loads_into_both_encoders(tmp_path):
    torch.manual_seed(1)
    full = timm.create_model(ENCODER, pretrained=False)
    state = {k: v.contiguous() for k, v in full.state_dict().items()}
    path = tmp_path / "model.safetensors"
    save_file(state, str(path))

    model = M2Caps(input_size=128, weights=path)
    expected = state["conv1.weight"]
    assert torch.equal(model.rgb_encoder.conv1.weight, expected)
    assert torch.equal(model.sar_encoder.conv1.weight, expected)

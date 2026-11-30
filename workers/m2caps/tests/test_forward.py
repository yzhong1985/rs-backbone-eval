"""CPU shape and gradient checks for the M2Caps skeleton. Random weights, no data."""

import torch
from m2caps_worker.model import CapsuleRouting, M2Caps, squash


def test_encoder_stages_at_512():
    model = M2Caps(input_size=512).eval()
    with torch.no_grad():
        stages = model.rgb_encoder(torch.zeros(1, 3, 512, 512))
    expected = [(256, 128), (512, 64), (1024, 32), (2048, 16)]
    assert [(s.shape[1], s.shape[2]) for s in stages] == expected


def test_forward_logits_at_512():
    model = M2Caps(input_size=512).eval()
    x = torch.zeros(1, 3, 512, 512)
    with torch.no_grad():
        logits = model(x, x)
    assert logits.shape == (1, 7, 512, 512)
    assert torch.isfinite(logits).all()


def test_backward_gradients_are_finite_at_128():
    model = M2Caps(input_size=128).train()
    rgb = torch.randn(2, 3, 128, 128)
    sar = torch.randn(2, 3, 128, 128)
    target = torch.randint(0, 7, (2, 128, 128))
    loss = torch.nn.functional.cross_entropy(model(rgb, sar), target)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_routing_output_shape_and_squash_norm():
    routing = CapsuleRouting(groups=8)
    x = torch.randn(2, 2048, 4, 4)
    out = routing(x)
    assert out.shape == (2, 256, 4, 4)
    assert torch.isfinite(out).all()
    norms = squash(torch.randn(3, 10) * 5).norm(dim=-1)
    assert (norms < 1.0).all()

"""M2Caps (RGB + SAR) reimplementation, shape-check stage.

The design choices are recorded in workers/m2caps/README.md. The modules follow the plan:
two ResNeXt-50 encoders,
bidirectional cross-attention on F4, capsule routing with 2 iterations over 8 capsule
groups, a cascaded F3 -> F2 -> F1 decoder, and a 7-class head. The official training
code is not public, so these modules come from the paper's text. Where the plan leaves
a choice open, the code says ``choice:``.
"""

from __future__ import annotations

import timm
import torch
import torch.nn.functional as F
from torch import nn

ENCODER = "resnext50_32x4d"
STAGE_CHANNELS = (256, 512, 1024, 2048)  # F1..F4, strides 4 / 8 / 16 / 32
ROUTING_ITERATIONS = 2
ATTENTION_HEADS = 8


def resnext_encoder(in_chans: int = 3, state: dict | None = None) -> nn.Module:
    """timm ResNeXt-50 returning F1..F4.

    ``state`` is a full timm state dict already read into memory (the caller hashes the same
    bytes it loads, so the file cannot change in between). Without it the encoder keeps
    random weights. A state dict that does not match the architecture raises.
    """
    encoder = timm.create_model(
        ENCODER,
        pretrained=False,
        features_only=True,
        out_indices=(1, 2, 3, 4),  # timm index 1 is layer1 (stride 4) ... index 4 is layer4
        in_chans=in_chans,
    )
    if state is not None:
        missing, unexpected = encoder.load_state_dict(state, strict=False)
        extra = [key for key in unexpected if not key.startswith("fc.")]
        if missing or extra:
            raise ValueError(
                f"state dict is not ResNeXt-50: missing {missing[:3]}, extra {extra[:3]}"
            )
    return encoder


def squash(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Capsule squash: keeps the direction and maps the norm into [0, 1). Computed in FP32."""
    x = x.float()
    norm_sq = (x * x).sum(dim=dim, keepdim=True)
    return (norm_sq / (1.0 + norm_sq)) * x / torch.sqrt(norm_sq + 1e-8)


class CrossFusion(nn.Module):
    """Bidirectional cross-attention on F4 tokens: RGB->SAR and SAR->RGB, outputs summed."""

    def __init__(self, dim: int, heads: int, hw: tuple[int, int]):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, hw[0] * hw[1], dim))  # learnable, per plan
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.rgb_to_sar = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.sar_to_rgb = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, rgb: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        b, c, h, w = rgb.shape
        r = rgb.flatten(2).transpose(1, 2) + self.pos
        s = sar.flatten(2).transpose(1, 2) + self.pos
        out = self.rgb_to_sar(r, s, s, need_weights=False)[0]
        out = out + self.sar_to_rgb(s, r, r, need_weights=False)[0]
        return out.transpose(1, 2).reshape(b, c, h, w)


class CapsuleRouting(nn.Module):
    """Routes the G capsule groups of the fused F4 map into one aggregated capsule.

    Each group is one flattened vector u_i of C/G * H * W values (65,536 for the standard
    2048 x 16 x 16 F4 at 512 px, G = 8). Each round, with logits b_i starting at zero:
    c = softmax over the input groups, s = sum_i c_i * u_i, v = squash(s), then
    b_i += u_i . v. The output v is reshaped back to a C/G-channel map. The softmax runs
    over the inputs, so each round changes the weights of the sum; with one output
    capsule, the routing matches the plan's sequence of softmax, weighted sum, squash and
    inner-product update.
    """

    def __init__(self, groups: int = 8, iterations: int = ROUTING_ITERATIONS):
        super().__init__()
        self.groups = groups
        self.iterations = iterations

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if c % self.groups:
            raise ValueError(f"{c} channels do not split into {self.groups} capsule groups")
        u = squash(x.reshape(b, self.groups, -1), dim=-1)  # B, G, D
        logits = torch.zeros(b, self.groups, device=x.device, dtype=torch.float32)
        v = None
        for _ in range(self.iterations):
            coupling = logits.softmax(dim=1)  # over input groups i
            v = squash(torch.einsum("bi,bid->bd", coupling, u))  # B, D
            logits = logits + torch.einsum("bid,bd->bi", u, v)
        return v.reshape(b, c // self.groups, h, w).to(x.dtype)


class ResidualBlock(nn.Module):
    """Two 3x3 conv-BN-ReLU layers plus a 1x1 projection shortcut."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        # choice: BN on the shortcut as well; the plan only names the 1x1 projection.
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch)
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.shortcut(x))


def _up_to(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class M2Caps(nn.Module):
    """RGB and SAR encoders, F4 cross-attention and routing, then the F3 -> F2 -> F1 cascade."""

    def __init__(
        self,
        num_classes: int = 7,
        input_size: int = 512,
        groups: int = 8,
        dropout: float = 0.1,
        weights: dict | None = None,
    ):
        super().__init__()
        if input_size % 32:
            raise ValueError(f"input_size {input_size} must be a multiple of 32 (F4 stride)")
        self.input_size = input_size
        f4 = input_size // 32
        c = STAGE_CHANNELS
        self.rgb_encoder = resnext_encoder(3, weights)  # weights: state dict or None
        # choice: SAR is a single band copied to 3 channels, so the same stem loads.
        self.sar_encoder = resnext_encoder(3, weights)
        self.cross = CrossFusion(c[3], ATTENTION_HEADS, (f4, f4))
        self.routing = CapsuleRouting(groups)
        routed = c[3] // groups  # 256
        self.cff3 = ResidualBlock(c[2] + routed, 512)  # F3 level (stride 16)
        self.cff2 = ResidualBlock(c[1] + 512, 256)  # F2 level (stride 8)
        self.cff1 = ResidualBlock(c[0] + 256, 128)  # F1 level (stride 4)
        self.head = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(128, num_classes, 1),
        )

    def forward(self, rgb: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        # The positional table and the F4 grid are fixed by input_size, so both inputs must
        # match it exactly. A mismatched pair fails here, not in a silent resize.
        expected = (self.input_size, self.input_size)
        if tuple(rgb.shape[-2:]) != expected or tuple(sar.shape[-2:]) != expected:
            raise ValueError(
                f"RGB {tuple(rgb.shape[-2:])} and SAR {tuple(sar.shape[-2:])} must both be "
                f"{expected} (input_size)"
            )
        fr = self.rgb_encoder(rgb)
        fs = self.sar_encoder(sar)
        x = self.routing(self.cross(fr[3], fs[3]))
        # Each level adds the same-level RGB and SAR features, then concatenates the
        # upsampled output of the previous level.
        x = self.cff3(torch.cat([fr[2] + fs[2], _up_to(x, fr[2])], dim=1))
        x = self.cff2(torch.cat([fr[1] + fs[1], _up_to(x, fr[1])], dim=1))
        x = self.cff1(torch.cat([fr[0] + fs[0], _up_to(x, fr[0])], dim=1))
        logits = self.head(x)
        return F.interpolate(logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False)

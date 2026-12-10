"""Shared visual and tactile encoders for DP-ResNet18, DP-DINOv3-ViT-B/16, and RDP.

All pretrained weights load strictly from local disk paths (offline compute-node safe).
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from dinov3_backbone import DINOv3SpatialEncoder


def replace_bn_with_gn(module: nn.Module, max_groups: int = 16) -> nn.Module:
    """Replace BatchNorm2d with GroupNorm (standard Diffusion Policy stability practice)."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            g = max_groups
            while c % g != 0 and g > 1:
                g //= 2
            gn = nn.GroupNorm(g, c, eps=child.eps, affine=True)
            if child.affine:
                with torch.no_grad():
                    gn.weight.copy_(child.weight)
                    gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, max_groups=max_groups)
    return module


class SpatialSoftmax(nn.Module):
    def __init__(self, in_channels: int, num_kp: int = 64):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_kp, kernel_size=1)
        self._grid_cache: dict[tuple[int, int, str, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_grid(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (h, w, str(device), str(dtype))
        if key not in self._grid_cache:
            ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self._grid_cache[key] = (gx.reshape(1, 1, h * w), gy.reshape(1, 1, h * w))
        return self._grid_cache[key]

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        b, _, h, w = fmap.shape
        logits = self.conv(fmap).flatten(2)  # (B, K, H*W)
        attn = F.softmax(logits, dim=-1)
        gx, gy = self._get_grid(h, w, attn.device, attn.dtype)
        exp_x = (attn * gx).sum(dim=-1)
        exp_y = (attn * gy).sum(dim=-1)
        return torch.cat((exp_x, exp_y), dim=-1)


class ResNet18SpatialEncoder(nn.Module):
    """ResNet18 (GroupNorm) + SpatialSoftmax + AvgPool readout."""

    def __init__(
        self,
        out_dim: int = 256,
        num_kp: int = 64,
        weights_path: str | Path | None = None,
        use_groupnorm: bool = True,
    ):
        super().__init__()
        net = resnet18(weights=None)
        if weights_path is not None and Path(weights_path).is_file():
            sd = torch.load(str(weights_path), map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            elif isinstance(sd, dict) and "model" in sd:
                sd = sd["model"]
            cleaned = {k.replace("module.", "").replace("encoder.", ""): v for k, v in sd.items() if not k.endswith("fc.weight") and not k.endswith("fc.bias")}
            net.load_state_dict(cleaned, strict=False)
        self.stem = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool,
            net.layer1, net.layer2, net.layer3, net.layer4,
        )
        if use_groupnorm:
            replace_bn_with_gn(self.stem)
        self.spatial_softmax = SpatialSoftmax(512, num_kp=num_kp)
        self.out_mlp = nn.Sequential(
            nn.Linear(num_kp * 2 + 512, out_dim),
            nn.LayerNorm(out_dim),
            nn.Mish(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.stem(x)  # (B, 512, 8, 8) for 256x256 input
        kp = self.spatial_softmax(fmap)
        avg = fmap.mean(dim=(2, 3))
        return self.out_mlp(torch.cat((kp, avg), dim=-1))


def build_visual_encoder(
    backbone: Literal["resnet18", "dinov3_vitb16"],
    out_dim: int = 256,
    resnet_weights: str | Path | None = None,
    dinov3_weights: str | Path | None = None,
    dinov3_freeze: Literal["frozen", "last2", "full"] = "frozen",
) -> nn.Module:
    if backbone == "resnet18":
        return ResNet18SpatialEncoder(out_dim=out_dim, num_kp=64, weights_path=resnet_weights)
    if backbone == "dinov3_vitb16":
        return DINOv3SpatialEncoder(weights_path=dinov3_weights, out_dim=out_dim, num_kp=64, freeze_mode=dinov3_freeze)
    raise ValueError(f"Unsupported visual backbone: {backbone}")

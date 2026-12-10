"""Standalone exact pure-PyTorch DINOv3 ViT-B/16 backbone + spatial coordinate readout.

Loads official `timm/vit_base_patch16_dinov3.lvd1689m/model.safetensors` with
`strict=True` (162/162 tensors, zero `timm` or `transformers` dependency, fully
compatible with PyTorch 2.5.1 in `UniVTAC45-C6`).

2D Axial RoPE matches Meta's official DINOv3 implementation:
- `rope_theta = 100.0`, normalized patch center coordinates in `[-1, +1]`,
- applied strictly to patch tokens (leaving `[CLS]` and 4 register tokens untouched).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _get_rope_cos_sin(
    num_patches_h: int,
    num_patches_w: int,
    head_dim: int,
    rope_theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    coords_h = (torch.arange(0.5, num_patches_h, device=device, dtype=torch.float32) / num_patches_h) * 2.0 - 1.0
    coords_w = (torch.arange(0.5, num_patches_w, device=device, dtype=torch.float32) / num_patches_w) * 2.0 - 1.0
    coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1).flatten(0, 1)  # (N, 2)
    inv_freq = 1.0 / (rope_theta ** torch.arange(0.0, 1.0, 4.0 / head_dim, device=device, dtype=torch.float32))
    angles = (2.0 * math.pi * coords[:, :, None] * inv_freq[None, None, :]).flatten(1, 2).tile(2)  # (N, head_dim)
    return torch.cos(angles).to(dtype=dtype), torch.sin(angles).to(dtype=dtype)


class _PatchEmbed(nn.Module):
    def __init__(self, embed_dim: int = 768, patch_size: int = 16):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _DINOv3Attention(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (B, H, N, D)

        num_patches = cos.shape[0]
        num_prefix = n - num_patches
        q_pre, q_pat = q.split((num_prefix, num_patches), dim=-2)
        k_pre, k_pat = k.split((num_prefix, num_patches), dim=-2)

        q_pat = (q_pat * cos) + (_rotate_half(q_pat) * sin)
        k_pat = (k_pat * cos) + (_rotate_half(k_pat) * sin)
        q = torch.cat((q_pre, q_pat), dim=-2)
        k = torch.cat((k_pre, k_pat), dim=-2)

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class _DINOv3MLP(nn.Module):
    def __init__(self, dim: int = 768, hidden_dim: int = 3072):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _DINOv3Block(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_dim: int = 3072):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = _DINOv3Attention(dim=dim, num_heads=num_heads)
        self.gamma_1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = _DINOv3MLP(dim=dim, hidden_dim=mlp_dim)
        self.gamma_2 = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.gamma_1 * self.attn(self.norm1(x), cos, sin)
        x = x + self.gamma_2 * self.mlp(self.norm2(x))
        return x


class DINOv3ViTB16(nn.Module):
    """Exact timm-compatible DINOv3 ViT-B/16 (12 layers, 768 dim, 4 register tokens, 2D RoPE)."""

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_dim: int = 3072,
        patch_size: int = 16,
        num_reg_tokens: int = 4,
        rope_theta: float = 100.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.num_reg_tokens = num_reg_tokens
        self.rope_theta = rope_theta
        self.head_dim = embed_dim // num_heads

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = nn.Parameter(torch.zeros(1, num_reg_tokens, embed_dim))
        self.patch_embed = _PatchEmbed(embed_dim=embed_dim, patch_size=patch_size)
        self.blocks = nn.ModuleList([_DINOv3Block(embed_dim, num_heads, mlp_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self._rope_cache: dict[tuple[int, int, str, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def load_safetensors(self, weights_path: str | Path) -> None:
        import safetensors.torch as st

        sd = st.load_file(str(weights_path))
        self.load_state_dict(sd, strict=True)

    def _get_rope(self, hp: int, wp: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (hp, wp, str(device), str(dtype))
        if key not in self._rope_cache:
            self._rope_cache[key] = _get_rope_cos_sin(hp, wp, self.head_dim, self.rope_theta, device, dtype)
        return self._rope_cache[key]

    def forward_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Return (cls_token [B, C], patch_tokens [B, Hp*Wp, C], Hp, Wp)."""
        b, _, h, w = x.shape
        hp, wp = h // self.patch_size, w // self.patch_size
        patches = self.patch_embed(x)
        cls = self.cls_token.expand(b, -1, -1)
        reg = self.reg_token.expand(b, -1, -1)
        tokens = torch.cat((cls, reg, patches), dim=1)

        cos, sin = self._get_rope(hp, wp, tokens.device, tokens.dtype)
        for blk in self.blocks:
            tokens = blk(tokens, cos, sin)
        tokens = self.norm(tokens)

        cls_out = tokens[:, 0]
        patch_out = tokens[:, 1 + self.num_reg_tokens :]
        return cls_out, patch_out, hp, wp


class DINOv3SpatialEncoder(nn.Module):
    """DINOv3-ViT-B/16 with 2D SpatialSoftmax coordinate readout + CLS token fusion.

    Preserves exact 2D spatial geometry of objects/holders (essential for sub-mm
    insertion) while retaining DINOv3's OOD semantic generalization.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        out_dim: int = 256,
        num_kp: int = 64,
        freeze_mode: Literal["frozen", "last2", "full"] = "frozen",
    ):
        super().__init__()
        self.freeze_mode = freeze_mode
        self.vit = DINOv3ViTB16()
        if weights_path is not None:
            self.vit.load_safetensors(weights_path)
        self.apply_freeze_mode(freeze_mode)

        # Learned keypoint attention over the Hp x Wp DINOv3 patch grid -> 2D expected (x, y) coords + weighted features
        self.kp_conv = nn.Conv2d(self.vit.embed_dim, num_kp, kernel_size=1)
        self.patch_proj = nn.Linear(self.vit.embed_dim, 128)
        self.cls_proj = nn.Linear(self.vit.embed_dim, 128)
        self.out_mlp = nn.Sequential(
            nn.Linear(num_kp * 2 + 128 + 128, out_dim),
            nn.LayerNorm(out_dim),
            nn.Mish(),
            nn.Linear(out_dim, out_dim),
        )
        self._grid_cache: dict[tuple[int, int, str, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def apply_freeze_mode(self, freeze_mode: Literal["frozen", "last2", "full"]) -> None:
        self.freeze_mode = freeze_mode
        if freeze_mode == "full":
            for p in self.vit.parameters():
                p.requires_grad = True
            return
        for p in self.vit.parameters():
            p.requires_grad = False
        if freeze_mode == "last2":
            for blk in self.vit.blocks[-2:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.vit.norm.parameters():
                p.requires_grad = True
        elif freeze_mode != "frozen":
            raise ValueError(f"Unsupported freeze_mode: {freeze_mode}")

    def _get_grid(self, hp: int, wp: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (hp, wp, str(device), str(dtype))
        if key not in self._grid_cache:
            ys = torch.linspace(-1.0, 1.0, hp, device=device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, wp, device=device, dtype=dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self._grid_cache[key] = (gx.reshape(1, 1, hp * wp), gy.reshape(1, 1, hp * wp))
        return self._grid_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_mode == "frozen":
            self.vit.eval()
            with torch.no_grad():
                cls_tok, patch_tok, hp, wp = self.vit.forward_tokens(x)
        else:
            cls_tok, patch_tok, hp, wp = self.vit.forward_tokens(x)

        b, _, c = patch_tok.shape
        fmap = patch_tok.transpose(1, 2).reshape(b, c, hp, wp)
        logits = self.kp_conv(fmap).flatten(2)  # (B, K, Hp*Wp)
        attn = F.softmax(logits, dim=-1)
        gx, gy = self._get_grid(hp, wp, attn.device, attn.dtype)
        exp_x = (attn * gx).sum(dim=-1)
        exp_y = (attn * gy).sum(dim=-1)
        coords = torch.cat((exp_x, exp_y), dim=-1)  # (B, 2*K)

        # Mean-pooled spatial semantic summary + CLS token
        patch_feat = self.patch_proj(patch_tok.mean(dim=1))
        cls_feat = self.cls_proj(cls_tok)
        return self.out_mlp(torch.cat((coords, patch_feat, cls_feat), dim=-1))

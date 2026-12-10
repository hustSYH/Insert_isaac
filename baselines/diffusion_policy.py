"""Pure-PyTorch 1D-UNet Conditional DDIM Diffusion Policy (DP-ResNet18 & DP-DINOv3).

Zero `diffusers` dependency — runs natively inside `UniVTAC45-C6` (torch 2.5.1).
Supports identical 1D-UNet action diffusion architecture while swapping only the
visual backbone between `resnet18` and `dinov3_vitb16` (frozen / last2 / full)
for a strictly controlled visual generalization comparison.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from encoders import ResNet18SpatialEncoder, build_visual_encoder


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb = math.log(10000.0) / max(1, half - 1)
        emb = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32) * -emb)
        emb = x.float()[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, inp_channels: int, out_channels: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        g = min(n_groups, out_channels)
        while out_channels % g != 0 and g > 1:
            g //= 2
        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(g, out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, kernel_size: int = 5):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size),
            Conv1dBlock(out_channels, out_channels, kernel_size),
        ])
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_channels * 2),
        )
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.blocks[0](x)
        scale, bias = self.cond_encoder(cond).chunk(2, dim=-1)
        out = out * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """Standard 3-level 1D UNet with FiLM global conditioning (works on T divisible by 4)."""

    def __init__(
        self,
        input_dim: int,
        global_cond_dim: int,
        diffusion_step_embed_dim: int = 128,
        down_dims: tuple[int, ...] = (256, 512, 1024),
        kernel_size: int = 5,
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )
        cond_dim = diffusion_step_embed_dim + global_cond_dim

        all_dims = [input_dim, *down_dims]
        in_out = list(zip(all_dims[:-1], all_dims[1:]))

        self.down_modules = nn.ModuleList()
        for idx, (dim_in, dim_out) in enumerate(in_out):
            is_last = idx >= len(in_out) - 1
            self.down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_in, dim_out, cond_dim, kernel_size),
                ConditionalResidualBlock1D(dim_out, dim_out, cond_dim, kernel_size),
                nn.Conv1d(dim_out, dim_out, 3, stride=2, padding=1) if not is_last else nn.Identity(),
            ]))

        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size),
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size),
        ])

        self.up_modules = nn.ModuleList()
        for idx, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = idx >= len(in_out) - 1
            self.up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_out * 2, dim_in, cond_dim, kernel_size),
                ConditionalResidualBlock1D(dim_in, dim_in, cond_dim, kernel_size),
                nn.ConvTranspose1d(dim_in, dim_in, 4, stride=2, padding=1) if not is_last else nn.Identity(),
            ]))

        self.final_conv = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size),
            nn.Conv1d(down_dims[0], input_dim, 1),
        )

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        """sample: (B, T, D) -> pred noise: (B, T, D)."""
        x = sample.transpose(1, 2)  # (B, D, T)
        t_emb = self.time_mlp(timestep)
        cond = torch.cat((t_emb, global_cond), dim=-1)

        skips: list[torch.Tensor] = []
        for res1, res2, down in self.down_modules:
            x = res1(x, cond)
            x = res2(x, cond)
            skips.append(x)
            x = down(x)

        for mid in self.mid_modules:
            x = mid(x, cond)

        for res1, res2, up in self.up_modules:
            skip = skips.pop()
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(x, size=skip.shape[-1], mode="nearest")
            x = torch.cat((x, skip), dim=1)
            x = res1(x, cond)
            x = res2(x, cond)
            x = up(x)

        if x.shape[-1] != sample.shape[1]:
            x = F.interpolate(x, size=sample.shape[1], mode="nearest")
        return self.final_conv(x).transpose(1, 2)


class CosineDDIMScheduler:
    """Cosine beta schedule DDPM training + deterministic DDIM sampling."""

    def __init__(self, num_train_timesteps: int = 100, s: float = 0.008):
        self.num_train_timesteps = num_train_timesteps
        steps = num_train_timesteps + 1
        t = torch.linspace(0, num_train_timesteps, steps, dtype=torch.float64) / num_train_timesteps
        alphas_cumprod = torch.cos(((t + s) / (1.0 + s)) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clamp(betas, 1e-4, 0.999)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0).float()

    def add_noise(self, clean: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        ac = self.alphas_cumprod.to(clean.device)[timesteps].view(-1, 1, 1)
        return torch.sqrt(ac) * clean + torch.sqrt(1.0 - ac) * noise

    @torch.no_grad()
    def sample_ddim(
        self,
        model_fn,
        shape: tuple[int, ...],
        device: torch.device,
        num_inference_steps: int = 16,
        clip_sample: float = 1.5,
    ) -> torch.Tensor:
        ac_all = self.alphas_cumprod.to(device)
        step_ids = torch.linspace(self.num_train_timesteps - 1, 0, num_inference_steps, device=device).long()
        x = torch.randn(shape, device=device)
        for i, t_idx in enumerate(step_ids):
            t_batch = torch.full((shape[0],), int(t_idx.item()), device=device, dtype=torch.long)
            eps = model_fn(x, t_batch)
            ac_t = ac_all[t_idx]
            x0_pred = (x - torch.sqrt(1.0 - ac_t) * eps) / torch.sqrt(ac_t)
            if clip_sample > 0:
                x0_pred = torch.clamp(x0_pred, -clip_sample, clip_sample)
            if i == len(step_ids) - 1:
                x = x0_pred
            else:
                ac_prev = ac_all[step_ids[i + 1]]
                x = torch.sqrt(ac_prev) * x0_pred + torch.sqrt(1.0 - ac_prev) * eps
        return x


class VisuoTactileDiffusionPolicy(nn.Module):
    """Multi-camera + bilateral GelSight Mini Conditional 1D-UNet Diffusion Policy."""

    def __init__(
        self,
        visual_backbone: Literal["resnet18", "dinov3_vitb16"] = "resnet18",
        dinov3_freeze: Literal["frozen", "last2", "full"] = "frozen",
        resnet_weights: str | Path | None = None,
        tactile_weights: str | Path | None = None,
        dinov3_weights: str | Path | None = None,
        use_tactile: bool = True,
        obs_horizon: int = 2,
        pred_horizon: int = 32,
        action_dim: int = 8,
        qpos_dim: int = 8,
        vis_feat_dim: int = 256,
        tac_feat_dim: int = 128,
        num_train_timesteps: int = 100,
    ):
        super().__init__()
        self.visual_backbone = visual_backbone
        self.dinov3_freeze = dinov3_freeze
        self.use_tactile = use_tactile
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.action_dim = action_dim

        # Separate spatial heads per camera (for DINOv3 we share the heavy ViT trunk to save VRAM/time!)
        if visual_backbone == "dinov3_vitb16":
            self.head_enc = build_visual_encoder("dinov3_vitb16", vis_feat_dim, dinov3_weights=dinov3_weights, dinov3_freeze=dinov3_freeze)
            self.wrist_enc = build_visual_encoder("dinov3_vitb16", vis_feat_dim, dinov3_weights=None, dinov3_freeze=dinov3_freeze)
            # Share the exact pretrained ViT trunk across head & wrist cameras (independent spatial keypoint heads)
            self.wrist_enc.vit = self.head_enc.vit
        else:
            self.head_enc = build_visual_encoder("resnet18", vis_feat_dim, resnet_weights=resnet_weights)
            self.wrist_enc = build_visual_encoder("resnet18", vis_feat_dim, resnet_weights=resnet_weights)

        per_step_dim = vis_feat_dim * 2 + qpos_dim
        if use_tactile:
            self.tac_left_enc = ResNet18SpatialEncoder(out_dim=tac_feat_dim, num_kp=32, weights_path=tactile_weights)
            self.tac_right_enc = ResNet18SpatialEncoder(out_dim=tac_feat_dim, num_kp=32, weights_path=tactile_weights)
            self.marker_mlp = nn.Sequential(
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.Mish(),
                nn.Linear(128, 64),
            )
            per_step_dim += tac_feat_dim * 2 + 64

        self.cond_proj = nn.Sequential(
            nn.Linear(per_step_dim * obs_horizon, 512),
            nn.LayerNorm(512),
            nn.Mish(),
            nn.Linear(512, 512),
        )
        self.unet = ConditionalUnet1D(
            input_dim=action_dim,
            global_cond_dim=512,
            diffusion_step_embed_dim=128,
            down_dims=(256, 512, 1024),
        )
        self.scheduler = CosineDDIMScheduler(num_train_timesteps=num_train_timesteps)

    def encode_obs(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        head = batch["head_rgb"]   # (B, To, 3, H, W)
        wrist = batch["wrist_rgb"]
        qpos = batch["qpos"]       # (B, To, 8)
        b, to = head.shape[:2]

        f_head = self.head_enc(head.reshape(b * to, *head.shape[2:])).reshape(b, to, -1)
        f_wrist = self.wrist_enc(wrist.reshape(b * to, *wrist.shape[2:])).reshape(b, to, -1)
        feats = [f_head, f_wrist, qpos]

        if self.use_tactile:
            tl = batch["tac_left_rgb"]
            tr = batch["tac_right_rgb"]
            f_tl = self.tac_left_enc(tl.reshape(b * to, *tl.shape[2:])).reshape(b, to, -1)
            f_tr = self.tac_right_enc(tr.reshape(b * to, *tr.shape[2:])).reshape(b, to, -1)
            f_mk = self.marker_mlp(batch["tac_marker"])
            feats.extend([f_tl, f_tr, f_mk])

        flat = torch.cat(feats, dim=-1).reshape(b, -1)
        return self.cond_proj(flat)

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        actions = batch["action"]  # (B, Tp, 8)
        b = actions.shape[0]
        cond = self.encode_obs(batch)
        noise = torch.randn_like(actions)
        t = torch.randint(0, self.scheduler.num_train_timesteps, (b,), device=actions.device, dtype=torch.long)
        noisy = self.scheduler.add_noise(actions, noise, t)
        pred_noise = self.unet(noisy, t, cond)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def predict_action(self, batch: dict[str, torch.Tensor], num_inference_steps: int = 16) -> torch.Tensor:
        cond = self.encode_obs(batch)
        b = cond.shape[0]
        return self.scheduler.sample_ddim(
            lambda x, t: self.unet(x, t, cond),
            shape=(b, self.pred_horizon, self.action_dim),
            device=cond.device,
            num_inference_steps=num_inference_steps,
        )


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])

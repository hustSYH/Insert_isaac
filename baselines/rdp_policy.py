"""Reactive Diffusion Policy (RDP): Action Tokenizer + Slow Visual Latent Diffusion + Fast Tactile Decoder.

Two-stage Slow-Fast visuo-tactile architecture (pure PyTorch, runs natively in UniVTAC45-C6):
  - Stage 1 (`ActionTokenizer`): 1D Temporal Conv KL-VAE compressing a 32-step 8D action
    chunk into an 8x16 latent action trajectory (4x temporal compression).
  - Stage 2 (`ReactiveDiffusionPolicy`):
      * Slow Policy: 1D-UNet DDIM conditioned on head+wrist vision + proprioception,
        generating the 8x16 latent trajectory every `action_horizon=8` steps (~3.75 Hz).
      * Fast Reactive Decoder: runs at every 30 Hz step, refining the decoded base action
        using live bilateral GelSight Mini marker displacement + live proprioception.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion_policy import ConditionalUnet1D, CosineDDIMScheduler
from encoders import build_visual_encoder


class ActionTokenizer(nn.Module):
    """1D Convolutional KL-VAE compressing (B, 32, 8) action chunks -> (B, 8, 16) latents."""

    def __init__(self, action_dim: int = 8, latent_dim: int = 16, hidden_dim: int = 128):
        super().__init__()
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv1d(action_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GroupNorm(8, hidden_dim),
            nn.Mish(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.GroupNorm(8, hidden_dim),
            nn.Mish(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.GroupNorm(8, hidden_dim),
            nn.Mish(),
        )
        self.to_mu = nn.Conv1d(hidden_dim, latent_dim, kernel_size=1)
        self.to_logvar = nn.Conv1d(hidden_dim, latent_dim, kernel_size=1)

        self.decoder = nn.Sequential(
            nn.Conv1d(latent_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.Mish(),
            nn.ConvTranspose1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            nn.GroupNorm(8, hidden_dim),
            nn.Mish(),
            nn.ConvTranspose1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),  # 16 -> 32
            nn.GroupNorm(8, hidden_dim),
            nn.Mish(),
            nn.Conv1d(hidden_dim, action_dim, kernel_size=3, padding=1),
        )

    def encode(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """actions: (B, 32, 8) -> mu, logvar: (B, 8, 16)."""
        h = self.encoder(actions.transpose(1, 2))
        mu = self.to_mu(h).transpose(1, 2)
        logvar = torch.clamp(self.to_logvar(h).transpose(1, 2), -10.0, 4.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, 8, 16) -> actions: (B, 32, 8)."""
        return self.decoder(z.transpose(1, 2)).transpose(1, 2)

    def compute_loss(self, actions: torch.Tensor, kl_weight: float = 1e-4) -> tuple[torch.Tensor, dict[str, float]]:
        mu, logvar = self.encode(actions)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        l_mse = F.mse_loss(recon, actions)
        l_l1 = F.l1_loss(recon, actions)
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        loss = l_mse + 0.5 * l_l1 + kl_weight * kl
        return loss, {"mse": float(l_mse.item()), "l1": float(l_l1.item()), "kl": float(kl.item())}


class FastTactileReactiveDecoder(nn.Module):
    """30 Hz reactive residual head refining decoded latent action with live tactile markers + qpos."""

    def __init__(self, action_dim: int = 8, latent_dim: int = 16, marker_dim: int = 256, qpos_dim: int = 8):
        super().__init__()
        self.marker_enc = nn.Sequential(
            nn.Linear(marker_dim, 128),
            nn.LayerNorm(128),
            nn.Mish(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.Mish(),
        )
        in_dim = action_dim + latent_dim + qpos_dim + 64
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.Mish(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.Mish(),
        )
        self.delta_head = nn.Linear(128, action_dim)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(
        self,
        a_base: torch.Tensor,
        z_up: torch.Tensor,
        qpos: torch.Tensor,
        tac_marker: torch.Tensor,
    ) -> torch.Tensor:
        """All tensors share leading dims (..., D). Returns reactive action (..., action_dim)."""
        m_feat = self.marker_enc(tac_marker)
        h = self.net(torch.cat((a_base, z_up, qpos, m_feat), dim=-1))
        return a_base + self.delta_head(h)


class ReactiveDiffusionPolicy(nn.Module):
    """Slow visual latent diffusion + Fast 30 Hz tactile reactive decoder."""

    def __init__(
        self,
        resnet_weights: str | Path | None = None,
        obs_horizon: int = 2,
        pred_horizon: int = 32,
        latent_horizon: int = 8,
        action_dim: int = 8,
        latent_dim: int = 16,
        qpos_dim: int = 8,
        vis_feat_dim: int = 256,
        num_train_timesteps: int = 100,
    ):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.latent_horizon = latent_horizon
        self.action_dim = action_dim
        self.latent_dim = latent_dim

        self.tokenizer = ActionTokenizer(action_dim=action_dim, latent_dim=latent_dim)
        self.head_enc = build_visual_encoder("resnet18", vis_feat_dim, resnet_weights=resnet_weights)
        self.wrist_enc = build_visual_encoder("resnet18", vis_feat_dim, resnet_weights=resnet_weights)

        per_step_dim = vis_feat_dim * 2 + qpos_dim
        self.cond_proj = nn.Sequential(
            nn.Linear(per_step_dim * obs_horizon, 512),
            nn.LayerNorm(512),
            nn.Mish(),
            nn.Linear(512, 512),
        )
        self.unet = ConditionalUnet1D(
            input_dim=latent_dim,
            global_cond_dim=512,
            diffusion_step_embed_dim=128,
            down_dims=(128, 256, 512),
            kernel_size=3,
        )
        self.scheduler = CosineDDIMScheduler(num_train_timesteps=num_train_timesteps)
        self.fast_decoder = FastTactileReactiveDecoder(
            action_dim=action_dim,
            latent_dim=latent_dim,
            marker_dim=256,
            qpos_dim=qpos_dim,
        )
        self.register_buffer("latent_scale", torch.ones(1, 1, latent_dim))
        self.register_buffer("latent_mean", torch.zeros(1, 1, latent_dim))

    def freeze_tokenizer(self) -> None:
        self.tokenizer.eval()
        for p in self.tokenizer.parameters():
            p.requires_grad = False

    def encode_slow_obs(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        head = batch["head_rgb"]
        wrist = batch["wrist_rgb"]
        qpos = batch["qpos"]
        b, to = head.shape[:2]
        f_head = self.head_enc(head.reshape(b * to, *head.shape[2:])).reshape(b, to, -1)
        f_wrist = self.wrist_enc(wrist.reshape(b * to, *wrist.shape[2:])).reshape(b, to, -1)
        flat = torch.cat((f_head, f_wrist, qpos), dim=-1).reshape(b, -1)
        return self.cond_proj(flat)

    def _upsample_latent(self, z: torch.Tensor) -> torch.Tensor:
        # (B, 8, 16) -> (B, 32, 16) via linear interpolation
        return F.interpolate(z.transpose(1, 2), size=self.pred_horizon, mode="linear", align_corners=False).transpose(1, 2)

    def compute_stage2_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        actions = batch["action"]  # (B, 32, 8)
        b = actions.shape[0]
        with torch.no_grad():
            z_raw, _ = self.tokenizer.encode(actions)
            z_norm = (z_raw - self.latent_mean) / torch.clamp(self.latent_scale, min=1e-3)
            a_base = self.tokenizer.decode(z_raw)

        # 1. Slow latent diffusion loss
        cond = self.encode_slow_obs(batch)
        noise = torch.randn_like(z_norm)
        t = torch.randint(0, self.scheduler.num_train_timesteps, (b,), device=actions.device, dtype=torch.long)
        noisy = self.scheduler.add_noise(z_norm, noise, t)
        pred_noise = self.unet(noisy, t, cond)
        loss_diff = F.mse_loss(pred_noise, noise)

        # 2. Fast reactive decoder loss (with small latent jitter so it learns real closed-loop tactile correction)
        z_jitter = z_raw + 0.05 * torch.randn_like(z_raw) * self.latent_scale
        with torch.no_grad():
            a_base_j = self.tokenizer.decode(z_jitter)
        z_up = self._upsample_latent(z_jitter)
        a_pred = self.fast_decoder(a_base_j, z_up, batch["qpos_future"], batch["tac_marker_future"])
        loss_fast = F.mse_loss(a_pred, actions) + 0.5 * F.l1_loss(a_pred, actions)

        total = loss_diff + 2.0 * loss_fast
        return total, {"diff": float(loss_diff.item()), "fast": float(loss_fast.item())}

    @torch.no_grad()
    def sample_slow_latent(self, batch: dict[str, torch.Tensor], num_inference_steps: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (z_up [B, 32, 16], a_base [B, 32, 8])."""
        cond = self.encode_slow_obs(batch)
        b = cond.shape[0]
        z_norm = self.scheduler.sample_ddim(
            lambda x, t: self.unet(x, t, cond),
            shape=(b, self.latent_horizon, self.latent_dim),
            device=cond.device,
            num_inference_steps=num_inference_steps,
            clip_sample=3.0,
        )
        z_raw = z_norm * self.latent_scale + self.latent_mean
        a_base = self.tokenizer.decode(z_raw)
        z_up = self._upsample_latent(z_raw)
        return z_up, a_base

    @torch.no_grad()
    def decode_fast_step(
        self,
        a_base_t: torch.Tensor,
        z_up_t: torch.Tensor,
        qpos_t: torch.Tensor,
        tac_marker_t: torch.Tensor,
    ) -> torch.Tensor:
        return self.fast_decoder(a_base_t, z_up_t, qpos_t, tac_marker_t)

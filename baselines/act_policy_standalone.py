"""Self-contained Action Chunking with Transformers (ACT) for insert_plug.

Matches UniVTAC `policy/ACT/train_config_all.yml` architecture:
  - ResNet18 visual encoders (head + wrist) + ResNet18 tactile encoders (left + right)
  - CVAE style encoder (4-layer Transformer over [CLS, qpos, action_chunk]) -> latent z (32D)
  - Policy Transformer (4 enc layers, 7 dec layers, d_model=512, nhead=8, FFN=2048)
  - Chunk size = 50 (at 30 Hz = 1.67 s), KL weight = 10.0, L1 action loss, temporal aggregation
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


def _sinusoid_pos_embed(n_pos: int, d_hid: int) -> torch.Tensor:
    pos = torch.arange(n_pos, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_hid, 2, dtype=torch.float32) * (-math.log(10000.0) / d_hid))
    pe = torch.zeros(n_pos, d_hid, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)  # (1, n_pos, d_hid)


class _ResNet18FeatureMap(nn.Module):
    def __init__(self, out_dim: int = 512, weights_path: str | Path | None = None):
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
        # Pool 8x8 -> 4x4 (16 spatial tokens per camera) so 4 cameras = 64 tokens total (fast & spatially rich!)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.proj = nn.Conv2d(512, out_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.proj(self.pool(self.stem(x)))  # (B, D, 4, 4)
        return f.flatten(2).transpose(1, 2)     # (B, 16, D)


class ACTPolicy(nn.Module):
    def __init__(
        self,
        state_dim: int = 8,
        action_dim: int = 8,
        chunk_size: int = 50,
        hidden_dim: int = 512,
        latent_dim: int = 32,
        enc_layers: int = 4,
        dec_layers: int = 7,
        nheads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        use_tactile: bool = True,
        resnet_weights: str | Path | None = None,
        tactile_weights: str | Path | None = None,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.use_tactile = use_tactile

        self.head_enc = _ResNet18FeatureMap(hidden_dim, weights_path=resnet_weights)
        self.wrist_enc = _ResNet18FeatureMap(hidden_dim, weights_path=resnet_weights)
        self.num_cams = 2
        if use_tactile:
            self.tac_left_enc = _ResNet18FeatureMap(hidden_dim, weights_path=tactile_weights)
            self.tac_right_enc = _ResNet18FeatureMap(hidden_dim, weights_path=tactile_weights)
            self.num_cams = 4

        # CVAE encoder (training only)
        self.cls_embed = nn.Embedding(1, hidden_dim)
        self.cvae_qpos_proj = nn.Linear(state_dim, hidden_dim)
        self.cvae_act_proj = nn.Linear(action_dim, hidden_dim)
        self.register_buffer("cvae_pos", _sinusoid_pos_embed(2 + chunk_size, hidden_dim))
        cvae_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nheads, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.cvae_encoder = nn.TransformerEncoder(cvae_layer, num_layers=4)
        self.latent_proj = nn.Linear(hidden_dim, latent_dim * 2)

        # Policy encoder-decoder
        self.latent_out_proj = nn.Linear(latent_dim, hidden_dim)
        self.policy_qpos_proj = nn.Linear(state_dim, hidden_dim)
        n_src_tokens = 2 + self.num_cams * 16
        self.src_pos_embed = nn.Parameter(torch.randn(1, n_src_tokens, hidden_dim) * 0.02)
        self.query_embed = nn.Embedding(chunk_size, hidden_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nheads, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=nheads, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)
        self.transformer_decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def _encode_cameras(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        # Use latest observation step (index -1)
        head = batch["head_rgb"][:, -1]
        wrist = batch["wrist_rgb"][:, -1]
        toks = [self.head_enc(head), self.wrist_enc(wrist)]
        if self.use_tactile:
            toks.append(self.tac_left_enc(batch["tac_left_rgb"][:, -1]))
            toks.append(self.tac_right_enc(batch["tac_right_rgb"][:, -1]))
        return torch.cat(toks, dim=1)  # (B, num_cams*16, D)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        qpos = batch["qpos"][:, -1]  # (B, 8)
        b = qpos.shape[0]
        mu, logvar = None, None

        if actions is not None:
            cls_tok = self.cls_embed.weight.unsqueeze(0).expand(b, -1, -1)
            q_tok = self.cvae_qpos_proj(qpos).unsqueeze(1)
            a_tok = self.cvae_act_proj(actions)
            cvae_in = torch.cat((cls_tok, q_tok, a_tok), dim=1) + self.cvae_pos
            if is_pad is not None:
                prefix_pad = torch.zeros((b, 2), device=qpos.device, dtype=torch.bool)
                pad_mask = torch.cat((prefix_pad, is_pad), dim=1)
            else:
                pad_mask = None
            cvae_out = self.cvae_encoder(cvae_in, src_key_padding_mask=pad_mask)
            latent_info = self.latent_proj(cvae_out[:, 0])
            mu, logvar = latent_info.chunk(2, dim=-1)
            logvar = torch.clamp(logvar, -10.0, 4.0)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            z = torch.zeros((b, self.latent_dim), device=qpos.device, dtype=qpos.dtype)

        z_tok = self.latent_out_proj(z).unsqueeze(1)
        q_tok = self.policy_qpos_proj(qpos).unsqueeze(1)
        cam_toks = self._encode_cameras(batch)
        src = torch.cat((z_tok, q_tok, cam_toks), dim=1) + self.src_pos_embed
        memory = self.transformer_encoder(src)

        queries = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)
        hs = self.transformer_decoder(queries, memory)
        pred_actions = self.action_head(hs)
        return pred_actions, mu, logvar

    def compute_loss(self, batch: dict[str, torch.Tensor], kl_weight: float = 10.0) -> tuple[torch.Tensor, dict[str, float]]:
        actions = batch["action"]
        is_pad = batch["is_pad"]
        pred, mu, logvar = self.forward(batch, actions=actions, is_pad=is_pad)
        all_l1 = F.l1_loss(pred, actions, reduction="none")
        valid = (~is_pad).unsqueeze(-1).float()
        l1 = (all_l1 * valid).sum() / torch.clamp(valid.sum() * actions.shape[-1], min=1.0)
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        loss = l1 + kl_weight * kl
        return loss, {"l1": float(l1.item()), "kl": float(kl.item())}

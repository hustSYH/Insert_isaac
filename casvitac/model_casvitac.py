"""Authentic CasViTac (ReTacFlow 6+3+1 Zero-Gated MoT) over official openpi PI0Pytorch + Frozen T3-Large.

Architecture matches the verified ReTacFlow re13-hdmi-mot specification:
  - Stage-I Base VLA: Official `PurePI05` (PaliGemma-3B + Gemma-300M Flow Expert, 50-step chunk,
    32D model action space, 8D physical = delta7 + absolute gripper, Training-Time RTC max_delay=16).
  - Stage-I CasViTac MoT (`6+3+1` Dual-Frequency Tactile Experts over frozen Base VLA):
      * 36 Tactile Tokens: 2x6D marker-shear resultant + 2x17 frozen T3-Large (CLS + 4x4 spatial pool).
      * Slow Action Basis (6 Euler flow steps, frozen PurePI05) + refreshed KV handoff cache at x6.
      * Context Tactile Expert (3 steps, tau in {0.4, 0.3, 0.2}): frozen base velocity reference +
        zero-initialized residual head with learnable gate (`gate_tanh = 0.5`) + tactile future aux head.
      * Refinement Tactile Expert (1 final step, tau = 0.1): frozen base velocity reference +
        zero-gated 4-branch Soft-MoE residual head conditioned on live delayed tactile observations.
      * Dual-frequency closed-loop inference: reuses cached `(basis, x9, tau9)` to run fast 1-step
        tactile refinement every `correction_period = 4` ticks with live GelSight Mini feedback!
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import importlib
import math
from pathlib import Path
import sys
import types
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers import DynamicCache


def build_pure_pi05(weights_path: str | Path | None = None, dtype: str = "bfloat16"):
    from openpi.models.pi0_config import Pi0Config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from safetensors.torch import load_model

    class PurePI05(PI0Pytorch):
        def _preprocess_observation(self, observation, *, train: bool = True):
            return super()._preprocess_observation(observation, train=bool(train and self.training))

    cfg = Pi0Config(pi05=True, action_dim=32, action_horizon=50, dtype=dtype, pytorch_compile_mode=None)
    model = PurePI05(cfg)
    if weights_path is not None:
        p = Path(weights_path)
        if p.suffix == ".safetensors":
            load_model(model, str(p), strict=True, device="cpu")
        else:
            sd = torch.load(str(p), map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "model" in sd:
                sd = sd["model"]
            model.load_state_dict(sd, strict=True)
    return model


def _load_t3_components(source_dir: str | Path):
    if "t3.models.encoder" in sys.modules and "t3.models.trunk" in sys.modules:
        return sys.modules["t3.models.encoder"].ViTEncoder, sys.modules["t3.models.trunk"].TransformerTrunk
    root = Path(source_dir)
    pkg = types.ModuleType("t3")
    pkg.__path__ = [str(root / "t3")]
    models = types.ModuleType("t3.models")
    models.__path__ = [str(root / "t3" / "models")]
    utils = types.ModuleType("t3.utils")
    utils.logging = lambda *args, **kwargs: None
    sys.modules.update({"t3": pkg, "t3.models": models, "t3.utils": utils})
    return (
        importlib.import_module("t3.models.encoder").ViTEncoder,
        importlib.import_module("t3.models.trunk").TransformerTrunk,
    )


class FrozenT3Large(nn.Module):
    """Official frozen T3-Large GelSight Mini encoder + shared transformer trunk."""

    def __init__(
        self,
        weights_dir: str | Path,
        source_dir: str | Path,
        width: int = 1024,
        encoder_depth: int = 6,
        trunk_depth: int = 9,
        heads: int = 8,
    ):
        super().__init__()
        ViTEncoder, TransformerTrunk = _load_t3_components(source_dir)
        self.encoder = ViTEncoder(
            embed_dim=width, depth=encoder_depth, num_heads=heads, mlp_ratio=4.0, patch_size=16, img_size=224
        )
        self.trunk = TransformerTrunk(
            embed_dim=width, depth=trunk_depth, num_heads=heads, mlp_ratio=4.0, pooling_type="none"
        )
        wdir = Path(weights_dir)
        self.encoder.load_state_dict(
            torch.load(str(wdir / "encoders" / "mini.pth"), map_location="cpu", weights_only=True), strict=True
        )
        self.trunk.load_state_dict(
            torch.load(str(wdir / "trunk.pth"), map_location="cpu", weights_only=True), strict=True
        )
        self.output_dim = width
        self.requires_grad_(False).eval()

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.trunk(self.encoder(pixels))


def pool_t3_patches(features: torch.Tensor) -> torch.Tensor:
    """Pool (N, 197, C) T3 tokens -> (N, 17, C) = CLS + 4x4 adaptive spatial grid."""
    patches = features[:, 1:].reshape(features.shape[0], 14, 14, features.shape[-1])
    grid = patches.permute(0, 3, 1, 2)
    spatial = F.adaptive_avg_pool2d(grid, (4, 4)).flatten(2).transpose(1, 2)
    return torch.cat((features[:, :1], spatial), dim=1)


class TactileTokens36(nn.Module):
    """Produces 36 tactile tokens: 2x6D force/shear resultant + 2x17 frozen T3 visual-tactile tokens."""

    def __init__(self, width: int, t3_weights_dir: str | Path, t3_source_dir: str | Path):
        super().__init__()
        self.width = width
        self.current = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width))
        self.image_encoder = FrozenT3Large(t3_weights_dir, t3_source_dir)
        self.image_projection = nn.Linear(self.image_encoder.output_dim, width)

    def train(self, mode: bool = True):
        super().train(mode)
        self.image_encoder.eval()
        return self

    def forward(self, current_f6: torch.Tensor, deform_rgb: torch.Tensor) -> torch.Tensor:
        b = current_f6.shape[0]
        with torch.no_grad():
            feats = self.image_encoder(deform_rgb.flatten(0, 1).float())
            pooled = pool_t3_patches(feats)  # (B*2, 17, 1024)
        img_toks = self.image_projection(pooled.float()).reshape(b, 34, self.width)
        cur_toks = self.current(current_f6.float())  # (B, 2, width)
        return torch.cat((cur_toks, img_toks), dim=1)  # (B, 36, width)


class ZeroGatedResidualHead(nn.Module):
    """Context residual velocity head: zero-init final projection + learnable tanh gate (init 0.5)."""

    def __init__(self, in_features: int, out_features: int, init_gate_tanh: float = 0.5):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.gate = nn.Parameter(torch.tensor(math.atanh(init_gate_tanh), dtype=torch.float32))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.gate) * self.proj(hidden.float())


class ZeroGatedMoEVelocityHead(nn.Module):
    """Refinement 4-branch Soft-MoE residual velocity head with zero-init learnable gate."""

    def __init__(self, in_features: int, out_features: int, branches: int = 4):
        super().__init__()
        self.router = nn.Linear(in_features, branches)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(in_features, in_features), nn.SiLU(), nn.Linear(in_features, out_features))
                for _ in range(branches)
            ]
        )
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        h = hidden.float()
        weights = self.router(h).softmax(dim=-1)
        outs = torch.stack([br(h) for br in self.branches], dim=-2)
        delta = (weights.unsqueeze(-1) * outs).sum(dim=-2)
        return torch.tanh(self.gate) * delta


def clone_cache(cache):
    return DynamicCache.from_legacy_cache(tuple((k, v) for k, v in cache))


def clamp_prefix(x: torch.Tensor, hard_prefix: torch.Tensor | None, prefix_mask: torch.Tensor | None) -> torch.Tensor:
    if hard_prefix is None or prefix_mask is None:
        return x
    return torch.where(prefix_mask[..., None], hard_prefix.to(x.dtype), x)


def supervised_postfix_mse(
    pred_v: torch.Tensor,
    target_v: torch.Tensor,
    valid_rows: torch.Tensor,
    prefix_mask: torch.Tensor | None,
    phys_dim: int = 8,
) -> torch.Tensor:
    err = (pred_v[..., :phys_dim].float() - target_v[..., :phys_dim].float()).square()
    mask = valid_rows.bool()
    if prefix_mask is not None:
        mask = mask & (~prefix_mask.bool())
    if not bool(mask.any()):
        return err.sum() * 0.0
    return err.masked_select(mask[..., None].expand_as(err)).mean()


class TactileExpertDecoder(nn.Module):
    """Gemma-300M tactile expert reading frozen VLM+X6 KV handoff cache + 36 tactile tokens."""

    def __init__(self, base, *, refinement: bool = False):
        super().__init__()
        self.decoder = copy.deepcopy(base.paligemma_with_expert.gemma_expert.model)
        self.action_in_proj = copy.deepcopy(base.action_in_proj)
        self.time_mlp_in = copy.deepcopy(base.time_mlp_in)
        self.time_mlp_out = copy.deepcopy(base.time_mlp_out)
        in_f = base.action_out_proj.in_features
        out_f = base.action_out_proj.out_features
        self.head = (
            ZeroGatedMoEVelocityHead(in_f, out_f, branches=4)
            if refinement
            else ZeroGatedResidualHead(in_f, out_f, init_gate_tanh=0.5)
        )
        self.config = base.config
        self.pi05 = True
        self.gradient_checkpointing_enabled = False

    def _apply_checkpoint(self, func, *args, **kwargs):
        return func(*args, **kwargs)

    def hidden(self, base, x, tau, state, cache, cache_mask, tactile_tokens) -> torch.Tensor:
        suffix, _, _, cond = type(base).embed_suffix(self, state, x, tau)
        tokens = torch.cat((tactile_tokens, suffix), dim=1)
        dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else self.decoder.layers[0].self_attn.q_proj.weight.dtype
        tokens = tokens.to(dtype)
        b, count = tokens.shape[:2]
        nt = tactile_tokens.shape[1]
        mask = torch.cat(
            (
                cache_mask[:, None, :].expand(b, count, -1),
                torch.ones(b, count, count, dtype=torch.bool, device=x.device),
            ),
            dim=-1,
        )
        # Tactile tokens cannot attend to future action tokens; action block is bidirectional.
        mask[:, :nt, cache_mask.shape[1] + nt :] = False
        positions = cache_mask.sum(-1)[:, None] + torch.arange(count, device=x.device)[None]
        self.decoder.config._attn_implementation = "eager"

        def decode(val, cnd):
            return self.decoder(
                inputs_embeds=val,
                past_key_values=cache,
                position_ids=positions,
                attention_mask=base._prepare_attention_masks_4d(mask),
                adarms_cond=cnd,
                use_cache=False,
            ).last_hidden_state

        if self.gradient_checkpointing_enabled and self.training:
            out = torch.utils.checkpoint.checkpoint(decode, tokens, cond, use_reentrant=False)
        else:
            out = decode(tokens, cond)
        return out[:, -self.config.action_horizon :].float()


@dataclass
class ActionBasis:
    x6: torch.Tensor
    base_cache: object
    base_pad: torch.Tensor
    handoff_cache: object
    handoff_mask: torch.Tensor
    state: torch.Tensor
    tau6: torch.Tensor
    dt: torch.Tensor
    hard_prefix: torch.Tensor | None = None
    prefix_mask: torch.Tensor | None = None


class CasViTacReTacFlow(nn.Module):
    """Full CasViTac 6+3+1 Dual-Frequency MoT with frozen PurePI05 base and frozen T3-Large."""

    def __init__(
        self,
        base,
        t3_weights_dir: str | Path,
        t3_source_dir: str | Path,
        *,
        action_dim: int = 8,
        tactile_aux_weight: float = 1.0,
        aux_horizons: int = 3,
    ):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.config = base.config
        self.action_dim = action_dim
        self.tactile_aux_weight = float(tactile_aux_weight)
        self.aux_horizons = int(aux_horizons)

        width = base.action_in_proj.out_features
        self.tactile = TactileTokens36(width, t3_weights_dir, t3_source_dir)
        self.context = TactileExpertDecoder(base, refinement=False)
        self.refinement = TactileExpertDecoder(base, refinement=True)
        self.tactile_aux_head = nn.Sequential(nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, aux_horizons * 12))

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        self.tactile.image_encoder.eval()
        return self

    @torch.no_grad()
    def _prefix_cache(self, observation):
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

        images, masks, lang, lang_mask, state = self.base._preprocess_observation(observation, train=False)
        tokens, pad, att = self.base.embed_prefix(images, masks, lang, lang_mask)
        dtype = self.base.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        tokens = tokens.to(dtype)
        self.base.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        _, cache = self.base.paligemma_with_expert.forward(
            inputs_embeds=[tokens, None],
            attention_mask=self.base._prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
            position_ids=pad.cumsum(-1) - 1,
            use_cache=True,
        )
        return cache, pad, state

    @torch.no_grad()
    def action_basis(self, observation, noise=None, hard_prefix=None, prefix_mask=None) -> ActionBasis:
        base_cache, base_pad, state = self._prefix_cache(observation)
        b = state.shape[0]
        if noise is None:
            noise = self.base.sample_noise((b, self.config.action_horizon, self.config.action_dim), state.device)
        dt = torch.tensor(-0.1, device=state.device, dtype=torch.float32)
        tau = torch.tensor(1.0, device=state.device, dtype=torch.float32)
        x = clamp_prefix(noise, hard_prefix, prefix_mask)
        for _ in range(6):
            v = self.base.denoise_step(state, base_pad, base_cache, x, tau.expand(b))
            x = clamp_prefix(x + dt * v, hard_prefix, prefix_mask)
            tau = tau + dt
        x6, tau6 = x, tau

        # Build refreshed KV handoff cache at (x6, tau6) without mutating base_cache
        handoff = clone_cache(base_cache)
        suffix, suffix_pad, _, cond = self.base.embed_suffix(state, x6, tau6.expand(b))
        dtype = self.base.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
        suffix = suffix.to(dtype)
        full_mask = torch.cat(
            (
                base_pad[:, None, :].expand(-1, suffix.shape[1], -1),
                torch.ones(b, suffix.shape[1], suffix.shape[1], dtype=torch.bool, device=x6.device),
            ),
            dim=-1,
        )
        self.base.paligemma_with_expert.gemma_expert.model(
            inputs_embeds=suffix,
            past_key_values=handoff,
            position_ids=base_pad.sum(-1)[:, None] + suffix_pad.cumsum(-1) - 1,
            attention_mask=self.base._prepare_attention_masks_4d(full_mask),
            adarms_cond=cond,
            use_cache=True,
        )
        handoff_mask = torch.cat((base_pad, suffix_pad), dim=1)
        return ActionBasis(
            x6=x6,
            base_cache=base_cache,
            base_pad=base_pad,
            handoff_cache=handoff,
            handoff_mask=handoff_mask,
            state=state,
            tau6=tau6,
            dt=dt,
            hard_prefix=hard_prefix,
            prefix_mask=prefix_mask,
        )

    @torch.no_grad()
    def _base_velocity(self, basis: ActionBasis, x: torch.Tensor, tau_vec: torch.Tensor) -> torch.Tensor:
        return self.base.denoise_step(basis.state, basis.base_pad, basis.base_cache, x, tau_vec).float()

    def forward_mot(
        self,
        observation,
        actions: torch.Tensor,
        valid_rows: torch.Tensor,
        slow_f6: torch.Tensor,
        slow_deform: torch.Tensor,
        fast_f6: torch.Tensor,
        fast_deform: torch.Tensor,
        tactile_future: torch.Tensor,
        tactile_future_valid: torch.Tensor,
        tactile_delay: torch.Tensor,
        *,
        max_rtc_delay: int = 16,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Detached 6+3+1 rollout residual training objective matching re13-hdmi-mot."""
        b, h, _ = actions.shape
        device = actions.device

        # Training-Time RTC prefix mask (causal w.r.t. elapsed tactile_delay)
        rtc_len = torch.randint(0, max_rtc_delay + 1, (b,), device=device)
        ctx_prefix_mask = torch.arange(h, device=device)[None] < rtc_len[:, None]
        ref_len = torch.maximum(rtc_len, tactile_delay.to(device))
        ref_prefix_mask = torch.arange(h, device=device)[None] < ref_len[:, None]

        noise = self.base.sample_noise(actions.shape, device)
        target_v = noise - actions

        # 1. Slow 6-step base rollout (gradient-free)
        basis = self.action_basis(observation, noise=noise, hard_prefix=actions, prefix_mask=ctx_prefix_mask)

        # 2. Context 3-step detached rollout residual + tactile future aux
        slow_tokens = self.tactile(slow_f6, slow_deform)
        x = basis.x6.detach()
        tau = basis.tau6
        ctx_losses = []
        aux_hiddens = []
        for _ in range(3):
            tau_vec = tau.expand(b)
            v_base = self._base_velocity(basis, x, tau_vec)
            h_ctx = self.context.hidden(
                self.base, x, tau_vec, basis.state, clone_cache(basis.handoff_cache), basis.handoff_mask, slow_tokens
            )
            v_total = v_base + self.context.head(h_ctx)
            ctx_losses.append(supervised_postfix_mse(v_total, target_v, valid_rows, ctx_prefix_mask, self.action_dim))
            aux_hiddens.append(h_ctx.mean(dim=1))
            x = clamp_prefix((x + basis.dt * v_total).detach(), actions, ctx_prefix_mask)
            tau = tau + basis.dt

        loss_ctx = torch.stack(ctx_losses).mean()

        # Tactile future auxiliary prediction from context action hidden states
        aux_pred = self.tactile_aux_head(torch.stack(aux_hiddens, dim=0).mean(dim=0)).reshape(b, self.aux_horizons, 12)
        valid_aux = tactile_future_valid.bool()
        if bool(valid_aux.any()):
            loss_aux = (aux_pred[valid_aux] - tactile_future.float()[valid_aux]).square().mean()
        else:
            loss_aux = aux_pred.sum() * 0.0

        # 3. Refinement 1-step residual at real x9, tau9 using delayed fast tactile tokens
        x9 = clamp_prefix(x.detach(), actions, ref_prefix_mask)
        tau9 = tau
        tau9_vec = tau9.expand(b)
        fast_tokens = self.tactile(fast_f6, fast_deform)
        v_base9 = self._base_velocity(basis, x9, tau9_vec)
        h_ref = self.refinement.hidden(
            self.base, x9, tau9_vec, basis.state, clone_cache(basis.handoff_cache), basis.handoff_mask, fast_tokens
        )
        v_ref_total = v_base9 + self.refinement.head(h_ref)
        loss_ref = supervised_postfix_mse(v_ref_total, target_v, valid_rows, ref_prefix_mask, self.action_dim)

        total = loss_ctx + loss_ref + self.tactile_aux_weight * loss_aux
        return total, {
            "total": float(total.item()),
            "ctx": float(loss_ctx.item()),
            "ref": float(loss_ref.item()),
            "aux": float(loss_aux.item()),
            "ctx_gate": float(torch.tanh(self.context.head.gate).item()),
            "ref_gate": float(torch.tanh(self.refinement.head.gate).item()),
        }

    @torch.no_grad()
    def slow_generate_to_x9(
        self,
        observation,
        slow_f6: torch.Tensor,
        slow_deform: torch.Tensor,
        hard_prefix: torch.Tensor | None = None,
        prefix_mask: torch.Tensor | None = None,
    ) -> tuple[ActionBasis, torch.Tensor, torch.Tensor]:
        """Run 6 base steps + 3 tactile context steps -> returns reusable (basis, x9, tau9)."""
        basis = self.action_basis(observation, noise=None, hard_prefix=hard_prefix, prefix_mask=prefix_mask)
        b = basis.x6.shape[0]
        slow_tokens = self.tactile(slow_f6, slow_deform)
        x, tau = basis.x6, basis.tau6
        for _ in range(3):
            tau_vec = tau.expand(b)
            v_base = self._base_velocity(basis, x, tau_vec)
            h_ctx = self.context.hidden(
                self.base, x, tau_vec, basis.state, clone_cache(basis.handoff_cache), basis.handoff_mask, slow_tokens
            )
            x = clamp_prefix(x + basis.dt * (v_base + self.context.head(h_ctx)), hard_prefix, prefix_mask)
            tau = tau + basis.dt
        return basis, x, tau

    @torch.no_grad()
    def fast_refine_step(
        self,
        basis: ActionBasis,
        x9: torch.Tensor,
        tau9: torch.Tensor,
        fast_f6: torch.Tensor,
        fast_deform: torch.Tensor,
        hard_prefix: torch.Tensor | None = None,
        prefix_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run 1 fast tactile refinement step reusing cached (basis, x9, tau9) with live tactile input."""
        b = x9.shape[0]
        x9_c = clamp_prefix(x9, hard_prefix, prefix_mask)
        tau_vec = tau9.expand(b)
        fast_tokens = self.tactile(fast_f6, fast_deform)
        v_base = self._base_velocity(basis, x9_c, tau_vec)
        h_ref = self.refinement.hidden(
            self.base, x9_c, tau_vec, basis.state, clone_cache(basis.handoff_cache), basis.handoff_mask, fast_tokens
        )
        return clamp_prefix(x9_c + basis.dt * (v_base + self.refinement.head(h_ref)), hard_prefix, prefix_mask)

    @torch.no_grad()
    def sample_actions_base_only(
        self,
        observation,
        hard_prefix: torch.Tensor | None = None,
        prefix_mask: torch.Tensor | None = None,
        num_steps: int = 10,
    ) -> torch.Tensor:
        """Pure 10-step Euler flow matching using only the PurePI05 base VLA (with RTC prefix clamping)."""
        base_cache, base_pad, state = self._prefix_cache(observation)
        b = state.shape[0]
        noise = self.base.sample_noise((b, self.config.action_horizon, self.config.action_dim), state.device)
        dt = torch.tensor(-1.0 / float(num_steps), device=state.device, dtype=torch.float32)
        tau = torch.tensor(1.0, device=state.device, dtype=torch.float32)
        x = clamp_prefix(noise, hard_prefix, prefix_mask)
        for _ in range(num_steps):
            v = self.base.denoise_step(state, base_pad, base_cache, x, tau.expand(b))
            x = clamp_prefix(x + dt * v, hard_prefix, prefix_mask)
            tau = tau + dt
        return x

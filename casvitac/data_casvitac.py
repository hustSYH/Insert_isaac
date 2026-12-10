"""Dataset, quantile normalization, and tactile feature extraction for CasViTac (ReTacFlow) on insert_plug.

Reads the trimmed 30 Hz prepared HDF5 caches (`datasets/prepared_casvitac_30hz_v2_trim/`)
and provides exact official Pi05 + T3-Large + 6+3+1 MoT batching with zero val leakage.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

TASK_PROMPT = "Pick up the plug from the orange holder and insert it cleanly into the green target holder."
ACTION_HORIZON = 50
MODEL_ACTION_DIM = 32
PHYS_ACTION_DIM = 8
DELTA_JOINT_DIM = 7


def marker_delta_to_f6(marker_128: np.ndarray) -> np.ndarray:
    """Convert 64-marker 2D shear displacement (..., 128) into a 6D physical tactile summary.

    Features per finger: [mean_dx, mean_dy, mean_mag, max_mag, std_dx, std_dy].
    Captures lateral shear direction/magnitude, contact pressure proxy, and shear gradient,
    computed identically in offline training and live Isaac Sim + GelSight Mini evaluation.
    """
    arr = np.asarray(marker_128, dtype=np.float32)
    orig_shape = arr.shape[:-1]
    xy = arr.reshape(*orig_shape, 64, 2)
    dx = xy[..., 0]
    dy = xy[..., 1]
    mag = np.sqrt(dx * dx + dy * dy + 1e-8)
    f6 = np.stack(
        [
            dx.mean(axis=-1),
            dy.mean(axis=-1),
            mag.mean(axis=-1),
            mag.max(axis=-1),
            dx.std(axis=-1),
            dy.std(axis=-1),
        ],
        axis=-1,
    )
    return f6.astype(np.float32)


def extract_bilateral_f6(ml_128: np.ndarray, mr_128: np.ndarray) -> np.ndarray:
    """Return (..., 2, 6) bilateral tactile summary from left/right marker deltas."""
    fl = marker_delta_to_f6(ml_128)
    fr = marker_delta_to_f6(mr_128)
    return np.stack([fl, fr], axis=-2).astype(np.float32)


def quantile_normalize(value: np.ndarray, stats: dict[str, list[float]]) -> np.ndarray:
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)
    return ((np.asarray(value, dtype=np.float32) - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0).astype(np.float32)


def quantile_unnormalize(value: np.ndarray, stats: dict[str, list[float]]) -> np.ndarray:
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)
    return ((np.asarray(value, dtype=np.float32) + 1.0) * 0.5 * (q99 - q01 + 1e-6) + q01).astype(np.float32)


def to_delta_actions(actions_8: np.ndarray, anchor_qpos_8: np.ndarray) -> np.ndarray:
    """Convert absolute 8D targets into 7D chunk-relative joint deltas + 1D absolute gripper."""
    out = np.asarray(actions_8, dtype=np.float32).copy()
    anchor = np.asarray(anchor_qpos_8, dtype=np.float32)
    if out.ndim == 2:
        out[:, :DELTA_JOINT_DIM] -= anchor[:DELTA_JOINT_DIM][None, :]
    else:
        out[..., :DELTA_JOINT_DIM] -= anchor[..., None, :DELTA_JOINT_DIM]
    return out


def decode_delta_actions(pred_32: np.ndarray, anchor_qpos_8: np.ndarray, norm_stats: dict[str, Any]) -> np.ndarray:
    """Invert 32D normalized delta prediction back to 8D absolute joint targets."""
    act8 = quantile_unnormalize(np.asarray(pred_32, dtype=np.float32)[..., :PHYS_ACTION_DIM], norm_stats["actions"])
    anchor = np.asarray(anchor_qpos_8, dtype=np.float32)
    if act8.ndim == 2:
        act8[:, :DELTA_JOINT_DIM] += anchor[:DELTA_JOINT_DIM][None, :]
    else:
        act8[..., :DELTA_JOINT_DIM] += anchor[..., None, :DELTA_JOINT_DIM]
    return act8.astype(np.float32)


def pad_to_32(values_8: np.ndarray) -> np.ndarray:
    arr = np.asarray(values_8, dtype=np.float32)
    pad_width = [(0, 0)] * (arr.ndim - 1) + [(0, MODEL_ACTION_DIM - PHYS_ACTION_DIM)]
    return np.pad(arr, pad_width, mode="constant", constant_values=0.0).astype(np.float32)


def compute_casvitac_norm_stats(train_h5: Path, out_json: Path, horizon: int = ACTION_HORIZON) -> dict[str, Any]:
    """Compute train-only exact q01/q99 statistics for state (8D), delta-chunk actions (8D), and tactile (12D)."""
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    states_all: list[np.ndarray] = []
    deltas_all: list[np.ndarray] = []
    tactiles_all: list[np.ndarray] = []

    with h5py.File(train_h5, "r") as f:
        ep_keys = sorted(k for k in f.keys() if k.startswith("ep_"))
        for key in ep_keys:
            grp = f[key]
            qpos = np.asarray(grp["qpos"][:], dtype=np.float32)
            act = np.asarray(grp["action"][:], dtype=np.float32)
            ml = np.asarray(grp["tac_left_marker_delta"][:], dtype=np.float32)
            mr = np.asarray(grp["tac_right_marker_delta"][:], dtype=np.float32)
            f12 = extract_bilateral_f6(ml, mr).reshape(-1, 12)

            states_all.append(qpos)
            tactiles_all.append(f12)

            # Sample delta chunks every 2 frames to cover full horizon-50 delta distribution accurately
            t_len = len(qpos)
            for t in range(0, t_len, 2):
                ids = np.minimum(np.arange(t, t + horizon, dtype=np.int64), t_len - 1)
                d_chunk = to_delta_actions(act[ids], qpos[t])
                deltas_all.append(d_chunk)

    s_cat = np.concatenate(states_all, axis=0)
    a_cat = np.concatenate(deltas_all, axis=0)
    t_cat = np.concatenate(tactiles_all, axis=0)

    stats = {
        "schema": "casvitac_pi05_quantile_v1",
        "prompt": TASK_PROMPT,
        "action_horizon": horizon,
        "delta_joint_dim": DELTA_JOINT_DIM,
        "state": {
            "q01": np.quantile(s_cat, 0.01, axis=0).tolist(),
            "q99": np.quantile(s_cat, 0.99, axis=0).tolist(),
        },
        "actions": {
            "q01": np.quantile(a_cat, 0.01, axis=0).tolist(),
            "q99": np.quantile(a_cat, 0.99, axis=0).tolist(),
        },
        "tactile": {
            "q01": np.quantile(t_cat, 0.01, axis=0).tolist(),
            "q99": np.quantile(t_cat, 0.99, axis=0).tolist(),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def load_paligemma_tokenizer(tokenizer_path: str | Path, max_len: int = 200):
    import sentencepiece
    from openpi.models.tokenizer import PaligemmaTokenizer

    obj = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
    obj._max_len = max_len
    obj._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=Path(tokenizer_path).read_bytes())
    return obj


def encode_pi05_observation(
    head_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    state_8: np.ndarray,
    stats: dict[str, Any],
    prompt: str,
    tokenizer,
) -> dict[str, Any]:
    from openpi.shared import image_tools

    state_n = quantile_normalize(state_8, stats["state"])
    tokens, token_mask = tokenizer.tokenize(prompt, state_n)
    head_224 = image_tools.resize_with_pad(head_rgb, 224, 224).astype(np.float32) / 127.5 - 1.0
    wrist_224 = image_tools.resize_with_pad(wrist_rgb, 224, 224).astype(np.float32) / 127.5 - 1.0
    zeros_224 = np.zeros_like(head_224)
    return {
        "images": {
            "base_0_rgb": head_224,
            "left_wrist_0_rgb": wrist_224,
            "right_wrist_0_rgb": zeros_224,
        },
        "image_masks": {
            "base_0_rgb": True,
            "left_wrist_0_rgb": True,
            "right_wrist_0_rgb": False,
        },
        "state": pad_to_32(state_n),
        "tokenized_prompt": np.asarray(tokens, dtype=np.int64),
        "tokenized_prompt_mask": np.asarray(token_mask, dtype=np.bool_),
    }


def make_t3_preprocess(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


class CasViTacDataset(Dataset):
    """Unified dataset for both Stage-I PurePI05 base and Stage-I CasViTac 6+3+1 MoT."""

    def __init__(
        self,
        h5_path: str | Path,
        stats: dict[str, Any],
        tokenizer,
        *,
        horizon: int = ACTION_HORIZON,
        include_tactile: bool = False,
        delay_choices: tuple[int, ...] = (0, 4, 8, 12),
        aux_horizons: tuple[int, ...] = (4, 8, 12),
        sample_stride: int = 1,
        prompt: str = TASK_PROMPT,
        is_train: bool = True,
    ):
        self.h5_path = str(h5_path)
        self.stats = stats
        self.tokenizer = tokenizer
        self.horizon = int(horizon)
        self.include_tactile = bool(include_tactile)
        self.delay_choices = tuple(int(d) for d in delay_choices)
        self.aux_horizons = tuple(int(h) for h in aux_horizons)
        self.prompt = prompt
        self.is_train = bool(is_train)
        self.t3_prep = make_t3_preprocess() if include_tactile else None
        self._h5: h5py.File | None = None

        self.ep_names: list[str] = []
        self.ep_lens: list[int] = []
        self.indices: list[tuple[int, int]] = []
        with h5py.File(self.h5_path, "r") as f:
            for ep_i, key in enumerate(sorted(k for k in f.keys() if k.startswith("ep_"))):
                length = int(f[key]["qpos"].shape[0])
                self.ep_names.append(key)
                self.ep_lens.append(length)
                for t in range(0, length, max(1, int(sample_stride))):
                    self.indices.append((ep_i, t))

    def _get_h5(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_i, t = self.indices[idx]
        length = self.ep_lens[ep_i]
        grp = self._get_h5()[self.ep_names[ep_i]]

        qpos_all = np.asarray(grp["qpos"][:], dtype=np.float32)
        act_all = np.asarray(grp["action"][:], dtype=np.float32)
        anchor_qpos = qpos_all[t]

        raw_ids = np.arange(t, t + self.horizon, dtype=np.int64)
        valid_rows = raw_ids < length
        act_ids = np.minimum(raw_ids, length - 1)
        act_delta = to_delta_actions(act_all[act_ids], anchor_qpos)
        act_norm_32 = pad_to_32(quantile_normalize(act_delta, self.stats["actions"]))

        head_rgb = np.asarray(grp["head_rgb"][t], dtype=np.uint8)
        wrist_rgb = np.asarray(grp["wrist_rgb"][t], dtype=np.uint8)
        obs = encode_pi05_observation(head_rgb, wrist_rgb, anchor_qpos, self.stats, self.prompt, self.tokenizer)

        item: dict[str, Any] = {
            **obs,
            "actions": act_norm_32,
            "valid_rows": valid_rows.astype(np.bool_),
        }

        if self.include_tactile:
            ml_all = np.asarray(grp["tac_left_marker_delta"][:], dtype=np.float32)
            mr_all = np.asarray(grp["tac_right_marker_delta"][:], dtype=np.float32)
            f12_all = extract_bilateral_f6(ml_all, mr_all).reshape(length, 12)

            # Slow tactile at t (for 3-step context expert)
            slow_f6 = quantile_normalize(f12_all[t], self.stats["tactile"]).reshape(2, 6)
            slow_tl = self.t3_prep(Image.fromarray(np.asarray(grp["tac_left_rgb"][t], dtype=np.uint8)))
            slow_tr = self.t3_prep(Image.fromarray(np.asarray(grp["tac_right_rgb"][t], dtype=np.uint8)))
            slow_deform = torch.stack([slow_tl, slow_tr], dim=0).numpy()  # (2, 3, 224, 224)

            # Fast tactile at t + d (for 1-step refinement expert with delay augmentation)
            valid_delays = [d for d in self.delay_choices if t + d < length] or [0]
            if self.is_train:
                d = int(valid_delays[np.random.randint(len(valid_delays))])
            else:
                d = int(valid_delays[0])
            tf = min(t + d, length - 1)
            fast_f6 = quantile_normalize(f12_all[tf], self.stats["tactile"]).reshape(2, 6)
            if tf == t:
                fast_deform = slow_deform
            else:
                fast_tl = self.t3_prep(Image.fromarray(np.asarray(grp["tac_left_rgb"][tf], dtype=np.uint8)))
                fast_tr = self.t3_prep(Image.fromarray(np.asarray(grp["tac_right_rgb"][tf], dtype=np.uint8)))
                fast_deform = torch.stack([fast_tl, fast_tr], dim=0).numpy()

            # Future tactile auxiliary targets at t + (4, 8, 12)
            fut = np.zeros((len(self.aux_horizons), 12), dtype=np.float32)
            fut_valid = np.zeros((len(self.aux_horizons), 12), dtype=np.bool_)
            for k, h in enumerate(self.aux_horizons):
                if t + h < length:
                    fut[k] = quantile_normalize(f12_all[t + h], self.stats["tactile"])
                    fut_valid[k] = True

            item.update(
                slow_tactile_current=slow_f6,
                slow_tactile_deform=slow_deform,
                fast_tactile_current=fast_f6,
                fast_tactile_deform=fast_deform,
                tactile_future=fut,
                tactile_future_valid=fut_valid,
                tactile_delay=np.int64(d),
            )
        return item


def collate_casvitac(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate list of sample dicts into CPU tensors ready for non-blocking GPU transfer."""
    out: dict[str, Any] = {
        "images": {
            k: torch.as_tensor(np.stack([s["images"][k] for s in samples]), dtype=torch.float32)
            .permute(0, 3, 1, 2)
            .contiguous()
            for k in samples[0]["images"]
        },
        "image_masks": {
            k: torch.as_tensor([s["image_masks"][k] for s in samples], dtype=torch.bool)
            for k in samples[0]["image_masks"]
        },
        "state": torch.as_tensor(np.stack([s["state"] for s in samples]), dtype=torch.float32),
        "tokenized_prompt": torch.as_tensor(np.stack([s["tokenized_prompt"] for s in samples]), dtype=torch.long),
        "tokenized_prompt_mask": torch.as_tensor(
            np.stack([s["tokenized_prompt_mask"] for s in samples]), dtype=torch.bool
        ),
        "actions": torch.as_tensor(np.stack([s["actions"] for s in samples]), dtype=torch.float32),
        "valid_rows": torch.as_tensor(np.stack([s["valid_rows"] for s in samples]), dtype=torch.bool),
    }
    if "slow_tactile_current" in samples[0]:
        out["slow_tactile_current"] = torch.as_tensor(
            np.stack([s["slow_tactile_current"] for s in samples]), dtype=torch.float32
        )
        out["slow_tactile_deform"] = torch.as_tensor(
            np.stack([s["slow_tactile_deform"] for s in samples]), dtype=torch.float32
        )
        out["fast_tactile_current"] = torch.as_tensor(
            np.stack([s["fast_tactile_current"] for s in samples]), dtype=torch.float32
        )
        out["fast_tactile_deform"] = torch.as_tensor(
            np.stack([s["fast_tactile_deform"] for s in samples]), dtype=torch.float32
        )
        out["tactile_future"] = torch.as_tensor(np.stack([s["tactile_future"] for s in samples]), dtype=torch.float32)
        out["tactile_future_valid"] = torch.as_tensor(
            np.stack([s["tactile_future_valid"] for s in samples]), dtype=torch.bool
        )
        out["tactile_delay"] = torch.as_tensor([s["tactile_delay"] for s in samples], dtype=torch.long)
    return out


def batch_to_observation(batch: dict[str, Any], device: torch.device):
    from openpi.models.model import Observation

    return Observation(
        images={k: v.to(device, non_blocking=True) for k, v in batch["images"].items()},
        image_masks={k: v.to(device, non_blocking=True) for k, v in batch["image_masks"].items()},
        state=batch["state"].to(device, non_blocking=True),
        tokenized_prompt=batch["tokenized_prompt"].to(device, non_blocking=True),
        tokenized_prompt_mask=batch["tokenized_prompt_mask"].to(device, non_blocking=True),
    )

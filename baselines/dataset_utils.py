"""Unified 30 Hz dataset loader and normalization utilities for ACT, DP, and RDP.

Reads compact prepared HDF5 files produced by `prepare_dataset.py` (converted from
raw 60 Hz Isaac Sim + TacEx episodes with `stride=2`, strictly filtering `PASS`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def decode_jpeg_resize(raw_bytes: bytes | np.bytes_, size: int = 256) -> np.ndarray:
    buf = np.frombuffer(bytes(raw_bytes), dtype=np.uint8)
    # UniVTAC `data.py:img_to_stream` passes RGB tensors directly into `cv2.imencode('.jpg', img)`
    # without RGB->BGR conversion, so `cv2.imdecode` already returns TRUE RGB channel order!
    rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError("Failed to decode JPEG buffer from HDF5")
    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    return rgb


def preprocess_visual_uint8(img_hwc: np.ndarray) -> np.ndarray:
    """Convert HWC uint8 RGB -> CHW float32 ImageNet-normalized (for ResNet18 & DINOv3)."""
    chw = img_hwc.astype(np.float32).transpose(2, 0, 1) / 255.0
    return (chw - IMAGENET_MEAN) / IMAGENET_STD


def preprocess_tactile_uint8(img_hwc: np.ndarray) -> np.ndarray:
    """Convert HWC uint8 tactile RGB -> CHW float32 in [0, 1] (matches UniVTAC tactile_transform)."""
    return img_hwc.astype(np.float32).transpose(2, 0, 1) / 255.0


def extract_marker_delta(marker_arr: np.ndarray) -> np.ndarray:
    """Extract normalized 2D marker shear displacement relative to frame 0 baseline.

    Input shape: (T, 2, 64, 2) where index 0 is initial rest grid and index 1 is current.
    Returns shape: (T, 128) float32 displacement in pixels.
    """
    arr = np.asarray(marker_arr, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == 2:
        disp = arr[:, 1] - arr[:, 0]  # (T, 64, 2)
    else:
        disp = arr - arr[:1]
    return disp.reshape(arr.shape[0], -1)


class Normalizer:
    """Supports both [-1, 1] minmax (for DP/RDP) and zero-mean/unit-std (for ACT)."""

    def __init__(self, stats: dict[str, Any]):
        self.stats = stats
        self.qpos_mean = np.asarray(stats["qpos_mean"], dtype=np.float32)
        self.qpos_std = np.maximum(np.asarray(stats["qpos_std"], dtype=np.float32), 1e-4)
        self.qpos_min = np.asarray(stats["qpos_min"], dtype=np.float32)
        self.qpos_max = np.asarray(stats["qpos_max"], dtype=np.float32)

        self.act_mean = np.asarray(stats["action_mean"], dtype=np.float32)
        self.act_std = np.maximum(np.asarray(stats["action_std"], dtype=np.float32), 1e-4)
        self.act_min = np.asarray(stats["action_min"], dtype=np.float32)
        self.act_max = np.asarray(stats["action_max"], dtype=np.float32)

        self.marker_std = max(float(stats.get("marker_std", 1.0)), 1e-3)

    @classmethod
    def from_json(cls, path: str | Path) -> "Normalizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def norm_qpos_minmax(self, x: np.ndarray) -> np.ndarray:
        span = np.maximum(self.qpos_max - self.qpos_min, 1e-4)
        return np.clip(2.0 * (x - self.qpos_min) / span - 1.0, -1.5, 1.5).astype(np.float32)

    def norm_action_minmax(self, x: np.ndarray) -> np.ndarray:
        span = np.maximum(self.act_max - self.act_min, 1e-4)
        return np.clip(2.0 * (x - self.act_min) / span - 1.0, -1.5, 1.5).astype(np.float32)

    def unnorm_action_minmax(self, y: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if isinstance(y, torch.Tensor):
            amin = torch.as_tensor(self.act_min, device=y.device, dtype=y.dtype)
            amax = torch.as_tensor(self.act_max, device=y.device, dtype=y.dtype)
            span = torch.clamp(amax - amin, min=1e-4)
            return (y + 1.0) * 0.5 * span + amin
        span = np.maximum(self.act_max - self.act_min, 1e-4)
        return ((y + 1.0) * 0.5 * span + self.act_min).astype(np.float32)

    def norm_qpos_zscore(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.qpos_mean) / self.qpos_std).astype(np.float32)

    def norm_action_zscore(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.act_mean) / self.act_std).astype(np.float32)

    def unnorm_action_zscore(self, y: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if isinstance(y, torch.Tensor):
            mean = torch.as_tensor(self.act_mean, device=y.device, dtype=y.dtype)
            std = torch.as_tensor(self.act_std, device=y.device, dtype=y.dtype)
            return y * std + mean
        return (y * self.act_std + self.act_mean).astype(np.float32)

    def norm_marker(self, m: np.ndarray) -> np.ndarray:
        return np.clip(m / self.marker_std, -5.0, 5.0).astype(np.float32)


class InsertPlugSequenceDataset(Dataset):
    """Fast chunked sequence dataset for DP, RDP, and ACT over prepared 30 Hz HDF5.

    Loads compact RAM-friendly arrays (optional `preload_images=False` keeps memory low
    while reading contiguous JPEG/uint8 frames cleanly from a single HDF5 per worker).
    """

    def __init__(
        self,
        h5_path: str | Path,
        norm_stats_path: str | Path,
        obs_horizon: int = 2,
        pred_horizon: int = 32,
        norm_mode: str = "minmax",
        use_tactile: bool = True,
        return_future_tactile: bool = False,
        sample_stride: int = 1,
    ):
        self.h5_path = str(h5_path)
        self.normalizer = Normalizer.from_json(norm_stats_path)
        self.obs_horizon = int(obs_horizon)
        self.pred_horizon = int(pred_horizon)
        self.norm_mode = norm_mode
        self.use_tactile = bool(use_tactile)
        self.return_future_tactile = bool(return_future_tactile)
        self._h5: h5py.File | None = None

        self.ep_names: list[str] = []
        self.ep_lens: list[int] = []
        self.indices: list[tuple[int, int]] = []

        with h5py.File(self.h5_path, "r") as f:
            ep_keys = sorted(k for k in f.keys() if k.startswith("ep_"))
            for ep_idx, key in enumerate(ep_keys):
                length = int(f[key]["qpos"].shape[0])
                self.ep_names.append(key)
                self.ep_lens.append(length)
                for t in range(0, length, max(1, int(sample_stride))):
                    self.indices.append((ep_idx, t))

    def _get_h5(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __len__(self) -> int:
        return len(self.indices)

    def _clamp_indices(self, start: int, count: int, length: int) -> np.ndarray:
        return np.clip(np.arange(start, start + count, dtype=np.int64), 0, length - 1)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, t = self.indices[idx]
        ep_name = self.ep_names[ep_idx]
        length = self.ep_lens[ep_idx]
        grp = self._get_h5()[ep_name]

        obs_ids = self._clamp_indices(t - self.obs_horizon + 1, self.obs_horizon, length)
        act_ids = self._clamp_indices(t, self.pred_horizon, length)

        qpos_raw = np.asarray(grp["qpos"][:], dtype=np.float32)
        act_raw = np.asarray(grp["action"][:], dtype=np.float32)

        qpos_obs = qpos_raw[obs_ids]
        act_seq = act_raw[act_ids]
        is_pad = (np.arange(t, t + self.pred_horizon) >= length).astype(np.bool_)

        if self.norm_mode == "minmax":
            qpos_obs_n = self.normalizer.norm_qpos_minmax(qpos_obs)
            act_seq_n = self.normalizer.norm_action_minmax(act_seq)
        else:
            qpos_obs_n = self.normalizer.norm_qpos_zscore(qpos_obs)
            act_seq_n = self.normalizer.norm_action_zscore(act_seq)

        head_frames = np.stack([preprocess_visual_uint8(grp["head_rgb"][i]) for i in obs_ids], axis=0)
        wrist_frames = np.stack([preprocess_visual_uint8(grp["wrist_rgb"][i]) for i in obs_ids], axis=0)

        out: dict[str, torch.Tensor] = {
            "head_rgb": torch.from_numpy(head_frames),
            "wrist_rgb": torch.from_numpy(wrist_frames),
            "qpos": torch.from_numpy(qpos_obs_n),
            "action": torch.from_numpy(act_seq_n),
            "is_pad": torch.from_numpy(is_pad),
        }

        if self.use_tactile or self.return_future_tactile:
            ml_all = np.asarray(grp["tac_left_marker_delta"][:], dtype=np.float32)
            mr_all = np.asarray(grp["tac_right_marker_delta"][:], dtype=np.float32)

        if self.use_tactile:
            tac_l = np.stack([preprocess_tactile_uint8(grp["tac_left_rgb"][int(i)]) for i in obs_ids], axis=0)
            tac_r = np.stack([preprocess_tactile_uint8(grp["tac_right_rgb"][int(i)]) for i in obs_ids], axis=0)
            ml = self.normalizer.norm_marker(ml_all[obs_ids])
            mr = self.normalizer.norm_marker(mr_all[obs_ids])
            out["tac_left_rgb"] = torch.from_numpy(tac_l)
            out["tac_right_rgb"] = torch.from_numpy(tac_r)
            out["tac_marker"] = torch.from_numpy(np.concatenate([ml, mr], axis=-1))  # (To, 256)

        if self.return_future_tactile:
            # Used by RDP Stage-2 fast reactive decoder across the action chunk
            qpos_fut = qpos_raw[act_ids]
            qpos_fut_n = (
                self.normalizer.norm_qpos_minmax(qpos_fut)
                if self.norm_mode == "minmax"
                else self.normalizer.norm_qpos_zscore(qpos_fut)
            )
            ml_f = self.normalizer.norm_marker(ml_all[act_ids])
            mr_f = self.normalizer.norm_marker(mr_all[act_ids])
            out["qpos_future"] = torch.from_numpy(qpos_fut_n)
            out["tac_marker_future"] = torch.from_numpy(np.concatenate([ml_f, mr_f], axis=-1))  # (Tp, 256)

        return out

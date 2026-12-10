"""Convert raw 60 Hz Isaac Sim + TacEx episodes into compact 30 Hz training caches.

Reads ONLY `status == "PASS"` episodes from `<dataset_root>/<train_split>` and
`<dataset_root>/<val_split>`, downsamples by `stride=2` (60 Hz -> 30 Hz), decodes
and resizes RGB images once to 256x256 uint8, extracts 64-marker shear displacements,
and writes:
  <out_dir>/train_episodes.h5
  <out_dir>/val_episodes.h5
  <out_dir>/norm_stats.json     (computed strictly on TRAIN split, zero val leakage)
  <out_dir>/dataset_manifest.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from dataset_utils import decode_jpeg_resize, extract_marker_delta


def _discover_pass_episodes(split_dir: Path, max_episodes: int | None = None) -> list[tuple[int, Path, dict]]:
    found: list[tuple[int, Path, dict]] = []
    for ep_dir in sorted(split_dir.glob("ep_*")):
        res_p = ep_dir / "result.json"
        if not res_p.exists():
            continue
        res = json.loads(res_p.read_text(encoding="utf-8"))
        if res.get("status") != "PASS" or res.get("success") is not True:
            continue
        idx = int(ep_dir.name.split("_")[-1])
        h5_p = ep_dir / f"ep_{idx:04d}.hdf5"
        if not h5_p.exists():
            cands = sorted((ep_dir / "hdf5").glob("*.hdf5"))
            if cands:
                h5_p = cands[0]
        if not h5_p.exists() or h5_p.stat().st_size < 1_000_000:
            continue
        found.append((idx, h5_p, res))
    if max_episodes is not None:
        found = found[:max_episodes]
    return found


def _trim_idle_indices(
    qpos_8: np.ndarray,
    action_8: np.ndarray,
    max_idle: int = 1,
    arm_tol: float = 1.5e-3,
    grip_tol: float = 3.0e-4,
    keep_tail: int = 3,
) -> np.ndarray:
    """Remove redundant scripted delay/wait plateaus to prevent BC stationary deadlock.

    Keeps every frame where either the arm, gripper, or commanded target changes,
    and caps purely stationary plateaus (where both state and command are frozen)
    to at most `max_idle` frames, plus the final `keep_tail` terminal frames.
    """
    t_len = len(qpos_8)
    if t_len <= keep_tail + 2 or max_idle < 0:
        return np.arange(t_len, dtype=np.int64)
    keep = [0]
    idle_run = 0
    for i in range(1, t_len):
        if i >= t_len - keep_tail:
            keep.append(i)
            continue
        prev = keep[-1]
        dq_arm = float(np.linalg.norm(qpos_8[i, :7] - qpos_8[prev, :7]))
        dq_grip = float(abs(qpos_8[i, 7] - qpos_8[prev, 7]))
        da_arm = float(np.linalg.norm(action_8[i, :7] - action_8[prev, :7]))
        da_grip = float(abs(action_8[i, 7] - action_8[prev, 7]))
        is_idle = (
            dq_arm < arm_tol
            and dq_grip < grip_tol
            and da_arm < arm_tol
            and da_grip < grip_tol
        )
        if is_idle:
            idle_run += 1
            if idle_run <= max_idle:
                keep.append(i)
        else:
            idle_run = 0
            keep.append(i)
    return np.asarray(keep, dtype=np.int64)


def _convert_split(
    episodes: list[tuple[int, Path, dict]],
    out_h5: Path,
    stride: int = 2,
    img_size: int = 256,
    max_idle: int = 1,
) -> dict:
    qpos_all: list[np.ndarray] = []
    act_all: list[np.ndarray] = []
    marker_all: list[np.ndarray] = []
    ep_lengths: list[int] = []
    ep_records: list[dict] = []

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as fout:
        for out_i, (src_idx, src_h5, res) in enumerate(episodes):
            with h5py.File(src_h5, "r") as fin:
                qpos_9 = np.asarray(fin["embodiment/joint"][::stride], dtype=np.float32)
                qpos_8 = qpos_9[:, :8]
                action_8 = np.asarray(fin["command/absolute_joint_target"][::stride], dtype=np.float32)
                t_len = min(qpos_8.shape[0], action_8.shape[0])
                qpos_8 = qpos_8[:t_len]
                action_8 = action_8[:t_len]
                keep_idx = _trim_idle_indices(qpos_8, action_8, max_idle=max_idle)
                qpos_8 = qpos_8[keep_idx]
                action_8 = action_8[keep_idx]

                head_raw = fin["observation/head/rgb"][::stride][:t_len][keep_idx]
                wrist_raw = fin["observation/wrist/rgb"][::stride][:t_len][keep_idx]
                tac_l_raw = fin["tactile/left_tactile/rgb_marker"][::stride][:t_len][keep_idx]
                tac_r_raw = fin["tactile/right_tactile/rgb_marker"][::stride][:t_len][keep_idx]

                head_rgb = np.stack([decode_jpeg_resize(b, img_size) for b in head_raw], axis=0)
                wrist_rgb = np.stack([decode_jpeg_resize(b, img_size) for b in wrist_raw], axis=0)
                tac_l_rgb = np.stack([decode_jpeg_resize(b, img_size) for b in tac_l_raw], axis=0)
                tac_r_rgb = np.stack([decode_jpeg_resize(b, img_size) for b in tac_r_raw], axis=0)

                ml_disp = extract_marker_delta(fin["tactile/left_tactile/marker"][::stride][:t_len])[keep_idx]
                mr_disp = extract_marker_delta(fin["tactile/right_tactile/marker"][::stride][:t_len])[keep_idx]
                t_len = len(keep_idx)

            grp = fout.create_group(f"ep_{out_i:04d}")
            grp.attrs["source_index"] = int(src_idx)
            grp.attrs["source_split"] = str(res.get("split", ""))
            grp.create_dataset("qpos", data=qpos_8, dtype=np.float32)
            grp.create_dataset("action", data=action_8, dtype=np.float32)
            grp.create_dataset("head_rgb", data=head_rgb, dtype=np.uint8, chunks=(1, img_size, img_size, 3))
            grp.create_dataset("wrist_rgb", data=wrist_rgb, dtype=np.uint8, chunks=(1, img_size, img_size, 3))
            grp.create_dataset("tac_left_rgb", data=tac_l_rgb, dtype=np.uint8, chunks=(1, img_size, img_size, 3))
            grp.create_dataset("tac_right_rgb", data=tac_r_rgb, dtype=np.uint8, chunks=(1, img_size, img_size, 3))
            grp.create_dataset("tac_left_marker_delta", data=ml_disp, dtype=np.float32)
            grp.create_dataset("tac_right_marker_delta", data=mr_disp, dtype=np.float32)

            qpos_all.append(qpos_8)
            act_all.append(action_8)
            marker_all.append(np.concatenate([ml_disp, mr_disp], axis=-1))
            ep_lengths.append(t_len)
            ep_records.append(
                {
                    "out_index": out_i,
                    "source_index": src_idx,
                    "frames": t_len,
                    "radial_error_mm": res.get("metrics", {}).get("radial_error_mm"),
                }
            )
            if (out_i + 1) % 10 == 0 or (out_i + 1) == len(episodes):
                print(f"  converted {out_i + 1}/{len(episodes)} -> {out_h5.name}", flush=True)

    q_cat = np.concatenate(qpos_all, axis=0)
    a_cat = np.concatenate(act_all, axis=0)
    m_cat = np.concatenate(marker_all, axis=0)
    return {
        "num_episodes": len(episodes),
        "total_frames": int(sum(ep_lengths)),
        "min_len": int(min(ep_lengths)),
        "max_len": int(max(ep_lengths)),
        "mean_len": float(np.mean(ep_lengths)),
        "episodes": ep_records,
        "stats": {
            "qpos_mean": q_cat.mean(axis=0).tolist(),
            "qpos_std": q_cat.std(axis=0).tolist(),
            "qpos_min": q_cat.min(axis=0).tolist(),
            "qpos_max": q_cat.max(axis=0).tolist(),
            "action_mean": a_cat.mean(axis=0).tolist(),
            "action_std": a_cat.std(axis=0).tolist(),
            "action_min": a_cat.min(axis=0).tolist(),
            "action_max": a_cat.max(axis=0).tolist(),
            "marker_std": float(m_cat.std()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--train-split", type=str, default="baseline_train_id")
    parser.add_argument("--val-split", type=str, default="val_id")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--max-idle", type=int, default=1, help="Max consecutive stationary delay frames to keep (<0 disables trimming)")
    parser.add_argument("--extra-train-split", type=str, default=None, help="Optional extra split (e.g. casvitac_train_id 100..199)")
    args = parser.parse_args()

    train_eps = _discover_pass_episodes(args.dataset_root / args.train_split)
    if args.extra_train_split:
        extra_eps = _discover_pass_episodes(args.dataset_root / args.extra_train_split)
        seen = {idx for idx, _, _ in train_eps}
        train_eps.extend([(idx, p, r) for idx, p, r in extra_eps if idx not in seen])
    val_eps = _discover_pass_episodes(args.dataset_root / args.val_split)

    if len(train_eps) == 0:
        raise RuntimeError(f"No PASS episodes found in {args.dataset_root / args.train_split}")
    if len(val_eps) == 0:
        raise RuntimeError(f"No PASS episodes found in {args.dataset_root / args.val_split}")

    print(f"Preparing dataset: train={len(train_eps)} eps, val={len(val_eps)} eps, stride={args.stride} (30 Hz), max_idle={args.max_idle}", flush=True)
    train_meta = _convert_split(train_eps, args.out_dir / "train_episodes.h5", stride=args.stride, img_size=args.img_size, max_idle=args.max_idle)
    val_meta = _convert_split(val_eps, args.out_dir / "val_episodes.h5", stride=args.stride, img_size=args.img_size, max_idle=args.max_idle)

    norm_stats = train_meta.pop("stats")
    val_meta.pop("stats")
    (args.out_dir / "norm_stats.json").write_text(json.dumps(norm_stats, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema": "insert_plug_prepared_30hz_v1",
        "stride": args.stride,
        "control_hz": 60.0 / args.stride,
        "img_size": args.img_size,
        "train": train_meta,
        "val": val_meta,
    }
    (args.out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"DONE prepared dataset at {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

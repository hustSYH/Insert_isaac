"""Unified 45-episode closed-loop Isaac Sim + TacEx evaluator for ACT, DP (ResNet/DINOv3), and RDP.

Maps eval_index in [0..44] deterministically to:
  0..14  -> eval_id[0..14]
  15..29 -> eval_ood_interp[0..14]
  30..44 -> eval_ood_extrap[0..14]

Runs real 120 Hz UIPC + GelSight Mini closed-loop control at 30 Hz (4 physics sub-steps
per control action with smooth linear joint-target interpolation), records the 4-stage
diagnostic funnel (Grasp -> Extract -> Enter-Bore -> Seated), and writes JSON metrics.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import cv2
import numpy as np
import torch

from act_policy_standalone import ACTPolicy
from dataset_utils import Normalizer, extract_marker_delta, preprocess_tactile_uint8, preprocess_visual_uint8
from diffusion_policy import VisuoTactileDiffusionPolicy
from rdp_policy import ReactiveDiffusionPolicy


def renderer_gpu() -> int:
    allocated = os.environ.get("SLURM_JOB_GPUS", os.environ.get("CUDA_VISIBLE_DEVICES", "0")).split(",")[0]
    if allocated.isdigit():
        return int(allocated)
    listing = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,index", "--format=csv,noheader"], text=True)
    for line in listing.splitlines():
        uuid, index = map(str.strip, line.split(","))
        if uuid.startswith(allocated):
            return int(index)
    raise ValueError(f"Cannot map Slurm GPU {allocated} to Vulkan")


def eval_index_to_split_seed(eval_index: int, per_split: int = 15) -> tuple[str, int]:
    splits = ("eval_id", "eval_ood_interp", "eval_ood_extrap")
    bucket = eval_index // per_split
    seed = eval_index % per_split
    if bucket < 0 or bucket >= len(splits):
        raise ValueError(f"eval_index={eval_index} out of range for per_split={per_split}")
    return splits[bucket], seed


def _resize_rgb(t: torch.Tensor, size: int = 256) -> np.ndarray:
    arr = t.detach().cpu().numpy()[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
    if arr.shape[0] != size or arr.shape[1] != size:
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_LINEAR)
    return arr


class PolicyRunner:
    """Unified inference wrapper for ACT, DP (ResNet18 / DINOv3), and RDP."""

    def __init__(self, ckpt_dir: Path, device: torch.device, ckpt_name: str = "best.pt", ddim_steps: int = 16):
        self.ckpt_dir = ckpt_dir
        self.device = device
        self.ddim_steps = ddim_steps
        self.cfg = json.loads((ckpt_dir / "train_config.json").read_text(encoding="utf-8"))
        self.normalizer = Normalizer.from_json(ckpt_dir / "norm_stats.json")
        self.policy_type = str(self.cfg["policy_type"])
        ckpt = torch.load(str(ckpt_dir / ckpt_name), map_location="cpu", weights_only=False)

        if self.policy_type == "act":
            self.obs_horizon = 1
            self.chunk_size = int(self.cfg["chunk_size"])
            self.temporal_agg = bool(self.cfg.get("temporal_agg", True))
            self.agg_k = float(self.cfg.get("temporal_agg_k", 0.01))
            self.model = ACTPolicy(
                state_dim=8,
                action_dim=8,
                chunk_size=self.chunk_size,
                use_tactile=bool(self.cfg.get("use_tactile", True)),
            ).to(device)
            self.model.load_state_dict(ckpt["model"], strict=True)
        elif self.policy_type == "dp":
            self.obs_horizon = int(self.cfg["obs_horizon"])
            self.pred_horizon = int(self.cfg["pred_horizon"])
            self.action_horizon = int(self.cfg.get("action_horizon", 8))
            self.model = VisuoTactileDiffusionPolicy(
                visual_backbone=str(self.cfg["visual_backbone"]),
                dinov3_freeze=str(self.cfg.get("dinov3_freeze", "frozen")),
                use_tactile=bool(self.cfg.get("use_tactile", True)),
                obs_horizon=self.obs_horizon,
                pred_horizon=self.pred_horizon,
            ).to(device)
            sd = ckpt.get("ema", ckpt["model"])
            self.model.load_state_dict(sd, strict=True)
        elif self.policy_type == "rdp":
            self.obs_horizon = int(self.cfg["obs_horizon"])
            self.pred_horizon = int(self.cfg["pred_horizon"])
            self.action_horizon = int(self.cfg.get("action_horizon", 8))
            self.model = ReactiveDiffusionPolicy(
                obs_horizon=self.obs_horizon,
                pred_horizon=self.pred_horizon,
            ).to(device)
            sd = ckpt.get("ema", ckpt["model"])
            self.model.load_state_dict(sd, strict=True)
        else:
            raise ValueError(f"Unsupported policy_type: {self.policy_type}")

        self.model.eval()
        self.reset()

    def reset(self) -> None:
        self.obs_buf: deque[dict[str, np.ndarray]] = deque(maxlen=self.obs_horizon)
        self.act_queue: deque[np.ndarray] = deque()
        self.rdp_latent_buf: deque[tuple[torch.Tensor, torch.Tensor]] = deque()
        self.act_history: dict[int, list[np.ndarray]] = {}
        self.step_idx = 0
        self.marker_init_l: np.ndarray | None = None
        self.marker_init_r: np.ndarray | None = None

    def _extract_step_obs(self, raw_obs: dict) -> dict[str, np.ndarray]:
        head = preprocess_visual_uint8(_resize_rgb(raw_obs["observation"]["head"]["rgb"], 256))
        wrist = preprocess_visual_uint8(_resize_rgb(raw_obs["observation"]["wrist"]["rgb"], 256))
        qpos = raw_obs["embodiment"]["joint"].detach().cpu().numpy().astype(np.float32)[:8]
        qpos_n = (
            self.normalizer.norm_qpos_zscore(qpos)
            if self.policy_type == "act"
            else self.normalizer.norm_qpos_minmax(qpos)
        )

        tl_entry = raw_obs["tactile"]["left_tactile"]
        tr_entry = raw_obs["tactile"]["right_tactile"]
        tl_key = "rgb_marker" if "rgb_marker" in tl_entry else "rgb"
        tr_key = "rgb_marker" if "rgb_marker" in tr_entry else "rgb"
        tac_l = preprocess_tactile_uint8(_resize_rgb(tl_entry[tl_key], 256))
        tac_r = preprocess_tactile_uint8(_resize_rgb(tr_entry[tr_key], 256))

        ml_raw = tl_entry["marker"].detach().cpu().numpy().astype(np.float32)[None, ...]
        mr_raw = tr_entry["marker"].detach().cpu().numpy().astype(np.float32)[None, ...]
        ml = extract_marker_delta(ml_raw)[0]
        mr = extract_marker_delta(mr_raw)[0]
        marker_n = self.normalizer.norm_marker(np.concatenate([ml, mr], axis=-1))

        return {
            "head_rgb": head,
            "wrist_rgb": wrist,
            "tac_left_rgb": tac_l,
            "tac_right_rgb": tac_r,
            "qpos": qpos_n,
            "tac_marker": marker_n,
        }

    def _make_batch(self) -> dict[str, torch.Tensor]:
        items = list(self.obs_buf)
        while len(items) < self.obs_horizon:
            items.insert(0, items[0])
        batch = {}
        for k in items[0].keys():
            arr = np.stack([it[k] for it in items], axis=0)[None, ...]  # (1, To, ...)
            batch[k] = torch.from_numpy(arr).to(self.device)
        return batch

    @torch.no_grad()
    def act(self, raw_obs: dict) -> np.ndarray:
        step_obs = self._extract_step_obs(raw_obs)
        self.obs_buf.append(step_obs)
        t = self.step_idx
        self.step_idx += 1

        if self.policy_type == "act":
            if self.temporal_agg or len(self.act_queue) == 0:
                batch = self._make_batch()
                pred_n, _, _ = self.model(batch)
                pred = self.normalizer.unnorm_action_zscore(pred_n[0].cpu().numpy())  # (chunk, 8)
                if self.temporal_agg:
                    for k in range(self.chunk_size):
                        self.act_history.setdefault(t + k, []).append(pred[k])
                    preds_t = np.stack(self.act_history.pop(t), axis=0)  # (M, 8)
                    weights = np.exp(-self.agg_k * np.arange(len(preds_t), dtype=np.float32))
                    weights /= weights.sum()
                    return (preds_t * weights[:, None]).sum(axis=0).astype(np.float32)
                for k in range(min(10, self.chunk_size)):
                    self.act_queue.append(pred[k])
            return self.act_queue.popleft()

        if self.policy_type == "dp":
            if len(self.act_queue) == 0:
                batch = self._make_batch()
                pred_n = self.model.predict_action(batch, num_inference_steps=self.ddim_steps)
                pred = self.normalizer.unnorm_action_minmax(pred_n[0].cpu().numpy())
                for k in range(self.action_horizon):
                    self.act_queue.append(pred[k])
            return self.act_queue.popleft()

        # RDP: slow latent diffusion every `action_horizon` steps + fast 30 Hz tactile reactive decoder every step
        if len(self.rdp_latent_buf) == 0:
            batch = self._make_batch()
            z_up, a_base = self.model.sample_slow_latent(batch, num_inference_steps=self.ddim_steps)
            for k in range(self.action_horizon):
                self.rdp_latent_buf.append((a_base[:, k], z_up[:, k]))
        a_base_t, z_up_t = self.rdp_latent_buf.popleft()
        qpos_t = torch.from_numpy(step_obs["qpos"][None, :]).to(self.device)
        marker_t = torch.from_numpy(step_obs["tac_marker"][None, :]).to(self.device)
        a_react_n = self.model.decode_fast_step(a_base_t, z_up_t, qpos_t, marker_t)
        return self.normalizer.unnorm_action_minmax(a_react_n[0].cpu().numpy()).astype(np.float32)


def main() -> None:
    sys.path.insert(0, str(Path.cwd()))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--splits-manifest", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--ckpt-name", type=str, default="best.pt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eval-index", type=int, required=True)
    parser.add_argument("--per-split", type=int, default=15)
    parser.add_argument("--max-control-steps", type=int, default=540, help="540 steps at 30 Hz = 18.0 s")
    parser.add_argument("--physics-substeps", type=int, default=4, help="120 Hz / 30 Hz = 4")
    parser.add_argument("--ddim-steps", type=int, default=16)
    parser.add_argument(
        "--gripper-close-snap",
        type=float,
        default=0.0076,
        help="Low-level kinematic gripper compliance target (m) when policy commands closed grasp (<0.013 m); <=0 disables",
    )
    parser.add_argument("--force", action="store_true")
    args, unknown = parser.parse_known_args()

    split, seed = eval_index_to_split_seed(args.eval_index, per_split=args.per_split)
    ep_dir = args.out_dir / f"ep_{args.eval_index:02d}_{split}_s{seed:02d}"
    result_path = ep_dir / "result.json"

    if not args.force and result_path.exists():
        try:
            prev = json.loads(result_path.read_text(encoding="utf-8"))
            if prev.get("status") in ("PASS", "TASK_FAIL"):
                print(f"SKIP_ALREADY_EVAL eval_index={args.eval_index} status={prev['status']}", flush=True)
                return
        except Exception:
            pass

    if ep_dir.exists():
        shutil.rmtree(ep_dir)
    ep_dir.mkdir(parents=True, exist_ok=True)

    from layouts import sample_layout

    scene_cfg = json.loads(args.scene.read_text(encoding="utf-8"))
    layout = sample_layout(scene_cfg, split=split, seed=seed, splits_manifest=args.splits_manifest)
    (ep_dir / "layout.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")

    save_media = (seed == 0)

    from isaaclab.app import AppLauncher

    app_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(app_parser)
    app_args = app_parser.parse_args(unknown)
    app_args.enable_cameras = True
    app_args.headless = True
    app_args.livestream = 0
    app_args.num_envs = 1
    app_args.kit_args += f" --/renderer/activeGpu={renderer_gpu()} --/renderer/multiGpu/enabled=false"

    app = AppLauncher(app_args, multi_gpu=False)
    task = None
    result = {
        "status": "RUNNING",
        "eval_index": args.eval_index,
        "split": split,
        "seed": seed,
        "ckpt_dir": str(args.ckpt_dir),
        "layout": layout,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "success": False,
        "strict_success_0p5mm": False,
        "funnel": {"grasped": False, "extracted": False, "entered_bore": False, "seated": False},
    }
    try:
        from insert_plug_task import InsertPlugTask, make_config

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        runner = PolicyRunner(args.ckpt_dir, device=device, ckpt_name=args.ckpt_name, ddim_steps=args.ddim_steps)

        cfg = make_config(scene_cfg, args.assets, ep_dir, layout=layout, enable_video=save_media)
        task = InsertPlugTask(cfg, mode="eval")
        task.keyframe_dir = (ep_dir / "keyframes") if save_media else None
        task.reset(seed=int(layout.get("seed", seed)), instructions=[scene_cfg["instruction"]])
        task.phase = "policy_eval"
        if save_media:
            task.save_keyframe("00_initial")

        prev_target = task._robot_manager.robot.data.joint_pos[0, torch.cat((task._robot_manager._arm_ids, task._robot_manager._gripper_ids[:1]))].detach().cpu().numpy().astype(np.float32)
        success_streak = 0
        funnel = {"grasped": False, "extracted": False, "entered_bore": False, "seated": False}
        min_r_err_mm = float("inf")
        max_bolt_z_m = 0.0

        for step in range(args.max_control_steps):
            obs = task._get_observations()
            action = runner.act(obs)
            action[7] = float(np.clip(action[7], 0.0, 0.039))
            if args.gripper_close_snap > 0.0 and action[7] < 0.013:
                action[7] = min(action[7], float(args.gripper_close_snap))

            for sub in range(1, args.physics_substeps + 1):
                alpha = sub / float(args.physics_substeps)
                interp = prev_target * (1.0 - alpha) + action * alpha
                arm_t = torch.as_tensor(interp[:7], device=task.device, dtype=torch.float32)
                grip_t = torch.as_tensor([interp[7], interp[7]], device=task.device, dtype=torch.float32)
                task._robot_manager.set_arm(arm_t, force=True)
                task._robot_manager.set_gripper(grip_t, force=True)
                # Render cameras & tactile sensors once per 30 Hz control tick (on the final 120 Hz substep)
                task.in_pre_move = (sub < args.physics_substeps)
                task._step(is_save=False)
            task.in_pre_move = False

            prev_target = action
            m = task.compute_metrics()
            r_err = float(m["radial_error_mm"])
            bolt_z = float(m["bolt_tip_xyz"][2])
            min_r_err_mm = min(min_r_err_mm, r_err)
            max_bolt_z_m = max(max_bolt_z_m, bolt_z)

            l_tac = float(task.tactile_stats["left_tactile"]["max_rgb_diff"])
            r_tac = float(task.tactile_stats["right_tactile"]["max_rgb_diff"])
            if (l_tac >= 1.5 and r_tac >= 1.5 and float(m["gripper_qpos_m"]) < 0.015):
                funnel["grasped"] = True
            if bolt_z >= float(scene_cfg["holder"]["rim_z_m"]) + 0.005:
                funnel["extracted"] = True
            if r_err < 3.0 and bolt_z < float(scene_cfg["holder"]["rim_z_m"]) - 0.005:
                funnel["entered_bore"] = True
            if m["success"]:
                funnel["seated"] = True
                success_streak += 1
                if success_streak >= 15:
                    break
            else:
                success_streak = 0

        if save_media:
            task.save_keyframe("05_final")

        final_m = task.compute_metrics()
        result.update(
            status="PASS" if final_m["success"] else "TASK_FAIL",
            policy_type=runner.policy_type,
            visual_backbone=runner.cfg.get("visual_backbone", "resnet18"),
            success=bool(final_m["success"]),
            strict_success_0p5mm=bool(final_m["strict_success_0p5mm"]),
            control_steps=step + 1,
            physics_seconds=float(task.elapsed()),
            funnel=funnel,
            min_radial_error_mm=min_r_err_mm,
            max_bolt_z_m=max_bolt_z_m,
            metrics=final_m,
            tactile_stats=task.tactile_stats,
        )
    except Exception:
        result["status"] = "ERROR"
        result["error"] = traceback.format_exc()
        (ep_dir / "error.txt").write_text(result["error"], encoding="utf-8")
        print(result["error"], file=sys.stderr, flush=True)
    finally:
        if task is not None:
            try:
                task.clean_cache(result="PASS" if result.get("success") else "FAIL")
            except Exception:
                pass
            scene_tmp = ep_dir / "scene"
            if scene_tmp.exists():
                shutil.rmtree(scene_tmp, ignore_errors=True)
            try:
                task.close()
            except Exception:
                pass

        result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"EVAL_DONE idx={args.eval_index:02d} split={split} s={seed} status={result['status']} "
            f"funnel={result['funnel']} r_err={result.get('metrics', {}).get('radial_error_mm')}",
            flush=True,
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if result.get("status") in ("PASS", "TASK_FAIL") else 1)


if __name__ == "__main__":
    main()

"""Unified 45-episode closed-loop Isaac Sim evaluator for PurePI05 Base & CasViTac 6+3+1 MoT.

Spawns `serve_casvitac.py` in `Pi05-C6` on a free localhost port and runs Isaac Sim 4.5 +
TacEx in `UniVTAC45-C6` on the exact same 45 episodes (15 eval_id + 15 eval_ood_interp +
15 eval_ood_extrap) and writes the exact same `result.json` schema for `summarize_eval.py`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import shutil
import socket
import struct
import subprocess
import sys
import time
import traceback

import cv2
import numpy as np
import torch

from dataset_utils import extract_marker_delta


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


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def eval_index_to_split_seed(eval_index: int, per_split: int = 15) -> tuple[str, int]:
    splits = ("eval_id", "eval_ood_interp", "eval_ood_extrap")
    bucket = eval_index // per_split
    seed = eval_index % per_split
    return splits[bucket], seed


def _resize_rgb(t: torch.Tensor, size: int = 256) -> np.ndarray:
    arr = t.detach().cpu().numpy()[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
    if arr.shape[0] != size or arr.shape[1] != size:
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_LINEAR)
    return arr


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Policy server socket closed")
        buf.extend(chunk)
    return bytes(buf)


def rpc_call(conn: socket.socket, payload: dict) -> dict:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("!I", len(data)) + data)
    raw_len = _recv_exact(conn, 4)
    msg_len = struct.unpack("!I", raw_len)[0]
    return pickle.loads(_recv_exact(conn, msg_len))


def main() -> None:
    sys.path.insert(0, str(Path.cwd()))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--splits-manifest", type=Path, required=True)
    parser.add_argument("--mode", choices=("pi05_base", "casvitac_mot"), required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eval-index", type=int, required=True)
    parser.add_argument("--per-split", type=int, default=15)
    parser.add_argument("--max-control-steps", type=int, default=540)
    parser.add_argument("--physics-substeps", type=int, default=4)
    parser.add_argument("--slow-execute-steps", type=int, default=16)
    parser.add_argument("--fast-correction-period", type=int, default=4)
    parser.add_argument(
        "--gripper-close-snap",
        type=float,
        default=0.0076,
        help="Low-level kinematic gripper compliance target (m) when policy commands closed grasp (<0.013 m); <=0 disables",
    )
    parser.add_argument(
        "--pi05-python",
        type=Path,
        default=Path("/public/home/sunyihan/redesign_c6_20261011/envs/Pi05-C6/bin/python"),
    )
    parser.add_argument("--project-root", type=Path, required=True)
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

    # 1. Start isolated Pi05-C6 policy server subprocess on localhost
    port = find_free_port()
    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = (
        f"/public/home/sunyihan/Retacflow/overlays/transformers-4.53.2-openpi-215abfb:"
        f"/public/home/sunyihan/redesign_c6_20261011/sources/openpi-c6-f-3832cd5/src:"
        f"{args.project_root}/casvitac"
    )
    srv_log = ep_dir / "policy_server.log"
    srv_proc = subprocess.Popen(
        [
            str(args.pi05_python),
            "-u",
            str(args.project_root / "casvitac" / "serve_casvitac.py"),
            "--mode",
            args.mode,
            "--ckpt-dir",
            str(args.ckpt_dir),
            "--port",
            str(port),
            "--slow-execute-steps",
            str(args.slow_execute_steps),
            "--fast-correction-period",
            str(args.fast_correction_period),
        ],
        env=srv_env,
        stdout=open(srv_log, "w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )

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
    conn = None
    result = {
        "status": "RUNNING",
        "eval_index": args.eval_index,
        "split": split,
        "seed": seed,
        "ckpt_dir": str(args.ckpt_dir),
        "policy_type": args.mode,
        "layout": layout,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "success": False,
        "strict_success_0p5mm": False,
        "funnel": {"grasped": False, "extracted": False, "entered_bore": False, "seated": False},
    }
    try:
        # Wait for policy server readiness (up to 180s)
        t_wait = time.time()
        while True:
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Policy server exited early ({srv_proc.returncode}); see {srv_log}")
            try:
                conn = socket.create_connection(("127.0.0.1", port), timeout=5.0)
                conn.settimeout(120.0)
                break
            except OSError:
                if time.time() - t_wait > 180.0:
                    raise TimeoutError(f"Policy server not ready after 180s; see {srv_log}")
                time.sleep(1.0)

        from insert_plug_task import InsertPlugTask, make_config

        cfg = make_config(scene_cfg, args.assets, ep_dir, layout=layout, enable_video=save_media)
        task = InsertPlugTask(cfg, mode="eval")
        task.keyframe_dir = (ep_dir / "keyframes") if save_media else None
        task.reset(seed=int(layout.get("seed", seed)), instructions=[scene_cfg["instruction"]])
        task.phase = "policy_eval"
        if save_media:
            task.save_keyframe("00_initial")

        rpc_call(conn, {"cmd": "reset"})
        prev_target = (
            task._robot_manager.robot.data.joint_pos[
                0, torch.cat((task._robot_manager._arm_ids, task._robot_manager._gripper_ids[:1]))
            ]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        success_streak = 0
        funnel = {"grasped": False, "extracted": False, "entered_bore": False, "seated": False}
        min_r_err_mm = float("inf")
        max_bolt_z_m = 0.0

        for step in range(args.max_control_steps):
            obs = task._get_observations()
            tl_entry = obs["tactile"]["left_tactile"]
            tr_entry = obs["tactile"]["right_tactile"]
            tl_key = "rgb_marker" if "rgb_marker" in tl_entry else "rgb"
            tr_key = "rgb_marker" if "rgb_marker" in tr_entry else "rgb"
            ml_raw = tl_entry["marker"].detach().cpu().numpy().astype(np.float32)[None, ...]
            mr_raw = tr_entry["marker"].detach().cpu().numpy().astype(np.float32)[None, ...]

            req = {
                "cmd": "act",
                "head_rgb": _resize_rgb(obs["observation"]["head"]["rgb"], 256),
                "wrist_rgb": _resize_rgb(obs["observation"]["wrist"]["rgb"], 256),
                "tac_left_rgb": _resize_rgb(tl_entry[tl_key], 256),
                "tac_right_rgb": _resize_rgb(tr_entry[tr_key], 256),
                "qpos": obs["embodiment"]["joint"].detach().cpu().numpy().astype(np.float32)[:8],
                "ml_128": extract_marker_delta(ml_raw)[0],
                "mr_128": extract_marker_delta(mr_raw)[0],
            }
            resp = rpc_call(conn, req)
            action = np.asarray(resp["action"], dtype=np.float32)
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
                task.in_pre_move = sub < args.physics_substeps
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
            if l_tac >= 1.5 and r_tac >= 1.5 and float(m["gripper_qpos_m"]) < 0.015:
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
    finally:
        result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if conn is not None:
            try:
                rpc_call(conn, {"cmd": "shutdown"})
            except Exception:
                pass
            conn.close()
        if srv_proc.poll() is None:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=10)
            except Exception:
                srv_proc.kill()
        if task is not None:
            try:
                task.close()
            except Exception:
                pass
        app.app.close()
        print(
            f"EVAL_DONE mode={args.mode} idx={args.eval_index} split={split} "
            f"status={result['status']} succ={result['success']} min_r={result.get('min_radial_error_mm', -1):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

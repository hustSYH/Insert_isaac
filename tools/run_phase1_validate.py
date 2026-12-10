"""Phase-1 real-simulator validation runner for insert_plug on gpu5880 (Slurm GPU).

Builds/verifies USD assets if absent, runs real scripted episodes (base + In-D + OOD),
records HDF5 + MP4 + keyframe PNGs, verifies bilateral GelSight Mini tactile response
and physical seating success, and writes phase1_summary.json.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from layouts import ALL_SPLITS, sample_layout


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


def main() -> None:
    sys.path.insert(0, str(Path.cwd()))
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=ALL_SPLITS, default="base")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--positions-yaml", type=Path, default=None)
    parser.add_argument("--splits-manifest", type=Path, default=None)
    parser.add_argument("--no-video", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    args.enable_cameras = True
    args.headless = True
    args.livestream = 0
    args.num_envs = 1
    args.kit_args += f" --/renderer/activeGpu={renderer_gpu()} --/renderer/multiGpu/enabled=false"

    args.output.mkdir(parents=True, exist_ok=False)
    scene_cfg = json.loads(args.scene.read_text(encoding="utf-8"))
    layout = sample_layout(
        scene_cfg,
        split=args.split,
        seed=args.seed,
        positions_yaml=args.positions_yaml,
        splits_manifest=args.splits_manifest,
    )
    (args.output / "layout.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")

    app = AppLauncher(args, multi_gpu=False)
    task = None
    result = {
        "status": "RUNNING",
        "split": args.split,
        "seed": args.seed,
        "layout": layout,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "renderer_gpu": renderer_gpu(),
        "packages": {name: metadata.version(name) for name in ("torch", "isaacsim", "isaaclab", "tacex")},
        "success": False,
    }
    try:
        from insert_plug_task import InsertPlugTask, make_config

        cfg = make_config(
            scene_cfg,
            args.assets,
            args.output,
            layout=layout,
            positions_yaml=args.positions_yaml,
            enable_video=not args.no_video,
        )
        task = InsertPlugTask(cfg, mode="collect")
        task.keyframe_dir = args.output / "keyframes"
        print("TASK_CREATED", flush=True)
        task.reset(seed=args.seed, instructions=[scene_cfg["instruction"]])
        print("TASK_RESET_COMPLETE", flush=True)
        task.play_once()
        metrics = task.compute_metrics()
        result.update(
            status="PASS" if metrics["success"] else "TASK_FAIL",
            success=bool(metrics["success"]),
            strict_success_0p5mm=bool(metrics["strict_success_0p5mm"]),
            physics_seconds=float(task.elapsed()),
            saved_frames=int(getattr(task, "save_count", 0)),
            metrics=metrics,
            tactile_stats=task.tactile_stats,
            wrench_stats=task.wrench_stats,
            phases=task.phases,
        )
    except Exception:
        result["status"] = "ERROR"
        result["error"] = traceback.format_exc()
        (args.output / "error.txt").write_text(result["error"], encoding="utf-8")
        print(result["error"], file=sys.stderr, flush=True)
    finally:
        if task is not None:
            try:
                if getattr(task, "save_count", 0) > 0:
                    task.save_to_hdf5()
                    task.clean_cache(result="PASS" if result.get("success") else "FAIL")
            except Exception:
                result["save_error"] = traceback.format_exc()
                print(result["save_error"], file=sys.stderr, flush=True)
            try:
                task.close()
            except Exception:
                pass
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print("FINAL_RESULT:", json.dumps({k: v for k, v in result.items() if k != "phases"}, indent=2), flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if result.get("status") in ("PASS", "TASK_FAIL") else 1)


if __name__ == "__main__":
    main()

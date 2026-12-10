"""Single-episode worker for Slurm array batch collection of insert_plug datasets.

Collects one deterministic episode from configs/insert_plug_splits_v2.json into:
  <dataset_root>/<split>/ep_<index:04d>/
    ├── layout.json
    ├── result.json
    ├── ep_<index:04d>.hdf5
    ├── keyframes/   (saved every N episodes or on failure)
    └── video/       (saved every N episodes or on failure)

Idempotent: skips immediately if result.json already records status == "PASS"
and ep_<index:04d>.hdf5 exists and is non-empty.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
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

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--splits-manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", choices=ALL_SPLITS, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--save-media-every", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    args, unknown = parser.parse_known_args()

    ep_dir = args.dataset_root / args.split / f"ep_{args.index:04d}"
    hdf5_final = ep_dir / f"ep_{args.index:04d}.hdf5"
    result_path = ep_dir / "result.json"

    if not args.force and result_path.exists() and hdf5_final.exists() and hdf5_final.stat().st_size > 1_000_000:
        try:
            prev = json.loads(result_path.read_text(encoding="utf-8"))
            if prev.get("status") == "PASS" and prev.get("success") is True:
                print(f"SKIP_ALREADY_PASS split={args.split} index={args.index} hdf5={hdf5_final}", flush=True)
                return
        except Exception:
            pass

    if ep_dir.exists():
        shutil.rmtree(ep_dir)
    ep_dir.mkdir(parents=True, exist_ok=True)

    scene_cfg = json.loads(args.scene.read_text(encoding="utf-8"))
    layout = sample_layout(
        scene_cfg,
        split=args.split,
        seed=args.index,
        splits_manifest=args.splits_manifest,
    )
    (ep_dir / "layout.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")

    save_media = (args.save_media_every > 0 and (args.index % args.save_media_every == 0))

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
        "split": args.split,
        "index": args.index,
        "layout": layout,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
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
            ep_dir,
            layout=layout,
            enable_video=save_media,
        )
        task = InsertPlugTask(cfg, mode="collect")
        task.keyframe_dir = (ep_dir / "keyframes") if save_media else None
        task.reset(seed=int(layout.get("seed", args.index)), instructions=[scene_cfg["instruction"]])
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
        (ep_dir / "error.txt").write_text(result["error"], encoding="utf-8")
        print(result["error"], file=sys.stderr, flush=True)
    finally:
        if task is not None:
            try:
                if getattr(task, "save_count", 0) > 0:
                    task.save_to_hdf5()
                    task.clean_cache(result="PASS" if result.get("success") else "FAIL")
                    raw_candidates = sorted((ep_dir / "hdf5").glob("*.hdf5"))
                    raw_hdf5 = raw_candidates[0] if raw_candidates else (ep_dir / "hdf5" / "0.hdf5")
                    if raw_hdf5.exists():
                        raw_hdf5.rename(hdf5_final)
                        result["hdf5_path"] = str(hdf5_final)
                        result["hdf5_bytes"] = int(hdf5_final.stat().st_size)
                        try:
                            (ep_dir / "hdf5").rmdir()
                        except OSError:
                            pass
            except Exception:
                result["save_error"] = traceback.format_exc()
                print(result["save_error"], file=sys.stderr, flush=True)
            if not save_media:
                vid_tmp = ep_dir / "video"
                if vid_tmp.exists():
                    shutil.rmtree(vid_tmp, ignore_errors=True)
            # Remove temporary UIPC scene cache directory to keep dataset folder clean
            scene_tmp = ep_dir / "scene"
            if scene_tmp.exists():
                shutil.rmtree(scene_tmp, ignore_errors=True)
            try:
                task.close()
            except Exception:
                pass

        # Hard integrity gate: NEVER mark PASS unless HDF5 exists and has >= 100 saved frames
        if result.get("status") == "PASS":
            if int(result.get("saved_frames", 0)) < 100 or not hdf5_final.exists() or hdf5_final.stat().st_size < 1_000_000:
                result["status"] = "ERROR"
                result["success"] = False
                result["error"] = f"HDF5 integrity gate failed: saved_frames={result.get('saved_frames')}, exists={hdf5_final.exists()}"

        result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"COLLECT_DONE split={args.split} idx={args.index} status={result['status']} "
            f"r_err={result.get('metrics', {}).get('radial_error_mm')} frames={result.get('saved_frames')}",
            flush=True,
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if result.get("status") == "PASS" else 1)


if __name__ == "__main__":
    main()

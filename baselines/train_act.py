"""Train Action Chunking with Transformers (ACT) on prepared 30 Hz insert_plug data."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from act_policy_standalone import ACTPolicy
from dataset_utils import InsertPlugSequenceDataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_val(model: ACTPolicy, loader: DataLoader, device: torch.device, kl_weight: float) -> tuple[float, float]:
    model.eval()
    l1s, tots = [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, info = model.compute_loss(batch, kl_weight=kl_weight)
        tots.append(float(loss.item()))
        l1s.append(info["l1"])
    return float(np.mean(tots)), float(np.mean(l1s))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resnet-weights", type=Path, default=Path("/public/home/sunyihan/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"))
    parser.add_argument("--tactile-weights", type=Path, default=Path("/public/home/sunyihan/redesign_c6_20261011/UniVTAC-main/encoder/checkpoints/resnet18/20251128-125750/best.pth"))
    parser.add_argument("--no-tactile", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--kl-weight", type=float, default=10.0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.multiprocessing.set_sharing_strategy("file_system")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = InsertPlugSequenceDataset(
        args.data_dir / "train_episodes.h5",
        args.data_dir / "norm_stats.json",
        obs_horizon=1,
        pred_horizon=args.chunk_size,
        norm_mode="zscore",
        use_tactile=not args.no_tactile,
    )
    val_ds = InsertPlugSequenceDataset(
        args.data_dir / "val_episodes.h5",
        args.data_dir / "norm_stats.json",
        obs_horizon=1,
        pred_horizon=args.chunk_size,
        norm_mode="zscore",
        use_tactile=not args.no_tactile,
        sample_stride=2,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    model = ACTPolicy(
        state_dim=8,
        action_dim=8,
        chunk_size=args.chunk_size,
        use_tactile=not args.no_tactile,
        resnet_weights=args.resnet_weights,
        tactile_weights=args.tactile_weights,
    ).to(device)

    bb_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("head_enc.stem", "wrist_enc.stem", "tac_left_enc.stem", "tac_right_enc.stem")):
            bb_params.append(p)
        else:
            other_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": other_params, "lr": args.lr}, {"params": bb_params, "lr": args.backbone_lr}],
        weight_decay=1e-4,
    )
    total_steps = max(1, args.epochs * len(train_loader))
    warmup = min(400, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        prog = float(step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    cfg_meta = {
        "policy_type": "act",
        "use_tactile": not args.no_tactile,
        "chunk_size": args.chunk_size,
        "kl_weight": args.kl_weight,
        "temporal_agg": True,
        "temporal_agg_k": 0.01,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "norm_stats_path": str(args.data_dir / "norm_stats.json"),
    }
    (args.out_dir / "train_config.json").write_text(json.dumps(cfg_meta, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "norm_stats.json").write_text((args.data_dir / "norm_stats.json").read_text(encoding="utf-8"), encoding="utf-8")

    print(f"START ACT training: tactile={not args.no_tactile} chunk={args.chunk_size} train={len(train_ds)} val={len(val_ds)}", flush=True)
    best_val_l1 = float("inf")
    history: list[dict] = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_l1s = []
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, info = model.compute_loss(batch, kl_weight=args.kl_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_l1s.append(info["l1"])

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            val_tot, val_l1 = evaluate_val(model, val_loader, device, args.kl_weight)
            rec = {"epoch": ep, "train_l1": float(np.mean(tr_l1s)), "val_l1": val_l1, "val_total": val_tot, "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[ACT] ep={ep:03d}/{args.epochs} train_l1={rec['train_l1']:.5f} val_l1={val_l1:.5f} t={rec['elapsed_s']}s", flush=True)
            ckpt = {"config": cfg_meta, "model": model.state_dict(), "epoch": ep, "val_l1": val_l1}
            torch.save(ckpt, args.out_dir / "last.pt")
            if val_l1 < best_val_l1:
                best_val_l1 = val_l1
                torch.save(ckpt, args.out_dir / "best.pt")

    (args.out_dir / "history.json").write_text(json.dumps({"best_val_l1": best_val_l1, "history": history}, indent=2) + "\n", encoding="utf-8")
    print(f"DONE ACT best_val_l1={best_val_l1:.5f} elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

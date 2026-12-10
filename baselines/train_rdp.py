"""Train Reactive Diffusion Policy (RDP: Stage-1 Action Tokenizer + Stage-2 Slow-Fast RDP)."""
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

from dataset_utils import InsertPlugSequenceDataset
from diffusion_policy import ModelEMA
from rdp_policy import ReactiveDiffusionPolicy


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def calibrate_latent_stats(model: ReactiveDiffusionPolicy, loader: DataLoader, device: torch.device) -> None:
    model.tokenizer.eval()
    zs: list[torch.Tensor] = []
    for batch in loader:
        act = batch["action"].to(device, non_blocking=True)
        mu, _ = model.tokenizer.encode(act)
        zs.append(mu.cpu())
    z_all = torch.cat(zs, dim=0)  # (N, 8, 16)
    mean = z_all.mean(dim=(0, 1), keepdim=True).to(device)
    std = torch.clamp(z_all.std(dim=(0, 1), keepdim=True), min=1e-2).to(device)
    model.latent_mean.copy_(mean)
    model.latent_scale.copy_(std)


@torch.no_grad()
def evaluate_stage2(model: ReactiveDiffusionPolicy, loader: DataLoader, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    tots, diffs, fasts = [], [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            tot, info = model.compute_stage2_loss(batch)
        tots.append(float(tot.item()))
        diffs.append(info["diff"])
        fasts.append(info["fast"])
    return float(np.mean(tots)), float(np.mean(diffs)), float(np.mean(fasts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resnet-weights", type=Path, default=Path("/public/home/sunyihan/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"))
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--pred-horizon", type=int, default=32)
    parser.add_argument("--at-epochs", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.7e-4)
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
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        norm_mode="minmax",
        use_tactile=True,
        return_future_tactile=True,
    )
    val_ds = InsertPlugSequenceDataset(
        args.data_dir / "val_episodes.h5",
        args.data_dir / "norm_stats.json",
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        norm_mode="minmax",
        use_tactile=True,
        return_future_tactile=True,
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

    model = ReactiveDiffusionPolicy(
        resnet_weights=args.resnet_weights,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
    ).to(device)

    cfg_meta = {
        "policy_type": "rdp",
        "obs_horizon": args.obs_horizon,
        "pred_horizon": args.pred_horizon,
        "action_horizon": 8,
        "at_epochs": args.at_epochs,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "norm_stats_path": str(args.data_dir / "norm_stats.json"),
    }
    (args.out_dir / "train_config.json").write_text(json.dumps(cfg_meta, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "norm_stats.json").write_text((args.data_dir / "norm_stats.json").read_text(encoding="utf-8"), encoding="utf-8")

    t0 = time.time()
    # Stage 1: Action Tokenizer (fast, action-only)
    print(f"START RDP Stage-1 ActionTokenizer ({args.at_epochs} epochs)...", flush=True)
    at_opt = torch.optim.AdamW(model.tokenizer.parameters(), lr=3e-4, weight_decay=1e-4)
    for ep in range(1, args.at_epochs + 1):
        model.tokenizer.train()
        mses = []
        for batch in train_loader:
            act = batch["action"].to(device, non_blocking=True)
            at_opt.zero_grad(set_to_none=True)
            loss, info = model.tokenizer.compute_loss(act, kl_weight=1e-4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.tokenizer.parameters(), 1.0)
            at_opt.step()
            mses.append(info["mse"])
        if ep == 1 or ep % 5 == 0 or ep == args.at_epochs:
            print(f"[RDP-AT] ep={ep:02d}/{args.at_epochs} recon_mse={np.mean(mses):.6f} t={time.time() - t0:.1f}s", flush=True)

    model.freeze_tokenizer()
    calibrate_latent_stats(model, train_loader, device)
    ema = ModelEMA(model, decay=0.995)

    # Stage 2: Slow Visual Latent Diffusion + Fast 30 Hz Tactile Reactive Decoder
    print(f"START RDP Stage-2 Slow-Fast ({args.epochs} epochs)...", flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup = min(500, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        prog = float(step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val = float("inf")
    history: list[dict] = []
    for ep in range(1, args.epochs + 1):
        model.train()
        model.tokenizer.eval()
        tr_losses = []
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, _ = model.compute_stage2_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            ema.update(model)
            tr_losses.append(float(loss.item()))

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            v_tot, v_diff, v_fast = evaluate_stage2(ema.ema, val_loader, device)
            rec = {"epoch": ep, "train_loss": float(np.mean(tr_losses)), "val_loss": v_tot, "val_diff": v_diff, "val_fast": v_fast, "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[RDP-S2] ep={ep:03d}/{args.epochs} train={rec['train_loss']:.5f} val={v_tot:.5f} (diff={v_diff:.5f}, fast={v_fast:.5f}) t={rec['elapsed_s']}s", flush=True)
            ckpt = {"config": cfg_meta, "model": model.state_dict(), "ema": ema.ema.state_dict(), "epoch": ep, "val_loss": v_tot}
            torch.save(ckpt, args.out_dir / "last.pt")
            if v_tot < best_val:
                best_val = v_tot
                torch.save(ckpt, args.out_dir / "best.pt")

    (args.out_dir / "history.json").write_text(json.dumps({"best_val": best_val, "history": history}, indent=2) + "\n", encoding="utf-8")
    print(f"DONE RDP best_val={best_val:.5f} elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Train Visuo-Tactile Diffusion Policy (DP-ResNet18 or DP-DINOv3-ViT-B/16) on prepared 30 Hz data."""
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
from diffusion_policy import ModelEMA, VisuoTactileDiffusionPolicy


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_val(model: VisuoTactileDiffusionPolicy, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses: list[float] = []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss = model.compute_loss(batch)
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("inf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--backbone", choices=["resnet18", "dinov3_vitb16"], default="resnet18")
    parser.add_argument("--dinov3-freeze", choices=["frozen", "last2", "full"], default="frozen")
    parser.add_argument("--resnet-weights", type=Path, default=Path("/public/home/sunyihan/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"))
    parser.add_argument("--tactile-weights", type=Path, default=Path("/public/home/sunyihan/redesign_c6_20261011/UniVTAC-main/encoder/checkpoints/resnet18/20251128-125750/best.pth"))
    parser.add_argument("--dinov3-weights", type=Path, default=Path("/public/home/sunyihan/Retacflow/insert_plug_isaac/pretrained/dinov3_vitb16_timm/model.safetensors"))
    parser.add_argument("--no-tactile", action="store_true")
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--pred-horizon", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--backbone-lr", type=float, default=1.5e-5)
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
        use_tactile=not args.no_tactile,
    )
    val_ds = InsertPlugSequenceDataset(
        args.data_dir / "val_episodes.h5",
        args.data_dir / "norm_stats.json",
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        norm_mode="minmax",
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

    model = VisuoTactileDiffusionPolicy(
        visual_backbone=args.backbone,
        dinov3_freeze=args.dinov3_freeze,
        resnet_weights=args.resnet_weights,
        tactile_weights=args.tactile_weights,
        dinov3_weights=args.dinov3_weights,
        use_tactile=not args.no_tactile,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
    ).to(device)
    ema = ModelEMA(model, decay=0.995)

    # Separate lower LR for pretrained ViT blocks when fine-tuning DINOv3
    vit_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".vit." in name:
            vit_params.append(p)
        else:
            other_params.append(p)
    param_groups = [{"params": other_params, "lr": args.lr}]
    if vit_params:
        param_groups.append({"params": vit_params, "lr": args.backbone_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = min(500, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    cfg_meta = {
        "policy_type": "dp",
        "visual_backbone": args.backbone,
        "dinov3_freeze": args.dinov3_freeze,
        "use_tactile": not args.no_tactile,
        "obs_horizon": args.obs_horizon,
        "pred_horizon": args.pred_horizon,
        "action_horizon": 8,
        "norm_stats_path": str(args.data_dir / "norm_stats.json"),
        "dinov3_weights": str(args.dinov3_weights),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
    }
    (args.out_dir / "train_config.json").write_text(json.dumps(cfg_meta, indent=2) + "\n", encoding="utf-8")
    norm_text = (args.data_dir / "norm_stats.json").read_text(encoding="utf-8")
    (args.out_dir / "norm_stats.json").write_text(norm_text, encoding="utf-8")

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"START DP training: backbone={args.backbone} freeze={args.dinov3_freeze} tactile={not args.no_tactile} "
        f"trainable={n_train:,} train_samples={len(train_ds)} val_samples={len(val_ds)} epochs={args.epochs}",
        flush=True,
    )

    best_val = float("inf")
    history: list[dict] = []
    t0 = time.time()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_losses: list[float] = []
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model.compute_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            ep_losses.append(float(loss.item()))
            global_step += 1

        train_loss = float(np.mean(ep_losses))
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_loss = evaluate_val(ema.ema, val_loader, device)
            rec = {"epoch": epoch, "step": global_step, "train_loss": train_loss, "val_loss": val_loss, "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"[DP {args.backbone}] ep={epoch:03d}/{args.epochs} train={train_loss:.5f} val_ema={val_loss:.5f} t={rec['elapsed_s']}s", flush=True)
            ckpt = {"config": cfg_meta, "model": model.state_dict(), "ema": ema.ema.state_dict(), "epoch": epoch, "val_loss": val_loss}
            torch.save(ckpt, args.out_dir / "last.pt")
            if val_loss < best_val:
                best_val = val_loss
                torch.save(ckpt, args.out_dir / "best.pt")

    (args.out_dir / "history.json").write_text(json.dumps({"best_val": best_val, "history": history}, indent=2) + "\n", encoding="utf-8")
    print(f"DONE DP ({args.backbone}) best_val={best_val:.5f} elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

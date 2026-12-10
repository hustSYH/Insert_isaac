"""Train Stage-I CasViTac 6+3+1 Zero-Gated MoT over frozen PurePI05 + frozen T3-Large.

Runs 4-GPU DDP via `torchrun --nproc_per_node=4` on node02 (4x RTX 5880 Ada 48 GiB).
Only the tactile tokens projection, 3-step Context Expert, 1-step MoE Refinement Expert,
and tactile future auxiliary head are trained; PurePI05 base and T3-Large stay strictly frozen.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data_casvitac import (
    ACTION_HORIZON,
    TASK_PROMPT,
    CasViTacDataset,
    batch_to_observation,
    collate_casvitac,
    load_paligemma_tokenizer,
)
from model_casvitac import CasViTacReTacFlow, build_pure_pi05


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_mot(model: CasViTacReTacFlow, loader: DataLoader, device: torch.device, max_rtc_delay: int) -> dict[str, float]:
    model.eval()
    sums = {"total": 0.0, "ctx": 0.0, "ref": 0.0, "aux": 0.0}
    cnt = 0.0
    for batch in loader:
        obs = batch_to_observation(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, info = model.forward_mot(
            obs,
            batch["actions"].to(device, non_blocking=True),
            batch["valid_rows"].to(device, non_blocking=True),
            batch["slow_tactile_current"].to(device, non_blocking=True),
            batch["slow_tactile_deform"].to(device, non_blocking=True),
            batch["fast_tactile_current"].to(device, non_blocking=True),
            batch["fast_tactile_deform"].to(device, non_blocking=True),
            batch["tactile_future"].to(device, non_blocking=True),
            batch["tactile_future_valid"].to(device, non_blocking=True),
            batch["tactile_delay"].to(device, non_blocking=True),
            max_rtc_delay=max_rtc_delay,
        )
        for k in sums:
            sums[k] += info[k]
        cnt += 1.0
    t = torch.tensor([sums["total"], sums["ctx"], sums["ref"], sums["aux"], cnt], device=device)
    if dist.is_initialized():
        dist.all_reduce(t)
    c = float(t[4].clamp_min(1.0).item())
    return {"total": float(t[0].item()) / c, "ctx": float(t[1].item()) / c, "ref": float(t[2].item()) / c, "aux": float(t[3].item()) / c}


def extract_trainable_state_dict(mot: CasViTacReTacFlow) -> dict[str, torch.Tensor]:
    """Save only the trainable MoT expert & tactile weights (~1.2 GB instead of duplicating 7 GB frozen base+T3)."""
    keep_prefixes = ("tactile.current.", "tactile.image_projection.", "context.", "refinement.", "tactile_aux_head.")
    return {k: v.detach().cpu() for k, v in mot.state_dict().items() if k.startswith(keep_prefixes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True, help="Directory containing Stage-I PurePI05 best.pt & casvitac_norm_stats.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--t3-weights",
        type=Path,
        default=Path("/public/home/sunyihan/redesign_c6_20261011/downloads/t3-large"),
    )
    parser.add_argument(
        "--t3-source",
        type=Path,
        default=Path("/public/home/sunyihan/redesign_c6_20261011/sources/t3-341177f"),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/public/home/sunyihan/redesign_c6_20261011/pi05_cache/big_vision/paligemma_tokenizer.model"),
    )
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--warmup-updates", type=int, default=300)
    parser.add_argument("--gate-lr-mult", type=float, default=10.0)
    parser.add_argument("--tactile-aux-weight", type=float, default=1.0)
    parser.add_argument("--max-rtc-delay", type=int, default=16)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.multiprocessing.set_sharing_strategy("file_system")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    seed_everything(args.seed + rank)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stats_src = args.base_dir / "casvitac_norm_stats.json"
    stats_dst = args.out_dir / "casvitac_norm_stats.json"
    if rank == 0:
        shutil.copy2(stats_src, stats_dst)
    if dist.is_initialized():
        dist.barrier()
    stats = json.loads(stats_dst.read_text(encoding="utf-8"))

    tokenizer = load_paligemma_tokenizer(args.tokenizer, max_len=200)
    train_ds = CasViTacDataset(
        args.data_dir / "train_episodes.h5",
        stats,
        tokenizer,
        horizon=ACTION_HORIZON,
        include_tactile=True,
        delay_choices=(0, 4, 8, 12),
        aux_horizons=(4, 8, 12),
        is_train=True,
    )
    val_ds = CasViTacDataset(
        args.data_dir / "val_episodes.h5",
        stats,
        tokenizer,
        horizon=ACTION_HORIZON,
        include_tactile=True,
        delay_choices=(0,),
        aux_horizons=(4, 8, 12),
        sample_stride=4,
        is_train=False,
    )

    grad_accum = max(1, args.global_batch // (world_size * args.micro_batch))
    eff_global = world_size * args.micro_batch * grad_accum

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_batch,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_casvitac,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.micro_batch,
        sampler=val_sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_casvitac,
    )

    base = build_pure_pi05(args.base_dir / "best.pt", dtype="bfloat16")
    mot = CasViTacReTacFlow(
        base,
        args.t3_weights,
        args.t3_source,
        action_dim=8,
        tactile_aux_weight=args.tactile_aux_weight,
        aux_horizons=3,
    )
    # Keep frozen base & T3 in BF16 for VRAM efficiency; keep all trainable MoT weights in FP32 master precision!
    for mod in (mot.tactile.current, mot.tactile.image_projection, mot.context, mot.refinement, mot.tactile_aux_head):
        mod.to(dtype=torch.float32)
    mot = mot.to(device)
    mot.context.gradient_checkpointing_enabled = True
    mot.refinement.gradient_checkpointing_enabled = True

    # Zero-gate optimizer: 10x LR & 0 weight decay on zero-initialized residual gates
    gate_params, other_params = [], []
    for name, p in mot.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".gate"):
            gate_params.append(p)
        else:
            other_params.append(p)

    # Sync initial trainable parameters from rank 0
    if world_size > 1:
        for p in mot.parameters():
            if p.requires_grad:
                dist.broadcast(p.data, src=0)

    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr, "weight_decay": 1e-4},
            {"params": gate_params, "lr": args.lr * args.gate_lr_mult, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        if step < args.warmup_updates:
            return float(step + 1) / max(1, args.warmup_updates)
        prog = min(1.0, float(step - args.warmup_updates) / max(1, args.updates - args.warmup_updates))
        ratio = args.min_lr / max(args.lr, 1e-12)
        return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    cfg_meta = {
        "policy_type": "casvitac_mot",
        "prompt": TASK_PROMPT,
        "action_horizon": ACTION_HORIZON,
        "base_ckpt": str(args.base_dir / "best.pt"),
        "t3_weights": str(args.t3_weights),
        "t3_source": str(args.t3_source),
        "schedule": [6, 3, 1],
        "tactile_tokens": 36,
        "correction_period_steps": 4,
        "max_rtc_delay": args.max_rtc_delay,
        "updates": args.updates,
        "global_batch": eff_global,
        "lr": args.lr,
        "gate_lr_mult": args.gate_lr_mult,
        "seed": args.seed,
    }
    if rank == 0:
        (args.out_dir / "train_config.json").write_text(json.dumps(cfg_meta, indent=2) + "\n", encoding="utf-8")
        n_train = sum(p.numel() for p in mot.parameters() if p.requires_grad)
        print(
            f"START CasViTac 6+3+1 MoT training: trainable={n_train:,} gates={len(gate_params)} "
            f"train={len(train_ds)} val={len(val_ds)} eff_bs={eff_global} updates={args.updates}",
            flush=True,
        )

    t0 = time.time()
    best_val = float("inf")
    update = 0
    epoch = 0
    optimizer.zero_grad(set_to_none=True)
    accum = 0
    log_acc = {"total": 0.0, "ctx": 0.0, "ref": 0.0, "aux": 0.0}
    log_n = 0

    while update < args.updates:
        train_sampler.set_epoch(epoch)
        epoch += 1
        mot.train()
        for batch in train_loader:
            obs = batch_to_observation(batch, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, info = mot.forward_mot(
                obs,
                batch["actions"].to(device, non_blocking=True),
                batch["valid_rows"].to(device, non_blocking=True),
                batch["slow_tactile_current"].to(device, non_blocking=True),
                batch["slow_tactile_deform"].to(device, non_blocking=True),
                batch["fast_tactile_current"].to(device, non_blocking=True),
                batch["fast_tactile_deform"].to(device, non_blocking=True),
                batch["tactile_future"].to(device, non_blocking=True),
                batch["tactile_future_valid"].to(device, non_blocking=True),
                batch["tactile_delay"].to(device, non_blocking=True),
                max_rtc_delay=args.max_rtc_delay,
            )
            # Manual all-reduce on final accumulation step for clean DDP sync
            (loss / float(grad_accum)).backward()
            for k in log_acc:
                log_acc[k] += info[k]
            log_n += 1
            accum += 1

            if accum >= grad_accum:
                if world_size > 1:
                    for p in mot.parameters():
                        if p.requires_grad and p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                gnorm = torch.nn.utils.clip_grad_norm_([p for p in mot.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                update += 1

                if update % 50 == 0 or update == 1:
                    if rank == 0:
                        print(
                            f"[CASVITAC-MOT] upd={update:04d}/{args.updates} ep={epoch} "
                            f"tot={log_acc['total']/log_n:.5f} ctx={log_acc['ctx']/log_n:.5f} "
                            f"ref={log_acc['ref']/log_n:.5f} aux={log_acc['aux']/log_n:.5f} "
                            f"gates=({info['ctx_gate']:.3f},{info['ref_gate']:.3f}) "
                            f"gn={float(gnorm):.2f} t={time.time()-t0:.1f}s",
                            flush=True,
                        )
                    log_acc = {k: 0.0 for k in log_acc}
                    log_n = 0

                if update % args.val_every == 0 or update == args.updates:
                    val_info = evaluate_mot(mot, val_loader, device, max_rtc_delay=0)
                    val_score = val_info["ctx"] + val_info["ref"]
                    if rank == 0:
                        print(
                            f"[CASVITAC-MOT] VAL upd={update:04d} ctx={val_info['ctx']:.5f} "
                            f"ref={val_info['ref']:.5f} aux={val_info['aux']:.5f} best={best_val:.5f}",
                            flush=True,
                        )
                        payload = {
                            "experts": extract_trainable_state_dict(mot),
                            "update": update,
                            "epoch": epoch,
                            "val_info": val_info,
                            "config": cfg_meta,
                        }
                        tmp = args.out_dir / "last_mot.pt.tmp"
                        torch.save(payload, str(tmp))
                        os.replace(tmp, args.out_dir / "last_mot.pt")
                        if val_score < best_val:
                            best_val = val_score
                            tmp_b = args.out_dir / "best_mot.pt.tmp"
                            torch.save(payload, str(tmp_b))
                            os.replace(tmp_b, args.out_dir / "best_mot.pt")
                    if dist.is_initialized():
                        dist.barrier()

                if update >= args.updates:
                    break

    if rank == 0:
        print(f"DONE CasViTac 6+3+1 MoT best_val={best_val:.5f} elapsed={time.time()-t0:.1f}s", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

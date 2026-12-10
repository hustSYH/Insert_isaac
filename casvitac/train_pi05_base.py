"""Train Stage-I Base VLA (PurePI05 + Training-Time RTC) on trimmed 30 Hz insert_plug data.

Runs 4-GPU FSDP (SHARD_GRAD_OP, BF16/FP32 mixed safe) via `torchrun --nproc_per_node=4`
on node02 (4x RTX 5880 Ada 48 GiB).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from data_casvitac import (
    ACTION_HORIZON,
    PHYS_ACTION_DIM,
    TASK_PROMPT,
    CasViTacDataset,
    batch_to_observation,
    collate_casvitac,
    compute_casvitac_norm_stats,
    load_paligemma_tokenizer,
)
from model_casvitac import build_pure_pi05


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def shard_model(model: torch.nn.Module, device: torch.device) -> FSDP:
    mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16)
    occurrences = Counter(id(p) for m in model.modules() for p in m.parameters(recurse=False))
    shared = {k for k, c in occurrences.items() if c > 1}

    def shard_leaves(module: torch.nn.Module) -> None:
        for name, child in list(module.named_children()):
            shard_leaves(child)
            params = list(child.parameters(recurse=False))
            if params and not any(id(p) in shared for p in params):
                setattr(
                    module,
                    name,
                    FSDP(
                        child,
                        sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
                        mixed_precision=mp,
                        device_id=device,
                        use_orig_params=True,
                    ),
                )

    shard_leaves(model)
    return FSDP(
        model,
        sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
        mixed_precision=mp,
        device_id=device,
        use_orig_params=True,
    )


@torch.no_grad()
def clip_sharded_grad_norm(model: torch.nn.Module, maximum: float) -> torch.Tensor:
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    sq = torch.stack([torch.linalg.vector_norm(g, dtype=torch.float32).square() for g in grads]).sum()
    if dist.is_initialized():
        dist.all_reduce(sq)
    norm = sq.sqrt()
    coef = (maximum / (norm + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(coef)
    return norm


def compute_masked_loss(
    per_elem_loss: torch.Tensor,
    valid_rows: torch.Tensor,
    prefix_mask: torch.Tensor | None,
    phys_only: bool = False,
) -> torch.Tensor:
    loss_grid = per_elem_loss[..., :PHYS_ACTION_DIM] if phys_only else per_elem_loss
    mask = valid_rows.bool()
    if prefix_mask is not None:
        mask = mask & (~prefix_mask.bool())
    if not bool(mask.any()):
        return loss_grid.sum() * 0.0
    return loss_grid.masked_select(mask[..., None].expand_as(loss_grid)).mean()


@torch.no_grad()
def evaluate_val(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_sum = torch.tensor(0.0, device=device)
    total_cnt = torch.tensor(0.0, device=device)
    for batch in loader:
        obs = batch_to_observation(batch, device)
        actions = batch["actions"].to(device, non_blocking=True)
        valid_rows = batch["valid_rows"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            per_elem = model(obs, actions)
        loss = compute_masked_loss(per_elem, valid_rows, prefix_mask=None, phys_only=True)
        total_sum += loss.detach().float()
        total_cnt += 1.0
    if dist.is_initialized():
        dist.all_reduce(total_sum)
        dist.all_reduce(total_cnt)
    return float((total_sum / total_cnt.clamp_min(1.0)).item())


def save_fsdp_checkpoint(fsdp_model: FSDP, out_path: Path, meta: dict) -> None:
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT, cfg):
        sd = fsdp_model.state_dict()
    if not dist.is_initialized() or dist.get_rank() == 0:
        tmp = out_path.with_suffix(".pt.tmp")
        torch.save({"model": sd, **meta}, str(tmp))
        os.replace(tmp, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--base-weights",
        type=Path,
        default=Path("/public/home/sunyihan/redesign_c6_20261011/downloads/pi05_base/model.safetensors"),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/public/home/sunyihan/redesign_c6_20261011/pi05_cache/big_vision/paligemma_tokenizer.model"),
    )
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--global-batch", type=int, default=128)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--warmup-updates", type=int, default=400)
    parser.add_argument("--max-rtc-delay", type=int, default=16)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--milestone-every", type=int, default=1000)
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

    stats_path = args.out_dir / "casvitac_norm_stats.json"
    if rank == 0:
        stats = compute_casvitac_norm_stats(args.data_dir / "train_episodes.h5", stats_path, horizon=ACTION_HORIZON)
    if dist.is_initialized():
        dist.barrier()
    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    tokenizer = load_paligemma_tokenizer(args.tokenizer, max_len=200)
    train_ds = CasViTacDataset(
        args.data_dir / "train_episodes.h5",
        stats,
        tokenizer,
        horizon=ACTION_HORIZON,
        include_tactile=False,
        is_train=True,
    )
    val_ds = CasViTacDataset(
        args.data_dir / "val_episodes.h5",
        stats,
        tokenizer,
        horizon=ACTION_HORIZON,
        include_tactile=False,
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

    base = build_pure_pi05(args.base_weights, dtype="float32")
    base.to(dtype=torch.float32)
    base.gradient_checkpointing_enable()
    model = shard_model(base, device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-10,
    )

    def lr_lambda(step: int) -> float:
        if step < args.warmup_updates:
            return float(step + 1) / max(1, args.warmup_updates)
        prog = min(1.0, float(step - args.warmup_updates) / max(1, args.updates - args.warmup_updates))
        ratio = args.min_lr / max(args.lr, 1e-12)
        return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    cfg_meta = {
        "policy_type": "pi05_base",
        "prompt": TASK_PROMPT,
        "action_horizon": ACTION_HORIZON,
        "max_rtc_delay": args.max_rtc_delay,
        "updates": args.updates,
        "global_batch": eff_global,
        "micro_batch": args.micro_batch,
        "world_size": world_size,
        "lr": args.lr,
        "seed": args.seed,
        "data_dir": str(args.data_dir),
    }
    if rank == 0:
        (args.out_dir / "train_config.json").write_text(json.dumps(cfg_meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"START PurePI05 Base VLA training: train_samples={len(train_ds)} val_samples={len(val_ds)} "
            f"world={world_size} micro={args.micro_batch} accum={grad_accum} eff_bs={eff_global} updates={args.updates}",
            flush=True,
        )

    t0 = time.time()
    best_val = float("inf")
    update = 0
    epoch = 0
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0
    log_loss_sum = 0.0
    log_steps = 0

    while update < args.updates:
        train_sampler.set_epoch(epoch)
        epoch += 1
        model.train()
        for batch in train_loader:
            obs = batch_to_observation(batch, device)
            actions = batch["actions"].to(device, non_blocking=True)
            valid_rows = batch["valid_rows"].to(device, non_blocking=True)

            b, h = actions.shape[:2]
            rtc_len = torch.randint(0, args.max_rtc_delay + 1, (b,), device=device)
            prefix_mask = torch.arange(h, device=device)[None] < rtc_len[:, None]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                per_elem = model(obs, actions, prefix_mask=prefix_mask)
            loss = compute_masked_loss(per_elem, valid_rows, prefix_mask=prefix_mask, phys_only=False)
            (loss / float(grad_accum)).backward()
            log_loss_sum += float(loss.detach().item())
            accum_count += 1

            if accum_count >= grad_accum:
                grad_norm = clip_sharded_grad_norm(model, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                update += 1
                log_steps += 1

                if update % 50 == 0 or update == 1:
                    avg_l = log_loss_sum / max(1, log_steps * grad_accum)
                    if rank == 0:
                        print(
                            f"[PI05-BASE] upd={update:04d}/{args.updates} ep={epoch} "
                            f"train_loss={avg_l:.5f} gnorm={float(grad_norm):.2f} "
                            f"lr={scheduler.get_last_lr()[0]:.2e} t={time.time()-t0:.1f}s",
                            flush=True,
                        )
                    log_loss_sum = 0.0
                    log_steps = 0

                if update % args.val_every == 0 or update == args.updates:
                    val_loss = evaluate_val(model, val_loader, device)
                    model.train()
                    if rank == 0:
                        print(f"[PI05-BASE] VAL upd={update:04d} val_phys8_mse={val_loss:.5f} best={best_val:.5f}", flush=True)
                    meta = {"update": update, "epoch": epoch, "val_loss": val_loss, "config": cfg_meta}
                    save_fsdp_checkpoint(model, args.out_dir / "last.pt", meta)
                    if args.milestone_every > 0 and update % args.milestone_every == 0:
                        save_fsdp_checkpoint(model, args.out_dir / f"step_{update:05d}.pt", meta)
                    if val_loss < best_val:
                        best_val = val_loss
                        save_fsdp_checkpoint(model, args.out_dir / "best.pt", meta)

                if update >= args.updates:
                    break

    if rank == 0:
        print(f"DONE PurePI05 Base VLA best_val={best_val:.5f} elapsed={time.time()-t0:.1f}s", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

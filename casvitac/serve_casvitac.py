"""Localhost TCP policy server for PurePI05 Base & CasViTac 6+3+1 Dual-Frequency MoT.

Runs inside `Pi05-C6` (`torch 2.7.1 + openpi + T3-Large`) and serves closed-loop actions
to `eval_casvitac_closed_loop.py` running in `UniVTAC45-C6` (Isaac Sim 4.5 + TacEx) on the same GPU.

Protocol (length-prefixed pickled dict over 127.0.0.1):
  - {"cmd": "reset"} -> {"ok": True}
  - {"cmd": "act", "head_rgb": (256,256,3) uint8, "wrist_rgb": (256,256,3) uint8,
     "tac_left_rgb": (256,256,3) uint8, "tac_right_rgb": (256,256,3) uint8,
     "qpos": (8,) float32, "ml_128": (128,) float32, "mr_128": (128,) float32}
    -> {"action": (8,) float32}
  - {"cmd": "shutdown"} -> {"ok": True}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import socket
import struct
from typing import Any

import numpy as np
from PIL import Image
import torch

from data_casvitac import (
    ACTION_HORIZON,
    TASK_PROMPT,
    decode_delta_actions,
    encode_pi05_observation,
    extract_bilateral_f6,
    load_paligemma_tokenizer,
    make_t3_preprocess,
    pad_to_32,
    quantile_normalize,
    to_delta_actions,
)
from model_casvitac import CasViTacReTacFlow, build_pure_pi05


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(conn: socket.socket) -> dict[str, Any]:
    raw_len = _recv_exact(conn, 4)
    msg_len = struct.unpack("!I", raw_len)[0]
    return pickle.loads(_recv_exact(conn, msg_len))


def send_msg(conn: socket.socket, obj: dict[str, Any]) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("!I", len(data)) + data)


class CasViTacPolicyServer:
    def __init__(
        self,
        mode: str,
        ckpt_dir: Path,
        tokenizer_path: Path,
        device: torch.device,
        *,
        slow_execute_steps: int = 16,
        fast_correction_period: int = 4,
    ):
        self.mode = mode
        self.device = device
        self.slow_execute_steps = int(slow_execute_steps)
        self.fast_correction_period = int(fast_correction_period)
        self.cfg = json.loads((ckpt_dir / "train_config.json").read_text(encoding="utf-8"))
        self.stats = json.loads((ckpt_dir / "casvitac_norm_stats.json").read_text(encoding="utf-8"))
        self.prompt = str(self.cfg.get("prompt", TASK_PROMPT))
        self.tokenizer = load_paligemma_tokenizer(tokenizer_path, max_len=200)
        self.t3_prep = make_t3_preprocess() if mode == "casvitac_mot" else None

        if mode == "pi05_base":
            base = build_pure_pi05(ckpt_dir / "best.pt", dtype="bfloat16").to(device).eval()
            base.gradient_checkpointing_disable()
            self.base = base
            self.mot = None
        elif mode == "casvitac_mot":
            base = build_pure_pi05(self.cfg["base_ckpt"], dtype="bfloat16")
            mot = CasViTacReTacFlow(
                base,
                self.cfg["t3_weights"],
                self.cfg["t3_source"],
                action_dim=8,
            )
            experts_blob = torch.load(str(ckpt_dir / "best_mot.pt"), map_location="cpu", weights_only=False)
            mot.load_state_dict(experts_blob["experts"], strict=False)
            mot = mot.to(device).eval()
            mot.base.gradient_checkpointing_disable()
            mot.context.gradient_checkpointing_enabled = False
            mot.refinement.gradient_checkpointing_enabled = False
            self.mot = mot
            self.base = mot.base
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.reset()

    def reset(self) -> None:
        self.chunk_abs: np.ndarray | None = None  # (50, 8)
        self.chunk_anchor: np.ndarray | None = None  # (8,)
        self.chunk_cursor: int = 0
        self.cached_basis = None
        self.cached_x9 = None
        self.cached_tau9 = None
        self.executed_in_chunk: list[np.ndarray] = []

    def _make_obs(self, req: dict[str, Any]):
        from openpi.models.model import Observation

        enc = encode_pi05_observation(
            req["head_rgb"], req["wrist_rgb"], req["qpos"], self.stats, self.prompt, self.tokenizer
        )
        return Observation(
            images={
                k: torch.as_tensor(v[None, ...], device=self.device, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
                for k, v in enc["images"].items()
            },
            image_masks={k: torch.as_tensor([v], device=self.device, dtype=torch.bool) for k, v in enc["image_masks"].items()},
            state=torch.as_tensor(enc["state"][None, ...], device=self.device, dtype=torch.float32),
            tokenized_prompt=torch.as_tensor(enc["tokenized_prompt"][None, ...], device=self.device, dtype=torch.long),
            tokenized_prompt_mask=torch.as_tensor(
                enc["tokenized_prompt_mask"][None, ...], device=self.device, dtype=torch.bool
            ),
        )

    def _make_tactile(self, req: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        f12 = extract_bilateral_f6(req["ml_128"], req["mr_128"]).reshape(12)
        f6_n = quantile_normalize(f12, self.stats["tactile"]).reshape(1, 2, 6)
        tl = self.t3_prep(Image.fromarray(req["tac_left_rgb"]))
        tr = self.t3_prep(Image.fromarray(req["tac_right_rgb"]))
        deform = torch.stack([tl, tr], dim=0).unsqueeze(0)  # (1, 2, 3, 224, 224)
        return (
            torch.as_tensor(f6_n, device=self.device, dtype=torch.float32),
            deform.to(self.device, dtype=torch.float32),
        )

    def _make_rtc_prefix(self, executed: list[np.ndarray], anchor: np.ndarray) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not executed:
            return None, None
        n = min(len(executed), ACTION_HORIZON - 1)
        arr = np.stack(executed[:n], axis=0)
        delta_n = quantile_normalize(to_delta_actions(arr, anchor), self.stats["actions"])
        buf = np.zeros((1, ACTION_HORIZON, 32), dtype=np.float32)
        buf[0, :n, :8] = delta_n
        mask = torch.arange(ACTION_HORIZON, device=self.device)[None] < n
        return torch.as_tensor(buf, device=self.device, dtype=torch.float32), mask

    @torch.no_grad()
    def act(self, req: dict[str, Any]) -> np.ndarray:
        qpos = np.asarray(req["qpos"], dtype=np.float32)

        if self.mode == "pi05_base":
            if self.chunk_abs is None or self.chunk_cursor >= self.slow_execute_steps:
                obs = self._make_obs(req)
                self.chunk_anchor = qpos.copy()
                # Sample pure 10-step flow matching chunk
                pred_32 = self.base.sample_actions(self.device, obs, num_steps=10)[0].float().cpu().numpy()
                self.chunk_abs = decode_delta_actions(pred_32, self.chunk_anchor, self.stats)
                self.chunk_cursor = 0
            action = self.chunk_abs[self.chunk_cursor].copy()
            self.chunk_cursor += 1
            return action

        # CasViTac Dual-Frequency 6+3+1 MoT:
        #   - Every `slow_execute_steps` (e.g. 16): run 6 base + 3 context -> cache (basis, x9, tau9)
        #   - Every `fast_correction_period` (e.g. 4): run 1 fast tactile refinement with live tactile + RTC prefix!
        need_slow = self.chunk_abs is None or self.chunk_cursor >= self.slow_execute_steps
        if need_slow:
            obs = self._make_obs(req)
            f6, deform = self._make_tactile(req)
            self.chunk_anchor = qpos.copy()
            self.executed_in_chunk = []
            self.cached_basis, self.cached_x9, self.cached_tau9 = self.mot.slow_generate_to_x9(obs, f6, deform)
            pred_32 = self.mot.fast_refine_step(
                self.cached_basis, self.cached_x9, self.cached_tau9, f6, deform
            )[0].float().cpu().numpy()
            self.chunk_abs = decode_delta_actions(pred_32, self.chunk_anchor, self.stats)
            self.chunk_cursor = 0
        elif self.chunk_cursor % self.fast_correction_period == 0:
            f6, deform = self._make_tactile(req)
            hard_p, p_mask = self._make_rtc_prefix(self.executed_in_chunk, self.chunk_anchor)
            pred_32 = self.mot.fast_refine_step(
                self.cached_basis,
                self.cached_x9,
                self.cached_tau9,
                f6,
                deform,
                hard_prefix=hard_p,
                prefix_mask=p_mask,
            )[0].float().cpu().numpy()
            self.chunk_abs = decode_delta_actions(pred_32, self.chunk_anchor, self.stats)

        action = self.chunk_abs[self.chunk_cursor].copy()
        self.executed_in_chunk.append(action.copy())
        self.chunk_cursor += 1
        return action


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pi05_base", "casvitac_mot"), required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/public/home/sunyihan/redesign_c6_20261011/pi05_cache/big_vision/paligemma_tokenizer.model"),
    )
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--slow-execute-steps", type=int, default=16)
    parser.add_argument("--fast-correction-period", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    server = CasViTacPolicyServer(
        args.mode,
        args.ckpt_dir,
        args.tokenizer,
        device,
        slow_execute_steps=args.slow_execute_steps,
        fast_correction_period=args.fast_correction_period,
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", args.port))
    sock.listen(1)
    print(f"CASVITAC_SERVER_READY mode={args.mode} port={args.port}", flush=True)

    conn, _ = sock.accept()
    try:
        while True:
            req = recv_msg(conn)
            cmd = req.get("cmd")
            if cmd == "reset":
                server.reset()
                send_msg(conn, {"ok": True})
            elif cmd == "act":
                act = server.act(req)
                send_msg(conn, {"action": act})
            elif cmd == "shutdown":
                send_msg(conn, {"ok": True})
                break
            else:
                send_msg(conn, {"error": f"Unknown cmd: {cmd}"})
    finally:
        conn.close()
        sock.close()


if __name__ == "__main__":
    main()

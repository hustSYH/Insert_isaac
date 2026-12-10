"""Aggregate 45-episode closed-loop evaluation results across ID, OOD-Interp, and OOD-Extrap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def summarize_dir(eval_dir: Path) -> dict:
    records = []
    for p in sorted(eval_dir.glob("ep_*/result.json")):
        records.append(json.loads(p.read_text(encoding="utf-8")))

    by_split: dict[str, list[dict]] = {}
    for r in records:
        by_split.setdefault(r["split"], []).append(r)

    def _agg(items: list[dict]) -> dict:
        n = len(items)
        if n == 0:
            return {"n": 0}
        succ = [1.0 if r.get("success") else 0.0 for r in items]
        strict = [1.0 if r.get("strict_success_0p5mm") else 0.0 for r in items]
        f_grasp = [1.0 if r.get("funnel", {}).get("grasped") else 0.0 for r in items]
        f_ext = [1.0 if r.get("funnel", {}).get("extracted") else 0.0 for r in items]
        f_ent = [1.0 if r.get("funnel", {}).get("entered_bore") else 0.0 for r in items]
        f_seat = [1.0 if r.get("funnel", {}).get("seated") else 0.0 for r in items]
        succ_r = [r["metrics"]["radial_error_mm"] for r in items if r.get("success") and r.get("metrics")]
        succ_t = [r["physics_seconds"] for r in items if r.get("success") and "physics_seconds" in r]
        return {
            "n": n,
            "success_rate": round(100.0 * float(np.mean(succ)), 1),
            "strict_0p5mm_rate": round(100.0 * float(np.mean(strict)), 1),
            "grasp_rate": round(100.0 * float(np.mean(f_grasp)), 1),
            "extract_rate": round(100.0 * float(np.mean(f_ext)), 1),
            "enter_bore_rate": round(100.0 * float(np.mean(f_ent)), 1),
            "seated_rate": round(100.0 * float(np.mean(f_seat)), 1),
            "mean_succ_r_err_mm": round(float(np.mean(succ_r)), 3) if succ_r else None,
            "mean_succ_time_s": round(float(np.mean(succ_t)), 2) if succ_t else None,
            "errors": sum(1 for r in items if r.get("status") == "ERROR"),
        }

    summary = {
        "eval_dir": str(eval_dir),
        "total_completed": len(records),
        "overall": _agg(records),
        "splits": {sp: _agg(by_split.get(sp, [])) for sp in ("eval_id", "eval_ood_interp", "eval_ood_extrap")},
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out = [summarize_dir(d) for d in args.eval_dirs]
    txt = json.dumps(out, indent=2)
    print(txt)
    if args.out is not None:
        args.out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Generate and validate the frozen experiment splits manifest for insert_plug_isaac.

Produces configs/insert_plug_splits_v2.json containing:
  - baseline_train_id : 100 eps (exact insert_plug_positions_v2.yaml pos0..pos99, 100% clean)
  - casvitac_train_id : 200 eps (130 clean [pos0..pos99 + 30 extra ID ring] + 70 recovery:
                                 25 above_hole_realign + 25 rim_contact_search +
                                 10 off_rim_descend + 10 jammed_edge_descend)
  - val_id            :  10 eps (held-out ID ring, clean)
  - eval_id           :  30 eps (held-out ID ring, clean)
  - eval_ood_interp   :  25 eps (inner 4cm x 4cm OOD interpolation core, clean)
  - eval_ood_extrap   :  25 eps (outer 2.5cm C-collar OOD extrapolation band, clean)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from layouts import (
    check_holder_visibility,
    check_robot_reachability,
    get_region_bounds,
    point_in_region,
    sample_recovery_spec,
    sample_stratified_ood_extrap_points,
    sample_stratified_ood_interp_points,
    sample_stratified_ring_points,
)


def _pair_points_with_min_sep(
    rng: np.random.Generator,
    src_pts: list[list[float]],
    tgt_pts: list[list[float]],
    min_sep: float,
) -> list[tuple[list[float], list[float]]]:
    """Pair source and target point lists one-to-one while guaranteeing min_sep for every pair."""
    assert len(src_pts) == len(tgt_pts)
    n = len(src_pts)
    for _ in range(2000):
        perm = rng.permutation(n)
        ok = True
        for i in range(n):
            sx, sy = src_pts[i]
            tx, ty = tgt_pts[int(perm[i])]
            if math.hypot(sx - tx, sy - ty) < min_sep:
                ok = False
                break
        if ok:
            return [(src_pts[i], tgt_pts[int(perm[i])]) for i in range(n)]
    raise RuntimeError(f"Failed to pair {n} layouts with min_sep={min_sep}")


def _validate_pair(
    src_xy: list[float],
    tgt_xy: list[float],
    region: str,
    cfg: dict,
) -> dict[str, Any]:
    min_sep = float(cfg["holder"]["min_separation_m"])
    sep = math.hypot(src_xy[0] - tgt_xy[0], src_xy[1] - tgt_xy[1])
    if sep < min_sep - 1e-9:
        raise ValueError(f"Separation {sep:.4f} < {min_sep:.4f} for src={src_xy}, tgt={tgt_xy}")
    if not point_in_region(src_xy, region, "source", cfg):
        raise ValueError(f"Source {src_xy} outside {region}")
    if not point_in_region(tgt_xy, region, "target", cfg):
        raise ValueError(f"Target {tgt_xy} outside {region}")
    if not check_robot_reachability(src_xy) or not check_robot_reachability(tgt_xy):
        raise ValueError(f"Reachability failed for src={src_xy}, tgt={tgt_xy}")
    vis_s = check_holder_visibility(src_xy, cfg)
    vis_t = check_holder_visibility(tgt_xy, cfg)
    if not vis_s["visible"] or not vis_t["visible"]:
        raise ValueError(f"Visibility failed: src={vis_s}, tgt={vis_t}")
    return {
        "separation_m": float(sep),
        "min_edge_margin_px": float(min(vis_s["min_edge_margin_px"], vis_t["min_edge_margin_px"])),
    }


def _build_stratified_pairs(
    seed: int,
    n_points: int,
    region: str,
    cfg: dict,
) -> list[tuple[list[float], list[float]]]:
    ring = cfg["v2_ring"]
    min_sep = float(cfg["holder"]["min_separation_m"])
    for attempt in range(50):
        rng = np.random.default_rng(seed + attempt * 9973)
        if region == "id_ring":
            src = sample_stratified_ring_points(rng, ring["source_center_xy"], ring["outer_side_m"], ring["ood_side_m"], n_points)
            tgt = sample_stratified_ring_points(rng, ring["target_center_xy"], ring["outer_side_m"], ring["ood_side_m"], n_points)
        elif region == "ood_interp":
            src = sample_stratified_ood_interp_points(rng, ring["source_center_xy"], ring["ood_side_m"], n_points)
            tgt = sample_stratified_ood_interp_points(rng, ring["target_center_xy"], ring["ood_side_m"], n_points)
        elif region == "ood_extrap":
            src = sample_stratified_ood_extrap_points(rng, cfg, "source", n_points)
            tgt = sample_stratified_ood_extrap_points(rng, cfg, "target", n_points)
        else:
            raise ValueError(f"Unknown region: {region}")
        try:
            pairs = _pair_points_with_min_sep(rng, src, tgt, min_sep)
            for s, t in pairs:
                _validate_pair(s, t, region, cfg)
            return pairs
        except ValueError:
            continue
    raise RuntimeError(f"Failed to generate valid stratified pairs for region={region}, n={n_points}")


def generate_splits_manifest(scene_path: Path, positions_yaml_path: Path) -> dict[str, Any]:
    cfg = json.loads(scene_path.read_text(encoding="utf-8"))
    v2_data = yaml.safe_load(positions_yaml_path.read_text(encoding="utf-8"))
    v2_rows = v2_data["positions"]
    if len(v2_rows) != 100:
        raise ValueError(f"Expected 100 positions in {positions_yaml_path}, got {len(v2_rows)}")

    # 1. baseline_train_id: exact 100 clean layouts from insert_plug_positions_v2.yaml
    baseline_train_id: list[dict[str, Any]] = []
    for idx, row in enumerate(v2_rows):
        src = [float(v) for v in row["source_xy"]]
        tgt = [float(v) for v in row["target_xy"]]
        check = _validate_pair(src, tgt, "id_ring", cfg)
        baseline_train_id.append(
            {
                "episode_index": idx,
                "split": "baseline_train_id",
                "seed": idx,
                "source_tag": row.get("name", f"pos{idx}"),
                "region": "id_ring",
                "source_xy": src,
                "target_xy": tgt,
                "recovery": {"mode": "clean", "submode": None},
                "checks": check,
            }
        )

    # 2. casvitac_train_id: 200 layouts = 130 clean (100 base + 30 extra ID ring) + 70 recovery
    casvitac_train_id: list[dict[str, Any]] = []
    for idx, ep in enumerate(baseline_train_id):
        casvitac_train_id.append(
            {
                "episode_index": idx,
                "split": "casvitac_train_id",
                "seed": idx,
                "source_tag": ep["source_tag"],
                "region": "id_ring",
                "source_xy": list(ep["source_xy"]),
                "target_xy": list(ep["target_xy"]),
                "recovery": {"mode": "clean", "submode": None},
                "checks": dict(ep["checks"]),
            }
        )

    extra_clean_pairs = _build_stratified_pairs(seed=20261201, n_points=30, region="id_ring", cfg=cfg)
    for k, (src, tgt) in enumerate(extra_clean_pairs):
        idx = 100 + k
        check = _validate_pair(src, tgt, "id_ring", cfg)
        casvitac_train_id.append(
            {
                "episode_index": idx,
                "split": "casvitac_train_id",
                "seed": idx,
                "source_tag": f"extra_clean_{k:02d}",
                "region": "id_ring",
                "source_xy": src,
                "target_xy": tgt,
                "recovery": {"mode": "clean", "submode": None},
                "checks": check,
            }
        )

    # 70 recovery layouts across the In-D ring — stratify EACH recovery sub-mode independently
    # across all 4 ring faces (+X, -X, +Y, -Y) so no sub-mode is spatially skewed:
    # 25 above_hole_realign + 25 rim_contact_search + 10 off_rim_descend + 10 jammed_edge_descend
    recovery_groups: list[tuple[str, str | None, int, int]] = [
        ("above_hole_realign", None, 25, 20261211),
        ("rim_contact_search", None, 25, 20261221),
        ("misaligned_descend_retract_reinsert", "off_rim_descend", 10, 20261231),
        ("misaligned_descend_retract_reinsert", "jammed_edge_descend", 10, 20261241),
    ]
    rec_rng = np.random.default_rng(20261299)
    k = 0
    for mode, submode, count, grp_seed in recovery_groups:
        grp_pairs = _build_stratified_pairs(seed=grp_seed, n_points=count, region="id_ring", cfg=cfg)
        for src, tgt in grp_pairs:
            idx = 130 + k
            check = _validate_pair(src, tgt, "id_ring", cfg)
            rec_spec = sample_recovery_spec(rec_rng, mode, submode, src, tgt, cfg)
            casvitac_train_id.append(
                {
                    "episode_index": idx,
                    "split": "casvitac_train_id",
                    "seed": idx,
                    "source_tag": f"recovery_{k:02d}_{submode or mode}",
                    "region": "id_ring",
                    "source_xy": src,
                    "target_xy": tgt,
                    "recovery": rec_spec,
                    "checks": check,
                }
            )
            k += 1
    assert k == 70

    # 3. Shared Val & Eval splits (100% clean)
    def _pack_clean_split(split_name: str, region: str, pairs: list[tuple[list[float], list[float]]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, (src, tgt) in enumerate(pairs):
            check = _validate_pair(src, tgt, region, cfg)
            out.append(
                {
                    "episode_index": idx,
                    "split": split_name,
                    "seed": idx,
                    "source_tag": f"{split_name}_{idx:02d}",
                    "region": region,
                    "source_xy": src,
                    "target_xy": tgt,
                    "recovery": {"mode": "clean", "submode": None},
                    "checks": check,
                }
            )
        return out

    val_id = _pack_clean_split("val_id", "id_ring", _build_stratified_pairs(seed=20261301, n_points=10, region="id_ring", cfg=cfg))
    eval_id = _pack_clean_split("eval_id", "id_ring", _build_stratified_pairs(seed=20261401, n_points=30, region="id_ring", cfg=cfg))
    eval_ood_interp = _pack_clean_split(
        "eval_ood_interp",
        "ood_interp",
        _build_stratified_pairs(seed=20261501, n_points=25, region="ood_interp", cfg=cfg),
    )
    eval_ood_extrap = _pack_clean_split(
        "eval_ood_extrap",
        "ood_extrap",
        _build_stratified_pairs(seed=20261601, n_points=25, region="ood_extrap", cfg=cfg),
    )

    splits = {
        "baseline_train_id": baseline_train_id,
        "casvitac_train_id": casvitac_train_id,
        "val_id": val_id,
        "eval_id": eval_id,
        "eval_ood_interp": eval_ood_interp,
        "eval_ood_extrap": eval_ood_extrap,
    }

    # Summarize recovery breakdown for quick auditability
    rec_counts: dict[str, int] = {}
    for ep in casvitac_train_id:
        r = ep["recovery"]
        key = r["mode"] if not r.get("submode") else f"{r['mode']}:{r['submode']}"
        rec_counts[key] = rec_counts.get(key, 0) + 1

    return {
        "schema": "insert_plug_experiment_splits_v2",
        "scene_config": scene_path.name,
        "base_positions_yaml": positions_yaml_path.name,
        "region_bounds_m": get_region_bounds(cfg),
        "summary": {
            "counts": {name: len(rows) for name, rows in splits.items()},
            "baseline_act_rdp_recovery_count": 0,
            "casvitac_train_breakdown": rec_counts,
        },
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "insert_plug_scene.json",
    )
    parser.add_argument(
        "--positions-yaml",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "insert_plug_positions_v2.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "insert_plug_splits_v2.json",
    )
    args = parser.parse_args()
    manifest = generate_splits_manifest(args.scene, args.positions_yaml)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()

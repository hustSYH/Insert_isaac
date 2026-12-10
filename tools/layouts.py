"""Deterministic In-D / OOD-Interp / OOD-Extrap layout sampler and split utilities.

Matches Jaymeeeee/MuJoCo insert_plug v2 square-ring geometry and extends it with:
  - Non-overlapping outer C-collar OOD-Extrapolation region (v2_ood_extrap)
  - Exact OpenGL pinhole projection matching insert_plug_task.py head camera
  - Frozen experiment split manifest loading (baseline_train_id, casvitac_train_id,
    val_id, eval_id, eval_ood_interp, eval_ood_extrap)
  - Recovery trajectory parameterization for CasViTac (clean + 3 recovery modes)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

LEGACY_SPLITS = ("base", "v2_train_yaml", "v2_ind", "v2_ood", "v2_ood_extrap")
MANIFEST_SPLITS = (
    "baseline_train_id",
    "casvitac_train_id",
    "val_id",
    "eval_id",
    "eval_ood_interp",
    "eval_ood_extrap",
)
ALL_SPLITS = LEGACY_SPLITS + MANIFEST_SPLITS


def get_region_bounds(cfg: dict) -> dict[str, dict[str, Any]]:
    """Return exact tabletop XY bounds (meters) for Source and Target regions."""
    ring = cfg["v2_ring"]
    oh = float(ring["outer_side_m"]) / 2.0
    ih = float(ring["ood_side_m"]) / 2.0
    margin = float(ring.get("extrap_margin_m", 0.025))
    inner_y_abs = float(ring.get("extrap_inner_y_abs_m", 0.015))

    def _r9(v: float) -> float:
        return round(float(v), 9)

    bounds: dict[str, dict[str, Any]] = {}
    for side, key in (("source", "source_center_xy"), ("target", "target_center_xy")):
        cx, cy = float(ring[key][0]), float(ring[key][1])
        id_x = [_r9(cx - oh), _r9(cx + oh)]
        id_y = [_r9(cy - oh), _r9(cy + oh)]
        ood_x = [_r9(cx - ih), _r9(cx + ih)]
        ood_y = [_r9(cy - ih), _r9(cy + ih)]
        ext_x = [_r9(cx - oh - margin), _r9(cx + oh + margin)]
        if side == "source":
            # Source sits at y < 0; clamp inner y at -inner_y_abs to never cross y=0.
            ext_y = [_r9(cy - oh - margin), _r9(min(cy + oh, -inner_y_abs))]
        else:
            # Target sits at y > 0; clamp inner y at +inner_y_abs to never cross y=0.
            ext_y = [_r9(max(cy - oh, inner_y_abs)), _r9(cy + oh + margin)]
        bounds[side] = {
            "center_xy": [_r9(cx), _r9(cy)],
            "id_outer_x": id_x,
            "id_outer_y": id_y,
            "ood_interp_x": ood_x,
            "ood_interp_y": ood_y,
            "ood_extrap_x": ext_x,
            "ood_extrap_y": ext_y,
        }
    return bounds


def point_in_region(xy: list[float] | np.ndarray, region: str, side: str, cfg: dict, eps: float = 1e-12) -> bool:
    """Return True iff 2D point xy belongs to region ('id_ring', 'ood_interp', 'ood_extrap') on side ('source'|'target')."""
    b = get_region_bounds(cfg)[side]
    x, y = float(xy[0]), float(xy[1])
    in_ood_core = (
        (b["ood_interp_x"][0] - eps <= x <= b["ood_interp_x"][1] + eps)
        and (b["ood_interp_y"][0] - eps <= y <= b["ood_interp_y"][1] + eps)
    )
    in_id_box = (
        (b["id_outer_x"][0] - eps <= x <= b["id_outer_x"][1] + eps)
        and (b["id_outer_y"][0] - eps <= y <= b["id_outer_y"][1] + eps)
    )
    in_ext_box = (
        (b["ood_extrap_x"][0] - eps <= x <= b["ood_extrap_x"][1] + eps)
        and (b["ood_extrap_y"][0] - eps <= y <= b["ood_extrap_y"][1] + eps)
    )
    if region == "ood_interp":
        return in_ood_core
    if region == "id_ring":
        # Strictly exclude inner OOD core (including its boundary) so regions partition cleanly.
        return in_id_box and not in_ood_core
    if region == "ood_extrap":
        strictly_outside_id = (
            x < b["id_outer_x"][0] - eps
            or x > b["id_outer_x"][1] + eps
            or y < b["id_outer_y"][0] - eps
            or y > b["id_outer_y"][1] + eps
        )
        return in_ext_box and strictly_outside_id
    raise ValueError(f"Unknown region: {region}")


def project_world_to_head_camera(pts_world: np.ndarray | list[list[float]], cfg: dict) -> np.ndarray:
    """Project 3D world coordinates (N, 3) to head camera pixel coordinates (u, v) in (N, 2).

    Matches the exact OpenGL look_at_opengl + PinholeCameraCfg in insert_plug_task.py.
    """
    head = cfg["cameras"]["head"]
    eye = np.asarray(head["eye"], dtype=np.float64)
    target = np.asarray(head["target"], dtype=np.float64)
    width = float(head["width"])
    height = float(head["height"])
    fovy_rad = math.radians(float(head["fovy_deg"]))

    z_cam = eye - target
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), z_cam)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    rot_wc = np.column_stack((x_cam, y_cam, z_cam))

    fy = (height / 2.0) / math.tan(fovy_rad / 2.0)
    fx = fy
    cx = width / 2.0
    cy = height / 2.0

    pts = np.atleast_2d(np.asarray(pts_world, dtype=np.float64))
    p_cam = (pts - eye) @ rot_wc
    depth = -p_cam[:, 2]
    if np.any(depth <= 1e-6):
        raise ValueError("One or more world points are behind the head camera plane")
    u = cx + fx * (p_cam[:, 0] / depth)
    v = cy - fy * (p_cam[:, 1] / depth)
    return np.column_stack((u, v))


def check_holder_visibility(
    xy: list[float] | np.ndarray,
    cfg: dict,
    *,
    min_margin_px: float = 25.0,
    min_v_px: float = 90.0,
) -> dict[str, Any]:
    """Verify all 8 corners of a holder placed at xy are inside the head camera FOV and clear of robot base."""
    hw = float(cfg["holder"]["outer_width_m"]) / 2.0
    rim_z = float(cfg["holder"]["rim_z_m"])
    head = cfg["cameras"]["head"]
    w, h = float(head["width"]), float(head["height"])
    x, y = float(xy[0]), float(xy[1])
    corners = np.array(
        [[x + dx, y + dy, dz] for dx in (-hw, hw) for dy in (-hw, hw) for dz in (0.0, rim_z)],
        dtype=np.float64,
    )
    uv = project_world_to_head_camera(corners, cfg)
    u_min, u_max = float(uv[:, 0].min()), float(uv[:, 0].max())
    v_min, v_max = float(uv[:, 1].min()), float(uv[:, 1].max())
    edge_margin = min(u_min, w - u_max, v_min, h - v_max)
    visible = bool(edge_margin >= min_margin_px and v_min >= min_v_px)
    return {
        "visible": visible,
        "min_edge_margin_px": edge_margin,
        "u_range": [u_min, u_max],
        "v_range": [v_min, v_max],
    }


def check_robot_reachability(
    xy: list[float] | np.ndarray,
    *,
    min_r_m: float = 0.35,
    max_r_m: float = 0.62,
) -> bool:
    """Check Franka Panda comfortable planar workspace radius from robot base (0, 0)."""
    r = float(math.hypot(float(xy[0]), float(xy[1])))
    return min_r_m <= r <= max_r_m


def _sample_ring_point(rng: np.random.Generator, center_xy: list[float], outer_side: float, ood_side: float) -> list[float]:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    oh = outer_side / 2.0
    ih = ood_side / 2.0
    for _ in range(1000):
        x = rng.uniform(cx - oh, cx + oh)
        y = rng.uniform(cy - oh, cy + oh)
        if abs(x - cx) > ih or abs(y - cy) > ih:
            return [float(x), float(y)]
    raise RuntimeError("Failed to sample In-D ring point")


def _sample_ood_point(rng: np.random.Generator, center_xy: list[float], ood_side: float) -> list[float]:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    ih = ood_side / 2.0
    x = rng.uniform(cx - ih, cx + ih)
    y = rng.uniform(cy - ih, cy + ih)
    return [float(x), float(y)]


def _extrap_strips(cfg: dict, side: str) -> list[tuple[str, float, float, float, float, float]]:
    """Decompose the C-collar OOD-Extrap region into 3 disjoint exact rectangles (name, x0, x1, y0, y1, area)."""
    b = get_region_bounds(cfg)[side]
    ex0, ex1 = b["ood_extrap_x"]
    ey0, ey1 = b["ood_extrap_y"]
    ix0, ix1 = b["id_outer_x"]
    iy0, iy1 = b["id_outer_y"]
    strips: list[tuple[str, float, float, float, float, float]] = [
        ("neg_x_strip", ex0, ix0, ey0, ey1, (ix0 - ex0) * (ey1 - ey0)),
        ("pos_x_strip", ix1, ex1, ey0, ey1, (ex1 - ix1) * (ey1 - ey0)),
    ]
    if side == "source":
        strips.append(("outer_y_strip", ix0, ix1, ey0, iy0, (ix1 - ix0) * (iy0 - ey0)))
    else:
        strips.append(("outer_y_strip", ix0, ix1, iy1, ey1, (ix1 - ix0) * (ey1 - iy1)))
    return [s for s in strips if s[5] > 1e-12]


def _sample_ood_extrap_point(rng: np.random.Generator, cfg: dict, side: str) -> list[float]:
    strips = _extrap_strips(cfg, side)
    areas = np.array([s[5] for s in strips], dtype=np.float64)
    probs = areas / areas.sum()
    idx = int(rng.choice(len(strips), p=probs))
    _, x0, x1, y0, y1, _ = strips[idx]
    eps = 1e-5
    x = rng.uniform(x0 + eps, x1 - eps)
    y = rng.uniform(y0 + eps, y1 - eps)
    return [float(x), float(y)]


def sample_stratified_ring_points(
    rng: np.random.Generator,
    center_xy: list[float],
    outer_side: float,
    ood_side: float,
    n_points: int,
) -> list[list[float]]:
    """Equal-area square-ring stratified sampling across the 4 trapezoidal faces."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    r_in = float(ood_side) / 2.0
    r_out = float(outer_side) / 2.0
    # Allocate counts evenly across the 4 ring faces (0:+x, 1:+y, 2:-x, 3:-y)
    base_n = n_points // 4
    rem = n_points % 4
    face_order = rng.permutation(4).tolist()
    face_counts = [base_n + (1 if f in face_order[:rem] else 0) for f in range(4)]

    pts: list[list[float]] = []
    eps = 1e-5
    for face, cnt in enumerate(face_counts):
        if cnt == 0:
            continue
        # Equal-area stratification in r^2 and tangent u in [-1, 1]
        u_perm = rng.permutation(cnt)
        for k in range(cnt):
            r2_lo = r_in * r_in + (r_out * r_out - r_in * r_in) * (k / float(cnt))
            r2_hi = r_in * r_in + (r_out * r_out - r_in * r_in) * ((k + 1) / float(cnt))
            r = math.sqrt(rng.uniform(r2_lo + eps * (r2_hi - r2_lo), r2_hi - eps * (r2_hi - r2_lo)))
            t_idx = int(u_perm[k])
            t_lo = -1.0 + 2.0 * (t_idx / float(cnt))
            t_hi = -1.0 + 2.0 * ((t_idx + 1) / float(cnt))
            t = rng.uniform(t_lo + 0.05 * (t_hi - t_lo), t_hi - 0.05 * (t_hi - t_lo))
            if face == 0:  # +x
                x, y = cx + r, cy + r * t
            elif face == 1:  # +y
                x, y = cx - r * t, cy + r
            elif face == 2:  # -x
                x, y = cx - r, cy - r * t
            else:  # -y
                x, y = cx + r * t, cy - r
            pts.append([float(x), float(y)])
    order = rng.permutation(len(pts))
    return [pts[int(i)] for i in order]


def sample_stratified_ood_interp_points(
    rng: np.random.Generator,
    center_xy: list[float],
    ood_side: float,
    n_points: int,
) -> list[list[float]]:
    """Stratified jittered grid sampling inside the inner OOD-Interp square."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    ih = float(ood_side) / 2.0
    g = int(math.ceil(math.sqrt(n_points)))
    cells = [(i, j) for i in range(g) for j in range(g)]
    rng.shuffle(cells)
    cells = cells[:n_points]
    step = float(ood_side) / float(g)
    pad = 0.08 * step
    pts: list[list[float]] = []
    for i, j in cells:
        x0 = cx - ih + i * step
        y0 = cy - ih + j * step
        x = rng.uniform(x0 + pad, x0 + step - pad)
        y = rng.uniform(y0 + pad, y0 + step - pad)
        pts.append([float(x), float(y)])
    return pts


def sample_stratified_ood_extrap_points(
    rng: np.random.Generator,
    cfg: dict,
    side: str,
    n_points: int,
) -> list[list[float]]:
    """Area-proportional stratified sampling across the 3 C-collar outer strips."""
    strips = _extrap_strips(cfg, side)
    areas = np.array([s[5] for s in strips], dtype=np.float64)
    raw = areas / areas.sum() * n_points
    counts = np.floor(raw).astype(int)
    rem = n_points - int(counts.sum())
    if rem > 0:
        frac_order = np.argsort(-(raw - counts))
        for idx in frac_order[:rem]:
            counts[idx] += 1

    pts: list[list[float]] = []
    for (name, x0, x1, y0, y1, _), cnt in zip(strips, counts.tolist()):
        if cnt <= 0:
            continue
        dx = x1 - x0
        dy = y1 - y0
        # Stratify along the longer axis of each strip, jittered in the shorter axis
        pad_x = min(0.0015, 0.12 * dx)
        pad_y = min(0.0015, 0.12 * dy)
        for k in range(cnt):
            if dy >= dx:
                sy0 = y0 + (dy * k) / cnt
                sy1 = y0 + (dy * (k + 1)) / cnt
                x = rng.uniform(x0 + pad_x, x1 - pad_x)
                y = rng.uniform(sy0 + 0.08 * (sy1 - sy0), sy1 - 0.08 * (sy1 - sy0))
            else:
                sx0 = x0 + (dx * k) / cnt
                sx1 = x0 + (dx * (k + 1)) / cnt
                x = rng.uniform(sx0 + 0.08 * (sx1 - sx0), sx1 - 0.08 * (sx1 - sx0))
                y = rng.uniform(y0 + pad_y, y1 - pad_y)
            pts.append([float(x), float(y)])
    order = rng.permutation(len(pts))
    return [pts[int(i)] for i in order]


def sample_recovery_spec(
    rng: np.random.Generator,
    mode: str,
    submode: str | None,
    source_xy: list[float],
    target_xy: list[float],
    cfg: dict,
) -> dict[str, Any]:
    """Build a deterministic, collision-checked recovery specification for a single episode."""
    if mode == "clean":
        return {"mode": "clean", "submode": None}

    rec_cfg = cfg["recovery"]
    tx, ty = float(target_xy[0]), float(target_xy[1])
    sx, sy = float(source_xy[0]), float(source_xy[1])

    if mode == "above_hole_realign":
        p = rec_cfg["above_hole_realign"]
        r = float(rng.uniform(p["offset_r_range_m"][0], p["offset_r_range_m"][1]))
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dx, dy = r * math.cos(ang), r * math.sin(ang)
        return {
            "mode": "above_hole_realign",
            "submode": None,
            "offset_xy_m": [float(dx), float(dy)],
            "offset_r_mm": float(r * 1000.0),
            "angle_deg": float(math.degrees(ang)),
            "hover_z_m": float(p["hover_z_m"]),
            "pause_steps": int(p["pause_steps"]),
            "realign_speed": float(p["realign_speed"]),
        }

    if mode == "rim_contact_search":
        p = rec_cfg["rim_contact_search"]
        r = float(rng.uniform(p["offset_r_range_m"][0], p["offset_r_range_m"][1]))
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dx, dy = r * math.cos(ang), r * math.sin(ang)
        return {
            "mode": "rim_contact_search",
            "submode": None,
            "offset_xy_m": [float(dx), float(dy)],
            "offset_r_mm": float(r * 1000.0),
            "angle_deg": float(math.degrees(ang)),
            "pre_contact_z_m": float(p["pre_contact_z_m"]),
            "contact_probe_z_m": float(p["contact_probe_z_m"]),
            "relief_z_m": float(p["relief_z_m"]),
            "probe_speed": float(p["probe_speed"]),
            "pause_steps": int(p["pause_steps"]),
            "realign_speed": float(p["realign_speed"]),
        }

    if mode == "misaligned_descend_retract_reinsert":
        holder_hw = float(cfg["holder"]["outer_width_m"]) / 2.0
        shaft_r = float(cfg["bolt"]["shaft_radius_m"])

        if submode == "off_rim_descend":
            p = rec_cfg["misaligned_descend_retract_reinsert"]["off_rim_descend"]
            min_src_clr = float(p.get("min_source_clearance_m", 0.035))
            min_wall_clr = float(p.get("min_target_wall_clearance_m", 0.0020))
            # Prefer +/-X (perpendicular to world-Y GelSight fingers) so gripper fingers
            # cleanly clear the green holder rim while bolt shaft descends beside the wall.
            for _ in range(300):
                base_ang = float(rng.choice([0.0, math.pi]))
                ang = base_ang + float(rng.uniform(-math.radians(22.0), math.radians(22.0)))
                r = float(rng.uniform(p["offset_r_range_m"][0], p["offset_r_range_m"][1]))
                dx, dy = r * math.cos(ang), r * math.sin(ang)
                # Explicit shaft-to-target-holder outer wall clearance check (25x25 mm square)
                cx_box = max(-holder_hw, min(holder_hw, dx))
                cy_box = max(-holder_hw, min(holder_hw, dy))
                shaft_wall_clr = math.hypot(dx - cx_box, dy - cy_box) - shaft_r
                if shaft_wall_clr < min_wall_clr:
                    continue
                cand = [tx + dx, ty + dy]
                dist_src = math.hypot(cand[0] - sx, cand[1] - sy)
                if dist_src >= min_src_clr and check_robot_reachability(cand):
                    vis = check_holder_visibility(cand, cfg, min_margin_px=20.0, min_v_px=88.0)
                    if vis["visible"]:
                        return {
                            "mode": "misaligned_descend_retract_reinsert",
                            "submode": "off_rim_descend",
                            "offset_xy_m": [float(dx), float(dy)],
                            "offset_r_mm": float(r * 1000.0),
                            "angle_deg": float(math.degrees(ang) % 360.0),
                            "descend_z_m": float(p["descend_z_m"]),
                            "retract_z_m": float(p["retract_z_m"]),
                            "descend_speed": float(p["descend_speed"]),
                            "retract_speed": float(p["retract_speed"]),
                            "pause_steps": int(p["pause_steps"]),
                            "realign_speed": float(p["realign_speed"]),
                        }
            raise RuntimeError(f"Failed to sample safe off_rim_descend offset for target={target_xy}, source={source_xy}")

        if submode == "jammed_edge_descend":
            p = rec_cfg["misaligned_descend_retract_reinsert"]["jammed_edge_descend"]
            max_axis_offset = holder_hw - shaft_r  # keep full bolt shaft inside 25x25 mm rim (zero outer overhang)
            for _ in range(300):
                r = float(rng.uniform(p["offset_r_range_m"][0], p["offset_r_range_m"][1]))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dx, dy = r * math.cos(ang), r * math.sin(ang)
                if max(abs(dx), abs(dy)) <= max_axis_offset + 1e-9:
                    return {
                        "mode": "misaligned_descend_retract_reinsert",
                        "submode": "jammed_edge_descend",
                        "offset_xy_m": [float(dx), float(dy)],
                        "offset_r_mm": float(r * 1000.0),
                        "angle_deg": float(math.degrees(ang)),
                        "descend_z_m": float(p["descend_z_m"]),
                        "retract_z_m": float(p["retract_z_m"]),
                        "descend_speed": float(p["descend_speed"]),
                        "retract_speed": float(p["retract_speed"]),
                        "pause_steps": int(p["pause_steps"]),
                        "realign_speed": float(p["realign_speed"]),
                    }
            raise RuntimeError(f"Failed to sample non-overhanging jammed_edge_descend offset for target={target_xy}")

        raise ValueError(f"Unknown submode for misaligned_descend_retract_reinsert: {submode}")

    raise ValueError(f"Unknown recovery mode: {mode}")


def load_manifest_layout(manifest_path: Path, split: str, index: int) -> dict[str, Any]:
    """Load a specific episode layout & recovery spec from a frozen split manifest JSON."""
    if not Path(manifest_path).is_file():
        raise FileNotFoundError(f"Missing splits manifest: {manifest_path}")
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    splits = data.get("splits", {})
    if split not in splits:
        raise ValueError(f"Split '{split}' not found in manifest {manifest_path}; available={list(splits.keys())}")
    episodes = splits[split]
    if not (0 <= int(index) < len(episodes)):
        raise IndexError(f"Episode index {index} out of range for split '{split}' (len={len(episodes)})")
    ep = dict(episodes[int(index)])
    ep.setdefault("split", split)
    ep.setdefault("seed", int(index))
    ep.setdefault("recovery", {"mode": "clean", "submode": None})
    return ep


def sample_layout(
    cfg: dict,
    *,
    split: str = "base",
    seed: int = 0,
    positions_yaml: Path | None = None,
    splits_manifest: Path | None = None,
) -> dict[str, Any]:
    """Return {'split': ..., 'seed': ..., 'source_xy': [x, y], 'target_xy': [x, y], 'recovery': {...}}."""
    if split in MANIFEST_SPLITS:
        if splits_manifest is None:
            raise FileNotFoundError(f"Split '{split}' requires splits_manifest path")
        return load_manifest_layout(Path(splits_manifest), split, int(seed))

    holder = cfg["holder"]
    ring = cfg["v2_ring"]
    min_sep = float(holder.get("min_separation_m", 0.045))
    clean_rec = {"mode": "clean", "submode": None}

    if split == "base":
        src = [float(v) for v in holder["default_source_xy"]]
        tgt = [float(v) for v in holder["default_target_xy"]]
        return {"split": "base", "seed": int(seed), "source_xy": src, "target_xy": tgt, "recovery": clean_rec}

    if split == "v2_train_yaml":
        if positions_yaml is None or not Path(positions_yaml).is_file():
            raise FileNotFoundError(f"Missing v2 positions YAML: {positions_yaml}")
        import yaml

        data = yaml.safe_load(Path(positions_yaml).read_text(encoding="utf-8"))
        rows = data["positions"] if "positions" in data else data["layouts"]
        row = rows[int(seed) % len(rows)]
        src = [float(v) for v in row["source_xy"]]
        tgt = [float(v) for v in row["target_xy"]]
        return {
            "split": "v2_train_yaml",
            "seed": int(seed),
            "row_index": int(seed) % len(rows),
            "source_xy": src,
            "target_xy": tgt,
            "recovery": clean_rec,
        }

    rng = np.random.default_rng(int(seed))
    for _ in range(200):
        if split == "v2_ind":
            src = _sample_ring_point(rng, ring["source_center_xy"], ring["outer_side_m"], ring["ood_side_m"])
            tgt = _sample_ring_point(rng, ring["target_center_xy"], ring["outer_side_m"], ring["ood_side_m"])
        elif split == "v2_ood":
            src = _sample_ood_point(rng, ring["source_center_xy"], ring["ood_side_m"])
            tgt = _sample_ood_point(rng, ring["target_center_xy"], ring["ood_side_m"])
        elif split == "v2_ood_extrap":
            src = _sample_ood_extrap_point(rng, cfg, "source")
            tgt = _sample_ood_extrap_point(rng, cfg, "target")
        else:
            raise ValueError(f"Unknown layout split: {split}")
        if float(np.hypot(src[0] - tgt[0], src[1] - tgt[1])) >= min_sep:
            return {"split": split, "seed": int(seed), "source_xy": src, "target_xy": tgt, "recovery": clean_rec}
    raise RuntimeError(f"Failed to sample separated source/target for split={split}, seed={seed}")

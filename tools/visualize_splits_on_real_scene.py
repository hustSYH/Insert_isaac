"""Visualize Train/Val/Eval ID & OOD regions and points directly on the real Isaac Sim head-camera render.

Reads configs/insert_plug_scene.json, configs/insert_plug_splits_v2.json, and a real
rendered keyframe image (00_initial.png), then generates:
  1. train_eval_regions_real_scene.png  (full head camera + zoomed real tabletop + top-down metric map)
  2. casvitac_vs_baseline_dataset_plan.png (dataset split comparison + 3 true-scale recovery trajectory schematics)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import numpy as np

from layouts import get_region_bounds, project_world_to_head_camera

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _rect_poly_3d(x_rng: list[float], y_rng: list[float], z: float = 0.0, n_edge: int = 24) -> np.ndarray:
    """Return dense 3D perimeter points along a tabletop rectangle (CCW) for smooth perspective projection."""
    x0, x1 = float(x_rng[0]), float(x_rng[1])
    y0, y1 = float(y_rng[0]), float(y_rng[1])
    xs_top = np.linspace(x0, x1, n_edge, endpoint=False)
    ys_top = np.full(n_edge, y0)
    xs_r = np.full(n_edge, x1)
    ys_r = np.linspace(y0, y1, n_edge, endpoint=False)
    xs_bot = np.linspace(x1, x0, n_edge, endpoint=False)
    ys_bot = np.full(n_edge, y1)
    xs_l = np.full(n_edge, x0)
    ys_l = np.linspace(y1, y0, n_edge, endpoint=False)
    xs = np.concatenate([xs_top, xs_r, xs_bot, xs_l])
    ys = np.concatenate([ys_top, ys_r, ys_bot, ys_l])
    return np.column_stack([xs, ys, np.full_like(xs, z)])


def _compound_ring_patch(outer_uv: np.ndarray, inner_uv: np.ndarray, **kwargs) -> patches.PathPatch:
    """Create a matplotlib PathPatch for outer polygon with an inner rectangular hole (even-odd / winding)."""
    # Ensure opposite winding: outer CCW, inner CW
    out_closed = np.vstack([outer_uv, outer_uv[0]])
    in_rev = np.vstack([inner_uv[::-1], inner_uv[-1]])
    verts = np.vstack([out_closed, in_rev])
    codes = (
        [MplPath.MOVETO]
        + [MplPath.LINETO] * (len(out_closed) - 2)
        + [MplPath.CLOSEPOLY]
        + [MplPath.MOVETO]
        + [MplPath.LINETO] * (len(in_rev) - 2)
        + [MplPath.CLOSEPOLY]
    )
    return patches.PathPatch(MplPath(verts, codes), **kwargs)


def _draw_regions_on_camera_ax(ax: plt.Axes, cfg: dict, alpha_scale: float = 1.0) -> None:
    bounds = get_region_bounds(cfg)
    for side in ("source", "target"):
        b = bounds[side]
        ext_uv = project_world_to_head_camera(_rect_poly_3d(b["ood_extrap_x"], b["ood_extrap_y"], 0.0), cfg)
        id_uv = project_world_to_head_camera(_rect_poly_3d(b["id_outer_x"], b["id_outer_y"], 0.0), cfg)
        ood_uv = project_world_to_head_camera(_rect_poly_3d(b["ood_interp_x"], b["ood_interp_y"], 0.0), cfg)

        # 1. OOD-Extrap C-collar (outer extrap minus ID outer box)
        ax.add_patch(
            _compound_ring_patch(
                ext_uv,
                id_uv,
                facecolor="#8e44ad",
                edgecolor="#6c3483",
                alpha=0.22 * alpha_scale,
                linewidth=1.3,
                linestyle=":",
                zorder=2,
            )
        )
        ax.plot(
            np.append(ext_uv[:, 0], ext_uv[0, 0]),
            np.append(ext_uv[:, 1], ext_uv[0, 1]),
            color="#7d3c98",
            linewidth=1.4,
            linestyle=":",
            zorder=3,
        )

        # 2. In-D Ring (ID outer minus OOD-Interp core)
        ax.add_patch(
            _compound_ring_patch(
                id_uv,
                ood_uv,
                facecolor="#1f77b4",
                edgecolor="#0d47a1",
                alpha=0.20 * alpha_scale,
                linewidth=1.5,
                zorder=2,
            )
        )
        ax.plot(
            np.append(id_uv[:, 0], id_uv[0, 0]),
            np.append(id_uv[:, 1], id_uv[0, 1]),
            color="#0d47a1",
            linewidth=1.6,
            zorder=3,
        )

        # 3. OOD-Interp Core
        ax.add_patch(
            patches.Polygon(
                ood_uv,
                closed=True,
                facecolor="#e6194b",
                edgecolor="#b71c1c",
                alpha=0.26 * alpha_scale,
                linewidth=1.4,
                linestyle="--",
                zorder=3,
            )
        )
        ax.plot(
            np.append(ood_uv[:, 0], ood_uv[0, 0]),
            np.append(ood_uv[:, 1], ood_uv[0, 1]),
            color="#c62828",
            linewidth=1.4,
            linestyle="--",
            zorder=4,
        )


def _extract_split_xy(manifest: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    splits = manifest["splits"]
    cas = splits["casvitac_train_id"]
    base = splits["baseline_train_id"]

    def _xy(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        src = np.array([r["source_xy"] for r in rows], dtype=np.float64)
        tgt = np.array([r["target_xy"] for r in rows], dtype=np.float64)
        return src, tgt

    extra_clean = [r for r in cas[100:] if r["recovery"]["mode"] == "clean"]
    cas_rec = [r for r in cas if r["recovery"]["mode"] != "clean"]
    return {
        "base_train_100": _xy(base),
        "cas_extra_clean_30": _xy(extra_clean),
        "cas_recovery_70": _xy(cas_rec),
        "val_id_10": _xy(splits["val_id"]),
        "eval_id_30": _xy(splits["eval_id"]),
        "eval_ood_interp_25": _xy(splits["eval_ood_interp"]),
        "eval_ood_extrap_25": _xy(splits["eval_ood_extrap"]),
    }


PLOT_STYLES: list[tuple[str, str, dict[str, Any]]] = [
    (
        "base_train_100",
        "ACT/RDP Train-ID (100 clean)",
        {"c": "#1565c0", "marker": "o", "s": 18, "alpha": 0.85, "edgecolors": "white", "linewidths": 0.4, "zorder": 5},
    ),
    (
        "cas_extra_clean_30",
        "CasViTac Extra Clean (+30, ID)",
        {"c": "#00acc1", "marker": "o", "s": 22, "alpha": 0.90, "edgecolors": "white", "linewidths": 0.45, "zorder": 6},
    ),
    (
        "cas_recovery_70",
        "CasViTac Recovery (+70, ID, 3 modes)",
        {"c": "#ff6f00", "marker": "^", "s": 28, "alpha": 0.92, "edgecolors": "#4e2600", "linewidths": 0.45, "zorder": 7},
    ),
    (
        "val_id_10",
        "Val-ID (10, shared)",
        {"c": "#2e7d32", "marker": "s", "s": 30, "alpha": 0.95, "edgecolors": "white", "linewidths": 0.6, "zorder": 8},
    ),
    (
        "eval_id_30",
        "Eval-ID (30, shared)",
        {"c": "#ffd600", "marker": "*", "s": 68, "alpha": 0.98, "edgecolors": "#3e2723", "linewidths": 0.55, "zorder": 9},
    ),
    (
        "eval_ood_interp_25",
        "Eval-OOD-Interp (25, 4×4cm 内核)",
        {"c": "#e6194b", "marker": "D", "s": 26, "alpha": 0.96, "edgecolors": "white", "linewidths": 0.55, "zorder": 10},
    ),
    (
        "eval_ood_extrap_25",
        "Eval-OOD-Extrap (25, 外扩2.5cm C环)",
        {"c": "#8e24aa", "marker": "P", "s": 34, "alpha": 0.96, "edgecolors": "white", "linewidths": 0.55, "zorder": 10},
    ),
]


def _scatter_on_camera(ax: plt.Axes, split_xy: dict, cfg: dict, size_scale: float = 1.0) -> None:
    for key, label, style in PLOT_STYLES:
        src, tgt = split_xy[key]
        pts_3d = np.vstack(
            [
                np.column_stack([src, np.zeros(len(src))]),
                np.column_stack([tgt, np.zeros(len(tgt))]),
            ]
        )
        uv = project_world_to_head_camera(pts_3d, cfg)
        st = dict(style)
        st["s"] = float(st["s"]) * size_scale
        ax.scatter(uv[:, 0], uv[:, 1], label=label, **st)


def plot_real_scene_regions(
    cfg: dict,
    manifest: dict,
    real_keyframe_path: Path,
    out_path: Path,
) -> None:
    raw_bgr = cv2.imread(str(real_keyframe_path))
    if raw_bgr is None:
        raise FileNotFoundError(f"Could not read real keyframe image: {real_keyframe_path}")
    head_rgb = cv2.cvtColor(raw_bgr[:270, :480], cv2.COLOR_BGR2RGB)
    split_xy = _extract_split_xy(manifest)
    bounds = get_region_bounds(cfg)

    fig = plt.figure(figsize=(17.5, 11.2), dpi=220, facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.15], hspace=0.26, wspace=0.14)

    # Panel A: Full real Isaac Sim head camera view (480x270) with projected regions
    ax_full = fig.add_subplot(gs[0, 0])
    ax_full.imshow(head_rgb, extent=[0, 480, 270, 0], interpolation="lanczos")
    _draw_regions_on_camera_ax(ax_full, cfg, alpha_scale=1.15)
    # Draw zoom crop box
    zx0, zx1, zy0, zy1 = 108, 372, 102, 212
    ax_full.add_patch(
        patches.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, edgecolor="#111111", linewidth=1.6, linestyle="-.", zorder=12)
    )
    ax_full.text(zx0 + 4, zy0 - 4, "Panel B 局部放大区域", fontsize=8.5, color="#111111", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#444444", alpha=0.88))
    ax_full.text(230, 224, "Source 源座区域 (左 / 橙)", ha="right", fontsize=8.8, color="#b34700", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#fff8f0", ec="#e67e22", alpha=0.92))
    ax_full.text(250, 224, "Target 目标座区域 (右 / 绿)", ha="left", fontsize=8.8, color="#1b5e20", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#f1f8e9", ec="#2e7d32", alpha=0.92))
    ax_full.set_xlim(0, 480)
    ax_full.set_ylim(270, 0)
    ax_full.set_title("A. 真实 Isaac Sim Head 相机视角 (480×270) — 训练/测试区域精确透视投影 (z=0 桌面)", fontsize=10.8, fontweight="bold", pad=8)
    ax_full.set_xlabel("像素 u (px)", fontsize=9)
    ax_full.set_ylabel("像素 v (px)", fontsize=9)

    # Panel B: Zoomed real Isaac Sim tabletop view with all exact split points
    ax_zoom = fig.add_subplot(gs[0, 1])
    ax_zoom.imshow(head_rgb, extent=[0, 480, 270, 0], interpolation="lanczos")
    _draw_regions_on_camera_ax(ax_zoom, cfg, alpha_scale=0.85)
    _scatter_on_camera(ax_zoom, split_xy, cfg, size_scale=1.05)
    ax_zoom.set_xlim(zx0, zx1)
    ax_zoom.set_ylim(zy1, zy0)
    ax_zoom.set_title("B. 真实桌面工作区放大图 — 全部训练/验证/ID测试/OOD测试点位分布", fontsize=10.8, fontweight="bold", pad=8)
    ax_zoom.set_xlabel("像素 u (px)   [← 源座 -Y  |  目标座 +Y →]", fontsize=9)
    ax_zoom.set_ylabel("像素 v (px)   [↑ 靠近机械臂  |  靠近相机 ↓]", fontsize=9)

    # Panel C: Exact 1:1 Top-Down Metric Map (cm), oriented identically to head camera view!
    # Head camera looks from +X toward -X: left is -Y (Source), right is +Y (Target), top is -X (Robot), bottom is +X (Camera)
    ax_top = fig.add_subplot(gs[1, 0])
    for side, s_label, base_col in (("source", "Source (橙座)", "#e67e22"), ("target", "Target (绿座)", "#2e7d32")):
        b = bounds[side]
        # Convert meters -> cm, with horizontal axis = Y (cm), vertical axis = X (cm, inverted so -X is top)
        def _rect_yx_cm(xr, yr):
            return patches.Rectangle(
                (yr[0] * 100.0, xr[0] * 100.0),
                (yr[1] - yr[0]) * 100.0,
                (xr[1] - xr[0]) * 100.0,
            )

        # Draw OOD-Extrap outer C-collar
        ex_x = np.array(b["ood_extrap_x"]) * 100.0
        ex_y = np.array(b["ood_extrap_y"]) * 100.0
        id_x = np.array(b["id_outer_x"]) * 100.0
        id_y = np.array(b["id_outer_y"]) * 100.0
        oo_x = np.array(b["ood_interp_x"]) * 100.0
        oo_y = np.array(b["ood_interp_y"]) * 100.0

        # OOD-Extrap outer rectangle
        ax_top.add_patch(
            patches.Rectangle(
                (ex_y[0], ex_x[0]),
                ex_y[1] - ex_y[0],
                ex_x[1] - ex_x[0],
                facecolor="#8e44ad",
                alpha=0.16,
                edgecolor="#7d3c98",
                linewidth=1.5,
                linestyle=":",
                zorder=1,
            )
        )
        # In-D outer square (paints over inner part of extrap rect cleanly)
        ax_top.add_patch(
            patches.Rectangle(
                (id_y[0], id_x[0]),
                id_y[1] - id_y[0],
                id_x[1] - id_x[0],
                facecolor="#e3f2fd",
                alpha=1.0,
                edgecolor="#0d47a1",
                linewidth=1.7,
                zorder=2,
            )
        )
        # OOD-Interp inner core
        ax_top.add_patch(
            patches.Rectangle(
                (oo_y[0], oo_x[0]),
                oo_y[1] - oo_y[0],
                oo_x[1] - oo_x[0],
                facecolor="#ffcdd2",
                alpha=0.95,
                edgecolor="#c62828",
                linewidth=1.5,
                linestyle="--",
                zorder=3,
            )
        )
        # True 2.5cm x 2.5cm holder physical footprint at default center
        cx_cm, cy_cm = b["center_xy"][0] * 100.0, b["center_xy"][1] * 100.0
        hw_cm = float(cfg["holder"]["outer_width_m"]) * 50.0
        ax_top.add_patch(
            patches.Rectangle(
                (cy_cm - hw_cm, cx_cm - hw_cm),
                2 * hw_cm,
                2 * hw_cm,
                facecolor="none",
                edgecolor=base_col,
                linewidth=2.0,
                zorder=4,
            )
        )
        ax_top.text(cy_cm, ex_x[0] - 1.2, s_label, ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=base_col)

    # Scatter all points on top-down metric map (horizontal = y_cm, vertical = x_cm)
    for key, label, style in PLOT_STYLES:
        src, tgt = split_xy[key]
        all_xy = np.vstack([src, tgt]) * 100.0
        st = dict(style)
        st["s"] = float(st["s"]) * 1.05
        ax_top.scatter(all_xy[:, 1], all_xy[:, 0], label=label, **st)

    # Centerline y=0 and dimension annotations
    ax_top.axvline(0.0, color="#616161", linestyle="--", linewidth=1.0, alpha=0.7, zorder=2)
    ax_top.annotate("", xy=(-1.5, 54.0), xytext=(1.5, 54.0), arrowprops=dict(arrowstyle="<->", color="#424242", lw=1.1))
    ax_top.text(0.0, 54.7, "3.0 cm 隔离带 (y=±1.5cm)\n源/目标区绝不重叠", ha="center", va="top", fontsize=7.6, color="#333333",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#bdbdbd", alpha=0.90))
    ax_top.text(-13.75, 45.0, "外扩\n2.5cm", ha="center", va="center", fontsize=7.2, color="#5b2c6f", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75), zorder=11)
    ax_top.text(+13.75, 45.0, "外扩\n2.5cm", ha="center", va="center", fontsize=7.2, color="#5b2c6f", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75), zorder=11)
    ax_top.annotate("4×4cm OOD内插核", xy=(-7.0, 47.0), xytext=(-10.8, 55.6), ha="center", va="center",
                    fontsize=7.4, color="#b71c1c", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#fff5f5", ec="#e57373", alpha=0.94),
                    arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.0), zorder=12)
    ax_top.annotate("4×4cm OOD内插核", xy=(+7.0, 47.0), xytext=(+10.8, 55.6), ha="center", va="center",
                    fontsize=7.4, color="#b71c1c", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#fff5f5", ec="#e57373", alpha=0.94),
                    arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.0), zorder=12)

    ax_top.set_xlim(-17.5, 17.5)
    ax_top.set_ylim(58.0, 33.8)  # Inverted X so top = robot base (-X), bottom = camera (+X), matching head view!
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.grid(True, linestyle=":", alpha=0.45)
    ax_top.set_title("C. 桌面俯视精确尺寸图 (cm，与 Head 相机同朝向：上=机械臂基座，下=相机)", fontsize=10.5, fontweight="bold", pad=8)
    ax_top.set_xlabel("世界坐标 Y (cm)   [Source: -15.0 ~ -1.5 cm  |  Target: +1.5 ~ +15.0 cm]", fontsize=8.8)
    ax_top.set_ylabel("世界坐标 X (cm)", fontsize=8.8)

    # Panel D: Clean Legend + Quantitative Split Summary Table
    ax_info = fig.add_subplot(gs[1, 1])
    ax_info.axis("off")

    handles, labels = ax_zoom.get_legend_handles_labels()
    # Add region patch legend entries
    region_handles = [
        patches.Patch(facecolor="#1f77b4", edgecolor="#0d47a1", alpha=0.30, label="In-D 环形训练/测试区 (11×11cm 挖去中心 4×4cm)"),
        patches.Patch(facecolor="#e6194b", edgecolor="#c62828", alpha=0.32, linestyle="--", label="OOD-Interp 内插核 (中心 4×4cm，训练完全未见)"),
        patches.Patch(facecolor="#8e44ad", edgecolor="#7d3c98", alpha=0.25, linestyle=":", label="OOD-Extrap 外推 C 环 (三面外扩 2.5cm，内侧锁死 y=±1.5cm)"),
        patches.Patch(facecolor="none", edgecolor="#e67e22", linewidth=1.8, label="实体底座尺寸参考 (2.5×2.5cm，Panel C 默认中心橙/绿框)"),
    ]
    leg1 = ax_info.legend(
        handles=handles,
        labels=labels,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.00),
        ncol=2,
        frameon=True,
        facecolor="#fafafa",
        edgecolor="#cccccc",
        fontsize=8.5,
        title="点位图例 (Marker Legend)",
        title_fontsize=9.2,
    )
    ax_info.add_artist(leg1)
    ax_info.legend(
        handles=region_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.62),
        ncol=1,
        frameon=True,
        facecolor="#fafafa",
        edgecolor="#cccccc",
        fontsize=8.3,
        title="空间区域定义 (Region Geometry)",
        title_fontsize=9.2,
    )

    rec_cfg = cfg["recovery"]
    m1_r = [v * 1000.0 for v in rec_cfg["above_hole_realign"]["offset_r_range_m"]]
    m2_r = [v * 1000.0 for v in rec_cfg["rim_contact_search"]["offset_r_range_m"]]
    m3a_r = [v * 1000.0 for v in rec_cfg["misaligned_descend_retract_reinsert"]["off_rim_descend"]["offset_r_range_m"]]
    m3b_r = [v * 1000.0 for v in rec_cfg["misaligned_descend_retract_reinsert"]["jammed_edge_descend"]["offset_r_range_m"]]
    counts = manifest["summary"]["counts"]
    cas_bd = manifest["summary"]["casvitac_train_breakdown"]
    n_base = counts["baseline_train_id"]
    n_cas = counts["casvitac_train_id"]
    n_clean = cas_bd["clean"]
    n_rec = n_cas - n_clean
    n_m1 = cas_bd["above_hole_realign"]
    n_m2 = cas_bd["rim_contact_search"]
    n_m3a = cas_bd["misaligned_descend_retract_reinsert:off_rim_descend"]
    n_m3b = cas_bd["misaligned_descend_retract_reinsert:jammed_edge_descend"]
    n_val = counts["val_id"]
    n_ev_id = counts["eval_id"]
    n_ev_oi = counts["eval_ood_interp"]
    n_ev_oe = counts["eval_ood_extrap"]
    total_unique = n_cas + n_val + n_ev_id + n_ev_oi + n_ev_oe
    min_sep_cm = float(cfg["holder"]["min_separation_m"]) * 100.0

    summary_lines = [
        "【数据与评测协议总览 (insert_plug_splits_v2.json)】",
        f"1. ACT / RDP 基线训练集 (baseline_train_id): {n_base} 条 100% 纯净完美轨迹 (pos0~pos{n_base-1})，不加孔口微偏纠偏",
        f"2. CasViTac 训练集 (casvitac_train_id): {n_cas} 条 = {n_clean} 条纯净完美轨迹 (pos0~pos{n_base-1} + {n_clean-n_base}条新增ID) + {n_rec} 条纠偏轨迹:",
        f"     • Mode 1 ({n_m1}条): 孔上方未对准 → 悬停观测 → 水平纠偏 → 插入 (offset {m1_r[0]:.1f}~{m1_r[1]:.1f} mm)",
        f"     • Mode 2 ({n_m2}条): 孔口微偏接触异常 → 触觉接触感知 → 垂直微抬泄力 → 插入 (offset {m2_r[0]:.1f}~{m2_r[1]:.1f} mm)",
        f"     • Mode 3 ({n_m3a+n_m3b}条): 偏位下插/卡滞 → 完全抬起脱离 → 重新对准 → 再插入 ({n_m3a}条旁侧 {m3a_r[0]:.0f}~{m3a_r[1]:.0f}mm + {n_m3b}条压边 {m3b_r[0]:.1f}~{m3b_r[1]:.1f}mm)",
        f"3. 共享验证与测试集 (ACT / RDP / CasViTac 完全一致): {n_val} Val-ID + {n_ev_id} Eval-ID + {n_ev_oi} OOD-Interp + {n_ev_oe} OOD-Extrap",
        f"4. 物理安全硬校验: 全部 {total_unique} 组点位满足 源/目标间距 ≥ {min_sep_cm:.1f}cm、机械臂可达半径 35~62cm、Head 相机留白 ≥ 25px",
    ]
    ax_info.text(
        0.01,
        0.27,
        "\n".join(summary_lines),
        transform=ax_info.transAxes,
        va="top",
        ha="left",
        fontsize=8.1,
        linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.50", facecolor="#f4f8fb", edgecolor="#90caf9", linewidth=1.1),
    )

    fig.suptitle(
        "Insert-Plug (Isaac Sim + TacEx) 训练/测试空间区域与点位分布 — 真实渲染图精确投影",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_dataset_and_recovery_plan(cfg: dict, manifest: dict, out_path: Path) -> None:
    fig = plt.figure(figsize=(16.8, 8.6), dpi=220, facecolor="white")
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.0, 1.35], hspace=0.58, wspace=0.22)

    counts = manifest["summary"]["counts"]
    cas_bd = manifest["summary"]["casvitac_train_breakdown"]
    rec_cfg = cfg["recovery"]
    n_base = counts["baseline_train_id"]
    n_cas = counts["casvitac_train_id"]
    n_clean = cas_bd["clean"]
    n_extra = n_clean - n_base
    n_m1 = cas_bd["above_hole_realign"]
    n_m2 = cas_bd["rim_contact_search"]
    n_m3a = cas_bd["misaligned_descend_retract_reinsert:off_rim_descend"]
    n_m3b = cas_bd["misaligned_descend_retract_reinsert:jammed_edge_descend"]
    n_val = counts["val_id"]
    n_ev_id = counts["eval_id"]
    n_ev_oi = counts["eval_ood_interp"]
    n_ev_oe = counts["eval_ood_extrap"]

    m1_cfg = rec_cfg["above_hole_realign"]
    m2_cfg = rec_cfg["rim_contact_search"]
    m3a_cfg = rec_cfg["misaligned_descend_retract_reinsert"]["off_rim_descend"]
    m3b_cfg = rec_cfg["misaligned_descend_retract_reinsert"]["jammed_edge_descend"]
    m1_r = [v * 1000.0 for v in m1_cfg["offset_r_range_m"]]
    m2_r = [v * 1000.0 for v in m2_cfg["offset_r_range_m"]]
    m3a_r = [v * 1000.0 for v in m3a_cfg["offset_r_range_m"]]
    m3b_r = [v * 1000.0 for v in m3b_cfg["offset_r_range_m"]]
    m1_hz = m1_cfg["hover_z_m"] * 1000.0
    m2_pz = m2_cfg["contact_probe_z_m"] * 1000.0
    m2_rz = m2_cfg["relief_z_m"] * 1000.0
    m3a_dz = m3a_cfg["descend_z_m"] * 1000.0
    m3a_rz = m3a_cfg["retract_z_m"] * 1000.0
    m3b_dz = m3b_cfg["descend_z_m"] * 1000.0
    m3b_rz = m3b_cfg["retract_z_m"] * 1000.0
    shaft_r_mm = float(cfg["bolt"]["shaft_radius_m"]) * 1000.0
    shaft_l_mm = float(cfg["bolt"]["shaft_length_m"]) * 1000.0

    # Top row (spanning all 3 cols): Stacked horizontal dataset breakdown bar chart
    ax_bar = fig.add_subplot(gs[0, :])
    categories = [
        "共享评测集\n(ACT/RDP/CasViTac)",
        f"CasViTac 训练集\n({n_cas} 条 = {n_clean}纯净 + {n_cas - n_clean}纠偏)",
        f"ACT / RDP 基线训练集\n({n_base} 条纯净，无纠偏)",
    ]
    y_pos = np.arange(len(categories))
    bar_h = 0.56

    # Row 2 (ACT/RDP Baseline)
    ax_bar.barh(2, n_base, height=bar_h, color="#1565c0", edgecolor="white", label=f"Clean 完美轨迹 (base pos0~{n_base-1})")
    ax_bar.text(n_base / 2.0, 2, f"{n_base} 条纯净完美轨迹 (0% 纠偏)", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")

    # Row 1 (CasViTac)
    segs_cas = [
        (n_base, "#1565c0", f"{n_base}\n(同基线)", None),
        (n_extra, "#00acc1", f"+{n_extra}\n纯净", f"Clean 新增纯净轨迹 (+{n_extra})"),
        (n_m1, "#ffb300", f"{n_m1}\n孔上纠偏", f"Mode 1: 孔上方未对准纠偏 ({n_m1})"),
        (n_m2, "#fb8c00", f"{n_m2}\n接触纠偏", f"Mode 2: 孔口微偏触觉纠偏 ({n_m2})"),
        (n_m3a, "#e53935", f"{n_m3a}\n旁侧", f"Mode 3a: 旁侧偏插→抬起再插 ({n_m3a})"),
        (n_m3b, "#8e24aa", f"{n_m3b}\n卡滞", f"Mode 3b: 边缘卡滞→抬起再插 ({n_m3b})"),
    ]
    left = 0
    for val, col, txt, lbl in segs_cas:
        ax_bar.barh(1, val, left=left, height=bar_h, color=col, edgecolor="white", label=lbl)
        ax_bar.text(left + val / 2.0, 1, txt, ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        left += val

    # Row 0 (Shared Val + Eval)
    segs_eval = [
        (n_val, "#2e7d32", f"{n_val}\nVal", f"Val-ID ({n_val})"),
        (n_ev_id, "#fdd835", f"{n_ev_id}\nEval-ID", f"Eval-ID ({n_ev_id})"),
        (n_ev_oi, "#e6194b", f"{n_ev_oi}\nOOD内插", f"Eval-OOD-Interp ({n_ev_oi})"),
        (n_ev_oe, "#6a1b9a", f"{n_ev_oe}\nOOD外推", f"Eval-OOD-Extrap ({n_ev_oe})"),
    ]
    left = 0
    for val, col, txt, lbl in segs_eval:
        ax_bar.barh(0, val, left=left, height=bar_h, color=col, edgecolor="white", label=lbl)
        tc = "#222222" if col == "#fdd835" else "white"
        ax_bar.text(left + val / 2.0, 0, txt, ha="center", va="center", color=tc, fontsize=8.0, fontweight="bold")
        left += val

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(categories, fontsize=9.5, fontweight="bold")
    ax_bar.set_xlim(0, max(n_cas, n_base) + 15)
    ax_bar.set_xlabel("Episode 数量 (条)", fontsize=9.5)
    ax_bar.set_title("A. ACT/RDP 纯净基线 vs CasViTac 扩增纠偏数据集配比总览", fontsize=11.2, fontweight="bold", pad=8)
    ax_bar.grid(axis="x", linestyle=":", alpha=0.45)
    ax_bar.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=5,
        fontsize=7.8,
        frameon=True,
        facecolor="#fafafa",
        edgecolor="#cccccc",
    )

    # Bottom row: 3 true-scale millimeter cross-section schematics of Target Holder + Bolt Tip Trajectory
    def _draw_holder_cross_section(ax: plt.Axes) -> None:
        # Target holder: outer [-12.5, +12.5] mm, bore [-5.8, +5.8] mm, height [0, 40] mm, bottom [0, 5] mm
        ax.add_patch(patches.Rectangle((-12.5, 5.0), 6.7, 35.0, facecolor="#81c784", edgecolor="#1b5e20", lw=1.3))
        ax.add_patch(patches.Rectangle((5.8, 5.0), 6.7, 35.0, facecolor="#81c784", edgecolor="#1b5e20", lw=1.3))
        ax.add_patch(patches.Rectangle((-12.5, 0.0), 25.0, 5.0, facecolor="#66bb6a", edgecolor="#1b5e20", lw=1.3))
        ax.add_patch(patches.Rectangle((-5.8, 5.0), 11.6, 35.0, facecolor="#e8f5e9", edgecolor="none", alpha=0.7))
        ax.axhline(0.0, color="#424242", lw=1.5)
        ax.axhline(40.0, color="#2e7d32", lw=0.8, ls=":", alpha=0.7)
        ax.axvline(0.0, color="#9e9e9e", lw=0.8, ls="--", alpha=0.7)
        ax.text(0.0, 1.3, "孔底 z=5mm", ha="center", va="bottom", fontsize=7.2, color="#1b5e20", fontweight="bold")
        ax.text(-21.2, 41.2, "孔口 z=40mm\n(孔径Ø11.6mm)", ha="left", va="bottom", fontsize=7.0, color="#1b5e20")
        ax.set_xlim(-22, 31)
        ax.set_ylim(-2, 72)
        ax.set_xlabel("相对孔心径向偏移 r (mm)", fontsize=8.5)
        ax.set_ylabel("螺栓尖端高度 z (mm)", fontsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.35)

    def _draw_bolt_silhouette(ax: plt.Axes, r_mm: float, tip_z_mm: float, color: str) -> None:
        """Draw translucent Ø10mm bolt shaft outline at (r_mm, tip_z_mm) so true physical rim contact is obvious."""
        ax.add_patch(
            patches.Rectangle(
                (r_mm - shaft_r_mm, tip_z_mm),
                2.0 * shaft_r_mm,
                min(shaft_l_mm, 70.5 - tip_z_mm),
                facecolor=color,
                edgecolor=color,
                alpha=0.18,
                linewidth=1.1,
                linestyle="--",
                zorder=5,
            )
        )

    def _draw_traj(ax: plt.Axes, pts: list[tuple[float, float]], color: str, label: str, ls: str = "-") -> None:
        arr = np.asarray(pts, dtype=np.float64)
        ax.plot(arr[:, 0], arr[:, 1], color=color, lw=2.2, ls=ls, label=label, zorder=6)
        ax.scatter(arr[:, 0], arr[:, 1], color=color, s=22, zorder=7)
        for i in range(len(arr) - 1):
            mid = 0.55 * arr[i + 1] + 0.45 * arr[i]
            d = arr[i + 1] - arr[i]
            if np.hypot(d[0], d[1]) > 1.5:
                ax.annotate(
                    "",
                    xy=(mid[0] + 0.08 * d[0], mid[1] + 0.08 * d[1]),
                    xytext=(mid[0] - 0.08 * d[0], mid[1] - 0.08 * d[1]),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.6),
                    zorder=8,
                )

    # Mode 1: above_hole_realign
    ax1 = fig.add_subplot(gs[1, 0])
    _draw_holder_cross_section(ax1)
    _draw_bolt_silhouette(ax1, 6.0, m1_hz, "#ff8f00")
    _draw_traj(ax1, [(6.0, 64), (6.0, m1_hz), (0.0, 44.0), (0.0, 32.0), (0.0, 12.5)], "#ff8f00", f"偏移 {m1_r[0]:.1f}~{m1_r[1]:.1f}mm → 悬停纠偏 → 插入")
    ax1.annotate(f"① 孔上方未对准\n悬停观测 (z={m1_hz:.0f}mm)", xy=(6.0, m1_hz), xytext=(11.5, 51.0),
                 arrowprops=dict(arrowstyle="->", color="#e65100"), fontsize=7.6, color="#e65100", fontweight="bold")
    ax1.annotate("② 水平对准后插入\n(虚线框=Ø10mm螺杆)", xy=(0.0, 26.0), xytext=(13.8, 20.0),
                 arrowprops=dict(arrowstyle="->", color="#bf360c"), fontsize=7.4, color="#bf360c")
    ax1.set_title(f"B1. Mode 1: 孔上方未对准纠偏 ({n_m1}条)", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.1, framealpha=0.92)

    # Mode 2: rim_contact_search
    ax2 = fig.add_subplot(gs[1, 1])
    _draw_holder_cross_section(ax2)
    _draw_bolt_silhouette(ax2, 2.8, 40.0, "#e65100")
    _draw_traj(ax2, [(2.8, 64), (2.8, 44.0), (2.8, m2_pz), (2.8, m2_rz), (0.0, 44.0), (0.0, 32.0), (0.0, 12.5)], "#e65100", f"微偏 {m2_r[0]:.1f}~{m2_r[1]:.1f}mm → 碰孔口 → 微抬纠偏")
    ax2.scatter([2.8], [m2_pz], c="red", s=70, marker="X", zorder=10)
    ax2.annotate(f"① 螺杆外缘碰孔口 (z={m2_pz:.1f}mm)\n产生真实 GelSight 触觉形变", xy=(5.8, 40.0), xytext=(9.0, 51.5),
                 arrowprops=dict(arrowstyle="->", color="#c62828"), fontsize=7.3, color="#c62828", fontweight="bold")
    ax2.annotate(f"② 垂直微抬泄力({m2_rz:.1f}mm)\n无侧拖再回正插入", xy=(2.8, m2_rz), xytext=(13.8, 24.0),
                 arrowprops=dict(arrowstyle="->", color="#e65100"), fontsize=7.3, color="#e65100")
    ax2.set_title(f"B2. Mode 2: 孔口接触异常触觉纠偏 ({n_m2}条)", fontsize=9.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.1, framealpha=0.92)

    # Mode 3: misaligned_descend_retract_reinsert (3a off_rim + 3b jammed_edge)
    ax3 = fig.add_subplot(gs[1, 2])
    _draw_holder_cross_section(ax3)
    _draw_bolt_silhouette(ax3, 23.0, m3a_dz, "#d32f2f")
    _draw_bolt_silhouette(ax3, -6.0, 40.0, "#7b1fa2")
    _draw_traj(ax3, [(23.0, 64), (23.0, 44.0), (23.0, m3a_dz), (23.0, m3a_rz), (0.0, m3a_rz), (0.0, 44.0), (0.0, 12.5)], "#d32f2f", f"3a 旁侧偏插({m3a_r[0]:.0f}~{m3a_r[1]:.0f}mm)→抬起再插 ({n_m3a}条)")
    _draw_traj(ax3, [(-6.0, 64), (-6.0, 44.0), (-6.0, m3b_dz), (-6.0, m3b_rz), (0.0, m3b_rz), (0.0, 44.0), (0.0, 12.5)], "#7b1fa2", f"3b 压边卡滞({m3b_r[0]:.1f}~{m3b_r[1]:.1f}mm)→抬起再插 ({n_m3b}条)", ls="--")
    ax3.scatter([23.0, -6.0], [m3a_dz, m3b_dz], c=["#d32f2f", "#7b1fa2"], s=65, marker="X", zorder=10)
    ax3.annotate(f"3a 偏出插下去\n(z={m3a_dz:.0f}mm)", xy=(23.0, m3a_dz), xytext=(13.0, 10.5),
                 arrowprops=dict(arrowstyle="->", color="#d32f2f"), fontsize=7.3, color="#d32f2f", fontweight="bold")
    ax3.annotate(f"3b 压边卡滞\n(z={m3b_dz:.1f}mm)", xy=(-6.0, m3b_dz), xytext=(-21.3, 20.5),
                 arrowprops=dict(arrowstyle="->", color="#7b1fa2"), fontsize=7.3, color="#7b1fa2", fontweight="bold")
    ax3.text(11.5, 66.5, f"垂直抬起至 z={m3b_rz:.0f}~{m3a_rz:.0f}mm\n脱离 → 回正 → 再插", ha="center", va="center",
             fontsize=7.5, color="#222222", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc="#fffde7", ec="#fbc02d", alpha=0.92))
    ax3.set_title(f"B3. Mode 3: 偏位下插/卡滞 → 抬起再插 ({n_m3a+n_m3b}条)", fontsize=9.8, fontweight="bold")
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=1, fontsize=7.2, frameon=True, facecolor="#fafafa")

    fig.suptitle(
        f"CasViTac 扩增纠偏数据 ({n_cas}条) vs ACT/RDP 纯净基线 ({n_base}条) — 轨迹设计与物理尺寸示意图",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "insert_plug_scene.json",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "insert_plug_splits_v2.json",
    )
    parser.add_argument(
        "--keyframe",
        type=Path,
        required=True,
        help="Path to real rendered 00_initial.png containing 480x270 head camera in top-left quadrant.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads(args.scene.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    out1 = args.out_dir / "train_eval_regions_real_scene.png"
    out2 = args.out_dir / "casvitac_vs_baseline_dataset_plan.png"
    plot_real_scene_regions(cfg, manifest, args.keyframe, out1)
    plot_dataset_and_recovery_plan(cfg, manifest, out2)
    print(f"Saved:\n  {out1}\n  {out2}")


if __name__ == "__main__":
    main()

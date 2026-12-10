"""Comprehensive unit tests for insert_plug_isaac splits, geometry, projection, and recovery logic."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import types
import unittest

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from layouts import (
    ALL_SPLITS,
    MANIFEST_SPLITS,
    check_holder_visibility,
    check_robot_reachability,
    get_region_bounds,
    load_manifest_layout,
    point_in_region,
    project_world_to_head_camera,
    sample_layout,
    sample_recovery_spec,
)


SCENE_PATH = PROJECT_ROOT / "configs" / "insert_plug_scene.json"
POS_YAML_PATH = PROJECT_ROOT / "configs" / "insert_plug_positions_v2.yaml"
MANIFEST_PATH = PROJECT_ROOT / "configs" / "insert_plug_splits_v2.json"
REAL_KEYFRAME = Path(
    r"C:\Users\LENOVO\.gemini\antigravity\brain\1a6903b1-4a60-4816-8dee-a9c8652c60ea\scratch\p1_22565\00_initial.png"
)


class TestSplitsAndGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = json.loads(SCENE_PATH.read_text(encoding="utf-8"))
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.v2_rows = yaml.safe_load(POS_YAML_PATH.read_text(encoding="utf-8"))["positions"]

    def test_exact_split_counts_and_recovery_ratios(self) -> None:
        splits = self.manifest["splits"]
        self.assertEqual(len(splits["baseline_train_id"]), 100)
        self.assertEqual(len(splits["casvitac_train_id"]), 200)
        self.assertEqual(len(splits["val_id"]), 10)
        self.assertEqual(len(splits["eval_id"]), 30)
        self.assertEqual(len(splits["eval_ood_interp"]), 25)
        self.assertEqual(len(splits["eval_ood_extrap"]), 25)

        # Baseline ACT/RDP must have ZERO recovery / rim-contact correction
        for ep in splits["baseline_train_id"]:
            self.assertEqual(ep["recovery"]["mode"], "clean")

        # Shared val/eval must be 100% clean
        for name in ("val_id", "eval_id", "eval_ood_interp", "eval_ood_extrap"):
            for ep in splits[name]:
                self.assertEqual(ep["recovery"]["mode"], "clean")

        # CasViTac breakdown: 130 clean + 25 above_hole + 25 rim_contact + 10 off_rim + 10 jammed_edge
        counts: dict[str, int] = {}
        for ep in splits["casvitac_train_id"]:
            r = ep["recovery"]
            k = r["mode"] if not r.get("submode") else f"{r['mode']}:{r['submode']}"
            counts[k] = counts.get(k, 0) + 1
        self.assertEqual(
            counts,
            {
                "clean": 130,
                "above_hole_realign": 25,
                "rim_contact_search": 25,
                "misaligned_descend_retract_reinsert:off_rim_descend": 10,
                "misaligned_descend_retract_reinsert:jammed_edge_descend": 10,
            },
        )

    def test_exact_prefix_alignment_with_v2_yaml(self) -> None:
        base = self.manifest["splits"]["baseline_train_id"]
        cas = self.manifest["splits"]["casvitac_train_id"]
        for i in range(100):
            self.assertEqual(base[i]["source_xy"], [float(v) for v in self.v2_rows[i]["source_xy"]])
            self.assertEqual(base[i]["target_xy"], [float(v) for v in self.v2_rows[i]["target_xy"]])
            self.assertEqual(cas[i]["source_xy"], base[i]["source_xy"])
            self.assertEqual(cas[i]["target_xy"], base[i]["target_xy"])
            self.assertEqual(cas[i]["recovery"]["mode"], "clean")

    def test_region_disjointness_and_non_overlapping_sides(self) -> None:
        b = get_region_bounds(self.cfg)
        # Source y max <= -0.015, Target y min >= +0.015 (30 mm gap across y=0)
        self.assertLessEqual(b["source"]["ood_extrap_y"][1], -0.015 + 1e-12)
        self.assertGreaterEqual(b["target"]["ood_extrap_y"][0], 0.015 - 1e-12)

        region_by_split = {
            "baseline_train_id": "id_ring",
            "casvitac_train_id": "id_ring",
            "val_id": "id_ring",
            "eval_id": "id_ring",
            "eval_ood_interp": "ood_interp",
            "eval_ood_extrap": "ood_extrap",
        }
        other_regions = {
            "id_ring": ("ood_interp", "ood_extrap"),
            "ood_interp": ("id_ring", "ood_extrap"),
            "ood_extrap": ("id_ring", "ood_interp"),
        }
        min_sep = float(self.cfg["holder"]["min_separation_m"])
        for split_name, expected_region in region_by_split.items():
            for ep in self.manifest["splits"][split_name]:
                src = ep["source_xy"]
                tgt = ep["target_xy"]
                self.assertTrue(point_in_region(src, expected_region, "source", self.cfg), f"{split_name} src={src}")
                self.assertTrue(point_in_region(tgt, expected_region, "target", self.cfg), f"{split_name} tgt={tgt}")
                for other in other_regions[expected_region]:
                    self.assertFalse(point_in_region(src, other, "source", self.cfg), f"leak {split_name} src={src} in {other}")
                    self.assertFalse(point_in_region(tgt, other, "target", self.cfg), f"leak {split_name} tgt={tgt} in {other}")
                self.assertGreaterEqual(np.hypot(src[0] - tgt[0], src[1] - tgt[1]), min_sep - 1e-9)
                self.assertTrue(check_robot_reachability(src))
                self.assertTrue(check_robot_reachability(tgt))
                self.assertTrue(check_holder_visibility(src, self.cfg)["visible"])
                self.assertTrue(check_holder_visibility(tgt, self.cfg)["visible"])

    def test_no_train_val_eval_layout_leakage(self) -> None:
        def _keys(split_name: str) -> set[tuple[float, float, float, float]]:
            return {
                (round(e["source_xy"][0], 7), round(e["source_xy"][1], 7), round(e["target_xy"][0], 7), round(e["target_xy"][1], 7))
                for e in self.manifest["splits"][split_name]
            }

        train_keys = _keys("casvitac_train_id")
        val_keys = _keys("val_id")
        eval_id_keys = _keys("eval_id")
        eval_oi_keys = _keys("eval_ood_interp")
        eval_oe_keys = _keys("eval_ood_extrap")

        self.assertEqual(len(train_keys), 200)
        self.assertTrue(train_keys.isdisjoint(val_keys))
        self.assertTrue(train_keys.isdisjoint(eval_id_keys))
        self.assertTrue(val_keys.isdisjoint(eval_id_keys))
        self.assertTrue(train_keys.isdisjoint(eval_oi_keys))
        self.assertTrue(train_keys.isdisjoint(eval_oe_keys))
        self.assertTrue(eval_oi_keys.isdisjoint(eval_oe_keys))

    def test_boundary_points_are_strictly_mutually_exclusive(self) -> None:
        b = get_region_bounds(self.cfg)
        for side in ("source", "target"):
            cx, cy = b[side]["center_xy"]
            ox0, ox1 = b[side]["ood_interp_x"]
            oy0, oy1 = b[side]["ood_interp_y"]
            ix0, ix1 = b[side]["id_outer_x"]
            iy0, iy1 = b[side]["id_outer_y"]
            boundary_pts = [
                [ox0, cy], [ox1, cy], [cx, oy0], [cx, oy1], [ox1, oy1],
                [ix0, cy], [ix1, cy], [cx, iy0], [cx, iy1],
            ]
            for pt in boundary_pts:
                membership = [
                    point_in_region(pt, reg, side, self.cfg)
                    for reg in ("ood_interp", "id_ring", "ood_extrap")
                ]
                self.assertEqual(
                    sum(membership),
                    1,
                    f"Boundary point {pt} on {side} had ambiguous region membership {membership}",
                )

    def test_recovery_submodes_spatially_balanced_across_all_4_faces(self) -> None:
        def _face(xy: list[float], center: list[float]) -> str:
            dx, dy = xy[0] - center[0], xy[1] - center[1]
            if abs(dx) >= abs(dy):
                return "+X" if dx >= 0 else "-X"
            return "+Y" if dy >= 0 else "-Y"

        src_c = self.cfg["v2_ring"]["source_center_xy"]
        tgt_c = self.cfg["v2_ring"]["target_center_xy"]
        cas = self.manifest["splits"]["casvitac_train_id"]
        for key in ("above_hole_realign", "rim_contact_search", "off_rim_descend", "jammed_edge_descend"):
            eps = [e for e in cas if (e["recovery"].get("submode") or e["recovery"]["mode"]) == key]
            for side_key, center in (("source_xy", src_c), ("target_xy", tgt_c)):
                counts = {"+X": 0, "-X": 0, "+Y": 0, "-Y": 0}
                for e in eps:
                    counts[_face(e[side_key], center)] += 1
                self.assertGreater(min(counts.values()), 0, f"{key} {side_key} missing a ring face: {counts}")
                self.assertLessEqual(
                    max(counts.values()) - min(counts.values()),
                    1,
                    f"{key} {side_key} unbalanced across faces: {counts}",
                )

    def test_recovery_physical_clearance_constraints(self) -> None:
        holder_hw = float(self.cfg["holder"]["outer_width_m"]) / 2.0
        rim_z = float(self.cfg["holder"]["rim_z_m"])
        d_hat = float(self.cfg["uipc"]["d_hat"])
        shaft_r = float(self.cfg["bolt"]["shaft_radius_m"])
        shaft_l = float(self.cfg["bolt"]["shaft_length_m"])
        grasp_off = float(self.cfg["expert"]["grasp_center_z_offset_from_tip_m"])
        rec_cfg = self.cfg["recovery"]

        for ep in self.manifest["splits"]["casvitac_train_id"]:
            r = ep["recovery"]
            mode = r["mode"]
            if mode == "clean":
                continue
            dx, dy = r["offset_xy_m"]
            rad_m = float(np.hypot(dx, dy))
            self.assertAlmostEqual(rad_m * 1000.0, r["offset_r_mm"], places=4)
            if mode == "above_hole_realign":
                lo, hi = rec_cfg["above_hole_realign"]["offset_r_range_m"]
                self.assertTrue(lo <= rad_m <= hi)
            elif mode == "rim_contact_search":
                lo, hi = rec_cfg["rim_contact_search"]["offset_r_range_m"]
                self.assertTrue(lo <= rad_m <= hi)
                self.assertLess(r["contact_probe_z_m"], rim_z)
                self.assertGreater(r["relief_z_m"], rim_z)
                # Gripper TCP stays strictly above bolt hex-head bottom during contact probe
                tcp_z = r["contact_probe_z_m"] + grasp_off
                head_bot_z = rim_z + d_hat + shaft_l
                self.assertGreater(tcp_z, head_bot_z)
            elif mode == "misaligned_descend_retract_reinsert":
                sub = r["submode"]
                self.assertGreater(r["retract_z_m"], rim_z + 0.015)
                if sub == "off_rim_descend":
                    lo, hi = rec_cfg["misaligned_descend_retract_reinsert"]["off_rim_descend"]["offset_r_range_m"]
                    self.assertTrue(lo <= rad_m <= hi)
                    cx_box = max(-holder_hw, min(holder_hw, dx))
                    cy_box = max(-holder_hw, min(holder_hw, dy))
                    shaft_wall_clr = float(np.hypot(dx - cx_box, dy - cy_box)) - shaft_r
                    self.assertGreaterEqual(shaft_wall_clr, 0.0020)
                    cand = [ep["target_xy"][0] + dx, ep["target_xy"][1] + dy]
                    dist_src = float(np.hypot(cand[0] - ep["source_xy"][0], cand[1] - ep["source_xy"][1]))
                    self.assertGreaterEqual(dist_src, 0.035)
                    self.assertTrue(check_robot_reachability(cand))
                elif sub == "jammed_edge_descend":
                    lo, hi = rec_cfg["misaligned_descend_retract_reinsert"]["jammed_edge_descend"]["offset_r_range_m"]
                    self.assertTrue(lo <= rad_m <= hi)
                    self.assertLess(r["descend_z_m"], rim_z)
                    # Zero outer-wall overhang: full shaft stays inside 25x25 mm holder rim
                    self.assertLessEqual(max(abs(dx), abs(dy)) + shaft_r, holder_hw + 1e-9)
                    # Gripper TCP stays strictly above bolt hex-head bottom during rim jam
                    tcp_z = r["descend_z_m"] + grasp_off
                    head_bot_z = rim_z + d_hat + shaft_l
                    self.assertGreater(tcp_z, head_bot_z)
                else:
                    self.fail(f"Unexpected submode: {sub}")

        # Stress-test 200 random samples of jammed_edge_descend & off_rim_descend for zero violations
        rng = np.random.default_rng(12345)
        for _ in range(200):
            spec_j = sample_recovery_spec(
                rng, "misaligned_descend_retract_reinsert", "jammed_edge_descend", [0.45, -0.07], [0.45, 0.07], self.cfg
            )
            dx, dy = spec_j["offset_xy_m"]
            self.assertLessEqual(max(abs(dx), abs(dy)) + shaft_r, holder_hw + 1e-9)
            spec_o = sample_recovery_spec(
                rng, "misaligned_descend_retract_reinsert", "off_rim_descend", [0.45, -0.07], [0.45, 0.07], self.cfg
            )
            dx, dy = spec_o["offset_xy_m"]
            cx_box = max(-holder_hw, min(holder_hw, dx))
            cy_box = max(-holder_hw, min(holder_hw, dy))
            self.assertGreaterEqual(float(np.hypot(dx - cx_box, dy - cy_box)) - shaft_r, 0.0020)

    def test_legacy_and_manifest_sample_layout_and_edge_cases(self) -> None:
        # Legacy splits remain fully backwards-compatible
        for sp in ("base", "v2_ind", "v2_ood", "v2_ood_extrap"):
            lay = sample_layout(self.cfg, split=sp, seed=7)
            self.assertEqual(lay["split"], sp)
            self.assertEqual(lay["recovery"]["mode"], "clean")
        lay_yaml = sample_layout(self.cfg, split="v2_train_yaml", seed=3, positions_yaml=POS_YAML_PATH)
        self.assertEqual(lay_yaml["source_xy"], [float(v) for v in self.v2_rows[3]["source_xy"]])

        # Manifest splits
        for sp in MANIFEST_SPLITS:
            lay = sample_layout(self.cfg, split=sp, seed=0, splits_manifest=MANIFEST_PATH)
            self.assertEqual(lay["split"], sp)

        # Edge cases: missing manifest, invalid split, out-of-range index
        with self.assertRaises(FileNotFoundError):
            sample_layout(self.cfg, split="casvitac_train_id", seed=0, splits_manifest=None)
        with self.assertRaises(ValueError):
            sample_layout(self.cfg, split="nonexistent_split", seed=0)
        with self.assertRaises(IndexError):
            load_manifest_layout(MANIFEST_PATH, "val_id", 10)
        with self.assertRaises(IndexError):
            load_manifest_layout(MANIFEST_PATH, "val_id", -1)

    def test_head_camera_projection_matches_real_rendered_image(self) -> None:
        if not REAL_KEYFRAME.is_file():
            self.skipTest(f"Real keyframe not present at {REAL_KEYFRAME}")
        img = cv2.imread(str(REAL_KEYFRAME))[:270, :480]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask_g = (hsv[:, :, 0] >= 55) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] > 50) & (hsv[:, :, 2] > 100)
        ys_g, xs_g = np.where(mask_g)
        hw = self.cfg["holder"]["outer_width_m"] / 2.0
        rim_z = self.cfg["holder"]["rim_z_m"]
        tx, ty = self.cfg["holder"]["default_target_xy"]
        corners = [[tx + dx, ty + dy, dz] for dx in (-hw, hw) for dy in (-hw, hw) for dz in (0.0, rim_z)]
        uv = project_world_to_head_camera(corners, self.cfg)
        self.assertAlmostEqual(float(uv[:, 0].min()), float(xs_g.min()), delta=2.0)
        self.assertAlmostEqual(float(uv[:, 0].max()), float(xs_g.max()), delta=2.0)
        self.assertAlmostEqual(float(uv[:, 1].max()), float(ys_g.max()), delta=2.0)


class TestInsertPlugTaskRecoveryDispatch(unittest.TestCase):
    """Test InsertPlugTask._execute_target_alignment_and_recovery and make_config via AST/mock without Isaac Sim."""

    def test_python_syntax_all_tools(self) -> None:
        for py_file in TOOLS_DIR.glob("*.py"):
            ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    def test_recovery_waypoint_sequences_and_frame_budget(self) -> None:
        # Dynamically import insert_plug_task with lightweight stub modules for Isaac Lab / TacEx
        stub_names = [
            "torch",
            "envs",
            "envs._base_task",
            "envs.sensors",
            "envs.sensors.camera",
            "envs.utils",
            "isaaclab",
            "isaaclab.sim",
            "isaaclab.assets",
            "isaaclab.utils",
            "tacex_uipc",
        ]
        saved_modules = {k: sys.modules.get(k) for k in stub_names + ["insert_plug_task"]}

        class _DummyMeta(type):
            def __getattr__(cls, name):
                return cls

        class _Dummy(metaclass=_DummyMeta):
            def __init__(self, *a, **kw):
                for k, v in kw.items():
                    setattr(self, k, v)

            def __getattr__(self, name):
                val = _Dummy()
                setattr(self, name, val)
                return val

        try:
            for name in stub_names:
                mod = types.ModuleType(name)
                sys.modules[name] = mod
            sys.modules["envs._base_task"].BaseTask = object
            sys.modules["envs._base_task"].BaseTaskCfg = _Dummy
            sys.modules["envs.sensors.camera"].CameraCfg = _Dummy
            sys.modules["envs.utils"].Action = _Dummy
            sys.modules["envs.utils"].Pose = _Dummy
            sys.modules["envs.utils"].construct_grasp_pose = lambda *a, **kw: None
            sys.modules["isaaclab.sim"].CuboidCfg = _Dummy
            sys.modules["isaaclab.sim"].RigidBodyPropertiesCfg = _Dummy
            sys.modules["isaaclab.sim"].CollisionPropertiesCfg = _Dummy
            sys.modules["isaaclab.sim"].PreviewSurfaceCfg = _Dummy
            sys.modules["isaaclab.sim"].DomeLightCfg = _Dummy
            sys.modules["isaaclab.sim"].PinholeCameraCfg = _Dummy
            sys.modules["isaaclab.assets"].RigidObjectCfg = _Dummy
            sys.modules["isaaclab.utils"].configclass = lambda cls: cls
            sys.modules["tacex_uipc"].UipcObjectCfg = _Dummy

            import importlib

            if "insert_plug_task" in sys.modules:
                del sys.modules["insert_plug_task"]
            ipt = importlib.import_module("insert_plug_task")

            cfg = json.loads(SCENE_PATH.read_text(encoding="utf-8"))
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

            # Verify make_config bumps max_save_frames for recovery episodes while keeping step_lim uniform
            clean_ep = manifest["splits"]["baseline_train_id"][0]
            rec_ep = manifest["splits"]["casvitac_train_id"][185]  # off_rim_descend
            c_clean = ipt.make_config(cfg, PROJECT_ROOT / "assets", PROJECT_ROOT / "tmp_clean", layout=clean_ep)
            c_rec = ipt.make_config(cfg, PROJECT_ROOT / "assets", PROJECT_ROOT / "tmp_rec", layout=rec_ep)
            self.assertEqual(c_clean.step_lim, 900)
            self.assertEqual(c_rec.step_lim, 900)
            self.assertGreater(c_rec.max_save_frames, c_clean.max_save_frames)
            self.assertGreaterEqual(c_rec.max_save_frames, 1500)

            # Verify every recovery mode executes the exact expected waypoint sequence,
            # handles lateral contact deflection via purely vertical live-XY lift, and
            # enables allow_contact_stall ONLY on intentional rim-contact phases.
            class _FakeBolt:
                def __init__(self):
                    self.p = np.array([0.45, 0.07, 0.068], dtype=np.float64)

                def get_pose(self):
                    return types.SimpleNamespace(p=self.p.copy())

            class _RecorderTask(ipt.InsertPlugTask):
                def __init__(self):
                    self.calls: list[tuple] = []
                    self.bolt = _FakeBolt()

                def move_bolt_vertical(self, desired_tip_xyz, tag, speed=0.4, allow_contact_stall=False):
                    xyz = [float(v) for v in desired_tip_xyz]
                    self.calls.append(("move", xyz, tag, float(speed), bool(allow_contact_stall)))
                    # Simulate a 0.6 mm lateral contact deflection on intentional rim-contact probes
                    if allow_contact_stall:
                        self.bolt.p = np.array([xyz[0] + 0.0006, xyz[1] - 0.0004, 0.0405], dtype=np.float64)
                    else:
                        self.bolt.p = np.array(xyz, dtype=np.float64)
                    return True

                def delay(self, steps, is_save=True):
                    self.calls.append(("delay", int(steps), bool(is_save)))

                def save_keyframe(self, label):
                    self.calls.append(("keyframe", label))

            exp = cfg["expert"]
            sample_indices = {
                "clean": 0,
                "above_hole_realign": 130,
                "rim_contact_search": 155,
                "off_rim_descend": 180,
                "jammed_edge_descend": 190,
            }
            for label, ep_idx in sample_indices.items():
                ep = manifest["splits"]["casvitac_train_id"][ep_idx]
                rec = _RecorderTask()
                rec._execute_target_alignment_and_recovery(ep["target_xy"], exp, ep["recovery"])
                moves = [c for c in rec.calls if c[0] == "move"]
                move_tags = [c[2] for c in moves]
                last_move_xyz = moves[-1][1]
                # Every mode MUST end centered exactly at (tgt_x, tgt_y, preinsert_z) ready for enter_bore!
                self.assertAlmostEqual(last_move_xyz[0], ep["target_xy"][0], places=7)
                self.assertAlmostEqual(last_move_xyz[1], ep["target_xy"][1], places=7)
                self.assertAlmostEqual(last_move_xyz[2], exp["preinsert_tip_z_m"], places=7)
                if label == "clean":
                    self.assertEqual(move_tags, ["transport_above_target", "align_at_target"])
                    self.assertFalse(any(c[4] for c in moves))
                elif label == "above_hole_realign":
                    self.assertEqual(
                        move_tags,
                        ["transport_above_target_misaligned", "hover_misaligned_above_hole", "realign_above_hole"],
                    )
                    self.assertFalse(any(c[4] for c in moves))
                elif label == "rim_contact_search":
                    self.assertEqual(
                        move_tags,
                        [
                            "transport_above_target_offset",
                            "approach_rim_offset",
                            "rim_contact_probe",
                            "rim_contact_relief_lift",
                            "rim_contact_realign",
                        ],
                    )
                    probe_call = [c for c in moves if c[2] == "rim_contact_probe"][0]
                    relief_call = [c for c in moves if c[2] == "rim_contact_relief_lift"][0]
                    self.assertTrue(probe_call[4])
                    self.assertFalse(relief_call[4])
                    # Verify relief lift lifts PURELY vertically from live deflected XY (+0.6mm, -0.4mm), zero drag!
                    self.assertAlmostEqual(relief_call[1][0], probe_call[1][0] + 0.0006, places=7)
                    self.assertAlmostEqual(relief_call[1][1], probe_call[1][1] - 0.0004, places=7)
                elif label == "off_rim_descend":
                    desc_call = [c for c in moves if c[2] == "misaligned_descend_off_rim_descend"][0]
                    ret_call = [c for c in moves if c[2] == "retract_from_off_rim_descend"][0]
                    self.assertFalse(desc_call[4])
                    self.assertEqual(desc_call[1][:2], ret_call[1][:2])
                    self.assertGreater(ret_call[1][2], cfg["holder"]["rim_z_m"] + 0.015)
                else:  # jammed_edge_descend
                    desc_call = [c for c in moves if c[2] == "misaligned_descend_jammed_edge_descend"][0]
                    ret_call = [c for c in moves if c[2] == "retract_from_jammed_edge_descend"][0]
                    self.assertTrue(desc_call[4])
                    # Verify retract lifts PURELY vertically from live deflected XY (+0.6mm, -0.4mm), zero drag!
                    self.assertAlmostEqual(ret_call[1][0], desc_call[1][0] + 0.0006, places=7)
                    self.assertAlmostEqual(ret_call[1][1], desc_call[1][1] - 0.0004, places=7)
                    self.assertGreater(ret_call[1][2], cfg["holder"]["rim_z_m"] + 0.015)

            # Verify move_grip accepts stall ONLY when allow_contact_stall=True
            class _StallTask(ipt.InsertPlugTask):
                def __init__(self):
                    self.bolt = _FakeBolt()
                    self._robot_manager = types.SimpleNamespace(gripper_center_to_ee=lambda p: types.SimpleNamespace(tolist=lambda: [0, 0, 0]))

                def set_phase(self, name):
                    pass

                def move(self, actions, tag="", time_dilation_factor=0.5):
                    return False

            st = _StallTask()
            self.assertFalse(st.move_grip(None, "rim_contact_probe", speed=0.12, allow_contact_stall=True))
            with self.assertRaises(RuntimeError):
                st.move_grip(None, "enter_bore", speed=0.18, allow_contact_stall=False)

            # Unsupported recovery mode raises ValueError
            rec = _RecorderTask()
            with self.assertRaises(ValueError):
                rec._execute_target_alignment_and_recovery([0.45, 0.07], exp, {"mode": "bad_mode", "offset_xy_m": [0, 0]})
        finally:
            for k, v in saved_modules.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class TestUIPCContactWrenchPhysics(unittest.TestCase):
    def test_bilateral_pinch_cancels_and_external_rim_load_preserved(self):
        from contact_wrench import combine_ee_wrench, reduce_wrench

        dt = 1.0 / 120.0
        # Left gel at y=-0.012 receives +5N pinch in +Y and +3N upward rim push in +Z.
        # Right gel at y=+0.012 receives -5N pinch in -Y and +3N upward rim push in +Z.
        pts_l = np.array([[0.45, 0.07 - 0.012, 0.06]], dtype=np.float64)
        pts_r = np.array([[0.45, 0.07 + 0.012, 0.06]], dtype=np.float64)
        f_l = np.array([[0.0, +5.0, +3.0]], dtype=np.float64)
        f_r = np.array([[0.0, -5.0, +3.0]], dtype=np.float64)

        # IPC gradient = -F * dt^2
        grad = np.vstack((-f_l * dt * dt, -f_r * dt * dt))
        idx = np.array([100, 200], dtype=np.int64)
        eye4 = np.eye(4, dtype=np.float64)
        eye4[:3, 3] = [0.45, 0.07, 0.06]

        wl = reduce_wrench(idx, grad, vertex_offset=100, positions_world=pts_l, frame_world=eye4, dt=dt)
        wr = reduce_wrench(idx, grad, vertex_offset=200, positions_world=pts_r, frame_world=eye4, dt=dt)
        self.assertAlmostEqual(float(wl[1]), +5.0, places=4)
        self.assertAlmostEqual(float(wr[1]), -5.0, places=4)
        self.assertAlmostEqual(float(wl[2]), +3.0, places=4)

        ee_local, ee_world = combine_ee_wrench([pts_l, pts_r], [f_l, f_r], tcp_frame_world=eye4)
        # Internal pinch (+5N vs -5N) cancels completely; external +6N vertical rim load preserved!
        self.assertAlmostEqual(float(ee_world[0]), 0.0, places=4)
        self.assertAlmostEqual(float(ee_world[1]), 0.0, places=4)
        self.assertAlmostEqual(float(ee_world[2]), 6.0, places=4)
        np.testing.assert_allclose(ee_local, ee_world, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)

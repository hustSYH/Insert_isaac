"""Isolated Isaac Lab / UniVTAC insert_plug task (Jaymeeeee/MuJoCo port + GelSight Mini tactile).

Supports:
  - mode='collect': scripted physical expert extracting the hex bolt from the orange
    source holder and inserting it into the green target holder, recording full
    ReTacFlow-compatible HDF5 observations (head + wrist RGB, dual GelSight Mini
    tactile RGB/depth/marker, 8D joint state/target, privileged 16D geometry).
  - mode='eval': closed-loop policy evaluation (ReTacFlow Stage-I MoT & Stage-II
    Refinement RL) from identical ungrasped initial states.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from envs._base_task import BaseTask, BaseTaskCfg
from envs.sensors.camera import CameraCfg
from envs.utils import Action, Pose, construct_grasp_pose
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import configclass
from tacex_uipc import UipcObjectCfg

from contact_wrench import UIPCContactWrench
from layouts import sample_layout


def quat_wxyz(matrix: np.ndarray) -> list[float]:
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return [float(w), float(x), float(y), float(z)]


def look_at_opengl(eye: np.ndarray, target: np.ndarray) -> list[float]:
    z = np.asarray(eye, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    z /= np.linalg.norm(z)
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return quat_wxyz(np.column_stack((x, y, z)))


def focal_and_aperture_from_fovy(fovy_deg: float, width: int, height: int, v_aperture_mm: float = 20.0) -> tuple[float, float]:
    h_aperture_mm = v_aperture_mm * float(width) / float(height)
    focal_mm = v_aperture_mm / (2.0 * math.tan(math.radians(fovy_deg) / 2.0))
    return float(focal_mm), float(h_aperture_mm)


@configclass
class InsertPlugTaskCfg(BaseTaskCfg):
    scene_description: dict = None
    asset_directory: str = ""
    layout_split: str = "base"
    positions_yaml: str = ""
    initial_layout: dict = None


def make_config(
    scene_cfg: dict,
    asset_dir: Path,
    output_dir: Path,
    *,
    layout: dict,
    positions_yaml: Path | None = None,
    enable_video: bool = True,
) -> InsertPlugTaskCfg:
    cfg = InsertPlugTaskCfg()
    cfg.scene_description = json.loads(json.dumps(scene_cfg))
    cfg.asset_directory = str(Path(asset_dir).resolve())
    cfg.layout_split = str(layout.get("split", "base"))
    cfg.positions_yaml = str(Path(positions_yaml).resolve()) if positions_yaml else ""
    cfg.initial_layout = dict(layout)

    cfg.save_dir = Path(output_dir)
    cfg.scene.num_envs = 1
    cfg.sim.dt = 1.0 / float(scene_cfg["physics_hz"])
    cfg.sim.render_interval = 1
    cfg.sim.enable_scene_query_support = True
    cfg.sim.physics_material.dynamic_friction = float(scene_cfg["physx"]["dynamic_friction"])
    cfg.sim.physics_material.static_friction = float(scene_cfg["physx"]["static_friction"])

    cfg.uipc_sim.dt = cfg.sim.dt
    cfg.uipc_sim.ground_height = float(scene_cfg["uipc"]["ground_height"])
    cfg.uipc_sim.newton.max_iter = int(scene_cfg["uipc"].get("newton_max_iter", 16))
    cfg.uipc_sim.newton.use_adaptive_tol = bool(scene_cfg["uipc"].get("newton_use_adaptive_tol", True))
    cfg.uipc_sim.contact.d_hat = float(scene_cfg["uipc"]["d_hat"])
    cfg.uipc_sim.contact.enable_friction = True
    cfg.uipc_sim.contact.eps_velocity = float(scene_cfg["uipc"]["eps_velocity"])
    cfg.uipc_sim.contact.default_friction_ratio = float(scene_cfg["uipc"]["friction_ratio"])
    cfg.uipc_sim.contact.default_contact_resistance = float(scene_cfg["uipc"].get("contact_resistance_gpa", 1.0))

    recovery = layout.get("recovery") or {"mode": "clean", "submode": None}
    is_recovery = str(recovery.get("mode", "clean")) != "clean"
    rec_cfg = scene_cfg.get("recovery", {})
    ep_seconds = float(scene_cfg["episode_seconds"])
    if is_recovery:
        ep_seconds = max(ep_seconds, float(rec_cfg.get("episode_seconds", 25.0)))

    cfg.decimation = 1
    cfg.save_frequency = int(scene_cfg["save_frequency"])
    # Upstream UniVTAC BaseTask._step checks `video_frequency > 0` to enable HDF5 observation saving!
    cfg.video_frequency = int(scene_cfg["video_frequency"]) if enable_video else 100000
    cfg.render_frequency = 0
    cfg.video_size = (960, 540)
    # Keep step_lim identical across clean and recovery episodes so privileged_16d norm_t stays consistent.
    cfg.step_lim = int(scene_cfg["step_lim"])
    cfg.max_save_frames = int(ep_seconds * scene_cfg["physics_hz"] / cfg.save_frequency) + 64
    cfg.reset_time_limit = 300.0

    cfg.tactile_sensor_type = str(scene_cfg["tactile"]["sensor_type"])
    cfg.use_adaptive_grasp = bool(scene_cfg["tactile"].get("use_adaptive_grasp", True))
    if "adaptive_grasp_depth_threshold" in scene_cfg["tactile"]:
        cfg.adaptive_grasp_depth_threshold = float(scene_cfg["tactile"]["adaptive_grasp_depth_threshold"])
    cfg.obs_data_type = {
        "camera": ["rgb"],
        "embodiment": ["joint", "ee"],
        "tactile": ["rgb", "rgb_marker", "marker", "depth", "pose"],
        "actor": True,
    }

    tbl = scene_cfg["table"]
    t_thick = float(tbl["thickness"])
    cfg.plate = RigidObjectCfg(
        prim_path="/World/envs/env_.*/ground_plate",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(float(tbl["center_xy"][0]), float(tbl["center_xy"][1]), -t_thick / 2.0)),
        spawn=sim_utils.CuboidCfg(
            size=(float(tbl["size_xy"][0]), float(tbl["size_xy"][1]), t_thick),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.30, 0.33, 0.35)),
        ),
    )
    cfg.light.spawn = sim_utils.DomeLightCfg(color=(0.95, 0.95, 0.95), intensity=2400.0)

    head = scene_cfg["cameras"]["head"]
    wrist = scene_cfg["cameras"]["wrist"]
    f_mm, h_ap = focal_and_aperture_from_fovy(head["fovy_deg"], head["width"], head["height"])
    cfg.cameras = [
        CameraCfg(
            name="head",
            prim_path="/World/envs/env_.*/Camera",
            offset=CameraCfg.OffsetCfg(
                pos=tuple(float(v) for v in head["eye"]),
                rot=tuple(look_at_opengl(head["eye"], head["target"])),
                convention="opengl",
            ),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=f_mm,
                horizontal_aperture=h_ap,
                focus_distance=1.0,
                clipping_range=(0.02, 20.0),
            ),
            data_types=["rgb", "depth"],
            width=int(head["width"]),
            height=int(head["height"]),
            update_period=cfg.sim.dt,
        ),
        CameraCfg(
            name="wrist",
            prim_path="/World/envs/env_.*/Robot/WristCamera/Camera",
            spawn=None,
            data_types=["rgb", "depth"],
            width=int(wrist["width"]),
            height=int(wrist["height"]),
            update_period=cfg.sim.dt,
        ),
    ]
    return cfg


class InsertPlugTask(BaseTask):
    cfg: InsertPlugTaskCfg

    def __init__(self, cfg: InsertPlugTaskCfg, mode: Literal["collect", "eval"] = "collect", render_mode: str | None = None, **kwargs):
        self.active_layout = dict(cfg.initial_layout)
        self.phase = "init"
        self.phases: list[dict] = []
        self.keyframe_dir: Path | None = None
        self._baseline_tactile_rgb: dict[str, np.ndarray] = {}
        self._baseline_tactile_depth: dict[str, np.ndarray] = {}
        self.tactile_stats: dict[str, dict] = {
            "left_tactile": {"max_rgb_diff": 0.0, "max_depth_delta_mm": 0.0, "samples": 0},
            "right_tactile": {"max_rgb_diff": 0.0, "max_depth_delta_mm": 0.0, "samples": 0},
        }
        super().__init__(cfg, mode, render_mode, **kwargs)

    @property
    def seated_tip_z(self) -> float:
        h = self.cfg.scene_description["holder"]
        b = self.cfg.scene_description["bolt"]
        return max(float(h["bottom_thickness_m"]), float(h["rim_z_m"]) - float(b["shaft_length_m"]))

    def create_actors(self):
        asset_dir = Path(self.cfg.asset_directory)
        cfg = self.cfg.scene_description
        src_xy = self.active_layout["source_xy"]
        tgt_xy = self.active_layout["target_xy"]
        init_bolt_z = self.seated_tip_z + float(cfg["bolt"]["initial_rim_clearance_m"])

        self.source_holder = self._actor_manager.add_from_usd_file(
            name="source_holder",
            asset_path=str(asset_dir / "holder_source.usda"),
            pose=Pose([src_xy[0], src_xy[1], 0.0], [1, 0, 0, 0]),
            constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=True),
            density=float(cfg["holder"]["density_kg_m3"]),
        )
        self.target_holder = self._actor_manager.add_from_usd_file(
            name="target_holder",
            asset_path=str(asset_dir / "holder_target.usda"),
            pose=Pose([tgt_xy[0], tgt_xy[1], 0.0], [1, 0, 0, 0]),
            constitution_cfg=UipcObjectCfg.AffineBodyConstitutionCfg(kinematic=True),
            density=float(cfg["holder"]["density_kg_m3"]),
        )
        self.bolt = self._actor_manager.add_from_usd_file(
            name="bolt",
            asset_path=str(asset_dir / "bolt.usda"),
            pose=Pose([src_xy[0], src_xy[1], init_bolt_z], [1, 0, 0, 0]),
            density=float(cfg["bolt"]["density_kg_m3"]),
        )

    def pre_move(self):
        # Settle the bolt gently onto the source holder rim; no pre-grasp hidden in reset.
        self.episode_start_step = self.step_count
        self.phase = "settled_initial"
        self.phases = []
        self._baseline_tactile_rgb = {}
        self._baseline_tactile_depth = {}
        self.tactile_stats = {
            "left_tactile": {"max_rgb_diff": 0.0, "max_depth_delta_mm": 0.0, "samples": 0},
            "right_tactile": {"max_rgb_diff": 0.0, "max_depth_delta_mm": 0.0, "samples": 0},
        }
        self._wrench_reader = None
        self.last_wrench = {
            "left_tactile": np.zeros(6, dtype=np.float32),
            "right_tactile": np.zeros(6, dtype=np.float32),
            "ee_wrench_6d": np.zeros(6, dtype=np.float32),
            "ee_wrench_world_6d": np.zeros(6, dtype=np.float32),
        }
        self.wrench_stats = {
            "left_max_force_n": 0.0,
            "right_max_force_n": 0.0,
            "ee_max_force_n": 0.0,
            "ee_max_fz_world_n": 0.0,
            "ee_max_torque_nm": 0.0,
            "samples": 0,
        }
        self.delay(24, is_save=False)
        self.episode_start_step = self.step_count
        self.metadata.update(
            task="insert_plug",
            layout=self.active_layout,
            recovery=self.active_layout.get("recovery") or {"mode": "clean", "submode": None},
            initial_bolt_pose=self.bolt.get_pose().tolist(),
            seated_tip_z_m=self.seated_tip_z,
        )

    def elapsed(self) -> float:
        return (self.step_count - getattr(self, "episode_start_step", self.step_count)) * float(self.cfg.sim.dt)

    def set_phase(self, name: str) -> None:
        self.phase = name
        self.phases.append({"name": name, "step": int(self.step_count - getattr(self, "episode_start_step", 0)), "time_s": float(self.elapsed())})
        print(f"PHASE {name} t={self.elapsed():.3f}s bolt_p={np.round(self.bolt.get_pose().p, 4).tolist()}", flush=True)

    def save_keyframe(self, label: str) -> None:
        if self.keyframe_dir is None:
            return
        self.keyframe_dir.mkdir(parents=True, exist_ok=True)
        obs = self._get_observations()
        shot = self.get_frame_shot(obs).detach().cpu().numpy()
        out = self.keyframe_dir / f"{label}.png"
        cv2.imwrite(str(out), cv2.cvtColor(shot, cv2.COLOR_RGB2BGR))

    def move_grip(self, pose: Pose, tag: str, speed: float = 0.5, allow_contact_stall: bool = False) -> bool:
        self.set_phase(tag)
        target = self._robot_manager.gripper_center_to_ee(pose)
        ok = self.move([Action("move", target_pose=target)], tag=tag, time_dilation_factor=speed)
        if not ok:
            if allow_contact_stall:
                print(
                    f"CONTACT_STALL_ACCEPTED phase={tag} bolt_p={np.round(self.bolt.get_pose().p, 4).tolist()}",
                    flush=True,
                )
                return False
            raise RuntimeError(f"Motion planning failed at phase={tag}, target={target.tolist()}")
        return True

    def move_bolt_vertical(
        self,
        desired_tip_xyz: np.ndarray | list[float],
        tag: str,
        speed: float = 0.4,
        allow_contact_stall: bool = False,
    ) -> bool:
        """Translate the live bolt tip to desired_tip_xyz while keeping the gripper strictly vertical."""
        cur_bolt_p = np.asarray(self.bolt.get_pose().p, dtype=np.float64)
        cur_grip_p = np.asarray(self._robot_manager.get_gripper_center_pose().p, dtype=np.float64)
        delta_xyz = np.asarray(desired_tip_xyz, dtype=np.float64) - cur_bolt_p
        target_grip_p = cur_grip_p + delta_xyz
        if float(target_grip_p[2]) < 0.038:
            target_grip_p[2] = 0.038
        target_grip = construct_grasp_pose(target_grip_p, [0, 0, 1], [1, 0, 0])
        return self.move_grip(target_grip, tag, speed=speed, allow_contact_stall=allow_contact_stall)

    def lift_bolt_vertical(self, desired_tip_z: float, tag: str, speed: float = 0.3) -> bool:
        """Lift the bolt purely vertically from its live XY to desired_tip_z (zero lateral drag)."""
        cur_bolt_p = np.asarray(self.bolt.get_pose().p, dtype=np.float64)
        return self.move_bolt_vertical([float(cur_bolt_p[0]), float(cur_bolt_p[1]), float(desired_tip_z)], tag, speed=speed)

    def _set_gripper_smooth(self, target_qpos: float, steps: int = 24, tag: str = "gripper") -> None:
        self.set_phase(tag)
        cur = float(self._robot_manager.get_gripper_qpos())
        for a in np.linspace(cur, float(target_qpos), max(2, int(steps))):
            self._robot_manager.set_gripper(float(a))
            self._step(is_save=True)

    def _execute_target_alignment_and_recovery(self, tgt_xy: list[float], exp: dict, recovery: dict) -> None:
        """Move extracted bolt above target holder, optionally executing a CasViTac recovery sequence."""
        mode = str((recovery or {}).get("mode", "clean"))
        tx, ty = float(tgt_xy[0]), float(tgt_xy[1])
        transport_z = float(exp["transport_tip_z_m"])
        preinsert_z = float(exp["preinsert_tip_z_m"])

        if mode == "clean":
            self.move_bolt_vertical([tx, ty, transport_z], "transport_above_target", speed=0.35)
            self.move_bolt_vertical([tx, ty, preinsert_z], "align_at_target", speed=0.22)
            self.save_keyframe("03_preinsert")
            return

        dx, dy = [float(v) for v in recovery["offset_xy_m"]]
        if mode == "above_hole_realign":
            hover_z = float(recovery.get("hover_z_m", preinsert_z))
            pause_steps = int(recovery.get("pause_steps", 18))
            realign_speed = float(recovery.get("realign_speed", 0.18))
            self.move_bolt_vertical([tx + dx, ty + dy, transport_z], "transport_above_target_misaligned", speed=0.35)
            self.move_bolt_vertical([tx + dx, ty + dy, hover_z], "hover_misaligned_above_hole", speed=0.22)
            self.delay(pause_steps, is_save=True)
            self.save_keyframe("03a_above_misaligned")
            self.move_bolt_vertical([tx, ty, preinsert_z], "realign_above_hole", speed=realign_speed)
            self.save_keyframe("03_preinsert")
            return

        if mode == "rim_contact_search":
            pre_z = float(recovery.get("pre_contact_z_m", preinsert_z))
            probe_z = float(recovery.get("contact_probe_z_m", 0.0394))
            relief_z = float(recovery.get("relief_z_m", 0.0425))
            probe_speed = float(recovery.get("probe_speed", 0.12))
            pause_steps = int(recovery.get("pause_steps", 18))
            realign_speed = float(recovery.get("realign_speed", 0.16))
            self.move_bolt_vertical([tx + dx, ty + dy, transport_z], "transport_above_target_offset", speed=0.35)
            self.move_bolt_vertical([tx + dx, ty + dy, pre_z], "approach_rim_offset", speed=0.22)
            self.move_bolt_vertical(
                [tx + dx, ty + dy, probe_z],
                "rim_contact_probe",
                speed=probe_speed,
                allow_contact_stall=True,
            )
            self.delay(pause_steps, is_save=True)
            self.save_keyframe("03a_rim_contact")
            # Purely vertical micro-relief from live bolt XY off the high-friction UIPC rim before lateral correction.
            self.lift_bolt_vertical(relief_z, "rim_contact_relief_lift", speed=realign_speed)
            self.move_bolt_vertical([tx, ty, preinsert_z], "rim_contact_realign", speed=realign_speed)
            self.save_keyframe("03_preinsert")
            return

        if mode == "misaligned_descend_retract_reinsert":
            submode = str(recovery.get("submode") or "off_rim_descend")
            descend_z = float(recovery["descend_z_m"])
            retract_z = float(recovery["retract_z_m"])
            descend_speed = float(recovery.get("descend_speed", 0.16))
            retract_speed = float(recovery.get("retract_speed", 0.22))
            pause_steps = int(recovery.get("pause_steps", 18))
            realign_speed = float(recovery.get("realign_speed", 0.20))
            self.move_bolt_vertical([tx + dx, ty + dy, transport_z], f"transport_misaligned_{submode}", speed=0.35)
            if submode != "off_rim_descend":
                self.move_bolt_vertical([tx + dx, ty + dy, preinsert_z], f"pre_descend_{submode}", speed=0.22)
            self.move_bolt_vertical(
                [tx + dx, ty + dy, descend_z],
                f"misaligned_descend_{submode}",
                speed=descend_speed,
                allow_contact_stall=(submode == "jammed_edge_descend"),
            )
            self.delay(pause_steps, is_save=True)
            self.save_keyframe(f"03a_misaligned_descended_{submode}")
            # Retract purely vertically from live bolt XY above the holder rim before moving laterally to target center.
            self.lift_bolt_vertical(retract_z, f"retract_from_{submode}", speed=retract_speed)
            self.save_keyframe(f"03b_retracted_{submode}")
            self.move_bolt_vertical([tx, ty, retract_z], "realign_xy_high", speed=realign_speed)
            self.move_bolt_vertical([tx, ty, preinsert_z], "realign_at_target", speed=realign_speed)
            self.save_keyframe("03_preinsert")
            return

        raise ValueError(f"Unsupported recovery mode: {mode}")

    def _play_once(self):
        cfg = self.cfg.scene_description
        exp = cfg["expert"]
        tgt_xy = self.active_layout["target_xy"]
        recovery = self.active_layout.get("recovery") or {"mode": "clean", "submode": None}

        self.save_keyframe("00_initial")
        self.set_phase("open_gripper")
        self.move(self.atom.open_gripper(0.9), tag="open_gripper")
        self.delay(12, is_save=True)

        # Compute grasp pose on the bolt hex head (world-Y flat faces -> camera_up=[1,0,0], grasp_from=[0,0,1])
        bolt_p = self.bolt.get_pose().p.copy()
        grasp_p = np.array([bolt_p[0], bolt_p[1], bolt_p[2] + float(exp["grasp_center_z_offset_from_tip_m"])], dtype=np.float64)
        approach_p = grasp_p + np.array([0.0, 0.0, float(exp["approach_clearance_m"])])

        self.move_grip(construct_grasp_pose(approach_p, [0, 0, 1], [1, 0, 0]), "approach_source", speed=0.65)
        self.move_grip(construct_grasp_pose(grasp_p, [0, 0, 1], [1, 0, 0]), "lower_to_grasp", speed=0.35)

        self.set_phase("close_and_grasp")
        self.move(self.atom.close_gripper(pos=0.0, depth_threshold="auto"), tag="close_and_grasp")
        self.delay(24, is_save=True)
        print(f"POST_GRASP gripper_qpos={self._robot_manager.get_gripper_qpos():.5f} tactile={self.tactile_stats}", flush=True)
        self.save_keyframe("01_grasped")

        # Vertical extraction out of the 30 mm bore
        grip = self._robot_manager.get_gripper_center_pose()
        self.move_grip(grip.add_bias([0.0, 0.0, float(exp["extract_lift_m"])], coord="world"), "extract_vertical", speed=0.20)
        self.save_keyframe("02_extracted")

        bolt_now = self.bolt.get_pose()
        if float(bolt_now.p[2]) < float(cfg["holder"]["rim_z_m"]) + 0.005:
            raise RuntimeError(f"Bolt extraction failed: bolt_tip_z={bolt_now.p[2]:.4f} m")

        # Transport & align above target holder (clean or CasViTac recovery trajectory)
        self._execute_target_alignment_and_recovery(tgt_xy, exp, recovery)

        # Two-stage vertical insertion: enter chamfered bore first, then seat to bottom
        enter_z = float(exp.get("enter_bore_tip_z_m", 0.032))
        self.move_bolt_vertical([tgt_xy[0], tgt_xy[1], enter_z], "enter_bore", speed=0.18)
        self.move_bolt_vertical([tgt_xy[0], tgt_xy[1], float(exp["insert_target_tip_z_m"])], "insert_vertical", speed=0.16)
        self.delay(24, is_save=True)
        self.save_keyframe("04_inserted_held")

        # Release and let bolt settle gently under gravity, then retract
        self.set_phase("release_bolt")
        self.move(self.atom.open_gripper(0.9), tag="release_bolt")
        self.delay(36, is_save=True)
        grip_after = self._robot_manager.get_gripper_center_pose()
        self.move_grip(grip_after.add_bias([0.0, 0.0, float(exp["retract_lift_m"])], coord="world"), "retract", speed=0.45)
        self.set_phase("final_observe")
        self.delay(36, is_save=True)
        self.save_keyframe("05_final_seated")

        self.metadata.update(
            phases=self.phases,
            recovery=recovery,
            metrics=self.compute_metrics(),
            tactile_stats=self.tactile_stats,
            elapsed_seconds=self.elapsed(),
        )

    def compute_metrics(self) -> dict:
        cfg = self.cfg.scene_description
        suc = cfg["success"]
        tgt_xy = np.asarray(self.active_layout["target_xy"], dtype=np.float64)
        rim_z = float(cfg["holder"]["rim_z_m"])
        target_rim = np.array([tgt_xy[0], tgt_xy[1], rim_z], dtype=np.float64)

        bpose = self.bolt.get_pose()
        tip = np.asarray(bpose.p, dtype=np.float64)
        axis = np.asarray(bpose.R[:, 2], dtype=np.float64)
        head_top_z = float(tip[2] + axis[2] * (float(cfg["bolt"]["shaft_length_m"]) + float(cfg["bolt"]["head_height_m"])))
        tcp = np.asarray(self._robot_manager.get_gripper_center_pose().p, dtype=np.float64)
        gq = float(self._robot_manager.get_gripper_qpos())

        radial_err = float(np.linalg.norm(tip[:2] - tgt_xy))
        tilt_rad = float(np.arccos(np.clip(axis[2], -1.0, 1.0)))
        depth = float(rim_z - tip[2])
        seating_err = float(abs(tip[2] - self.seated_tip_z))
        mouth_err = float("inf")
        if axis[2] > 0.1:
            inter = tip + axis * ((rim_z - tip[2]) / axis[2])
            mouth_err = float(np.linalg.norm(inter[:2] - tgt_xy))

        released = bool(gq >= float(suc["min_gripper_qpos_m"]) and (tcp[2] >= head_top_z + float(suc["min_tcp_above_head_m"])))
        standard_ok = bool(
            radial_err < float(suc["radial_clearance_m"])
            and mouth_err < float(suc["radial_clearance_m"])
            and seating_err < float(suc["seating_tolerance_m"])
            and tilt_rad < float(suc["max_tilt_rad"])
            and released
        )
        strict_ok = bool(
            standard_ok
            and radial_err < float(suc["strict_radial_clearance_m"])
            and mouth_err < float(suc["strict_radial_clearance_m"])
        )
        return {
            "success": standard_ok,
            "strict_success_0p5mm": strict_ok,
            "radial_error_mm": radial_err * 1000.0,
            "mouth_error_mm": mouth_err * 1000.0 if np.isfinite(mouth_err) else None,
            "insertion_depth_mm": depth * 1000.0,
            "seating_error_mm": seating_err * 1000.0,
            "tilt_deg": math.degrees(tilt_rad),
            "bolt_tip_xyz": tip.tolist(),
            "target_rim_xyz": target_rim.tolist(),
            "tcp_xyz": tcp.tolist(),
            "gripper_qpos_m": gq,
            "released_and_retracted": released,
        }

    def get_privileged_state(self) -> np.ndarray:
        """16D privileged geometry + clock state for ReTacFlow Stage-II Asymmetric Critic & AuxGeomHead."""
        cfg = self.cfg.scene_description
        src_xy = np.asarray(self.active_layout["source_xy"], dtype=np.float64)
        tgt_xy = np.asarray(self.active_layout["target_xy"], dtype=np.float64)
        rim_z = float(cfg["holder"]["rim_z_m"])
        bpose = self.bolt.get_pose()
        tip = np.asarray(bpose.p, dtype=np.float64)
        axis = np.asarray(bpose.R[:, 2], dtype=np.float64)
        head_center = tip + axis * (float(cfg["bolt"]["shaft_length_m"]) + 0.5 * float(cfg["bolt"]["head_height_m"]))
        tcp = np.asarray(self._robot_manager.get_gripper_center_pose().p, dtype=np.float64)
        gq = float(self._robot_manager.get_gripper_qpos())

        rel_tgt = tip - np.array([tgt_xy[0], tgt_xy[1], rim_z])
        rel_src = tip - np.array([src_xy[0], src_xy[1], rim_z])
        ee_to_head = tcp - head_center
        in_target_bore = 1.0 if (np.linalg.norm(tip[:2] - tgt_xy) < 0.006 and tip[2] < rim_z) else 0.0
        norm_t = min(1.0, float(self.step_count - getattr(self, "episode_start_step", 0)) / max(1.0, float(self.cfg.step_lim)))
        l_d = float(self.tactile_stats["left_tactile"]["max_depth_delta_mm"])
        r_d = float(self.tactile_stats["right_tactile"]["max_depth_delta_mm"])
        return np.array(
            [
                rel_tgt[0], rel_tgt[1], rel_tgt[2],
                rel_src[0], rel_src[1], rel_src[2],
                ee_to_head[0], ee_to_head[1], ee_to_head[2],
                axis[2], tip[2], gq,
                l_d, r_d, in_target_bore, norm_t,
            ],
            dtype=np.float32,
        )

    def _update_tactile_telemetry(self, obs: dict) -> None:
        tactile = obs.get("tactile", {})
        for side in ("left_tactile", "right_tactile"):
            if side not in tactile:
                continue
            entry = tactile[side]
            rgb = entry.get("rgb")
            depth = entry.get("depth")
            if rgb is not None:
                arr = rgb.detach().cpu().numpy().astype(np.float32)[..., :3]
                if side not in self._baseline_tactile_rgb:
                    self._baseline_tactile_rgb[side] = arr.copy()
                diff = float(np.mean(np.abs(arr - self._baseline_tactile_rgb[side])))
                self.tactile_stats[side]["max_rgb_diff"] = max(self.tactile_stats[side]["max_rgb_diff"], diff)
            if depth is not None:
                darr = depth.detach().cpu().numpy().astype(np.float32)
                if side not in self._baseline_tactile_depth:
                    self._baseline_tactile_depth[side] = darr.copy()
                dd = float(np.max(np.abs(darr - self._baseline_tactile_depth[side])))
                # Convert to mm if stored in metres
                if dd < 0.05:
                    dd *= 1000.0
                self.tactile_stats[side]["max_depth_delta_mm"] = max(self.tactile_stats[side]["max_depth_delta_mm"], dd)
            self.tactile_stats[side]["samples"] += 1

    def _init_wrench_state(self) -> None:
        self._wrench_reader = None
        self.last_wrench = {
            "left_tactile": np.zeros(6, dtype=np.float32),
            "right_tactile": np.zeros(6, dtype=np.float32),
            "ee_wrench_6d": np.zeros(6, dtype=np.float32),
            "ee_wrench_world_6d": np.zeros(6, dtype=np.float32),
        }
        self.wrench_stats = {
            "left_max_force_n": 0.0,
            "right_max_force_n": 0.0,
            "ee_max_force_n": 0.0,
            "ee_max_fz_world_n": 0.0,
            "ee_max_torque_nm": 0.0,
            "samples": 0,
        }

    def _read_contact_wrench(self) -> dict[str, np.ndarray]:
        if not hasattr(self, "wrench_stats"):
            self._init_wrench_state()
        if getattr(self, "_wrench_reader", None) is None:
            self._wrench_reader = UIPCContactWrench(self)
        w = self._wrench_reader.read()
        self.last_wrench = w
        if "left_tactile" in w:
            self.wrench_stats["left_max_force_n"] = max(
                self.wrench_stats["left_max_force_n"], float(np.linalg.norm(w["left_tactile"][:3]))
            )
        if "right_tactile" in w:
            self.wrench_stats["right_max_force_n"] = max(
                self.wrench_stats["right_max_force_n"], float(np.linalg.norm(w["right_tactile"][:3]))
            )
        ee_w = w["ee_wrench_world_6d"]
        self.wrench_stats["ee_max_force_n"] = max(
            self.wrench_stats["ee_max_force_n"], float(np.linalg.norm(ee_w[:3]))
        )
        self.wrench_stats["ee_max_fz_world_n"] = max(
            self.wrench_stats["ee_max_fz_world_n"], float(abs(ee_w[2]))
        )
        self.wrench_stats["ee_max_torque_nm"] = max(
            self.wrench_stats["ee_max_torque_nm"], float(np.linalg.norm(ee_w[3:6]))
        )
        self.wrench_stats["samples"] += 1
        return w

    def _get_observations(self):
        obs = super()._get_observations()
        if hasattr(self, "bolt"):
            self._update_tactile_telemetry(obs)
            w = self._read_contact_wrench()
            for side in ("left_tactile", "right_tactile"):
                if side in obs.get("tactile", {}) and side in w:
                    obs["tactile"][side]["wrench_6d"] = w[side]
            if "embodiment" in obs:
                obs["embodiment"]["ee_wrench_6d"] = w["ee_wrench_6d"]
                obs["embodiment"]["ee_wrench_world_6d"] = w["ee_wrench_world_6d"]
            m = self.compute_metrics()
            obs["task"] = {
                "time_s": float(self.elapsed()),
                "phase": self.phase,
                "bolt_pose": np.asarray(self.bolt.get_pose().tolist(), dtype=np.float32),
                "privileged_16d": self.get_privileged_state(),
                "metrics_json": json.dumps(m),
            }
            mgr = self._robot_manager
            ids = torch.cat((mgr._arm_ids, mgr._gripper_ids[:1]))
            obs["command"] = {"absolute_joint_target": mgr.robot.data.joint_pos_target[0, ids].clone()}
        return obs

    def check_success(self) -> bool:
        if not hasattr(self, "bolt"):
            return False
        return bool(self.compute_metrics()["success"])

    def get_frame_shot(self, obs: dict) -> torch.Tensor:
        canvas = np.full((540, 960, 3), 20, dtype=np.uint8)
        for i, name in enumerate(("head", "wrist")):
            if name in obs.get("observation", {}):
                rgb = obs["observation"][name]["rgb"].detach().cpu().numpy()[..., :3]
                canvas[:270, i * 480 : (i + 1) * 480] = cv2.resize(rgb, (480, 270))
                cv2.putText(canvas, name, (i * 480 + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2)
        for i, side in enumerate(("left_tactile", "right_tactile")):
            if side in obs.get("tactile", {}):
                key = "rgb_marker" if "rgb_marker" in obs["tactile"][side] else "rgb"
                trgb = obs["tactile"][side][key].detach().cpu().numpy()[..., :3]
                canvas[285:525, 20 + i * 330 : 340 + i * 330] = cv2.resize(trgb, (320, 240))
                cv2.putText(canvas, side, (25 + i * 330, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
        m = self.compute_metrics() if hasattr(self, "bolt") else {}
        ee_w = getattr(self, "last_wrench", {}).get("ee_wrench_world_6d", np.zeros(6, dtype=np.float32))
        lines = [
            "insert_plug (Isaac+TacEx)",
            f"phase: {self.phase}",
            f"t = {self.elapsed():.2f} s",
            f"r_err: {m.get('radial_error_mm', -1):.2f} mm",
            f"depth: {m.get('insertion_depth_mm', -1):.2f} mm",
            f"seat:  {m.get('seating_error_mm', -1):.2f} mm",
            f"tilt:  {m.get('tilt_deg', -1):.2f} deg",
            f"F_ee:  [{ee_w[0]:+.2f},{ee_w[1]:+.2f},{ee_w[2]:+.2f}]N",
            f"succ:  {m.get('success', False)}",
        ]
        for k, text in enumerate(lines):
            cv2.putText(canvas, text, (690, 298 + k * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
        return torch.from_numpy(canvas)

"""Ground-truth 6D contact force/torque (wrench) reader from TacEx libuipc solver.

Reads exact IPC barrier + Coulomb friction energy gradients directly from
`libuipc`'s `ContactSystemFeature` (pure physics solver truth, zero image proxy):
  - `left_tactile`  : 6D wrench [Fx, Fy, Fz, Tx, Ty, Tz] in left gel attach frame (N, N*m)
  - `right_tactile` : 6D wrench [Fx, Fy, Fz, Tx, Ty, Tz] in right gel attach frame (N, N*m)
  - `ee_wrench_6d`  : combined 6D end-effector wrench in TCP (gripper_center) frame (N, N*m)
  - `ee_wrench_world_6d` : combined 6D end-effector wrench about TCP origin in world frame (N, N*m)

Because internal opposing pinch forces on left and right gels sum to zero vectorially,
`ee_wrench_6d` isolates pure external contact loads (rim impact, jamming torque, bore drag).
"""
from __future__ import annotations

import numpy as np


def _extract_gel_forces_world(
    indices: np.ndarray,
    gradients: np.ndarray,
    vertex_offset: int,
    positions_world: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (contact_positions_world [K,3], contact_forces_world [K,3]) in Newtons."""
    idx = np.asarray(indices, dtype=np.int64).reshape(-1) - int(vertex_offset)
    grad = np.asarray(gradients, dtype=np.float64).reshape(-1, 3)
    pos = np.asarray(positions_world, dtype=np.float64).reshape(-1, 3)
    if len(idx) != len(grad):
        raise ValueError("Contact gradient index/vector length mismatch")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("Physics dt must be finite and positive")
    selected = (idx >= 0) & (idx < len(pos))
    if not np.any(selected):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    # libuipc IPC contact gradients include dt**2 scaling
    forces_w = -grad[selected] / (dt * dt)
    pts_w = pos[idx[selected]]
    return pts_w, forces_w


def reduce_wrench(
    indices: np.ndarray,
    gradients: np.ndarray,
    vertex_offset: int,
    positions_world: np.ndarray,
    frame_world: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Reduce contact gradients on one gelpad to a 6D wrench in `frame_world` (N, N*m)."""
    frame = np.asarray(frame_world, dtype=np.float64)
    if frame.shape != (4, 4):
        raise ValueError("frame_world must be a 4x4 homogeneous transform")
    pts_w, forces_w = _extract_gel_forces_world(indices, gradients, vertex_offset, positions_world, dt)
    if len(forces_w) == 0:
        return np.zeros(6, dtype=np.float32)
    rot = frame[:3, :3]
    origin = frame[:3, 3]
    arms = pts_w - origin[None, :]
    force_local = forces_w.sum(axis=0) @ rot
    torque_local = np.cross(arms, forces_w).sum(axis=0) @ rot
    return np.concatenate((force_local, torque_local)).astype(np.float32)


def combine_ee_wrench(
    all_pts_world: list[np.ndarray],
    all_forces_world: list[np.ndarray],
    tcp_frame_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine bilateral gelpad contact forces into TCP-frame and world-frame 6D EE wrenches."""
    frame = np.asarray(tcp_frame_world, dtype=np.float64)
    if frame.shape != (4, 4):
        raise ValueError("tcp_frame_world must be a 4x4 homogeneous transform")
    non_empty = [p for p in all_pts_world if len(p) > 0]
    if not non_empty:
        z = np.zeros(6, dtype=np.float32)
        return z, z.copy()
    pts_w = np.concatenate([p for p in all_pts_world if len(p) > 0], axis=0)
    forces_w = np.concatenate([f for f in all_forces_world if len(f) > 0], axis=0)
    origin = frame[:3, 3]
    rot = frame[:3, :3]
    f_world = forces_w.sum(axis=0)
    t_world = np.cross(pts_w - origin[None, :], forces_w).sum(axis=0)
    ee_world = np.concatenate((f_world, t_world)).astype(np.float32)
    ee_local = np.concatenate((f_world @ rot, t_world @ rot)).astype(np.float32)
    return ee_local, ee_world


class UIPCContactWrench:
    """Live bilateral + combined TCP 6D wrench reader attached to an InsertPlugTask."""

    def __init__(self, task):
        from uipc.core import ContactSystemFeature
        from uipc.geometry import Geometry

        self.task = task
        self.feature = task.uipc_sim.world.features().find(ContactSystemFeature.FeatureName)
        if self.feature is None:
            raise RuntimeError("Bundled UIPC did not expose contact_system feature")
        self.gradient = Geometry()

    def read(self) -> dict[str, np.ndarray]:
        from uipc import builtin, view

        self.feature.contact_gradient(self.gradient)
        inst = self.gradient.instances()
        i_attr = inst.find("i")
        g_attr = inst.find("grad")
        if i_attr is None or g_attr is None:
            indices = np.zeros((0,), dtype=np.int64)
            gradients = np.zeros((0, 3), dtype=np.float64)
        else:
            indices = np.asarray(view(i_attr)).copy()
            gradients = np.asarray(view(g_attr), dtype=np.float64).copy()

        dt = float(self.task.uipc_sim.cfg.dt)
        results: dict[str, np.ndarray] = {}
        all_pts_w: list[np.ndarray] = []
        all_forces_w: list[np.ndarray] = []

        for name, tactile in self.task._tactile_manager.tactiles.items():
            gel = tactile.gelpad
            geometry = gel.geo_slot_list[0].geometry()
            offset = int(view(geometry.meta().find(builtin.global_vertex_offset))[0])
            positions = gel.data.nodal_pos_w.detach().cpu().numpy()
            attach_frame = tactile.get_attach_pose().to_transformation_matrix()
            results[name] = reduce_wrench(indices, gradients, offset, positions, attach_frame, dt)
            pts_w, forces_w = _extract_gel_forces_world(indices, gradients, offset, positions, dt)
            all_pts_w.append(pts_w)
            all_forces_w.append(forces_w)

        tcp_frame = self.task._robot_manager.get_gripper_center_pose().to_transformation_matrix()
        ee_local, ee_world = combine_ee_wrench(all_pts_w, all_forces_w, tcp_frame)
        results["ee_wrench_6d"] = ee_local
        results["ee_wrench_world_6d"] = ee_world
        return results

"""Build watertight metre-scale tetrahedral USD assets for insert_plug (UIPC-ready).

Exact geometry mirrors Jaymeeeee/MuJoCo (assets/螺栓.STL and assets/放置桶.STL):
  - Bolt (bolt.usda): local origin (0,0,0) = shaft bottom tip, shaft along +Z.
      * Tapered tip z in [0.000, 0.001] m (r: 4.5 mm -> 5.0 mm)
      * Cylindrical shaft z in [0.001, 0.030] m (r = 5.0 mm)
      * Regular hexagonal head z in [0.030, 0.0375] m (across-flats 24.0 mm along Y,
        across-corners 27.7128 mm along X)
      * Single conforming positive-volume tetrahedral mesh with shared interface at z=0.030 m.
  - Holders (holder_source.usda orange, holder_target.usda green):
      * Outer 25x25 mm square prism, z in [0.000, 0.040] m
      * Solid bottom plate z in [0.000, 0.005] m
      * Hollow cylindrical bore wall z in [0.005, 0.040] m, inner radius r = 5.5 mm
        (exact 0.5 mm radial clearance around the 5.0 mm bolt shaft; zero convex plugging).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def _orient_tets_positive(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    tets = np.asarray(tets, dtype=np.int64).copy()
    v0 = vertices[tets[:, 0]]
    det = np.linalg.det(vertices[tets[:, 1:]] - v0[:, None, :])
    if not np.all(np.abs(det) > 1e-18):
        raise ValueError(f"Degenerate tetrahedron found: min |det|={np.min(np.abs(det)):.3e}")
    neg = det < 0.0
    tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()
    return tets


def _extract_watertight_surface(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    face_records = []
    for tet in tets:
        a, b, c, d = int(tet[0]), int(tet[1]), int(tet[2]), int(tet[3])
        # For positively oriented (a,b,c,d): det([b-a, c-a, d-a]) > 0
        # Outward-pointing faces: (a,c,b), (a,b,d), (a,d,c), (b,c,d)
        for f in ((a, c, b), (a, b, d), (a, d, c), (b, c, d)):
            face_records.append(f)
    counts = Counter(tuple(sorted(f)) for f in face_records)
    surface = np.asarray([f for f in face_records if counts[tuple(sorted(f))] == 1], dtype=np.int64)
    # Verify watertight closed manifold: every directed edge (u,v) has exact opposite (v,u)
    edge_counts = Counter()
    for f in surface:
        for i in range(3):
            edge_counts[(int(f[i]), int(f[(i + 1) % 3]))] += 1
    bad_edges = sum(1 for (u, v), c in edge_counts.items() if c != 1 or edge_counts.get((v, u), 0) != 1)
    if bad_edges != 0:
        raise ValueError(f"Surface is not a watertight manifold: {bad_edges} bad directed edges")
    return surface


def _extrude_prism_tets(layer0_ids: np.ndarray, layer1_ids: np.ndarray, tris: list[tuple[int, int, int]]) -> list[tuple[int, int, int, int]]:
    tets = []
    for i, j, k in tris:
        # Sort by canonical 2D vertex index so shared quad diagonals always match across adjacent prisms!
        a, b, c = sorted((i, j, k))
        a0, b0, c0 = int(layer0_ids[a]), int(layer0_ids[b]), int(layer0_ids[c])
        a1, b1, c1 = int(layer1_ids[a]), int(layer1_ids[b]), int(layer1_ids[c])
        tets.append((a0, b0, c0, c1))
        tets.append((a0, b0, b1, c1))
        tets.append((a0, a1, b1, c1))
    return tets


def _ray_to_polygon_radius(angles: np.ndarray, vertices_2d: np.ndarray) -> np.ndarray:
    """Distance from origin along each ray (cos a, sin a) to a convex 2D polygon boundary."""
    n = len(vertices_2d)
    radii = np.full(len(angles), np.inf, dtype=np.float64)
    dirs = np.column_stack((np.cos(angles), np.sin(angles)))
    for e in range(n):
        p0 = vertices_2d[e]
        p1 = vertices_2d[(e + 1) % n]
        edge = p1 - p0
        # Solve t * dir = p0 + u * edge, t > 0, u in [0, 1]
        denom = dirs[:, 0] * edge[1] - dirs[:, 1] * edge[0]
        valid = np.abs(denom) > 1e-12
        t = np.where(valid, (p0[0] * edge[1] - p0[1] * edge[0]) / np.where(valid, denom, 1.0), np.inf)
        u = np.where(valid, (p0[0] * dirs[:, 1] - p0[1] * dirs[:, 0]) / np.where(valid, denom, 1.0), -1.0)
        hit = valid & (t > 0.0) & (u >= -1e-9) & (u <= 1.0 + 1e-9)
        radii = np.where(hit & (t < radii), t, radii)
    if not np.all(np.isfinite(radii)):
        raise ValueError("Ray-polygon intersection failed")
    return radii


def build_bolt_mesh(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    n = int(cfg["angular_segments"])
    if n % 6 != 0:
        raise ValueError("bolt.angular_segments must be a multiple of 6 so hex corners lie on exact rays")
    r_shaft = float(cfg["shaft_radius_m"])
    r_tip = float(cfg["tip_chamfer_radius_m"])
    h_chamfer = float(cfg["tip_chamfer_height_m"])
    l_shaft = float(cfg["shaft_length_m"])
    r_head = float(cfg["head_circumradius_m"])
    h_head = float(cfg["head_height_m"])

    angles = np.arange(n, dtype=np.float64) * (2.0 * np.pi / n)
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    # Hex head vertices match collision.json exactly: corners at 0, 60, 120, 180, 240, 300 deg
    # so flats are at y = +/- r_head * sqrt(3)/2 = +/- 0.012 m!
    hex_angles = np.arange(6, dtype=np.float64) * (np.pi / 3.0)
    hex_corners = np.column_stack((np.cos(hex_angles), np.sin(hex_angles))) * r_head
    r_outer = _ray_to_polygon_radius(angles, hex_corners)

    # Lean Z levels for fast UIPC narrow-phase while preserving exact tip bevel, shaft, and hex head
    shaft_z = [0.0, h_chamfer, l_shaft]
    shaft_r = [r_tip, r_shaft, r_shaft]
    head_z = [l_shaft, l_shaft + h_head]

    # 2D disk indices: 0 = center, 1..n = inner ring
    disk_tris = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    # 2D annulus indices (in full 1 + 2n layer): inner = 1..n, outer = 1+n..2n
    annulus_tris = []
    for i in range(n):
        j = (i + 1) % n
        annulus_tris.append((1 + i, 1 + n + i, 1 + n + j))
        annulus_tris.append((1 + i, 1 + n + j, 1 + j))

    verts_list: list[np.ndarray] = []
    tets_list: list[tuple[int, int, int, int]] = []
    next_vid = 0

    def add_layer(xy: np.ndarray, z: float) -> np.ndarray:
        nonlocal next_vid
        pts = np.column_stack((xy, np.full(len(xy), z, dtype=np.float64)))
        ids = np.arange(next_vid, next_vid + len(pts), dtype=np.int64)
        verts_list.append(pts)
        next_vid += len(pts)
        return ids

    # Build shaft layers (center + inner ring)
    shaft_layers = []
    for z, rad in zip(shaft_z, shaft_r):
        xy = np.vstack(([0.0, 0.0], unit * rad))
        shaft_layers.append(add_layer(xy, z))
    for k in range(len(shaft_layers) - 1):
        tets_list.extend(_extrude_prism_tets(shaft_layers[k], shaft_layers[k + 1], disk_tris))

    # Build head layers: reuse shaft_layers[-1] (center + inner ring at z = l_shaft) and append outer hex ring!
    outer_xy = unit * r_outer[:, None]
    inner_xy = np.vstack(([0.0, 0.0], unit * r_shaft))
    outer_at_interface = add_layer(outer_xy, l_shaft)
    head_layer_0 = np.concatenate((shaft_layers[-1], outer_at_interface))

    head_layers = [head_layer_0]
    for z in head_z[1:]:
        head_layers.append(add_layer(np.vstack((inner_xy, outer_xy)), z))

    full_head_tris = disk_tris + annulus_tris
    for k in range(len(head_layers) - 1):
        tets_list.extend(_extrude_prism_tets(head_layers[k], head_layers[k + 1], full_head_tris))

    vertices = np.vstack(verts_list)
    tets = _orient_tets_positive(vertices, np.asarray(tets_list, dtype=np.int64))
    surface = _extract_watertight_surface(vertices, tets)

    vol = float(np.sum(np.linalg.det(vertices[tets[:, 1:]] - vertices[tets[:, 0, None]]) / 6.0))
    meta = {
        "vertices": int(len(vertices)),
        "tets": int(len(tets)),
        "surface_triangles": int(len(surface)),
        "bbox_min_m": vertices.min(axis=0).tolist(),
        "bbox_max_m": vertices.max(axis=0).tolist(),
        "volume_m3": vol,
        "mass_kg_at_density": vol * float(cfg["density_kg_m3"]),
    }
    return vertices, tets, surface, meta


def build_holder_mesh(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    n = int(cfg["angular_segments"])
    if n % 4 != 0:
        raise ValueError("holder.angular_segments must be a multiple of 4 so square corners align with rays")
    half = float(cfg["outer_width_m"]) / 2.0
    z_floor = float(cfg["bottom_thickness_m"])
    z_rim = float(cfg["rim_z_m"])
    r_hole = float(cfg["hole_radius_m"])

    # Shift angles by pi/4? Wait: corners of axis-aligned square are at 45, 135, 225, 315 deg!
    # If n is divisible by 8 (e.g. 64), BOTH 0/90/180/270 and 45/135/225/315 are exact rays!
    if n % 8 != 0:
        raise ValueError("holder.angular_segments must be a multiple of 8 so square corners lie on exact rays")
    angles = np.arange(n, dtype=np.float64) * (2.0 * np.pi / n)
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    sq_corners = np.array([[half, half], [-half, half], [-half, -half], [half, -half]], dtype=np.float64)
    r_outer = _ray_to_polygon_radius(angles, sq_corners)

    # Scale polygon vertex radius by 1/cos(pi/n) so the inscribed bore circle has exact radius r_hole!
    r_hole_vert = r_hole / float(np.cos(np.pi / n))
    inner_xy = unit * r_hole_vert
    outer_xy = unit * r_outer[:, None]

    # Bottom plate z in [0, z_floor]: full square = center (0) + inner ring (1..n) + outer ring (1+n..2n)
    # Wall z in [z_floor, z_rim]: ONLY annulus = inner ring (0..n-1) + outer ring (n..2n-1), sharing interface vertices!
    disk_tris = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    annulus_tris_full = []
    annulus_tris_wall = []
    for i in range(n):
        j = (i + 1) % n
        annulus_tris_full.append((1 + i, 1 + n + i, 1 + n + j))
        annulus_tris_full.append((1 + i, 1 + n + j, 1 + j))
        annulus_tris_wall.append((i, n + i, n + j))
        annulus_tris_wall.append((i, n + j, j))

    verts_list: list[np.ndarray] = []
    tets_list: list[tuple[int, int, int, int]] = []
    next_vid = 0

    def add_layer(xy: np.ndarray, z: float) -> np.ndarray:
        nonlocal next_vid
        pts = np.column_stack((xy, np.full(len(xy), z, dtype=np.float64)))
        ids = np.arange(next_vid, next_vid + len(pts), dtype=np.int64)
        verts_list.append(pts)
        next_vid += len(pts)
        return ids

    full_xy = np.vstack(([0.0, 0.0], inner_xy, outer_xy))
    ring_xy = np.vstack((inner_xy, outer_xy))

    floor_0 = add_layer(full_xy, 0.0)
    floor_1 = add_layer(full_xy, z_floor)
    tets_list.extend(_extrude_prism_tets(floor_0, floor_1, disk_tris + annulus_tris_full))

    # Wall starts from floor_1[1:] (inner + outer ring at z_floor); single lean vertical span for fast UIPC
    wall_z = [z_floor, z_rim]
    wall_layers = [floor_1[1:]]
    for z in wall_z[1:]:
        wall_layers.append(add_layer(ring_xy, z))
    for k in range(len(wall_layers) - 1):
        tets_list.extend(_extrude_prism_tets(wall_layers[k], wall_layers[k + 1], annulus_tris_wall))

    vertices = np.vstack(verts_list)
    tets = _orient_tets_positive(vertices, np.asarray(tets_list, dtype=np.int64))
    surface = _extract_watertight_surface(vertices, tets)

    # Verify open bore cavity: no tet centroid inside (r < r_hole - 1e-6) for z > z_floor
    centroids = vertices[tets].mean(axis=1)
    c_r = np.linalg.norm(centroids[:, :2], axis=1)
    in_bore = (centroids[:, 2] > z_floor + 1e-6) & (c_r < r_hole - 1e-6)
    if np.any(in_bore):
        raise ValueError(f"Holder bore is plugged by {int(np.sum(in_bore))} tetrahedra!")

    vol = float(np.sum(np.linalg.det(vertices[tets[:, 1:]] - vertices[tets[:, 0, None]]) / 6.0))
    meta = {
        "vertices": int(len(vertices)),
        "tets": int(len(tets)),
        "surface_triangles": int(len(surface)),
        "bbox_min_m": vertices.min(axis=0).tolist(),
        "bbox_max_m": vertices.max(axis=0).tolist(),
        "volume_m3": vol,
        "bore_radius_m": r_hole,
        "bore_verified_open": True,
    }
    return vertices, tets, surface, meta


def write_uipc_usda(path: Path, points: np.ndarray, tets: np.ndarray, faces: np.ndarray, color: list[float]) -> str:
    """Write standard ASCII USDA 1.0 matching pxr UsdGeom.Mesh + UIPC tet attributes (zero pxr dependency)."""
    pts_str = ", ".join(f"({p[0]:.9g}, {p[1]:.9g}, {p[2]:.9g})" for p in points)
    fvc_str = ", ".join(["3"] * len(faces))
    fvi_str = ", ".join(str(int(i)) for i in faces.flatten())
    ti_str = ", ".join(str(int(i)) for i in tets.flatten())
    c0, c1, c2 = (float(color[0]), float(color[1]), float(color[2]))

    text = (
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "Object"\n'
        "    metersPerUnit = 1\n"
        '    upAxis = "Z"\n'
        ")\n\n"
        'def Xform "Object"\n'
        "{\n"
        '    def Mesh "mesh"\n'
        "    {\n"
        f"        int[] faceVertexCounts = [{fvc_str}]\n"
        f"        int[] faceVertexIndices = [{fvi_str}]\n"
        f"        point3f[] points = [{pts_str}]\n"
        f"        color3f[] primvars:displayColor = [({c0:.6g}, {c1:.6g}, {c2:.6g})]\n"
        '        uniform token subdivisionScheme = "none"\n'
        f"        custom int[] tet_indices = [{ti_str}]\n"
        f"        custom point3f[] tet_points = [{pts_str}]\n"
        f"        custom int[] tet_surf_indices = [{fvi_str}]\n"
        f"        custom point3f[] tet_surf_points = [{pts_str}]\n"
        "    }\n"
        "}\n"
    )
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_all(scene_path: Path, output_dir: Path, dry_run_no_usd: bool = False) -> dict:
    cfg = json.loads(scene_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)

    b_pts, b_tets, b_surf, b_meta = build_bolt_mesh(cfg["bolt"])
    h_pts, h_tets, h_surf, h_meta = build_holder_mesh(cfg["holder"])

    manifest = {
        "schema": "insert_plug_uipc_assets_v1",
        "bolt": b_meta,
        "holder": h_meta,
        "files": {},
    }
    if not dry_run_no_usd:
        for fname, pts, tets, surf, color in (
            ("bolt.usda", b_pts, b_tets, b_surf, cfg["bolt"]["color"]),
            ("holder_source.usda", h_pts, h_tets, h_surf, cfg["holder"]["source_color"]),
            ("holder_target.usda", h_pts, h_tets, h_surf, cfg["holder"]["target_color"]),
        ):
            out = output_dir / fname
            manifest["files"][fname] = {
                "path": str(out),
                "sha256": write_uipc_usda(out, pts, tets, surf, color),
                "bytes": out.stat().st_size,
            }
    (output_dir / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Verify mesh math without pxr/USD writing")
    args = parser.parse_args()
    manifest = build_all(args.scene, args.output, dry_run_no_usd=args.dry_run)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

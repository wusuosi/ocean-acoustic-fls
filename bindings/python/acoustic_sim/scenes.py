"""Procedural benchmark scenes & Wavefront OBJ mesh loader for headless verification."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
import numpy as np

from .wrapper import (
    AcousticMaterial,
    AcousticMaterialFlags,
    AcousticStructure,
    AcousticReflectionModel,
    AcousticMesh,
    AcousticSSPProfile,
    AcousticScene,
    AcousticVolumeCloud,
)


def load_obj_mesh(
    obj_path: str | Path,
    mesh_id: int,
    material_id: int = 0,
    semantic_id: int = 1,
    instance_id: int = 1,
) -> AcousticMesh:
    verts = []
    tris = []
    with open(obj_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                idxs = [int(p.split("/")[0]) - 1 for p in parts[1:]]
                for k in range(1, len(idxs) - 1):
                    tris.append([idxs[0], idxs[k], idxs[k + 1]])
    v_arr = np.array(verts, dtype=np.float32)
    i_arr = np.array(tris, dtype=np.uint32)
    m_arr = np.full((i_arr.shape[0],), material_id, dtype=np.uint32)
    return AcousticMesh(
        mesh_id=mesh_id,
        vertices_xyz=v_arr,
        indices_tri=i_arr,
        tri_material_ids=m_arr,
        semantic_id=semantic_id,
        instance_id=instance_id,
    )


def make_box_mesh(
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    mesh_id: int,
    material_id: int,
    semantic_id: int,
    instance_id: int,
) -> AcousticMesh:
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.uint32,
    )
    mats = np.full((tris.shape[0],), material_id, dtype=np.uint32)
    return AcousticMesh(mesh_id, verts, tris, mats, semantic_id, instance_id)


def make_cylinder_mesh(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    radius: float,
    segments: int,
    mesh_id: int,
    material_id: int,
    semantic_id: int,
    instance_id: int,
    *, analytic_normals: bool = False,
) -> AcousticMesh:
    a = np.array(p0, dtype=np.float32)
    b = np.array(p1, dtype=np.float32)
    axis = b - a
    length = float(np.linalg.norm(axis))
    u = axis / max(length, 1e-6)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v = np.cross(up, u)
    v /= np.linalg.norm(v)
    w = np.cross(u, v)

    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    verts = []
    for base in (a, b):
        for ang in angles:
            pt = base + radius * (np.cos(ang) * v + np.sin(ang) * w)
            verts.append(pt)
    verts.append(a)
    verts.append(b)
    c0_idx = 2 * segments
    c1_idx = 2 * segments + 1

    tris = []
    for i in range(segments):
        j = (i + 1) % segments
        tris.append([i, j, segments + j])
        tris.append([i, segments + j, segments + i])
        tris.append([c0_idx, j, i])
        tris.append([c1_idx, segments + i, segments + j])

    v_arr = np.array(verts, dtype=np.float32)
    i_arr = np.array(tris, dtype=np.uint32)
    mats = np.full((i_arr.shape[0],), material_id, dtype=np.uint32)
    if not analytic_normals:
        return AcousticMesh(mesh_id, v_arr, i_arr, mats, semantic_id, instance_id)
    # Do not weld the rims across the 90 degree crease. Otherwise the
    # diagonal of each quad biases the normal along the entire cylinder.
    ring = v_arr[:2*segments]
    side = (ring[:segments]-a)/radius
    v_arr = np.vstack((v_arr, ring))
    caps = i_arr.reshape(segments, 4, 3)[:, 2:, 1:]
    caps += c1_idx+1
    normals = np.vstack((side, side, -u, u,
                         np.tile(-u, (segments, 1)), np.tile(u, (segments, 1))))
    return AcousticMesh(mesh_id, v_arr, i_arr, mats, semantic_id, instance_id, normals_xyz=normals)


def make_heightfield_grid(
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    nx: int,
    ny: int,
    z_func,
    mesh_id: int,
    material_id: int,
    semantic_id: int,
    instance_id: int,
) -> AcousticMesh:
    xs = np.linspace(x_range[0], x_range[1], nx, dtype=np.float32)
    ys = np.linspace(y_range[0], y_range[1], ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = z_func(gx, gy).astype(np.float32)
    verts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    tris = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            i0 = ix * ny + iy
            i1 = (ix + 1) * ny + iy
            i2 = (ix + 1) * ny + (iy + 1)
            i3 = ix * ny + (iy + 1)
            tris.append([i0, i1, i2])
            tris.append([i0, i2, i3])
    i_arr = np.array(tris, dtype=np.uint32)
    mats = np.full((i_arr.shape[0],), material_id, dtype=np.uint32)
    return AcousticMesh(mesh_id, verts, i_arr, mats, semantic_id, instance_id)


def register_standard_materials(scene: AcousticScene) -> None:
    def solid(cs):
        return AcousticStructure(model=AcousticReflectionModel.ELASTIC_HALFSPACE, shear_speed_mps=cs)

    scene.register_materials(
        [
            AcousticMaterial(0, 9.0e6, 0.40, 0.60, 0.015, longitudinal_speed_mps=4000, structure=solid(2300)),  # Concrete pool wall/floor
            AcousticMaterial(1, 4.5e7, 0.85, 0.15, 0.002, .02, longitudinal_speed_mps=5900, structure=solid(3200)),  # Stainless steel pipe
            AcousticMaterial(2, 400.0, 0.95, 0.05, 0.004, flags=AcousticMaterialFlags.WATER_AIR_INTERFACE),
            AcousticMaterial(3, 1.4e7, 0.20, 0.80, 0.045, .12, longitudinal_speed_mps=5000, structure=solid(2800)),  # Cave / rock
            AcousticMaterial(4, 3.6e6, 0.10, 0.90, 0.025),  # Seabed sand
            AcousticMaterial(5, 1.9e6, 0.05, 0.95, 0.008),  # Seabed mud
        ]
    )


def build_indoor_pool_pipes_scene(scene: AcousticScene) -> None:
    """V1 benchmark scene: 12m x 8m x 4m indoor test tank with steel pipes, blocks, water surface & bubbles."""
    register_standard_materials(scene)
    scene.set_environment(
        AcousticSSPProfile(
            temperature_c=18.0,
            salinity_psu=0.5,
            turbidity_backscatter=2.8e-3,
            sea_state=1.5,
        )
    )

    # Pool floor z = -2.2 (subdivided so multipath/speckle is smooth)
    floor = make_heightfield_grid(
        (-6.0, 6.0), (-4.0, 4.0), 32, 24,
        lambda x, y: np.full_like(x, -2.2),
        mesh_id=1, material_id=0, semantic_id=10, instance_id=1,
    )
    scene.upsert_mesh(floor)

    # Concrete pool walls (front x=+6, back x=-6, left y=+4, right y=-4)
    scene.upsert_mesh(make_box_mesh((6.1, 0.0, -0.2), (0.2, 8.2, 4.2), 2, 0, 11, 2))
    scene.upsert_mesh(make_box_mesh((-6.1, 0.0, -0.2), (0.2, 8.2, 4.2), 3, 0, 11, 3))
    scene.upsert_mesh(make_box_mesh((0.0, 4.1, -0.2), (12.2, 0.2, 4.2), 4, 0, 11, 4))
    scene.upsert_mesh(make_box_mesh((0.0, -4.1, -0.2), (12.2, 0.2, 4.2), 5, 0, 11, 5))

    # Water-air surface at z = +1.8 (with gentle ripples & pi phase-flip flag)
    water = make_heightfield_grid(
        (-6.0, 6.0), (-4.0, 4.0), 40, 28,
        lambda x, y: 1.8 + 0.025 * np.sin(1.8 * x) * np.cos(1.4 * y),
        mesh_id=6, material_id=2, semantic_id=20, instance_id=6,
    )
    scene.upsert_mesh(water)

    # Vertical stainless steel pipe (produces bright glint, sidelobe arcs & crisp rear acoustic shadow)
    pipe_vert = make_cylinder_mesh(
        (0.8, -1.1, -2.2), (0.8, -1.1, 1.3),
        radius=0.28, segments=48, mesh_id=7, material_id=1, semantic_id=30, instance_id=7,
    )
    scene.upsert_mesh(pipe_vert)

    # Horizontal steel pipeline resting above pool bottom
    pipe_horiz = make_cylinder_mesh(
        (2.4, -0.2, -1.55), (3.8, 2.3, -1.55),
        radius=0.24, segments=40, mesh_id=8, material_id=1, semantic_id=30, instance_id=8,
    )
    scene.upsert_mesh(pipe_horiz)

    # Concrete calibration block on left
    block = make_box_mesh((-0.2, 1.8, -1.65), (0.9, 0.7, 1.1), 9, 0, 40, 9)
    scene.upsert_mesh(block)

    # Local bubble / sediment plume spheres
    scene.update_volume_clouds(
        [
            AcousticVolumeCloud(
                cloud_id=1,
                centers_xyz_radius=np.array(
                    [
                        [-1.4, -0.2, -0.2, 0.35],
                        [-1.1, 0.0, 0.1, 0.28],
                        [-1.2, -0.35, 0.25, 0.24],
                    ],
                    dtype=np.float32,
                ),
                backscatter_density=np.array([0.055, 0.048, 0.042], dtype=np.float32),
                attenuation_coeff=np.array([0.85, 0.75, 0.70], dtype=np.float32),
            )
        ]
    )


def build_open_water_scene(scene: AcousticScene) -> None:
    """Open-water seabed terrain (up to 45 m) for LF vs HF absorption & TVG noise verification."""
    register_standard_materials(scene)
    scene.set_environment(
        AcousticSSPProfile(
            temperature_c=14.0,
            salinity_psu=35.0,
            turbidity_backscatter=2.2e-3,
            sea_state=3.0,
        )
    )

    seabed = make_heightfield_grid(
        (-5.0, 48.0), (-35.0, 35.0), 80, 80,
        lambda x, y: -4.2 + 0.45 * np.sin(0.22 * x) * np.cos(0.18 * y) + 0.15 * np.sin(0.7 * x + 0.5 * y),
        mesh_id=101, material_id=4, semantic_id=50, instance_id=101,
    )
    scene.upsert_mesh(seabed)

    # Sea surface at z = +6.0
    surface = make_heightfield_grid(
        (-5.0, 48.0), (-35.0, 35.0), 32, 32,
        lambda x, y: 6.0 + 0.08 * np.sin(0.5 * x) * np.cos(0.4 * y),
        mesh_id=102, material_id=2, semantic_id=20, instance_id=102,
    )
    scene.upsert_mesh(surface)

    # Rock outcrop at ~12 m and ~24 m
    scene.upsert_mesh(make_cylinder_mesh((12.0, -4.0, -4.5), (12.3, -3.8, -0.8), 1.1, 24, 103, 3, 60, 103))
    scene.upsert_mesh(make_cylinder_mesh((24.0, 6.5, -4.5), (24.0, 6.5, -0.4), 1.4, 24, 104, 3, 60, 104))
    # Metallic wreck container at ~18 m and ~31 m
    scene.upsert_mesh(make_box_mesh((18.0, 2.2, -3.1), (2.2, 1.4, 1.6), 105, 1, 70, 105))
    scene.upsert_mesh(make_box_mesh((31.0, -5.0, -3.0), (2.8, 1.8, 2.0), 106, 1, 70, 106))

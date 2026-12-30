#!/usr/bin/env python3
"""V2 High-Order Acoustic Physics Verification Suite:
1. Stratified SSP c(z) adaptive curved ray refraction
2. Dynamic Gerstner wave water surface BLAS refit & pi-phase polarity reversal
3. Deformable mesh vertex refit accuracy & latency
4. Exact SE(3) Rodrigues angular motion distortion vs analytical prediction
5. Combined V2 GPU real-time performance benchmark on RTX 3090 (target P95 <= 15 ms)
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings" / "python"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from acoustic_sim import (  # noqa: E402
    AcousticMaterial,
    AcousticMaterialFlags,
    AcousticMesh,
    AcousticMode,
    AcousticOutputFlags,
    AcousticPoseMotion,
    AcousticSSPProfile,
    AcousticScene,
    AcousticSensor,
    AcousticSonarConfig,
    AcousticWaterSurface,
    build_indoor_pool_pipes_scene,
    make_pose_matrix,
)


def make_box_mesh(
    mesh_id: int,
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
    mat_id: int = 1,
    semantic_id: int = 10,
    is_deformable: bool = False,
) -> AcousticMesh:
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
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
    mats = np.full((len(tris),), mat_id, dtype=np.uint32)
    return AcousticMesh(
        mesh_id=mesh_id,
        vertices_xyz=verts,
        indices_tri=tris,
        tri_material_ids=mats,
        semantic_id=semantic_id,
        instance_id=mesh_id,
        is_deformable=is_deformable,
    )


def make_subdivided_plane(
    mesh_id: int,
    x0: float, x1: float,
    y0: float, y1: float,
    z0: float,
    nx: int = 24, ny: int = 24,
    mat_id: int = 4,
    semantic_id: int = 2,
) -> AcousticMesh:
    xs = np.linspace(x0, x1, nx, dtype=np.float32)
    ys = np.linspace(y0, y1, ny, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    verts = np.stack([xx, yy, np.full_like(xx, z0)], axis=-1).reshape(-1, 3)
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            tris.append([a, b, d])
            tris.append([a, d, c])
    tris_arr = np.array(tris, dtype=np.uint32)
    mats = np.full((len(tris_arr),), mat_id, dtype=np.uint32)
    return AcousticMesh(
        mesh_id=mesh_id,
        vertices_xyz=verts,
        indices_tri=tris_arr,
        tri_material_ids=mats,
        semantic_id=semantic_id,
        instance_id=mesh_id,
        is_deformable=False,
    )


def test_ssp_refraction() -> None:
    scene = AcousticScene(0)
    scene.upsert_mesh(make_subdivided_plane(1, 1.0, 28.0, -18.0, 18.0, -6.5, nx=32, ny=32, mat_id=4, semantic_id=2))
    scene.upsert_mesh(make_box_mesh(2, 18.0, 0.0, -2.5, 1.6, 2.4, 2.2, mat_id=1, semantic_id=42))

    cfg = AcousticSonarConfig(
        mode=AcousticMode.M1200D_LF_1200KHZ,
        range_min_m=0.2,
        range_max_m=24.0,
        num_beams=512,
        num_range_bins=512,
        rays_per_beam=512,
        max_bounces=2,
        gain_db=4.0,
        tvg_spread_factor=1.05,
        tvg_absorption_comp=0.35,
        output_mask=int(AcousticOutputFlags.ALL),
        random_seed=101,
    )
    sensor = AcousticSensor(scene, cfg)
    pose = AcousticPoseMotion(transform_4x4=make_pose_matrix(0.0, 0.0, -2.5, pitch_deg=0.0))

    scene.set_environment(AcousticSSPProfile(turbidity_backscatter=1.2e-3, sea_state=1.0))
    out_const = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sensor.render_ping(pose).items()}

    depths = np.array([0.0, 1.5, 4.5, 12.0], dtype=np.float32)
    speeds = np.array([1540.0, 1525.0, 1460.0, 1450.0], dtype=np.float32)
    scene.set_environment(
        AcousticSSPProfile(depths_m=depths, sound_speeds_mps=speeds, turbidity_backscatter=1.2e-3, sea_state=1.0)
    )
    out_ssp = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sensor.render_ping(pose).items()}

    diff = np.abs(out_ssp["polar_intensity"] - out_const["polar_intensity"])
    max_diff = float(np.max(diff))
    tgt_c = out_const["gt_semantic_instance"][..., 0] == 42
    tgt_s = out_ssp["gt_semantic_instance"][..., 0] == 42
    rng_axis = np.linspace(cfg.range_min_m, cfg.range_max_m, cfg.num_range_bins)[:, None]
    mean_r_const = float(np.mean(np.broadcast_to(rng_axis, tgt_c.shape)[tgt_c]))
    mean_r_ssp = float(np.mean(np.broadcast_to(rng_axis, tgt_s.shape)[tgt_s]))
    delta_r = mean_r_ssp - mean_r_const

    print(
        f"[Test 1 - SSP Refraction] max_abs_diff={max_diff:.3f}, target_mean_range const={mean_r_const:.3f}m -> "
        f"thermocline={mean_r_ssp:.3f}m (delta={delta_r:+.3f}m)"
    )
    assert max_diff > 0.15, f"SSP refraction shift too small: {max_diff}"
    assert abs(delta_r) > 0.10, f"SSP apparent range shift too small: {delta_r}"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#0b0f14")
    for ax in axes:
        ax.set_facecolor("#0b0f14")
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].imshow(out_const["cartesian_rgba"][..., :3]); axes[0].set_title("Constant SSP (1500 m/s)", color="white")
    axes[1].imshow(out_ssp["cartesian_rgba"][..., :3]); axes[1].set_title("Thermocline SSP (1540->1450 m/s)", color="#7fd4ff")
    axes[2].imshow(np.flipud(diff), cmap="hot", aspect="auto"); axes[2].set_title(f"|Diff| (max={max_diff:.3f}, dr={delta_r:+.2f}m)", color="white")
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / "v2_ssp_refraction.png", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    sensor.close()
    scene.close()


def test_dynamic_wave_and_pi_flip() -> None:
    # Part A: Gerstner surface deformation updates multipath / wave reflection cleanly
    scene = AcousticScene(0)
    scene.upsert_mesh(make_subdivided_plane(1, -6.0, 12.0, -8.0, 8.0, -2.2, nx=24, ny=24, mat_id=0, semantic_id=10))
    scene.upsert_mesh(make_box_mesh(2, 5.5, 0.0, -0.5, 1.0, 1.8, 1.2, mat_id=1, semantic_id=30))
    cfg = AcousticSonarConfig(
        mode=AcousticMode.M1200D_LF_1200KHZ,
        range_min_m=0.1,
        range_max_m=14.0,
        max_bounces=3,
        gain_db=3.5,
        output_mask=int(AcousticOutputFlags.ALL),
        random_seed=202,
    )
    sensor = AcousticSensor(scene, cfg)
    pose = AcousticPoseMotion(transform_4x4=make_pose_matrix(-4.2, 0.0, -0.2, pitch_deg=-10.0))

    scene.set_environment(
        AcousticSSPProfile(turbidity_backscatter=1.0e-3),
        AcousticWaterSurface(enabled=True, mean_z_m=1.8, wave_amplitude_m=0.25, wave_wind_speed_mps=4.5, sim_time_sec=0.0),
    )
    r0 = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sensor.render_ping(pose).items()}

    scene.set_environment(
        None,
        AcousticWaterSurface(enabled=True, mean_z_m=1.8, wave_amplitude_m=0.22, wave_wind_speed_mps=4.5, sim_time_sec=0.90),
    )
    r1 = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in sensor.render_ping(pose).items()}

    diff = np.abs(r1["decomp_direct"] - r0["decomp_direct"])
    max_diff = float(np.max(diff))
    mean_diff = float(np.mean(diff))
    print(f"[Test 2a - Gerstner Wave Refit] direct max_diff={max_diff:.3f}, mean_diff={mean_diff:.4f}")
    assert max_diff > 0.10, f"Wave refit did not change surface echo: {max_diff}"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#0b0f14")
    for ax in axes:
        ax.set_facecolor("#0b0f14")
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].imshow(r0["cartesian_rgba"][..., :3]); axes[0].set_title("Dynamic Wave t=0.00s", color="white")
    axes[1].imshow(r1["cartesian_rgba"][..., :3]); axes[1].set_title("Dynamic Wave t=0.90s", color="#7fd4ff")
    axes[2].imshow(np.flipud(diff), cmap="magma", aspect="auto"); axes[2].set_title(f"|Direct Diff| (max={max_diff:.3f})", color="white")
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / "v2_dynamic_wave_surface.png", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    sensor.close()
    scene.close()

    # Part B: Exact pi-phase polarity reversal on identical geometry with/without WATER_AIR_INTERFACE
    def run_flat_plate(is_water_air: bool) -> np.ndarray:
        sc = AcousticScene(0)
        mat = AcousticMaterial(
            material_id=0,
            acoustic_impedance=400.0 if is_water_air else 4.5e7,
            specular_weight=0.95,
            diffuse_weight=0.05,
            roughness_rms_m=0.002,
            flags=AcousticMaterialFlags.WATER_AIR_INTERFACE if is_water_air else AcousticMaterialFlags.NONE,
        )
        sc.register_materials([mat])
        sc.upsert_mesh(make_box_mesh(1, 4.0, 0.0, 0.0, 0.2, 6.0, 3.0, mat_id=0, semantic_id=99))
        sc.set_environment(AcousticSSPProfile(turbidity_backscatter=0.0, sea_state=0.0))
        c = AcousticSonarConfig(
            mode=AcousticMode.M1200D_LF_1200KHZ,
            range_min_m=0.5,
            range_max_m=8.0,
            num_beams=128,
            num_range_bins=256,
            rays_per_beam=256,
            max_bounces=1,
            self_noise_level=0.0,
            output_mask=int(AcousticOutputFlags.BEAM_IQ | AcousticOutputFlags.POLAR_INTENSITY),
            random_seed=55,
        )
        sn = AcousticSensor(sc, c)
        out = sn.render_ping(AcousticPoseMotion(transform_4x4=make_pose_matrix(0.0, 0.0, 0.0)))
        iq = out["beam_iq"].copy()
        sn.close()
        sc.close()
        return iq

    iq_rigid = run_flat_plate(False)
    iq_water = run_flat_plate(True)
    # Cosine similarity of complex I/Q near the peak return (~4m): expected ~ -1.0 (pi flip)
    mag_mask = np.abs(iq_rigid) > 0.3 * np.max(np.abs(iq_rigid))
    dot = float(np.sum(np.real(iq_rigid[mag_mask] * np.conj(iq_water[mag_mask]))))
    denom = float(np.linalg.norm(iq_rigid[mag_mask]) * np.linalg.norm(iq_water[mag_mask]))
    cos_phase = dot / max(1e-12, denom)
    print(f"[Test 2b - Water-Air Pi Flip] complex I/Q cosine similarity = {cos_phase:.4f} (expected ~ -1.000)")
    assert cos_phase < -0.95, f"Expected ~-1.0 pi-phase flip, got {cos_phase}"


def test_deformable_refit() -> None:
    scene = AcousticScene(0)
    mesh = make_box_mesh(10, 6.0, 0.0, 0.0, 0.8, 1.5, 1.5, mat_id=1, semantic_id=33, is_deformable=True)
    scene.upsert_mesh(mesh)
    cfg = AcousticSonarConfig(
        mode=AcousticMode.M1200D_LF_1200KHZ,
        range_min_m=0.2,
        range_max_m=12.0,
        max_bounces=1,
        output_mask=int(AcousticOutputFlags.POLAR_INTENSITY | AcousticOutputFlags.GT_SEMANTIC_INSTANCE),
        random_seed=303,
    )
    sensor = AcousticSensor(scene, cfg)
    pose = AcousticPoseMotion(transform_4x4=make_pose_matrix(0.0, 0.0, 0.0))

    r_a = sensor.render_ping(pose)
    rng_axis = np.linspace(cfg.range_min_m, cfg.range_max_m, cfg.num_range_bins)[:, None]
    m_a = r_a["gt_semantic_instance"][..., 0] == 33
    center_a = float(np.mean(np.broadcast_to(rng_axis, m_a.shape)[m_a]))

    moved_verts = mesh.vertices_xyz.copy()
    moved_verts[:, 0] += 2.0
    t0 = time.perf_counter()
    scene.update_deformable_vertices(10, moved_verts)
    r_b = sensor.render_ping(pose)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    m_b = r_b["gt_semantic_instance"][..., 0] == 33
    center_b = float(np.mean(np.broadcast_to(rng_axis, m_b.shape)[m_b]))
    shift = center_b - center_a

    print(f"[Test 3 - Deformable BLAS Refit] range center {center_a:.3f}m -> {center_b:.3f}m (shift={shift:+.3f}m), refit+render={dt_ms:.2f}ms")
    assert abs(shift - 2.0) < 0.30, f"Deformable vertex refit shift mismatch: {shift}"
    assert dt_ms < 10.0, f"Deformable refit+render too slow: {dt_ms}"
    sensor.close()
    scene.close()


def test_se3_motion_distortion() -> None:
    scene = AcousticScene(0)
    scene.upsert_mesh(make_box_mesh(1, 20.0, 0.0, 0.0, 0.5, 0.4, 1.2, mat_id=1, semantic_id=55))
    scene.set_environment(AcousticSSPProfile(turbidity_backscatter=0.0, sea_state=0.0))
    cfg = AcousticSonarConfig(
        mode=AcousticMode.M1200D_LF_1200KHZ,
        range_min_m=0.5,
        range_max_m=25.0,
        num_beams=512,
        num_range_bins=512,
        rays_per_beam=512,
        max_bounces=1,
        self_noise_level=0.0,
        output_mask=int(AcousticOutputFlags.DECOMP_DIRECT),
        random_seed=404,
    )
    sensor = AcousticSensor(scene, cfg)
    T = make_pose_matrix(0.0, 0.0, 0.0)

    d_static = sensor.render_ping(AcousticPoseMotion(transform_4x4=T))["decomp_direct"].copy()
    omega_z = 1.5
    d_spin = sensor.render_ping(AcousticPoseMotion(transform_4x4=T, angular_vel_radps=(0.0, 0.0, omega_z)))["decomp_direct"].copy()

    def beam_centroid(img: np.ndarray) -> float:
        w = np.maximum(0.0, img - 0.15 * float(np.max(img)))
        beams = np.arange(img.shape[1], dtype=np.float64)[None, :]
        return float(np.sum(w * beams) / max(1e-9, float(np.sum(w))))

    b0 = beam_centroid(d_static)
    b1 = beam_centroid(d_spin)
    measured_shift = b1 - b0

    tau = 2.0 * 20.0 / 1500.0
    expected_deg_shift = np.rad2deg(omega_z * tau)
    deg_per_bin = 130.0 / 512.0
    expected_bins = expected_deg_shift / deg_per_bin

    print(
        f"[Test 4 - SE(3) Motion Distortion] omega_z={omega_z:.1f} rad/s -> "
        f"beam centroid {b0:.2f} -> {b1:.2f} (measured={measured_shift:+.2f} bins, expected={expected_bins:+.2f} bins)"
    )
    assert abs(measured_shift - expected_bins) <= 2.5, (
        f"Motion distortion shift mismatch: measured={measured_shift:.2f}, expected={expected_bins:.2f}"
    )
    sensor.close()
    scene.close()


def test_v2_perf_40hz() -> None:
    scene = AcousticScene(0)
    build_indoor_pool_pipes_scene(scene)
    depths = np.linspace(0.0, 10.0, 16, dtype=np.float32)
    speeds = 1520.0 - 4.0 * depths
    ssp = AcousticSSPProfile(depths_m=depths, sound_speeds_mps=speeds, turbidity_backscatter=2.0e-3, sea_state=2.0)

    cfg = AcousticSonarConfig(
        mode=AcousticMode.M1200D_LF_1200KHZ,
        range_min_m=0.1,
        range_max_m=15.0,
        num_beams=512,
        num_range_bins=512,
        rays_per_beam=512,
        max_bounces=3,
        output_mask=int(
            AcousticOutputFlags.POLAR_INTENSITY | AcousticOutputFlags.CARTESIAN_RGBA | AcousticOutputFlags.BEAM_IQ
        ),
        random_seed=999,
    )
    sensor = AcousticSensor(scene, cfg)
    pose = AcousticPoseMotion(transform_4x4=make_pose_matrix(-4.2, 0.0, -0.3))

    for i in range(5):
        scene.set_environment(
            ssp if i == 0 else None,
            AcousticWaterSurface(enabled=True, mean_z_m=1.8, wave_amplitude_m=0.12, wave_wind_speed_mps=3.0, sim_time_sec=i * 0.025),
        )
        sensor.render_ping(pose)

    gpu_ms = []
    wall_ms = []
    for i in range(50):
        t0 = time.perf_counter()
        scene.set_environment(
            None,
            AcousticWaterSurface(enabled=True, mean_z_m=1.8, wave_amplitude_m=0.12, wave_wind_speed_mps=3.0, sim_time_sec=0.2 + i * 0.025),
        )
        out = sensor.render_ping(pose)
        wall_ms.append((time.perf_counter() - t0) * 1000.0)
        gpu_ms.append(float(out["stats"].total_frame_ms))

    p50_g = float(np.percentile(gpu_ms, 50))
    p95_g = float(np.percentile(gpu_ms, 95))
    p95_w = float(np.percentile(wall_ms, 95))
    print(
        f"[Test 5 - V2 SSP+Wave Performance] GPU P50={p50_g:.2f}ms, P95={p95_g:.2f}ms ({1000.0/p95_g:.1f} Hz) | "
        f"Total Wall(incl. Gerstner+BLAS Refit) P95={p95_w:.2f}ms ({1000.0/p95_w:.1f} Hz)"
    )
    assert p95_w <= 15.0, f"V2 P95 wall time {p95_w:.2f}ms exceeds 15 ms (40 Hz) budget"
    sensor.close()
    scene.close()


def main() -> int:
    test_ssp_refraction()
    test_dynamic_wave_and_pi_flip()
    test_deformable_refit()
    test_se3_motion_distortion()
    test_v2_perf_40hz()
    print("ALL V2 HIGH-ORDER PHYSICS & PERFORMANCE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

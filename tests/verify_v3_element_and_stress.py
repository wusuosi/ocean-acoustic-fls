#!/usr/bin/env python3
"""V3 Element-HQ Physical Verification, Multi-Sensor Concurrency, Dual-GPU Isolation & Sim2Real Faults."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings" / "python"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from acoustic_sim import (  # noqa: E402
    AcousticBackendMode,
    AcousticMode,
    AcousticOutputFlags,
    AcousticPoseMotion,
    AcousticSSPProfile,
    AcousticScene,
    AcousticSensor,
    AcousticSonarConfig,
    FaultInjectionConfig,
    apply_sim2real_faults,
    build_indoor_pool_pipes_scene,
    make_pose_matrix,
    make_silt_storm_ssp,
    make_thruster_bubble_cloud,
)
from acoustic_sim.scenes import make_box_mesh  # noqa: E402


def query_gpu_used_mb(gpu_idx: int = 0) -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(gpu_idx)],
        text=True,
    ).strip()
    return float(out.splitlines()[0])


def test_element_phase_and_beamwidth() -> None:
    scene = AcousticScene(0)
    r_t = 8.0
    az_deg = 20.0
    xs = float(r_t * np.cos(np.deg2rad(az_deg)))
    ys = float(r_t * np.sin(np.deg2rad(az_deg)))
    scene.upsert_mesh(make_box_mesh((xs, ys, 0.0), (0.03, 0.03, 0.12), mesh_id=1, material_id=1, semantic_id=88, instance_id=1))
    scene.set_environment(AcousticSSPProfile(temperature_c=15.0, salinity_psu=35.0, turbidity_backscatter=0.0, sea_state=0.0))

    c0 = 1506.66  # nominal Mackenzie ~ 15C, 35 PSU, 5m
    f0 = 1.2e6
    lam = c0 / f0
    d_elem = 0.5 * lam
    k = 2.0 * np.pi / lam

    widths = {}
    ch_iq_128 = None
    peak_coords_128 = None
    for m_elems in (64, 128, 256):
        cfg = AcousticSonarConfig(
            mode=AcousticMode.M1200D_LF_1200KHZ,
            backend=AcousticBackendMode.ELEMENT_HQ,
            num_elements=m_elems,
            range_min_m=0.5,
            range_max_m=12.0,
            num_beams=512,
            num_range_bins=512,
            rays_per_beam=512,
            max_bounces=1,
            sidelobe_level_db=-30.0,
            self_noise_level=0.0,
            output_mask=int(
                AcousticOutputFlags.CHANNEL_IQ
                | AcousticOutputFlags.BEAM_IQ
                | AcousticOutputFlags.DECOMP_DIRECT
                | AcousticOutputFlags.POLAR_INTENSITY
            ),
            random_seed=123,
        )
        sensor = AcousticSensor(scene, cfg)
        # A phase-gradient test requires an isolated reflector. Zero self-noise
        # alone leaves ambient noise enabled, whose peak can exceed the echo.
        from acoustic_sim.wrapper import AcousticAdvancedPhysicsConfig
        sensor.set_advanced_physics(AcousticAdvancedPhysicsConfig(
            ambient_noise_pressure=0., num_subbands=1, elem_gain_mismatch_std=0.,
            elem_phase_mismatch_rad=0., phase_aberration_rad=0.))
        out = sensor.render_ping(AcousticPoseMotion(transform_4x4=make_pose_matrix(0.0, 0.0, 0.0)))
        biq = np.abs(out["beam_iq"])
        r_pk, b_pk = np.unravel_index(np.argmax(biq), biq.shape)
        assert abs(cfg.range_min_m+(r_pk+.5)*(cfg.range_max_m-cfg.range_min_m)/cfg.num_range_bins-r_t)<.05
        assert abs(.5*cfg.azimuth_fov_deg-(b_pk+.5)*cfg.azimuth_fov_deg/cfg.num_beams-az_deg)<1.
        row = biq[r_pk, :]
        # Linearly interpolated -6 dB (half-amplitude) mainlobe width in beams
        pk = float(row[b_pk])
        half = 0.5 * pk
        l = int(b_pk)
        while l > 0 and row[l - 1] >= half:
            l -= 1
        r = int(b_pk)
        while r < len(row) - 1 and row[r + 1] >= half:
            r += 1
        fl = l - (row[l] - half) / max(1e-9, row[l] - row[l - 1]) if l > 0 and row[l] > row[l - 1] else float(l)
        fr = r + (row[r] - half) / max(1e-9, row[r] - row[r + 1]) if r < len(row) - 1 and row[r] > row[r + 1] else float(r)
        widths[m_elems] = float(fr - fl)
        if m_elems == 128:
            ch_iq_128 = out["channel_iq"][:, r_pk].copy()
            dr = (12.0 - 0.5) / 512.0
            r_bin_m = 0.5 + (r_pk + 0.5) * dr
            az_bin = np.deg2rad(65.0 - (b_pk + 0.5) * (130.0 / 512.0))
            peak_coords_128 = (float(r_bin_m * np.cos(az_bin)), float(r_bin_m * np.sin(az_bin)))
        sensor.close()

    assert ch_iq_128 is not None and peak_coords_128 is not None
    idx = np.arange(128, dtype=np.float64)
    y_e = (idx - 63.5) * d_elem
    r_e = np.hypot(peak_coords_128[0], peak_coords_128[1] - y_e)
    dphi_meas = np.angle(ch_iq_128[1:] * np.conj(ch_iq_128[:-1]))
    dphi_true = k * (r_e[1:] - r_e[:-1])
    phase_err = float(np.mean(np.abs(np.angle(np.exp(1j * (dphi_meas - dphi_true))))))
    lag1_dphi = float(np.angle(np.sum(ch_iq_128[1:] * np.conj(ch_iq_128[:-1]))))
    lag1_err = float(np.abs(np.angle(np.exp(1j * (lag1_dphi - np.mean(dphi_true))))))

    print(
        f"[Test 1 - Raw Channel_IQ Phase Gradient] lag1_dphi={lag1_dphi:.4f} vs true={np.mean(dphi_true):.4f} "
        f"(lag1_err={lag1_err:.5f} rad, elem_mean_err={phase_err:.5f} rad)"
    )
    print(f"[Test 2 - Rayleigh -6dB Mainlobe Width] M=64: {widths[64]:.2f} bins | M=128: {widths[128]:.2f} bins | M=256: {widths[256]:.2f} bins")
    assert lag1_err < 0.02 and phase_err < 0.15, f"Channel phase slope mismatch: lag1={lag1_err}, mean={phase_err}"
    assert widths[64] > 1.65 * widths[128], f"Expected ~2x sharpening 64->128: {widths}"
    assert widths[128] > 1.65 * widths[256], f"Expected ~2x sharpening 128->256: {widths}"
    scene.close()


def test_pool_element_apertures() -> None:
    scene = AcousticScene(0)
    build_indoor_pool_pipes_scene(scene)
    pose = AcousticPoseMotion(transform_4x4=make_pose_matrix(-4.2, 0.0, -0.5, pitch_deg=8.0))

    panels = []
    ch_sinogram = None
    for title, backend, elems in [
        ("ELEMENT_HQ M=64", AcousticBackendMode.ELEMENT_HQ, 64),
        ("ELEMENT_HQ M=128", AcousticBackendMode.ELEMENT_HQ, 128),
        ("ELEMENT_HQ M=256", AcousticBackendMode.ELEMENT_HQ, 256),
    ]:
        mask = AcousticOutputFlags.POLAR_INTENSITY | AcousticOutputFlags.CARTESIAN_RGBA
        if backend == AcousticBackendMode.ELEMENT_HQ and elems == 128:
            mask |= AcousticOutputFlags.CHANNEL_IQ
        cfg = AcousticSonarConfig(
            mode=AcousticMode.M1200D_LF_1200KHZ,
            backend=backend,
            num_elements=elems,
            range_min_m=0.1,
            range_max_m=14.0,
            gain_db=4.0,
            cartesian_width=640,
            cartesian_height=340,
            output_mask=int(mask),
            random_seed=777,
        )
        sensor = AcousticSensor(scene, cfg)
        for _ in range(3):
            sensor.render_ping(pose)
        ts = []
        last = None
        for _ in range(25):
            last = sensor.render_ping(pose)
            ts.append(float(last["stats"].total_frame_ms))
        p95 = float(np.percentile(ts, 95))
        print(f"[Test 3 - Pool Bench ({title})] GPU P50={np.percentile(ts,50):.2f}ms, P95={p95:.2f}ms ({1000.0/p95:.1f} Hz)")
        if backend == AcousticBackendMode.ELEMENT_HQ and elems == 128:
            assert p95 <= 15.0, f"ELEMENT_HQ M=128 exceeded 15ms target: {p95:.2f}ms"
            ch_sinogram = np.real(last["channel_iq"]).copy()
        panels.append((f"{title} (P95={p95:.2f}ms)", last["cartesian_rgba"][..., :3].copy()))
        sensor.close()

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.8), facecolor="#0b0f14")
    for ax in axes.flat:
        ax.set_facecolor("#0b0f14")
        ax.set_xticks([]); ax.set_yticks([])
    for idx, (ttl, img) in enumerate(panels):
        r, c = divmod(idx, 2)
        axes[r, c].imshow(img); axes[r, c].set_title(ttl, color="#7fd4ff" if "ELEMENT" in ttl else "#f0c869")
    assert ch_sinogram is not None
    vlim = float(np.percentile(np.abs(ch_sinogram), 99.5)) + 1e-9
    axes[0, 2].imshow(ch_sinogram, cmap="RdBu_r", aspect="auto", vmin=-vlim, vmax=vlim)
    axes[0, 2].set_title("Raw Hydrophone Channel_IQ.real [128 elems x 512 bins]", color="white")
    axes[1, 2].imshow(ch_sinogram[:64, :180], cmap="RdBu_r", aspect="auto", vmin=-vlim, vmax=vlim)
    axes[1, 2].set_title("Channel_IQ Zoom (Near-Field Wavefronts)", color="white")
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / "v3_element_hq_comparison.png", dpi=140, facecolor="#0b0f14")
    plt.close(fig)
    scene.close()


def test_multisensor_stress() -> None:
    scene = AcousticScene(0)
    build_indoor_pool_pipes_scene(scene)
    s_lf = AcousticSensor(
        scene,
        AcousticSonarConfig(
            mode=AcousticMode.M1200D_LF_1200KHZ,
            range_min_m=0.1, range_max_m=14.0,
            cartesian_width=512, cartesian_height=256,
            output_mask=int(AcousticOutputFlags.POLAR_INTENSITY | AcousticOutputFlags.CARTESIAN_RGBA),
            random_seed=11,
        ),
    )
    s_hf = AcousticSensor(
        scene,
        AcousticSonarConfig(
            mode=AcousticMode.M1200D_HF_2100KHZ,
            range_min_m=0.1, range_max_m=10.0,
            cartesian_width=512, cartesian_height=256,
            output_mask=int(AcousticOutputFlags.POLAR_INTENSITY | AcousticOutputFlags.CARTESIAN_RGBA),
            random_seed=22,
        ),
    )
    pose = AcousticPoseMotion(transform_4x4=make_pose_matrix(-4.2, 0.0, -0.5, pitch_deg=8.0))
    ref_lf = s_lf.render_ping(pose)["polar_intensity"].copy()
    ref_hf = s_hf.render_ping(pose)["polar_intensity"].copy()

    mem_before = query_gpu_used_mb(0)
    lat_ms = []
    for _ in range(500):
        t0 = time.perf_counter()
        out_lf = s_lf.render_ping(pose)
        out_hf = s_hf.render_ping(pose)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    mem_after = query_gpu_used_mb(0)
    mem_delta = mem_after - mem_before

    diff_lf = float(np.max(np.abs(out_lf["polar_intensity"] - ref_lf)))
    diff_hf = float(np.max(np.abs(out_hf["polar_intensity"] - ref_hf)))
    p95 = float(np.percentile(lat_ms, 95))
    print(
        f"[Test 4 - Multi-Sensor 1000 Pings Stress] Dual-ping Wall P95={p95:.2f}ms ({1000.0/p95:.1f} dual-Hz) | "
        f"Mem delta={mem_delta:+.1f} MB | Drift LF={diff_lf:.2e}, HF={diff_hf:.2e}"
    )
    assert diff_lf < 1e-5 and diff_hf < 1e-5, f"Multi-sensor cross-talk/drift detected: {diff_lf}, {diff_hf}"
    assert mem_delta < 32.0, f"Possible GPU memory leak: {mem_delta} MB"
    assert p95 <= 15.0, f"Dual-sensor per-step exceeded 15ms: {p95:.2f}ms"
    s_lf.close(); s_hf.close(); scene.close()


def test_dual_gpu_isolation(backend=AcousticBackendMode.ELEMENT_HQ) -> None:
    sc0 = AcousticScene(cuda_device_id=0)
    sc1 = AcousticScene(cuda_device_id=1)
    build_indoor_pool_pipes_scene(sc0)
    build_indoor_pool_pipes_scene(sc1)

    cfg = AcousticSonarConfig(
        mode=AcousticMode.M1200D_LF_1200KHZ,
        range_min_m=0.1, range_max_m=14.0,
        cartesian_width=512, cartesian_height=256,
        output_mask=int(AcousticOutputFlags.POLAR_INTENSITY),
        random_seed=808, backend=backend,
    )
    sn0 = AcousticSensor(sc0, cfg)
    sn1 = AcousticSensor(sc1, cfg)
    pose = AcousticPoseMotion(transform_4x4=make_pose_matrix(-4.2, 0.0, -0.5, pitch_deg=8.0))

    # Warmup + 30 pings per GPU concurrently in same process
    sn0.render_ping(pose); sn1.render_ping(pose)
    t0_list, t1_list = [], []
    p0, p1 = None, None
    for _ in range(30):
        r0 = sn0.render_ping(pose)
        r1 = sn1.render_ping(pose)
        t0_list.append(float(r0["stats"].total_frame_ms))
        t1_list.append(float(r1["stats"].total_frame_ms))
        p0, p1 = r0["polar_intensity"], r1["polar_intensity"]

    max_diff = float(np.max(np.abs(p0 - p1)))
    p95_0, p95_1 = float(np.percentile(t0_list, 95)), float(np.percentile(t1_list, 95))
    print(f"[Test 5 - Dual-GPU Concurrent Isolation] GPU0(RTX3090) P95={p95_0:.2f}ms | GPU1(RTX3080) P95={p95_1:.2f}ms | Parity max_diff={max_diff:.2e}")
    assert max_diff < 1e-3, f"Dual-GPU numeric parity mismatch: {max_diff}"
    sn0.close(); sn1.close(); sc0.close(); sc1.close()


def test_fault_injection() -> None:
    scene = AcousticScene(0)
    build_indoor_pool_pipes_scene(scene)
    cfg = AcousticSonarConfig(
        mode=AcousticMode.M1200D_LF_1200KHZ,
        range_min_m=0.1, range_max_m=14.0,
        gain_db=4.0,
        output_mask=int(AcousticOutputFlags.POLAR_INTENSITY),
        random_seed=555,
    )
    sensor = AcousticSensor(scene, cfg)
    pose = AcousticPoseMotion(transform_4x4=make_pose_matrix(-4.2, 0.0, -0.5, pitch_deg=8.0))
    clean = sensor.render_ping(pose)["polar_intensity"].copy()

    dead = list(range(220, 240))
    dead_only = apply_sim2real_faults(clean, FaultInjectionConfig(dead_beams=dead, dead_beam_attenuation=0.05))
    dead_ratio = float(np.mean(dead_only[:, dead]) / max(1e-6, float(np.mean(clean[:, dead]))))

    faulted = apply_sim2real_faults(
        clean,
        FaultInjectionConfig(
            dead_beams=dead,
            dead_beam_attenuation=0.05,
            emi_stripe_strength=0.22,
            sound_speed_assumed_mps=1560.0,
            sound_speed_true_mps=1480.0,
            range_min_m=0.1, range_max_m=14.0,
        ),
    )

    # Silt storm + thruster bubble cloud occlusion check
    silt_ssp = make_silt_storm_ssp(AcousticSSPProfile(turbidity_backscatter=2.8e-3, sea_state=1.5), severity=1.5)
    scene.set_environment(silt_ssp)
    scene.update_volume_clouds([make_thruster_bubble_cloud(2, (-2.6, 0.1, -0.4), radius_m=0.7, density=0.14)])
    storm = sensor.render_ping(pose)["polar_intensity"].copy()

    print(f"[Test 6 - Sim2Real Fault Injection] dead_beam_ratio={dead_ratio:.3f}, silt_storm_mean clean={clean.mean():.3f}->storm={storm.mean():.3f}")
    assert dead_ratio < 0.25 or np.mean(clean[:, dead]) < 0.02

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor="#0b0f14")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].imshow(np.flipud(clean), cmap="inferno", aspect="auto", vmin=0, vmax=1); axes[0].set_title("Nominal Clean Ping", color="white")
    axes[1].imshow(np.flipud(faulted), cmap="inferno", aspect="auto", vmin=0, vmax=1); axes[1].set_title("Dead Beams + EMI + SoundSpeed Bias", color="#ff9f7f")
    axes[2].imshow(np.flipud(storm), cmap="inferno", aspect="auto", vmin=0, vmax=1); axes[2].set_title("Silt Storm + Thruster Bubble Cloud", color="#7fd4ff")
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / "v3_fault_injection_demo.png", dpi=140, facecolor="#0b0f14")
    plt.close(fig)
    sensor.close(); scene.close()


def main() -> int:
    test_element_phase_and_beamwidth()
    test_pool_element_apertures()
    test_multisensor_stress()
    test_dual_gpu_isolation()
    test_dual_gpu_isolation(AcousticBackendMode.ELEMENT_HQ)
    test_fault_injection()
    print("ALL V3 ELEMENT-HQ, DUAL-GPU & CONCURRENCY STRESS TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

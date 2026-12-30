#!/usr/bin/env python3
"""V1 automated verification suite: performance (40 Hz), determinism, speckle statistics,
multipath & shadow physics, LF vs HF absorption/TVG, and high-res diagnostic renders."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings" / "python"))

import matplotlib.pyplot as plt
import numpy as np

from acoustic_sim import (
    AcousticMode,
    AcousticOutputFlags,
    AcousticPoseMotion,
    AcousticScene,
    AcousticSensor,
    AcousticSonarConfig,
    build_indoor_pool_pipes_scene,
    build_open_water_scene,
    make_pose_matrix,
)


def compute_fwhm_1d(acf: np.ndarray) -> float:
    mid = len(acf) // 2
    peak = acf[mid]
    if peak <= 0:
        return 0.0
    half = 0.5 * peak
    left = mid
    while left > 0 and acf[left] > half:
        left -= 1
    right = mid
    while right < len(acf) - 1 and acf[right] > half:
        right += 1
    return float(right - left)


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Building Indoor Pool + Steel Pipes Benchmark Scene (GPU 0: RTX 3090) ===")
    scene = AcousticScene(cuda_device_id=0)
    build_indoor_pool_pipes_scene(scene)

    cfg_lf = AcousticSonarConfig(
        mode=AcousticMode.M1200D_LF_1200KHZ,
        range_min_m=0.1,
        range_max_m=14.0,
        num_beams=512,
        num_range_bins=512,
        rays_per_beam=512,
        max_bounces=3,
        pulse_length_m=0.015,
        sidelobe_level_db=-19.0,
        gain_db=3.0,
        tvg_spread_factor=1.05,
        tvg_absorption_comp=0.25,
        dynamic_range_db=55.0,
        adc_saturation_level=0.35,
        self_noise_level=0.35,
        cartesian_width=1024,
        cartesian_height=512,
        output_mask=int(AcousticOutputFlags.ALL),
        random_seed=2026,
    )
    sensor = AcousticSensor(scene, cfg_lf)
    pose = AcousticPoseMotion(
        transform_4x4=make_pose_matrix(-4.2, 0.0, -0.5, yaw_deg=0.0, pitch_deg=8.0),
        linear_vel_mps=(0.4, 0.0, 0.0),
        angular_vel_radps=(0.0, 0.0, 0.15),
    )

    # -------------------------------------------------------------------------
    # 2. Determinism verification
    # -------------------------------------------------------------------------
    out1 = sensor.render_ping(pose)
    polar1 = out1["polar_intensity"].copy()
    iq1 = out1["beam_iq"].copy()
    out2 = sensor.render_ping(pose)
    polar2 = out2["polar_intensity"]
    iq2 = out2["beam_iq"]
    det_diff = float(np.max(np.abs(polar1 - polar2)))
    iq_diff = float(np.max(np.abs(iq1 - iq2)))
    print(f"[Determinism] max_abs_diff(polar)={det_diff:.3e}, max_abs_diff(beam_iq)={iq_diff:.3e}")
    assert det_diff < 1e-5 and iq_diff < 1e-6, "Non-deterministic output detected!"

    # -------------------------------------------------------------------------
    # 3. Real-time performance benchmark (warmup 20 + 200 frames)
    # -------------------------------------------------------------------------
    # Test production realtime output mask (polar + cartesian + beam_iq) and ALL mask
    for label, mask in [("Realtime (Polar+Cart+IQ)", int(AcousticOutputFlags.POLAR_INTENSITY | AcousticOutputFlags.CARTESIAN_RGBA | AcousticOutputFlags.BEAM_IQ)),
                        ("Full GT + Decomp (ALL)", int(AcousticOutputFlags.ALL))]:
        for _ in range(20):
            sensor.render_ping(pose, output_mask=mask)
        gpu_times = []
        wall_times = []
        for f in range(200):
            t0 = time.perf_counter()
            res = sensor.render_ping(pose, output_mask=mask)
            t1 = time.perf_counter()
            gpu_times.append(float(res["stats"].total_frame_ms))
            wall_times.append((t1 - t0) * 1000.0)
        gpu_arr = np.array(gpu_times)
        wall_arr = np.array(wall_times)
        st = res["stats"]
        print(
            f"[Perf - {label}] GPU Mean={gpu_arr.mean():.2f} ms, P50={np.median(gpu_arr):.2f} ms, "
            f"P95={np.percentile(gpu_arr, 95):.2f} ms ({1000.0/np.percentile(gpu_arr, 95):.1f} Hz) | "
            f"Wall P95={np.percentile(wall_arr, 95):.2f} ms | "
            f"Breakdown(trace={st.optix_trace_ms:.2f}, reverb={st.reverb_ms:.2f}, psf={st.psf_ms:.2f}, "
            f"sig={st.signal_chain_ms:.2f}, cart={st.cartesian_ms:.2f}, readback={st.readback_ms:.2f})"
        )
        assert np.percentile(gpu_arr, 95) <= 15.0, f"Exceeded 15 ms budget for {label}!"

    # -------------------------------------------------------------------------
    # 4. Physics verification: Speckle CV, Spatial Autocorrelation, Multipath, Shadow
    # -------------------------------------------------------------------------
    res_lf = sensor.render_ping(pose)
    polar_lf = res_lf["polar_intensity"].copy()
    cart_lf = res_lf["cartesian_rgba"].copy()
    iq_lf = res_lf["beam_iq"].copy()
    d_dir = res_lf["decomp_direct"].copy()
    d_mp = res_lf["decomp_multipath"].copy()
    d_rev = res_lf["decomp_reverb"].copy()
    d_noi = res_lf["decomp_noise"].copy()
    gt_sem = res_lf["gt_semantic_instance"][..., 0].copy()

    # Check speckle statistics on a homogeneous pool-floor region free of steel-pipe multipath glints
    floor_mask = (gt_sem == 10)
    floor_mask[:165, :] = False
    floor_mask[205:, :] = False
    floor_env = np.abs(iq_lf[floor_mask])
    floor_env = floor_env[floor_env > 1e-7]
    speckle_cv = float(np.std(floor_env) / max(1e-12, float(np.mean(floor_env))))
    print(f"[Speckle Stats] Pool floor local patch samples={floor_env.size}, CV={speckle_cv:.3f} (Rayleigh theory ~0.523)")
    assert 0.35 <= speckle_cv <= 0.85, f"Unexpected speckle CV={speckle_cv}"

    # Azimuthal spatial correlation (beam width overlap 0.6 deg / 0.25 deg ~ 2.4 bins)
    # Pick mid-range slab where floor backscatter is active
    patch = np.abs(iq_lf[140:260, 180:330])
    patch = patch - patch.mean(axis=1, keepdims=True)
    acf_sum = np.zeros(41, dtype=np.float64)
    for row in patch:
        if np.std(row) < 1e-9:
            continue
        c = np.correlate(row, row, mode="same")
        mid = len(c) // 2
        acf_sum += c[mid - 20 : mid + 21] / max(1e-12, c[mid])
    az_fwhm = compute_fwhm_1d(acf_sum)
    print(f"[Beam Overlap] Azimuthal autocorrelation FWHM = {az_fwhm:.2f} bins (expected >= 2.0 bins due to 2.4x beam overlap)")
    assert az_fwhm >= 1.5, f"Azimuthal beam correlation too narrow: {az_fwhm}"

    # Multipath presence check
    mp_active_ratio = float(np.mean(d_mp > 0.15))
    mp_max = float(np.max(d_mp))
    print(f"[Multipath] max={mp_max:.3f}, active_ratio(>0.15)={mp_active_ratio:.3f}")
    assert mp_max > 0.30 and mp_active_ratio > 0.02, "Multipath signal too weak!"

    # Acoustic shadow behind vertical steel pipe (located at (0.8, -1.1), distance ~5.12 m, azimuth ~ -12.4 deg)
    # Beam index mapping: beam 0 = +65 deg, beam 511 = -65 deg -> az=-12.4 deg is around beam (65 - (-12.4))/130 * 512 ~ 305
    r_pipe_bin = int((5.12 - 0.1) / (14.0 - 0.1) * 512)
    b_pipe_bin = int((65.0 - (-12.4)) / 130.0 * 512)
    front_energy = float(np.max(d_dir[max(0, r_pipe_bin - 18) : min(512, r_pipe_bin + 18), b_pipe_bin - 12 : b_pipe_bin + 12]))
    shadow_energy = float(np.mean(d_dir[min(511, r_pipe_bin + 30) : min(511, r_pipe_bin + 75), b_pipe_bin - 3 : b_pipe_bin + 3]))
    print(f"[Acoustic Shadow] Pipe front direct={front_energy:.3f}, Rear shadow direct={shadow_energy:.3f}")
    assert front_energy > 0.55 and shadow_energy < 0.15, "Pipe acoustic shadow failed!"

    # Render HF 2.1 MHz on same pool scene
    cfg_hf = AcousticSonarConfig(
        mode=AcousticMode.M1200D_HF_2100KHZ,
        range_min_m=0.1,
        range_max_m=10.0,
        num_beams=512,
        num_range_bins=512,
        rays_per_beam=512,
        max_bounces=3,
        pulse_length_m=0.012,
        sidelobe_level_db=-19.0,
        gain_db=4.0,
        tvg_spread_factor=1.05,
        tvg_absorption_comp=0.25,
        dynamic_range_db=55.0,
        adc_saturation_level=0.35,
        self_noise_level=0.35,
        cartesian_width=1024,
        cartesian_height=512,
        output_mask=int(AcousticOutputFlags.ALL),
        random_seed=2026,
    )
    sensor.update_config(cfg_hf)
    res_hf = sensor.render_ping(pose)
    cart_hf = res_hf["cartesian_rgba"].copy()
    polar_hf = res_hf["polar_intensity"].copy()

    # Save Figure 1: Pool + Pipes LF vs HF
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor="#0b0f14")
    for ax in axes.flat:
        ax.set_facecolor("#0b0f14")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].imshow(cart_lf[..., :3])
    axes[0, 0].set_title("Oculus M1200d Sim - 1.2 MHz LF (130°×20°, 14 m)", color="white", fontsize=12)
    axes[0, 1].imshow(cart_hf[..., :3])
    axes[0, 1].set_title("Oculus M1200d Sim - 2.1 MHz HF (60°×12°, 10 m)", color="white", fontsize=12)
    axes[1, 0].imshow(np.flipud(polar_lf), cmap="inferno", aspect="auto", vmin=0.0, vmax=1.0)
    axes[1, 0].set_title("Polar 1.2 MHz [Range × Beam] (Speckle + Sidelobes + Shadow)", color="white", fontsize=11)
    axes[1, 1].imshow(np.flipud(polar_hf), cmap="inferno", aspect="auto", vmin=0.0, vmax=1.0)
    axes[1, 1].set_title("Polar 2.1 MHz [Range × Beam] (High Angular Resolution)", color="white", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "v1_pool_pipes_lf_hf.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Save Figure 2: Physical Decomposition + Ground Truth
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor="#0b0f14")
    panels = [
        (np.flipud(polar_lf), "inferno", "1. Composite Output (Polar)"),
        (np.flipud(d_dir), "inferno", "2. Direct Echo Only"),
        (np.flipud(d_mp), "magma", "3. Multipath Ghosts (2-3 Bounces)"),
        (np.flipud(d_rev), "viridis", "4. Volume Reverb + Bubbles + Ringdown"),
        (np.flipud(d_noi), "plasma", "5. Wenz Noise + Self-Noise + TVG"),
        (np.flipud(gt_sem.astype(np.float32)), "tab20", "6. Semantic Segmentation GT"),
    ]
    for ax, (data, cmap, ttl) in zip(axes.flat, panels):
        ax.set_facecolor("#0b0f14")
        ax.imshow(data, cmap=cmap, aspect="auto")
        ax.set_title(ttl, color="white", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_dir / "v1_decomposition_panel.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 5. Open-Water 40m LF vs 30m HF TVG Noise Floor & Absorption Slope Verification
    # -------------------------------------------------------------------------
    sensor.close()
    scene.close()

    scene_open = AcousticScene(cuda_device_id=0)
    build_open_water_scene(scene_open)
    pose_open = AcousticPoseMotion(transform_4x4=make_pose_matrix(0.0, 0.0, 0.0, pitch_deg=9.0))

    cfg_open_lf = AcousticSonarConfig(
        mode=AcousticMode.M1200D_LF_1200KHZ,
        range_min_m=0.2,
        range_max_m=40.0,
        num_beams=512,
        num_range_bins=512,
        rays_per_beam=512,
        max_bounces=2,
        gain_db=2.0,
        tvg_spread_factor=1.05,
        tvg_absorption_comp=0.25,
        dynamic_range_db=55.0,
        self_noise_level=0.40,
        output_mask=int(AcousticOutputFlags.ALL),
        random_seed=777,
    )
    sensor_open = AcousticSensor(scene_open, cfg_open_lf)
    res_open_lf = sensor_open.render_ping(pose_open)

    cfg_open_hf = AcousticSonarConfig(
        mode=AcousticMode.M1200D_HF_2100KHZ,
        range_min_m=0.2,
        range_max_m=30.0,
        num_beams=512,
        num_range_bins=512,
        rays_per_beam=512,
        max_bounces=2,
        gain_db=2.0,
        tvg_spread_factor=1.05,
        tvg_absorption_comp=0.25,
        dynamic_range_db=55.0,
        self_noise_level=0.40,
        output_mask=int(AcousticOutputFlags.ALL),
        random_seed=777,
    )
    sensor_open.update_config(cfg_open_hf)
    res_open_hf = sensor_open.render_ping(pose_open)

    noise_lf = res_open_lf["decomp_noise"]
    noise_hf = res_open_hf["decomp_noise"]
    # Compare noise rise from ~3m to ~28m (bin 38 vs bin 358 in 40m; bin 51 vs bin 477 in 30m)
    lf_near = float(np.mean(noise_lf[35:45, :]))
    lf_far = float(np.mean(noise_lf[350:365, :]))
    hf_near = float(np.mean(noise_hf[48:58, :]))
    hf_far = float(np.mean(noise_hf[470:485, :]))
    print(f"[TVG Far-Field Noise] LF(1.2MHz): 3m={lf_near:.3f} -> 28m={lf_far:.3f} | HF(2.1MHz): 3m={hf_near:.3f} -> 28m={hf_far:.3f}")
    assert lf_far > lf_near and hf_far > hf_near and (hf_far - hf_near) > (lf_far - lf_near), \
        "TVG far-field noise rise slope mismatch between LF and HF!"

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0b0f14")
    for ax in axes:
        ax.set_facecolor("#0b0f14")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].imshow(res_open_lf["cartesian_rgba"][..., :3])
    axes[0].set_title("Open Water 40 m - 1.2 MHz LF (Seabed + Rocks + Wrecks + TVG Noise)", color="white", fontsize=11)
    axes[1].imshow(res_open_hf["cartesian_rgba"][..., :3])
    axes[1].set_title("Open Water 30 m - 2.1 MHz HF (Rapid High-Freq Attenuation & Far Noise)", color="white", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "v1_openwater_40m_tvg.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    sensor_open.close()
    scene_open.close()
    print("ALL V1 VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()

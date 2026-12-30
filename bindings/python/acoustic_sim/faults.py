"""Sim2Real sonar degradation & fault injection utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple
import numpy as np

from .wrapper import AcousticSSPProfile, AcousticVolumeCloud


@dataclass
class FaultInjectionConfig:
    dead_beams: Sequence[int] = field(default_factory=tuple)
    dead_beam_attenuation: float = 0.08
    emi_stripe_strength: float = 0.0
    emi_freq_cycles: float = 14.0
    sound_speed_assumed_mps: float = 1500.0
    sound_speed_true_mps: float = 1500.0
    range_min_m: float = 0.1
    range_max_m: float = 15.0


def apply_sim2real_faults(
    polar: np.ndarray,
    cfg: FaultInjectionConfig,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply transducer biofouling/dead beams, EMI banding & sound-speed miscalibration warp."""
    out = np.array(polar, dtype=np.float32, copy=True)
    n_r, n_b = out.shape

    if abs(cfg.sound_speed_assumed_mps - cfg.sound_speed_true_mps) > 0.5:
        scale = cfg.sound_speed_assumed_mps / max(1000.0, cfg.sound_speed_true_mps)
        r_disp = np.linspace(cfg.range_min_m, cfg.range_max_m, n_r, dtype=np.float32)
        r_true = r_disp / max(0.5, scale)
        bin_true = (r_true - cfg.range_min_m) / max(1e-4, cfg.range_max_m - cfg.range_min_m) * (n_r - 1)
        warped = np.zeros_like(out)
        valid = (bin_true >= 0.0) & (bin_true <= float(n_r - 1))
        idx_f = np.clip(bin_true, 0.0, float(n_r - 1))
        i0 = np.floor(idx_f).astype(np.int32)
        i1 = np.minimum(n_r - 1, i0 + 1)
        t = (idx_f - i0)[:, None]
        warped[valid] = (1.0 - t[valid]) * out[i0[valid]] + t[valid] * out[i1[valid]]
        out = warped

    if cfg.dead_beams:
        att = float(np.clip(cfg.dead_beam_attenuation, 0.0, 1.0))
        for b in cfg.dead_beams:
            if 0 <= int(b) < n_b:
                out[:, int(b)] *= att

    if cfg.emi_stripe_strength > 0.0:
        if rng is None:
            rng = np.random.default_rng(7)
        r_norm = np.linspace(0.0, 1.0, n_r, dtype=np.float32)[:, None]
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        bands = 0.5 + 0.5 * np.sin(2.0 * np.pi * cfg.emi_freq_cycles * r_norm + phase)
        beam_jitter = (0.75 + 0.25 * rng.random((1, n_b))).astype(np.float32)
        out = np.clip(out + float(cfg.emi_stripe_strength) * (bands ** 3) * beam_jitter, 0.0, 1.0)

    return out


def make_silt_storm_ssp(base_ssp: AcousticSSPProfile, severity: float = 1.0) -> AcousticSSPProfile:
    """Return high-turbidity SSP mimicking propeller wash or bottom silt storm."""
    return AcousticSSPProfile(
        depths_m=base_ssp.depths_m,
        sound_speeds_mps=base_ssp.sound_speeds_mps,
        medium=base_ssp.medium,
        temperature_c=base_ssp.temperature_c,
        salinity_psu=base_ssp.salinity_psu,
        turbidity_backscatter=float(np.clip(base_ssp.turbidity_backscatter + 0.012 * severity, 0.0, 0.08)),
        sea_state=float(np.clip(base_ssp.sea_state + 1.5 * severity, 0.0, 6.0)),
    )


def make_thruster_bubble_cloud(
    cloud_id: int,
    origin_xyz: Tuple[float, float, float],
    radius_m: float = 0.6,
    density: float = 0.14,
) -> AcousticVolumeCloud:
    ox, oy, oz = origin_xyz
    spheres = np.array(
        [
            [ox, oy, oz, radius_m],
            [ox + 0.45 * radius_m, oy + 0.25 * radius_m, oz + 0.1 * radius_m, 0.72 * radius_m],
            [ox + 0.85 * radius_m, oy - 0.20 * radius_m, oz + 0.2 * radius_m, 0.55 * radius_m],
        ],
        dtype=np.float32,
    )
    bs = np.full((3,), density, dtype=np.float32)
    at = np.full((3,), 1.6 * density * 10.0, dtype=np.float32)
    return AcousticVolumeCloud(cloud_id=cloud_id, centers_xyz_radius=spheres, backscatter_density=bs, attenuation_coeff=at)

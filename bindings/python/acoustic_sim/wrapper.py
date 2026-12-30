"""ctypes wrapper for libacoustic_core.so (pure-C ABI)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
import os
from pathlib import Path
from typing import Dict, Optional, Sequence
import numpy as np

ACOUSTIC_API_VERSION = 2


class AcousticAdvancedPhysicsConfig(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32)] + [(name, ctypes.c_float) for name in ['kaiser_beta', 'wideband_sigma_m', 'elem_gain_mismatch_std', 'elem_phase_mismatch_rad', 'phase_aberration_rad', 'anisotropic_scatter_strength', 'anisotropic_corr_scale_m', 'specular_glint_softcap', 'range_sidelobe_level', 'pulse_length_m', 'fractional_bandwidth']] + [('num_subbands', ctypes.c_uint32), ('elem_crosstalk_coeff', ctypes.c_float), ('range_ring_decay_m', ctypes.c_float), ('range_ring_strength', ctypes.c_float), ('elevation_sidelobe_strength', ctypes.c_float), ('ringdown_strength', ctypes.c_float), ('boresight_seam_gain', ctypes.c_float), ('boresight_seam_width_deg', ctypes.c_float), ('gain_assist_window_m', ctypes.c_float), ('gain_assist_strength', ctypes.c_float), ('ambient_noise_pressure', ctypes.c_float), ('noise_fir_tap', ctypes.c_float)]

    def __init__(self, **kwargs):
        super().__init__()
        self.struct_size = ctypes.sizeof(self)
        # Zero-initialize disabled controls and ABI-only compatibility slots.
        # Older complete profiles can still populate the original v2 layout.
        defaults = dict(kaiser_beta=-1., elem_gain_mismatch_std=.015,
                        elem_phase_mismatch_rad=.035, phase_aberration_rad=.18,
                        range_sidelobe_level=.06, pulse_length_m=.0045,
                        fractional_bandwidth=.18, num_subbands=5,
                        boresight_seam_width_deg=.55, gain_assist_window_m=.05,
                        ambient_noise_pressure=1.2e-4)
        if kwargs.keys() - {name for name, _ in AcousticAdvancedPhysicsConfig._fields_[1:]}:
            raise ValueError("Unknown advanced physics field")
        defaults.update(kwargs)
        for key, value in defaults.items():
            setattr(self, key, value)

    def as_dict(self):
        return {name: getattr(self, name) for name, _ in AcousticAdvancedPhysicsConfig._fields_}


class AcousticLayerSpectrum(ctypes.Structure):
    """Condition a layer's angular spectrum on stationary object-space fields."""
    _fields_ = [(name, ctypes.c_float) for name in (
        "grain_ratio", "short_correlation_ratio", "long_correlation_ratio",
        "short_log2_sd", "long_log2_sd", "unresolved_log2_sd")]

    def __init__(self, **values):
        if values.keys() - {name for name, _ in self._fields_}:
            raise ValueError("Unknown layer spectrum field")
        super().__init__(**values)


class AcousticAdvancedAcquisitionConfig(AcousticAdvancedPhysicsConfig):
    """Optional v2 tail. The C base is the prefix of this ctypes object."""
    _fields_ = [(name, ctypes.c_float) for name in (
        "tgc_exponent", "tgc_start_m", "tgc_reference_m", "tgc_end_m",
        "elevation_height_m", "elevation_steering_rad", "delay_step_s", "delay_rms_ns", "delay_correlation_m",
        "iq_full_scale")] + [
        ("volume_samples_per_packet", ctypes.c_uint32), ("layer", AcousticLayerSpectrum),
        ("resonance_fraction", ctypes.c_float), ("resonance_time_s", ctypes.c_float)]

    def __init__(self, **values):
        extra = {k: values.pop(k) for k, _ in self._fields_ if k in values}
        super().__init__(**values)
        count = extra.get("volume_samples_per_packet", 0)
        if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= 1048576:
            raise ValueError("Invalid volume sample count")
        for key, value in extra.items():
            setattr(self, key, value)

    @classmethod
    def from_base(cls, base: AcousticAdvancedPhysicsConfig, **values):
        if type(base) is not AcousticAdvancedPhysicsConfig or base.struct_size != ctypes.sizeof(base):
            raise ValueError("Expected a complete v2 base profile")
        fields = base.as_dict()
        fields.pop("struct_size")
        return cls(**fields, **values)

    def as_dict(self):
        fields = super().as_dict()
        fields.update({k: getattr(self, k) for k, _ in self._fields_ if k != "layer"})
        fields["layer"] = {k: getattr(self.layer, k) for k, _ in self.layer._fields_}
        return fields


class AcousticMode(IntEnum):
    M1200D_LF_1200KHZ = 0
    M1200D_HF_2100KHZ = 1
    CUSTOM = 2


class AcousticBackendMode(IntEnum):
    ELEMENT_HQ = 1


class AcousticOutputFlags(IntEnum):
    POLAR_INTENSITY = 1 << 0
    CARTESIAN_RGBA = 1 << 1
    BEAM_IQ = 1 << 2
    GT_RANGE_NORMAL = 1 << 3
    GT_SEMANTIC_INSTANCE = 1 << 4
    DECOMP_DIRECT = 1 << 5
    DECOMP_MULTIPATH = 1 << 6
    DECOMP_REVERB = 1 << 7
    DECOMP_NOISE = 1 << 8
    ALL = 0x1FF
    CHANNEL_IQ = 1 << 9


class AcousticMaterialFlags(IntEnum):
    NONE = 0
    WATER_AIR_INTERFACE = 1 << 0
    LAMBERT = 1 << 1


class AcousticReflectionModel(IntEnum):
    FLUID = 0
    ELASTIC_HALFSPACE = 1
    ELASTIC_LAYER = 2


class AcousticBacking(IntEnum):
    WATER = 0
    AIR = 1


class AcousticStructure(ctypes.Structure):
    _fields_ = [
        ("model", ctypes.c_int32),
        ("shear_speed_mps", ctypes.c_float),
        ("longitudinal_loss_np_m", ctypes.c_float),
        ("shear_loss_np_m", ctypes.c_float),
        ("thickness_m", ctypes.c_float),
        ("backing", ctypes.c_int32),
    ]


class _AcousticMaterialDesc(ctypes.Structure):
    _fields_ = [
        ("material_id", ctypes.c_uint32),
        ("acoustic_impedance", ctypes.c_float),
        ("specular_weight", ctypes.c_float),
        ("diffuse_weight", ctypes.c_float),
        ("roughness_rms_m", ctypes.c_float),
        ("corr_length_m", ctypes.c_float),
        ("transmission_loss", ctypes.c_float),
        ("flags", ctypes.c_uint32),
        ("longitudinal_speed_mps", ctypes.c_float),
        ("normal_tex_id", ctypes.c_uint32),
        ("roughness_tex_id", ctypes.c_uint32),
        ("impedance_tex_id", ctypes.c_uint32),
        ("structure", AcousticStructure),
    ]


class _AcousticMeshDesc(ctypes.Structure):
    _fields_ = [
        ("mesh_id", ctypes.c_uint32),
        ("vertices_xyz", ctypes.POINTER(ctypes.c_float)),
        ("num_vertices", ctypes.c_uint32),
        ("indices_tri", ctypes.POINTER(ctypes.c_uint32)),
        ("num_triangles", ctypes.c_uint32),
        ("tri_material_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("semantic_id", ctypes.c_uint32),
        ("instance_id", ctypes.c_uint32),
        ("is_deformable", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 3),
        ("uv0_xy", ctypes.POINTER(ctypes.c_float)),
        ("normals_xyz", ctypes.POINTER(ctypes.c_float)),
        ("tangents_xyzw", ctypes.POINTER(ctypes.c_float)),
    ]


class _AcousticVolumeCloudDesc(ctypes.Structure):
    _fields_ = [
        ("cloud_id", ctypes.c_uint32),
        ("centers_xyz_radius", ctypes.POINTER(ctypes.c_float)),
        ("backscatter_density", ctypes.POINTER(ctypes.c_float)),
        ("attenuation_coeff", ctypes.POINTER(ctypes.c_float)),
        ("num_spheres", ctypes.c_uint32),
    ]


class _Spectrum(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint32)] + [
        (name, ctypes.POINTER(ctypes.c_float)) for name in ("radius_m", "density_m4", "width_m")]


class _Cell(ctypes.Structure):
    _fields_ = [
        ("radius_m", ctypes.c_float), ("packet_key", ctypes.c_uint32),
        ("parabolic", ctypes.c_uint32), ("clip_surface", ctypes.c_uint32),
        ("surface_z_m", ctypes.c_float), ("xyz_m", ctypes.c_float * 3), ("velocity_mps", ctypes.c_float * 3),
        ("temperature_c", ctypes.c_float), ("salinity_psu", ctypes.c_float),
        ("pressure_pa", ctypes.c_float), ("sediment_mg_l", ctypes.c_float),
        ("gas_fraction", ctypes.c_float), ("sediment", _Spectrum), ("bubbles", _Spectrum)]


class _Snapshot(ctypes.Structure):
    _fields_ = [("timestamp_sec", ctypes.c_double), ("count", ctypes.c_uint32),
                ("cells", ctypes.POINTER(_Cell))]


class _AcousticSSPProfile(ctypes.Structure):
    _fields_ = [
        ("depths_m", ctypes.POINTER(ctypes.c_float)),
        ("sound_speeds_mps", ctypes.POINTER(ctypes.c_float)),
        ("num_samples", ctypes.c_uint32),
        ("temperature_c", ctypes.c_float),
        ("salinity_psu", ctypes.c_float),
        ("turbidity_backscatter", ctypes.c_float),
        ("sea_state", ctypes.c_float),
        ("medium", ctypes.POINTER(_Snapshot)),
    ]


class _AcousticWaterSurfaceDesc(ctypes.Structure):
    _fields_ = [
        ("enabled", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 3),
        ("mean_z_m", ctypes.c_float),
        ("heightfield_data", ctypes.POINTER(ctypes.c_float)),
        ("hf_width", ctypes.c_uint32),
        ("hf_height", ctypes.c_uint32),
        ("hf_world_origin_xy", ctypes.c_float * 2),
        ("hf_world_extent_xy", ctypes.c_float * 2),
        ("wave_amplitude_m", ctypes.c_float),
        ("wave_wind_speed_mps", ctypes.c_float),
        ("sim_time_sec", ctypes.c_double),
    ]


class _AcousticSonarConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("mode", ctypes.c_int32),
        ("backend", ctypes.c_int32),
        ("center_freq_hz", ctypes.c_float),
        ("azimuth_fov_deg", ctypes.c_float),
        ("elevation_fov_deg", ctypes.c_float),
        ("beam_width_deg", ctypes.c_float),
        ("range_min_m", ctypes.c_float),
        ("range_max_m", ctypes.c_float),
        ("num_beams", ctypes.c_uint32),
        ("num_range_bins", ctypes.c_uint32),
        ("rays_per_beam", ctypes.c_uint32),
        ("max_bounces", ctypes.c_uint32),
        ("num_elements", ctypes.c_uint32),
        ("pulse_length_m", ctypes.c_float),
        ("sidelobe_level_db", ctypes.c_float),
        ("gain_db", ctypes.c_float),
        ("tvg_spread_factor", ctypes.c_float),
        ("tvg_absorption_comp", ctypes.c_float),
        ("dynamic_range_db", ctypes.c_float),
        ("gamma", ctypes.c_float),
        ("adc_saturation_level", ctypes.c_float),
        ("self_noise_level", ctypes.c_float),
        ("cartesian_width", ctypes.c_uint32),
        ("cartesian_height", ctypes.c_uint32),
        ("output_mask", ctypes.c_uint32),
        ("random_seed", ctypes.c_uint32),
        ("element_pitch_m", ctypes.c_float),
        ("receiver", ctypes.c_void_p),
    ]


class _AcousticPoseMotion(ctypes.Structure):
    _fields_ = [
        ("transform_4x4", ctypes.c_float * 16),
        ("linear_vel_mps", ctypes.c_float * 3),
        ("angular_vel_radps", ctypes.c_float * 3),
        ("timestamp_sec", ctypes.c_double),
    ]


class AcousticFrameStats(ctypes.Structure):
    _fields_ = [
        ("total_frame_ms", ctypes.c_float),
        ("optix_trace_ms", ctypes.c_float),
        ("reverb_ms", ctypes.c_float),
        ("psf_ms", ctypes.c_float),
        ("signal_chain_ms", ctypes.c_float),
        ("cartesian_ms", ctypes.c_float),
        ("readback_ms", ctypes.c_float),
        ("primary_rays", ctypes.c_uint32),
        ("active_beams", ctypes.c_uint32),
    ]


class _AcousticNoiseFork(ctypes.Structure):
    _fields_ = [
        ("noise_seed", ctypes.c_uint32),
        ("enable_clean", ctypes.c_uint32),
        ("clean_iq_re", ctypes.POINTER(ctypes.c_float)),
        ("clean_iq_im", ctypes.POINTER(ctypes.c_float)),
        ("clean_polar", ctypes.POINTER(ctypes.c_float)),
    ]


_F = ctypes.POINTER(ctypes.c_float)
_U8 = ctypes.POINTER(ctypes.c_uint8)
_U = ctypes.c_uint32


class _Calibration(ctypes.Structure):
    _fields_ = [("noise_rms", ctypes.c_float), ("negative_tail_probability", ctypes.c_float),
                ("knot_count", _U), ("range_m", _F), ("gain", _F)] + [
        (k, ctypes.c_float) for k in ("attack_s", "release_s", "display_floor_db", "display_ceiling_db",
                                     "tail_scale_db", "max_gain_db", "headroom_db", "lna_knee", "gamma")]


class _State(ctypes.Structure):
    _fields_ = [("rows", _U), ("seed", _U), ("next_ping", _U), ("timestamp_sec", ctypes.c_double),
                ("noisy_gain", _F), ("free_gain", _F)]


class _ReceiverIO(ctypes.Structure):
    _fields_ = [("fork", _AcousticNoiseFork), ("struct_size", _U), ("reset", _U),
                ("restore", ctypes.POINTER(_State)), ("snapshot", ctypes.POINTER(_State)),
                ("forced_gain", _F), ("response", _F), ("noisy_display", _U8),
                ("clean_fixed", _U8), ("clean_free", _U8), ("gt_surface", _F)]


@dataclass(frozen=True)
class AcousticReceiverCalibration:
    range_m: Sequence[float]
    gain: Sequence[float]
    noise_rms: float
    negative_tail_probability: float
    attack_s: float
    release_s: float
    display_floor_db: float
    display_ceiling_db: float
    tail_scale_db: float
    max_gain_db: float
    headroom_db: float
    lna_knee: float
    gamma: float

    def to_c(self):
        n = len(self.range_m)
        if n != len(self.gain) or not 2 <= n <= 65536:
            raise ValueError("Expected paired range and response arrays")
        array = ctypes.c_float * n
        return _Calibration(**(vars(self) | dict(knot_count=n, range_m=array(*self.range_m),
                                                gain=array(*self.gain))))


@dataclass(frozen=True)
class AcousticReceiverState:
    seed: int
    next_ping: int
    timestamp_sec: float
    noisy_gain: np.ndarray
    free_gain: np.ndarray

    def to_c(self, rows):
        if not 0 <= self.seed < 2**32 or not 0 < self.next_ping < 2**32:
            raise ValueError("Invalid receiver counters")
        return _State(rows, self.seed, self.next_ping, self.timestamp_sec,
                      _row_ptr(self.noisy_gain, rows), _row_ptr(self.free_gain, rows))


def _row_ptr(x, rows):
    if x.shape != (rows,) or x.dtype != np.float32 or not x.flags.c_contiguous:
        raise ValueError("Expected one contiguous float32 gain per range gate")
    return x.ctypes.data_as(_F)


class _AcousticRenderOutputs(ctypes.Structure):
    _fields_ = [
        ("polar_intensity", ctypes.POINTER(ctypes.c_float)),
        ("cartesian_rgba", ctypes.POINTER(ctypes.c_uint8)),
        ("beam_iq_re", ctypes.POINTER(ctypes.c_float)),
        ("beam_iq_im", ctypes.POINTER(ctypes.c_float)),
        ("gt_range_normal", ctypes.POINTER(ctypes.c_float)),
        ("gt_semantic_instance", ctypes.POINTER(ctypes.c_uint32)),
        ("decomp_direct", ctypes.POINTER(ctypes.c_float)),
        ("decomp_multipath", ctypes.POINTER(ctypes.c_float)),
        ("decomp_reverb", ctypes.POINTER(ctypes.c_float)),
        ("decomp_noise", ctypes.POINTER(ctypes.c_float)),
        ("stats", ctypes.POINTER(AcousticFrameStats)),
        ("channel_iq_re", ctypes.POINTER(ctypes.c_float)),
        ("channel_iq_im", ctypes.POINTER(ctypes.c_float)),
        ("noise_fork", ctypes.POINTER(_AcousticNoiseFork)),
    ]


def _load_library() -> ctypes.CDLL:
    env_lib = os.environ.get("ACOUSTIC_CORE_LIB")
    candidates = []
    if env_lib:
        candidates.append(Path(env_lib))
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / "build" / "libacoustic_core.so")
    for c in candidates:
        if c.is_file():
            lib = ctypes.CDLL(str(c))
            break
    else:
        raise FileNotFoundError(f"Could not find libacoustic_core.so in {candidates}")

    lib.acoustic_create_scene_v2.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    lib.acoustic_create_scene_v2.restype = ctypes.c_int

    lib.acoustic_destroy_scene.argtypes = [ctypes.c_void_p]
    lib.acoustic_destroy_scene.restype = ctypes.c_int

    lib.acoustic_register_materials.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_AcousticMaterialDesc),
        ctypes.c_uint32,
    ]
    lib.acoustic_register_materials.restype = ctypes.c_int

    lib.acoustic_upsert_mesh.argtypes = [ctypes.c_void_p, ctypes.POINTER(_AcousticMeshDesc)]
    lib.acoustic_upsert_mesh.restype = ctypes.c_int

    lib.acoustic_upsert_instance.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
    lib.acoustic_upsert_instance.restype = ctypes.c_int

    lib.acoustic_update_instance_transforms.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.acoustic_update_instance_transforms.restype = ctypes.c_int

    lib.acoustic_update_deformable_vertices.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.acoustic_update_deformable_vertices.restype = ctypes.c_int

    lib.acoustic_update_volume_clouds.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_AcousticVolumeCloudDesc),
        ctypes.c_uint32,
    ]
    lib.acoustic_update_volume_clouds.restype = ctypes.c_int

    lib.acoustic_set_environment.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_AcousticSSPProfile),
        ctypes.POINTER(_AcousticWaterSurfaceDesc),
    ]
    lib.acoustic_set_environment.restype = ctypes.c_int

    lib.acoustic_create_sensor.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_AcousticSonarConfig),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.acoustic_create_sensor.restype = ctypes.c_int

    lib.acoustic_update_sensor_config.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_AcousticSonarConfig),
    ]
    lib.acoustic_update_sensor_config.restype = ctypes.c_int

    lib.acoustic_render_ping.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_AcousticPoseMotion),
        ctypes.POINTER(_AcousticRenderOutputs),
    ]
    lib.acoustic_render_ping.restype = ctypes.c_int

    lib.acoustic_destroy_sensor.argtypes = [ctypes.c_void_p]
    lib.acoustic_destroy_sensor.restype = ctypes.c_int

    lib.acoustic_get_last_error.argtypes = []
    lib.acoustic_get_last_error.restype = ctypes.c_char_p
    return lib


_LIB: Optional[ctypes.CDLL] = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_library()
    return _LIB


def _check(rc: int, what: str) -> None:
    if rc != 0:
        err = get_lib().acoustic_get_last_error()
        msg = err.decode("utf-8", errors="replace") if err else f"code {rc}"
        raise RuntimeError(f"{what} failed ({rc}): {msg}")


@dataclass
class AcousticMaterial:
    material_id: int
    acoustic_impedance: float
    specular_weight: float
    diffuse_weight: float
    roughness_rms_m: float
    corr_length_m: float = 0.05
    transmission_loss: float = 0.0
    flags: int = AcousticMaterialFlags.NONE
    longitudinal_speed_mps: float = 0.0
    normal_tex_id: int = 0
    roughness_tex_id: int = 0
    impedance_tex_id: int = 0
    structure: Optional[AcousticStructure] = None
    beta: Optional[float] = None
    lambert_mu_db: float = 0.0
    lambert_power: float = 2.0


@dataclass
class AcousticMesh:
    mesh_id: int
    vertices_xyz: np.ndarray
    indices_tri: np.ndarray
    tri_material_ids: Optional[np.ndarray] = None
    semantic_id: int = 1
    instance_id: int = 1
    is_deformable: bool = False
    uv0_xy: Optional[np.ndarray] = None
    normals_xyz: Optional[np.ndarray] = None
    tangents_xyzw: Optional[np.ndarray] = None


@dataclass
class AcousticVolumeCloud:
    cloud_id: int
    centers_xyz_radius: np.ndarray
    backscatter_density: np.ndarray
    attenuation_coeff: np.ndarray


@dataclass(frozen=True)
class AcousticRadiusSpectrum:
    radius_m: Sequence[float] = ()
    density_m4: Sequence[float] = ()
    width_m: Sequence[float] = ()

    def to_c(self):
        n = len(self.radius_m)
        if n > 256 or len(self.density_m4) != n or len(self.width_m) != n:
            raise ValueError("Expected matching radius, number density and width arrays (<=256)")
        vector = ctypes.c_float * n
        return _Spectrum(n, vector(*self.radius_m), vector(*self.density_m4), vector(*self.width_m))


@dataclass
class AcousticMediumCell:
    xyz_m: Sequence[float]
    radius_m: float
    velocity_mps: Sequence[float] = (0, 0, 0)
    temperature_c: float = 15
    salinity_psu: float = 35
    pressure_pa: float = 101325
    sediment_mg_l: float = 0
    gas_fraction: float = 0
    sediment: AcousticRadiusSpectrum = AcousticRadiusSpectrum()
    bubbles: AcousticRadiusSpectrum = AcousticRadiusSpectrum()
    packet_key: int = 0
    parabolic: bool = False
    surface_z_m: Optional[float] = None

    def to_c(self):
        if len(self.xyz_m) != 3 or len(self.velocity_mps) != 3 or not 0 <= self.packet_key < 2**32:
            raise ValueError("Expected 3D position, velocity and uint32 packet key")
        vec = ctypes.c_float * 3
        return _Cell(self.radius_m, self.packet_key, self.parabolic, self.surface_z_m is not None,
                     self.surface_z_m or 0., vec(*self.xyz_m), vec(*self.velocity_mps),
                     self.temperature_c, self.salinity_psu, self.pressure_pa, self.sediment_mg_l,
                     self.gas_fraction, self.sediment.to_c(), self.bubbles.to_c())


@dataclass
class AcousticMediumSnapshot:
    timestamp_sec: float
    cells: Sequence[AcousticMediumCell] = ()

    def to_c(self):
        if len(self.cells) > 4096:
            raise ValueError("Too many packets")
        array = (_Cell * len(self.cells))(*(cell.to_c() for cell in self.cells))
        return _Snapshot(self.timestamp_sec, len(array), array)


@dataclass
class AcousticSSPProfile:
    depths_m: Optional[np.ndarray] = None
    sound_speeds_mps: Optional[np.ndarray] = None
    temperature_c: float = 15.0
    salinity_psu: float = 35.0
    turbidity_backscatter: float = 2.0e-3
    sea_state: float = 2.0
    medium: Optional[AcousticMediumSnapshot] = None


@dataclass
class AcousticWaterSurface:
    enabled: bool = True
    mean_z_m: float = 1.8
    heightfield_data: Optional[np.ndarray] = None
    world_origin_xy: Sequence[float] = (-40.0, -40.0)
    world_extent_xy: Sequence[float] = (80.0, 80.0)
    wave_amplitude_m: float = 0.02
    wave_wind_speed_mps: float = 2.0
    sim_time_sec: float = 0.0


@dataclass
class AcousticSonarConfig:
    mode: AcousticMode = AcousticMode.M1200D_LF_1200KHZ
    backend: AcousticBackendMode = AcousticBackendMode.ELEMENT_HQ
    center_freq_hz: float = 1.2e6
    azimuth_fov_deg: float = 130.0
    elevation_fov_deg: float = 20.0
    beam_width_deg: float = 0.6
    range_min_m: float = 0.1
    range_max_m: float = 15.0
    num_beams: int = 512
    num_range_bins: int = 512
    rays_per_beam: int = 512
    max_bounces: int = 3
    num_elements: int = 64
    pulse_length_m: float = 0.0045
    sidelobe_level_db: float = -20.0
    gain_db: float = 6.0
    tvg_spread_factor: float = 1.15
    tvg_absorption_comp: float = 0.55
    dynamic_range_db: float = 55.0
    gamma: float = 1.0
    adc_saturation_level: float = 0.35
    self_noise_level: float = 0.35
    cartesian_width: int = 1024
    cartesian_height: int = 512
    output_mask: int = AcousticOutputFlags.ALL
    random_seed: int = 42
    element_pitch_m: float = 0.0
    receiver: Optional[AcousticReceiverCalibration] = None

    def to_c(self) -> _AcousticSonarConfig:
        c = _AcousticSonarConfig()
        c.struct_size = ctypes.sizeof(_AcousticSonarConfig)
        c.api_version = ACOUSTIC_API_VERSION
        c.mode = int(self.mode)
        c.backend = int(self.backend)
        c.center_freq_hz = self.center_freq_hz
        c.azimuth_fov_deg = self.azimuth_fov_deg
        c.elevation_fov_deg = self.elevation_fov_deg
        c.beam_width_deg = self.beam_width_deg
        c.range_min_m = self.range_min_m
        c.range_max_m = self.range_max_m
        c.num_beams = self.num_beams
        c.num_range_bins = self.num_range_bins
        c.rays_per_beam = self.rays_per_beam
        c.max_bounces = self.max_bounces
        c.num_elements = self.num_elements
        c.pulse_length_m = self.pulse_length_m
        c.sidelobe_level_db = self.sidelobe_level_db
        c.gain_db = self.gain_db
        c.tvg_spread_factor = self.tvg_spread_factor
        c.tvg_absorption_comp = self.tvg_absorption_comp
        c.dynamic_range_db = self.dynamic_range_db
        c.gamma = self.gamma
        c.adc_saturation_level = self.adc_saturation_level
        c.self_noise_level = self.self_noise_level
        c.cartesian_width = self.cartesian_width
        c.cartesian_height = self.cartesian_height
        c.output_mask = int(self.output_mask)
        c.random_seed = self.random_seed
        c.element_pitch_m = self.element_pitch_m
        if self.receiver is not None:
            c.receiver = ctypes.cast(ctypes.pointer(self.receiver.to_c()), ctypes.c_void_p)
        if (not 1 <= self.num_beams <= 1024 or not 1 <= self.num_range_bins <= 65535
                or min(self.cartesian_width, self.cartesian_height) <= 0):
            raise ValueError("Invalid output grid")
        return c


@dataclass
class AcousticPoseMotion:
    transform_4x4: np.ndarray
    linear_vel_mps: Sequence[float] = (0.0, 0.0, 0.0)
    angular_vel_radps: Sequence[float] = (0.0, 0.0, 0.0)
    timestamp_sec: float = 0.0


def make_pose_matrix(
    x: float, y: float, z: float, yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0
) -> np.ndarray:
    """Build row-major 4x4 sensor-to-world transform (Z-up, +X forward, +Y left)."""
    cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
    cr, sr = np.cos(np.deg2rad(roll_deg)), np.sin(np.deg2rad(roll_deg))

    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float32)
    R = Rz @ Ry @ Rx
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[0, 3] = x
    T[1, 3] = y
    T[2, 3] = z
    return T


class AcousticScene:
    def __init__(self, cuda_device_id: int = 0) -> None:
        self._lib = get_lib()
        self._handle = ctypes.c_void_p()
        _check(self._lib.acoustic_create_scene_v2(cuda_device_id, ctypes.byref(self._handle)), "acoustic_create_scene_v2")

    def close(self) -> None:
        if self._handle and self._handle.value:
            self._lib.acoustic_destroy_scene(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def register_materials(self, materials: Sequence[AcousticMaterial]) -> None:
        arr = (_AcousticMaterialDesc * len(materials))()
        for i, m in enumerate(materials):
            explicit = m.beta is not None
            if int(m.flags) & AcousticMaterialFlags.LAMBERT and not explicit:
                raise ValueError("LAMBERT needs an explicit beta")
            arr[i] = _AcousticMaterialDesc(
                m.material_id,
                m.acoustic_impedance,
                m.lambert_power if explicit else m.specular_weight,
                m.beta if explicit else m.diffuse_weight,
                m.roughness_rms_m,
                m.corr_length_m,
                m.lambert_mu_db if explicit else m.transmission_loss,
                int(m.flags) | (AcousticMaterialFlags.LAMBERT if explicit else 0),
                m.longitudinal_speed_mps,
                m.normal_tex_id, m.roughness_tex_id, m.impedance_tex_id,
                m.structure or AcousticStructure(),
            )
        _check(self._lib.acoustic_register_materials(self._handle, arr, len(materials)), "acoustic_register_materials")

    def upsert_texture(self, tex_id: int, rgba_data: np.ndarray, format: int = 0) -> None:
        if not 0 < tex_id < 2**32 - 1 or format != 0:
            raise ValueError("texture ID must be nonzero uint32 and format must be RGBA8 (0)")
        pixels = np.asarray(rgba_data)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 4 or min(pixels.shape[:2]) <= 0:
            raise ValueError("texture must be a nonempty uint8 array of shape (height, width, 4)")
        pixels = np.ascontiguousarray(pixels)
        fn = self._lib.acoustic_upsert_texture
        fn.argtypes = [ctypes.c_void_p] + [ctypes.c_uint32] * 4 + [ctypes.POINTER(ctypes.c_uint8)]
        fn.restype = ctypes.c_int
        _check(fn(self._handle, tex_id, pixels.shape[1], pixels.shape[0], format,
                  pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))), "acoustic_upsert_texture")

    def upsert_mesh(self, mesh: AcousticMesh) -> None:
        verts = np.ascontiguousarray(mesh.vertices_xyz, dtype=np.float32)
        inds = np.ascontiguousarray(mesh.indices_tri, dtype=np.uint32)
        mats = (
            np.ascontiguousarray(mesh.tri_material_ids, dtype=np.uint32)
            if mesh.tri_material_ids is not None
            else None
        )
        desc = _AcousticMeshDesc()
        desc.mesh_id = mesh.mesh_id
        desc.vertices_xyz = verts.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        desc.num_vertices = verts.shape[0]
        desc.indices_tri = inds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        desc.num_triangles = inds.shape[0]
        desc.tri_material_ids = (
            mats.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if mats is not None else None
        )
        desc.semantic_id = mesh.semantic_id
        desc.instance_id = mesh.instance_id
        attributes = []  # Keep contiguous host arrays alive through the C call.
        for name, width in (("uv0_xy", 2), ("normals_xyz", 3), ("tangents_xyzw", 4)):
            source = getattr(mesh, name)
            if source is not None:
                array = np.ascontiguousarray(source, dtype=np.float32)
                if array.shape != (desc.num_vertices, width):
                    raise ValueError(f"{name} must have shape ({desc.num_vertices}, {width})")
                attributes.append(array)
                setattr(desc, name, array.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        desc.is_deformable = 1 if mesh.is_deformable else 0
        _check(self._lib.acoustic_upsert_mesh(self._handle, ctypes.byref(desc)), "acoustic_upsert_mesh")

    def upsert_instance(self, instance_id: int, mesh_id: int, semantic_id: int = 1,
                        transform_4x4: Optional[np.ndarray] = None) -> None:
        """Register shared geometry; None selects an identity row-major transform."""
        transform = None
        if transform_4x4 is not None:
            transform = np.ascontiguousarray(transform_4x4, dtype=np.float32)
            if transform.size != 16:
                raise ValueError("transform_4x4 must contain 16 values")
        ptr = transform.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if transform is not None else None
        _check(self._lib.acoustic_upsert_instance(self._handle, instance_id, mesh_id, semantic_id, ptr),
               "acoustic_upsert_instance")

    def update_instance_transforms(self, instance_ids: Sequence[int], transforms: np.ndarray) -> None:
        ids_arr = np.ascontiguousarray(instance_ids, dtype=np.uint32)
        t_arr = np.ascontiguousarray(transforms, dtype=np.float32)
        _check(
            self._lib.acoustic_update_instance_transforms(
                self._handle,
                ids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                len(instance_ids),
            ),
            "acoustic_update_instance_transforms",
        )

    def update_deformable_vertices(self, mesh_id: int, vertices_xyz: np.ndarray) -> None:
        verts = np.ascontiguousarray(vertices_xyz, dtype=np.float32)
        _check(
            self._lib.acoustic_update_deformable_vertices(
                self._handle,
                int(mesh_id),
                verts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(verts.shape[0]),
            ),
            "acoustic_update_deformable_vertices",
        )

    def update_volume_clouds(self, clouds: Sequence[AcousticVolumeCloud]) -> None:
        arr = (_AcousticVolumeCloudDesc * len(clouds))()
        keep = []
        for i, c in enumerate(clouds):
            xyzr = np.ascontiguousarray(c.centers_xyz_radius, dtype=np.float32)
            bs = np.ascontiguousarray(c.backscatter_density, dtype=np.float32)
            at = np.ascontiguousarray(c.attenuation_coeff, dtype=np.float32)
            if xyzr.ndim != 2 or xyzr.shape[1] != 4 or bs.shape != (len(xyzr),) or at.shape != bs.shape:
                raise ValueError("Expected [N,4] cloud spheres and two [N] coefficient arrays")
            keep.extend([xyzr, bs, at])
            arr[i].cloud_id = c.cloud_id
            arr[i].centers_xyz_radius = xyzr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            arr[i].backscatter_density = bs.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            arr[i].attenuation_coeff = at.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            arr[i].num_spheres = xyzr.shape[0]
        _check(self._lib.acoustic_update_volume_clouds(self._handle, arr, len(clouds)), "acoustic_update_volume_clouds")

    def set_environment(
        self, ssp: Optional[AcousticSSPProfile] = None, water: Optional[AcousticWaterSurface] = None
    ) -> None:
        c_ssp = None
        c_water = None
        keep = []
        if ssp is not None:
            c_ssp = _AcousticSSPProfile()
            if (ssp.depths_m is None) != (ssp.sound_speeds_mps is None):
                raise ValueError("Provide both SSP arrays")
            if ssp.depths_m is not None:
                d_arr = np.ascontiguousarray(ssp.depths_m, dtype=np.float32)
                s_arr = np.ascontiguousarray(ssp.sound_speeds_mps, dtype=np.float32)
                if d_arr.ndim != 1 or s_arr.shape != d_arr.shape:
                    raise ValueError("SSP requires matching 1D arrays")
                keep.extend([d_arr, s_arr])
                c_ssp.depths_m = d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                c_ssp.sound_speeds_mps = s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                c_ssp.num_samples = len(d_arr)
            else:
                c_ssp.depths_m = None
                c_ssp.sound_speeds_mps = None
                c_ssp.num_samples = 0
            c_ssp.temperature_c = ssp.temperature_c
            c_ssp.salinity_psu = ssp.salinity_psu
            c_ssp.turbidity_backscatter = ssp.turbidity_backscatter
            c_ssp.sea_state = ssp.sea_state
            if ssp.medium is not None:
                c_ssp.medium = ctypes.pointer(ssp.medium.to_c())
        if water is not None:
            c_water = _AcousticWaterSurfaceDesc()
            c_water.enabled = 1 if water.enabled else 0
            c_water.mean_z_m = water.mean_z_m
            if water.heightfield_data is not None:
                hf = np.ascontiguousarray(water.heightfield_data, dtype=np.float32)
                keep.append(hf)
                c_water.heightfield_data = hf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                c_water.hf_height, c_water.hf_width = hf.shape[0], hf.shape[1]
            else:
                c_water.heightfield_data = None
                c_water.hf_width = 0
                c_water.hf_height = 0
            c_water.hf_world_origin_xy[0] = float(water.world_origin_xy[0])
            c_water.hf_world_origin_xy[1] = float(water.world_origin_xy[1])
            c_water.hf_world_extent_xy[0] = float(water.world_extent_xy[0])
            c_water.hf_world_extent_xy[1] = float(water.world_extent_xy[1])
            c_water.wave_amplitude_m = water.wave_amplitude_m
            c_water.wave_wind_speed_mps = water.wave_wind_speed_mps
            c_water.sim_time_sec = water.sim_time_sec
        _check(
            self._lib.acoustic_set_environment(
                self._handle,
                ctypes.byref(c_ssp) if c_ssp is not None else None,
                ctypes.byref(c_water) if c_water is not None else None,
            ),
            "acoustic_set_environment",
        )


class AcousticSensor:
    def __init__(self, scene: AcousticScene, config: AcousticSonarConfig) -> None:
        self._lib = get_lib()
        self._scene = scene
        self._cfg = config
        self._handle = ctypes.c_void_p()
        c_cfg = config.to_c()
        _check(
            self._lib.acoustic_create_sensor(scene._handle, ctypes.byref(c_cfg), ctypes.byref(self._handle)),
            "acoustic_create_sensor",
        )
        self._alloc_buffers()

    def _alloc_buffers(self) -> None:
        nr, nb = self._cfg.num_range_bins, self._cfg.num_beams
        ch, cw = self._cfg.cartesian_height, self._cfg.cartesian_width
        default_elements = 160 if self._cfg.mode == AcousticMode.M1200D_HF_2100KHZ else 256
        ne = max(16, min(512, int(self._cfg.num_elements or default_elements)))
        self._polar = np.empty((nr, nb), dtype=np.float32)
        self._cart = np.empty((ch, cw, 4), dtype=np.uint8)
        self._iq_re = np.empty((nr, nb), dtype=np.float32)
        self._iq_im = np.empty((nr, nb), dtype=np.float32)
        self._gt_rn = np.empty((nr, nb, 4), dtype=np.float32)
        self._gt_si = np.empty((nr, nb, 2), dtype=np.uint32)
        self._d_dir = np.empty((nr, nb), dtype=np.float32)
        self._d_mp = np.empty((nr, nb), dtype=np.float32)
        self._d_rev = np.empty((nr, nb), dtype=np.float32)
        self._d_noi = np.empty((nr, nb), dtype=np.float32)
        self._ch_re = np.empty((ne, nr), dtype=np.float32)
        self._ch_im = np.empty((ne, nr), dtype=np.float32)
        self._stats = AcousticFrameStats()
        self._noise_seed = self._cfg.random_seed

    def set_advanced_physics(self, config: AcousticAdvancedPhysicsConfig) -> None:
        if not isinstance(config, AcousticAdvancedPhysicsConfig) or config.struct_size != ctypes.sizeof(config):
            raise ValueError("Advanced profile size mismatch")
        fn = self._lib.acoustic_set_advanced_physics
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(AcousticAdvancedPhysicsConfig)]
        fn.restype = ctypes.c_int
        _check(fn(self._handle, ctypes.byref(config)), "acoustic_set_advanced_physics")

    def update_config(self, config: AcousticSonarConfig) -> None:
        c_cfg = config.to_c()
        _check(self._lib.acoustic_update_sensor_config(self._handle, ctypes.byref(c_cfg)), "acoustic_update_sensor_config")
        self._cfg = config
        self._alloc_buffers()

    def render_ping(self, pose: AcousticPoseMotion, output_mask: Optional[int] = None,
                    *, clean: bool = False, noise_seed: Optional[int] = None,
                    reset=False, restore: Optional[AcousticReceiverState] = None,
                    forced_gain: Optional[np.ndarray] = None) -> Dict[str, object]:
        """Optionally fork before receiver noise mixes with the acoustic channels."""
        mask = int(self._cfg.output_mask if output_mask is None else output_mask)
        t_flat = np.ascontiguousarray(pose.transform_4x4, dtype=np.float32).reshape(-1)
        c_pose = _AcousticPoseMotion()
        for i in range(16):
            c_pose.transform_4x4[i] = float(t_flat[i])
        for i in range(3):
            c_pose.linear_vel_mps[i] = float(pose.linear_vel_mps[i])
            c_pose.angular_vel_radps[i] = float(pose.angular_vel_radps[i])
        c_pose.timestamp_sec = float(pose.timestamp_sec)

        out = _AcousticRenderOutputs()
        calibrated = self._cfg.receiver is not None
        if (reset or restore is not None or forced_gain is not None) and not calibrated:
            raise ValueError("Receiver controls require calibration")
        if restore is not None and (reset or noise_seed is not None):
            raise ValueError("Restore supplies both seed and history")
        if clean or noise_seed is not None or calibrated:
            seed = self._cfg.random_seed if reset or not calibrated else self._noise_seed
            if noise_seed is not None:
                seed = noise_seed
            if not 0 <= seed < 2**32:
                raise ValueError("Expected uint32 noise seed")
            fork = _AcousticNoiseFork(seed, int(clean) + 2*calibrated)
            if clean:
                re, im, polar = np.empty((3, *self._polar.shape), dtype=np.float32)
                fork.clean_iq_re, fork.clean_iq_im, fork.clean_polar = (
                    a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in (re, im, polar))
            if calibrated:
                shape = self._polar.shape
                rows = shape[0]
                gains = np.empty((2, rows), np.float32)
                response = np.empty(rows, np.float32)
                snap = _State(rows, 0, 0, 0, *(_row_ptr(g, rows) for g in gains))
                io = _ReceiverIO(fork, ctypes.sizeof(_ReceiverIO), int(reset))
                io.snapshot = ctypes.pointer(snap)
                if restore is not None:
                    io.restore = ctypes.pointer(restore.to_c(rows))
                if forced_gain is not None:
                    io.forced_gain = _row_ptr(forced_gain, rows)
                io.response = response.ctypes.data_as(_F)
                noisy = np.empty(shape, np.uint8)
                io.noisy_display = noisy.ctypes.data_as(_U8)
                if clean:
                    fixed, free = np.empty((2, *shape), np.uint8)
                    io.clean_fixed, io.clean_free = (a.ctypes.data_as(_U8) for a in (fixed, free))
                    surface = np.empty((*shape, 4), np.float32)
                    io.gt_surface = surface.ctypes.data_as(_F)
                out.noise_fork = ctypes.cast(ctypes.pointer(io), ctypes.POINTER(_AcousticNoiseFork))
            else:
                out.noise_fork = ctypes.pointer(fork)
        if mask & AcousticOutputFlags.POLAR_INTENSITY:
            out.polar_intensity = self._polar.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if mask & AcousticOutputFlags.CARTESIAN_RGBA:
            out.cartesian_rgba = self._cart.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        if mask & AcousticOutputFlags.BEAM_IQ:
            out.beam_iq_re = self._iq_re.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            out.beam_iq_im = self._iq_im.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if mask & AcousticOutputFlags.GT_RANGE_NORMAL:
            out.gt_range_normal = self._gt_rn.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if mask & AcousticOutputFlags.GT_SEMANTIC_INSTANCE:
            out.gt_semantic_instance = self._gt_si.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        if mask & AcousticOutputFlags.DECOMP_DIRECT:
            out.decomp_direct = self._d_dir.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if mask & AcousticOutputFlags.DECOMP_MULTIPATH:
            out.decomp_multipath = self._d_mp.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if mask & AcousticOutputFlags.DECOMP_REVERB:
            out.decomp_reverb = self._d_rev.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if mask & AcousticOutputFlags.DECOMP_NOISE:
            out.decomp_noise = self._d_noi.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        want_ch = (mask & AcousticOutputFlags.CHANNEL_IQ) and (self._cfg.backend == AcousticBackendMode.ELEMENT_HQ)
        if want_ch:
            out.channel_iq_re = self._ch_re.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            out.channel_iq_im = self._ch_im.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        out.stats = ctypes.pointer(self._stats)

        _check(self._lib.acoustic_render_ping(self._handle, ctypes.byref(c_pose), ctypes.byref(out)), "acoustic_render_ping")

        result: Dict[str, object] = {"stats": self._stats}
        if calibrated:
            self._noise_seed = snap.seed
            state = AcousticReceiverState(snap.seed, snap.next_ping, snap.timestamp_sec, *gains)
            result.update(receiver_state=state, noisy_display=noisy, response=response)
            if clean:
                result.update(clean_fixed=fixed, clean_free=free, gt_surface=surface)
        if clean:
            result.update(clean_iq=re + 1j * im, clean_polar=polar)
        if mask & AcousticOutputFlags.POLAR_INTENSITY:
            result["polar_intensity"] = self._polar
        if mask & AcousticOutputFlags.CARTESIAN_RGBA:
            result["cartesian_rgba"] = self._cart
        if mask & AcousticOutputFlags.BEAM_IQ:
            result["beam_iq"] = self._iq_re + 1j * self._iq_im
        if mask & AcousticOutputFlags.GT_RANGE_NORMAL:
            result["gt_range_normal"] = self._gt_rn
        if mask & AcousticOutputFlags.GT_SEMANTIC_INSTANCE:
            result["gt_semantic_instance"] = self._gt_si
        if mask & AcousticOutputFlags.DECOMP_DIRECT:
            result["decomp_direct"] = self._d_dir
        if mask & AcousticOutputFlags.DECOMP_MULTIPATH:
            result["decomp_multipath"] = self._d_mp
        if mask & AcousticOutputFlags.DECOMP_REVERB:
            result["decomp_reverb"] = self._d_rev
        if mask & AcousticOutputFlags.DECOMP_NOISE:
            result["decomp_noise"] = self._d_noi
        if want_ch:
            result["channel_iq"] = self._ch_re + 1j * self._ch_im
        if calibrated and clean:
            # Paired observations must remain internally consistent across pings.
            # The diagnostic interface otherwise borrows these reusable buffers.
            result["stats"] = AcousticFrameStats.from_buffer_copy(self._stats)
            for key in ("polar_intensity", "cartesian_rgba", "gt_range_normal", "gt_semantic_instance",
                        "decomp_direct", "decomp_multipath", "decomp_reverb", "decomp_noise"):
                if key in result:
                    result[key] = result[key].copy()
        return result

    def close(self) -> None:
        if self._handle and self._handle.value:
            self._lib.acoustic_destroy_sensor(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

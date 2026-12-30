#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file acoustic_c_api.h
 * @brief Stable pure-C ABI boundary for the Oculus M1200d FLS acoustic physics core.
 *
 * Coordinate System & Units Convention:
 * - Right-handed Z-up world coordinate system in meters (m).
 * - Sensor local frame: +X forward (boresight), +Y left (positive azimuth), +Z up (positive elevation).
 * - All 4x4 transform matrices are row-major float[16]:
 *     [ r00 r01 r02 tx ]
 *     [ r10 r11 r12 ty ]
 *     [ r20 r21 r22 tz ]
 *     [   0   0   0  1 ]
 */

#define ACOUSTIC_API_VERSION 2

typedef struct AcousticScene_t*  AcousticSceneHandle;
typedef struct AcousticSensor_t* AcousticSensorHandle;

typedef enum AcousticMode {
    ACOUSTIC_MODE_M1200D_LF_1200KHZ = 0, /**< 1.2 MHz, 130 deg H x 20 deg V, up to 40 m */
    ACOUSTIC_MODE_M1200D_HF_2100KHZ = 1, /**< 2.1 MHz,  60 deg H x 12 deg V, up to 10 m */
    ACOUSTIC_MODE_CUSTOM            = 2
} AcousticMode;

typedef enum AcousticBackendMode {
    ACOUSTIC_BACKEND_ELEMENT_HQ    = 1  /**< Wideband element IQ, Kaiser-windowed DAS */
} AcousticBackendMode;

typedef enum AcousticOutputFlags {
    ACOUSTIC_OUT_POLAR_INTENSITY      = 1u << 0,
    ACOUSTIC_OUT_CARTESIAN_RGBA       = 1u << 1,
    ACOUSTIC_OUT_BEAM_IQ              = 1u << 2,
    ACOUSTIC_OUT_GT_RANGE_NORMAL      = 1u << 3,
    ACOUSTIC_OUT_GT_SEMANTIC_INSTANCE = 1u << 4,
    ACOUSTIC_OUT_DECOMP_DIRECT        = 1u << 5,
    ACOUSTIC_OUT_DECOMP_MULTIPATH     = 1u << 6,
    ACOUSTIC_OUT_DECOMP_REVERB        = 1u << 7,
    ACOUSTIC_OUT_DECOMP_NOISE         = 1u << 8,
    ACOUSTIC_OUT_ALL = 0x1FFu,
    ACOUSTIC_OUT_CHANNEL_IQ           = 1u << 9
} AcousticOutputFlags;

typedef enum AcousticMaterialFlags {
    ACOUSTIC_MAT_FLAG_NONE                = 0u,
    ACOUSTIC_MAT_FLAG_WATER_AIR_INTERFACE = 1u << 0, /**< Free surface geometry. Phase comes from R. */
    ACOUSTIC_MAT_FLAG_LAMBERT = 1u << 1 /**< Select beta and Lambert fields below */
} AcousticMaterialFlags;

/** Fluid: Z and longitudinal speed on the base material.
 * Elastic halfspace adds shear speed. Layer also requires thickness and backing.
 * Losses are pressure attenuation in Np/m. Zero initialization selects fluid. */
typedef enum AcousticReflectionModel {
    ACOUSTIC_FLUID = 0,
    ACOUSTIC_ELASTIC_HALFSPACE = 1,
    ACOUSTIC_ELASTIC_LAYER = 2
} AcousticReflectionModel;

typedef enum AcousticBacking {
    ACOUSTIC_BACKING_WATER = 0, ACOUSTIC_BACKING_AIR = 1
} AcousticBacking;

typedef struct AcousticStructure {
    AcousticReflectionModel model;
    float shear_speed_mps;
    float longitudinal_loss_np_m;
    float shear_loss_np_m;
    float thickness_m;
    AcousticBacking backing;
} AcousticStructure;

typedef struct AcousticMaterialDesc {
    uint32_t material_id;
    float    acoustic_impedance; /**< Z = rho * c in kg/(m^2*s), e.g., water ~1.5e6, steel ~4.5e7 */
    /* Preserve the v2 stride. Without LAMBERT the legacy weights specify
     * beta = diffuse / (specular + diffuse). With LAMBERT use only the
     * second names, with an optional monostatic power ceiling in dB. */
    union { float specular_weight; float lambert_power; }; /**< n, 0 selects 2 */
    union { float diffuse_weight; float beta; }; /**< fraction [0,1] */
    float    roughness_rms_m;    /**< Surface RMS height roughness (m) */
    float    corr_length_m;      /**< Surface correlation length (m) */
    union { float transmission_loss; float lambert_mu_db; }; /**< <=0 dB */
    uint32_t flags;              /**< Bitmask of AcousticMaterialFlags */
    float longitudinal_speed_mps; /* <= 0: infer from impedance */
    uint32_t normal_tex_id;
    uint32_t roughness_tex_id;
    uint32_t impedance_tex_id;
    AcousticStructure structure;
} AcousticMaterialDesc;

typedef struct AcousticMeshDesc {
    uint32_t        mesh_id;
    const float*    vertices_xyz;     /**< [num_vertices * 3] float */
    uint32_t        num_vertices;
    const uint32_t* indices_tri;      /**< [num_triangles * 3] uint32 */
    uint32_t        num_triangles;
    const uint32_t* tri_material_ids; /**< [num_triangles] material ID per triangle (NULL -> 0) */
    uint32_t        semantic_id;
    uint32_t        instance_id;
    uint8_t         is_deformable;    /**< 1 = allow per-frame vertex refit */
    uint8_t         reserved[3];
    const float* uv0_xy;         /**< Optional [num_vertices * 2], NULL if absent. */
    const float* normals_xyz;    /**< Optional [num_vertices * 3], NULL selects fallback. */
    const float* tangents_xyzw;  /**< Optional [num_vertices * 4], w = handedness +/-1. */
} AcousticMeshDesc;

typedef struct AcousticVolumeCloudDesc {
    uint32_t     cloud_id;
    const float* centers_xyz_radius;  /**< [num_spheres * 4]: x, y, z, radius (m) */
    const float* backscatter_density; /**< [num_spheres]: s_v (m^-1 sr^-1), compatibility input */
    const float* attenuation_coeff;   /**< [num_spheres]: one-way attenuation (Np/m) */
    uint32_t     num_spheres;
} AcousticVolumeCloudDesc;

/** Midpoint quadrature. Each bin contributes density_m4 * width_m (#/m^3).
 * Independent populations add in overlapping spherical packets. Number spectra
 * must reproduce sediment_mg_l (quartz, 2650 kg/m^3) and gas_fraction via
 * their third moments. Neither bulk value is a second multiplier.
 * All arrays are deep copied before set_environment returns. */
typedef struct AcousticRadiusSpectrum {
    uint32_t count;
    const float *radius_m, *density_m4, *width_m;
} AcousticRadiusSpectrum;

typedef struct AcousticMediumCell {
    float radius_m; /**< Positive support radius, independent of grain radii. */
    uint32_t packet_key; /**< Stable nonzero population key, zero selects ordinal. */
    uint32_t parabolic; /**< 0 uniform. 1 scales centre n(a) by max(0,1-r^2/R^2). */
    uint32_t clip_surface; /**< If 1, truncate the packet at surface_z_m. */
    float surface_z_m;
    float xyz_m[3], velocity_mps[3];
    float temperature_c, salinity_psu, pressure_pa;
    float sediment_mg_l, gas_fraction;
    AcousticRadiusSpectrum sediment, bubbles;
} AcousticMediumCell;

typedef struct AcousticMediumSnapshot {
    double timestamp_sec; /**< Must match the ping time for loaded cells. */
    uint32_t count;
    const AcousticMediumCell* cells;
} AcousticMediumSnapshot;

typedef struct AcousticSSPProfile {
    const float* depths_m;              /**< Strictly increasing depths (m) */
    const float* sound_speeds_mps;      /**< Sound speed c(z) in m/s */
    uint32_t     num_samples;           /**< <= 1 implies constant speed */
    float        temperature_c;         /**< Water temperature (C) */
    float        salinity_psu;          /**< Salinity (PSU) */
    float        turbidity_backscatter; /**< Global volume backscatter strength [0..1e-1] */
    float        sea_state;             /**< Linear scaling of complex Gaussian background by sea state [0..6] */
    const AcousticMediumSnapshot* medium; /**< NULL clears the physical snapshot. Non-NULL replaces legacy clouds and global turbidity. */
} AcousticSSPProfile;

typedef struct AcousticWaterSurfaceDesc {
    uint8_t      enabled;
    uint8_t      reserved[3];
    float        mean_z_m;
    const float* heightfield_data;
    uint32_t     hf_width;
    uint32_t     hf_height;
    float        hf_world_origin_xy[2];
    float        hf_world_extent_xy[2];
    float        wave_amplitude_m;
    float        wave_wind_speed_mps;
    double       sim_time_sec;
} AcousticWaterSurfaceDesc;

/** Phase 4 calibration, R2 knots are strictly increasing physical ranges.
 * R1 pressure is per element per band relative to source. Zero RMS disables
 * detector dropout as well. Set ambient_noise_pressure to zero separately
 * for anechoic tests. R2 gain is a pressure ratio. */
typedef struct AcousticReceiverCalibration {
    float noise_rms, negative_tail_probability;
    uint32_t knot_count;
    const float *range_m, *gain;
    float attack_s, release_s;
    float display_floor_db, display_ceiling_db; /**< dB re unit pressure */
    float tail_scale_db; /**< exponential negative detector excursion, zero disables */
    float max_gain_db, headroom_db; /**< AGC boost cap and peak margin */
    float lna_knee; /**< Rapp input pressure per element. Zero disables */
    float gamma; /**< positive display exponent */
} AcousticReceiverCalibration;

typedef struct AcousticSonarConfig {
    uint32_t            struct_size;
    uint32_t            api_version;
    AcousticMode        mode;
    AcousticBackendMode backend;
    float               center_freq_hz;       /**< Used in CUSTOM mode (otherwise preset) */
    float               azimuth_fov_deg;      /**< LF: 130, HF: 60 */
    float               elevation_fov_deg;    /**< LF: 20,  HF: 12 */
    float               beam_width_deg;       /**< LF: 0.6, HF: 0.4 */
    float               range_min_m;          /**< e.g. 0.1 */
    float               range_max_m;          /**< LF up to 40.0, HF up to 10.0..30.0 */
    uint32_t            num_beams;            /**< Default 512 */
    uint32_t            num_range_bins;       /**< Default 512 */
    uint32_t            rays_per_beam;        /**< Default 512 (total 262,144 primary rays) */
    uint32_t            max_bounces;          /**< 1..4, default 3 */
    uint32_t            num_elements;         /**< ELEMENT_HQ mode */
    float               pulse_length_m;       /**< Range PSF width, e.g. 0.012 m */
    float               sidelobe_level_db;    /**< e.g. -20.0 dB */
    float               gain_db;              /**< Receiver gain offset (dB) */
    float               tvg_spread_factor;    /**< Range spreading TVG exponent (e.g. 1.5..2.0) */
    float               tvg_absorption_comp;  /**< Absorption compensation factor [0..1] */
    float               dynamic_range_db;     /**< Display log dynamic range (e.g. 55.0 dB) */
    float               gamma;                /**< Display gamma (e.g. 1.0) */
    float               adc_saturation_level; /**< Soft saturation threshold before log */
    float               self_noise_level;     /**< Platform radial streak self-noise [0..1] */
    uint32_t            cartesian_width;      /**< Output fan image width (e.g. 1024) */
    uint32_t            cartesian_height;     /**< Output fan image height (e.g. 512) */
    uint32_t            output_mask;          /**< Bitmask of AcousticOutputFlags */
    uint32_t            random_seed;          /**< Deterministic RNG seed */
    float element_pitch_m; /**< 0 selects half the centre wavelength */
    const AcousticReceiverCalibration* receiver; /**< NULL selects diagnostic detector. Deep copied. Config update resets receiver. */
} AcousticSonarConfig;

typedef struct AcousticPoseMotion {
    float  transform_4x4[16];     /**< Row-major sensor-to-world T(t0) */
    float  linear_vel_mps[3];     /**< World-frame linear velocity */
    float  angular_vel_radps[3];  /**< Sensor-frame angular velocity */
    double timestamp_sec;
} AcousticPoseMotion;

typedef struct AcousticFrameStats {
    float    total_frame_ms;
    float    optix_trace_ms;
    float    reverb_ms;
    float    psf_ms;
    float    signal_chain_ms;
    float    cartesian_ms;
    float    readback_ms;
    uint32_t primary_rays;
    uint32_t active_beams;
} AcousticFrameStats;

typedef struct AcousticNoiseFork {
    uint32_t noise_seed; /**< Independent of geometry, surface and volume RNG */
    uint32_t enable_clean; /**< bit 0 requests Clean. Bit 1 selects AcousticReceiverIO below */
    float *clean_iq_re, *clean_iq_im, *clean_polar; /**< Each [rows, beams], optional */
} AcousticNoiseFork;

/** Snapshot after a successful ping. All gain arrays are [rows], linear
 * pressure ratios. Restore only with the same grid and calibration.
 * Noise is Philox(seed, next_ping, band, element, gate), independent of
 * scene RNG. Both gain memories advance even on noisy-only renders. */
typedef struct AcousticReceiverState {
    uint32_t rows, seed, next_ping;
    double timestamp_sec;
    float *noisy_gain, *free_gain;
} AcousticReceiverState;

/** Optional extension. Pass &io.fork as noise_fork and set enable_clean=2
 * (noisy only) or 3 (paired). Requires non-NULL receiver calibration.
 * Set struct_size. Other pointers optional. Reset clears both gain memories
 * and counter before the ping. Restore takes seed from state for that ping.
 * forced_gain overrides noisy gain for independent fixed-gain validation.
 * All display planes [rows, beams] in uint8 DN, clean_polar is fixed / 255.
 * gt_surface [rows, beams, 4] = material slot, RMS roughness m, impedance
 * Rayl, peak direct pressure. Validity is gt_range_normal.range > 0.
 */
typedef struct AcousticReceiverIO {
    AcousticNoiseFork fork;
    uint32_t struct_size, reset;
    const AcousticReceiverState* restore;
    AcousticReceiverState* snapshot;
    const float* forced_gain;
    float* response; /**< [rows] R2 pressure ratios at gate centres */
    uint8_t *noisy_display, *clean_fixed, *clean_free;
    float* gt_surface;
} AcousticReceiverIO;

/**
 * @brief Caller-allocated host output buffers. Any pointer may be NULL if not requested.
 * Polar buffers use row-major layout [num_range_bins, num_beams].
 */
typedef struct AcousticRenderOutputs {
    float*               polar_intensity;      /**< [num_range_bins * num_beams] normalized [0, 1] */
    uint8_t*             cartesian_rgba;       /**< [cartesian_height * cartesian_width * 4] */
    float*               beam_iq_re;           /**< [num_range_bins * num_beams] */
    float*               beam_iq_im;           /**< [num_range_bins * num_beams] */
    float*               gt_range_normal;      /**< [num_range_bins * num_beams * 4]: range, nx, ny, nz */
    uint32_t*            gt_semantic_instance; /**< [num_range_bins * num_beams * 2]: semantic_id, instance_id */
    float*               decomp_direct;        /**< [num_range_bins * num_beams] dB-mapped or linear scaled [0,1] */
    float*               decomp_multipath;     /**< [num_range_bins * num_beams] */
    float*               decomp_reverb;        /**< [num_range_bins * num_beams] */
    float*               decomp_noise;         /**< [num_range_bins * num_beams] */
    AcousticFrameStats*  stats;                /**< Optional per-frame timing breakdown */
    float*               channel_iq_re;        /**< ELEMENT_HQ: [num_elements * num_range_bins] */
    float*               channel_iq_im;        /**< ELEMENT_HQ: [num_elements * num_range_bins] */
    AcousticNoiseFork* noise_fork; /**< NULL: noisy only. A calibrated sensor retains the last seed
        (initially random_seed), a diagnostic sensor uses random_seed.
        Normal outputs remain noisy. See AcousticReceiverIO for R1/R2/R3. */
} AcousticRenderOutputs;

/** Versioned factory prevents mixing old material/output layouts before
 * the first sensor is created. Resolve this symbol before calling any API.
 * Zero-initialize all descriptors, set struct_size and api_version where present.
 * Input and output pointers are borrowed for the duration of their calls. */
int acoustic_create_scene_v2(int cuda_device_id, AcousticSceneHandle* out_scene);
int acoustic_destroy_scene(AcousticSceneHandle scene);
int acoustic_register_materials(AcousticSceneHandle scene, const AcousticMaterialDesc* mats, uint32_t count);
/** Upload tightly packed RGBA8; ID zero is reserved for no texture. */
int acoustic_upsert_texture(AcousticSceneHandle scene, uint32_t tex_id, uint32_t width, uint32_t height, uint32_t format, const uint8_t* rgba_data);

int acoustic_upsert_mesh(AcousticSceneHandle scene, const AcousticMeshDesc* mesh);
/** NULL transform selects identity; mesh_id must already exist. */
int acoustic_upsert_instance(AcousticSceneHandle scene, uint32_t instance_id, uint32_t mesh_id, uint32_t semantic_id, const float* transform_4x4);
int acoustic_update_instance_transforms(AcousticSceneHandle scene, const uint32_t* instance_ids, const float* transforms_4x4, uint32_t count);
int acoustic_update_deformable_vertices(AcousticSceneHandle scene, uint32_t mesh_id, const float* vertices_xyz, uint32_t num_vertices);
int acoustic_update_volume_clouds(AcousticSceneHandle scene, const AcousticVolumeCloudDesc* clouds, uint32_t count);
int acoustic_set_environment(AcousticSceneHandle scene, const AcousticSSPProfile* ssp, const AcousticWaterSurfaceDesc* water);

typedef struct AcousticAdvancedPhysicsConfig {
    uint32_t struct_size;
    float kaiser_beta; /* -1 derives beta from sidelobe dB, 0 rectangular */
    float wideband_sigma_m; /* profile compatibility only, unused by ELEMENT_HQ */
    float elem_gain_mismatch_std;
    float elem_phase_mismatch_rad;
    float phase_aberration_rad;
    float anisotropic_scatter_strength; /* profile compatibility only, unused by ELEMENT_HQ */
    float anisotropic_corr_scale_m; /* profile compatibility only, unused by ELEMENT_HQ */
    float specular_glint_softcap; /* profile compatibility only, unused by ELEMENT_HQ */
    float range_sidelobe_level;
    float pulse_length_m;
    float fractional_bandwidth;
    uint32_t num_subbands;
    float elem_crosstalk_coeff;
    float range_ring_decay_m; /* zero disables causal ringing */
    float range_ring_strength;
    float elevation_sidelobe_strength; /* 0: cosine taper, positive: subband sinc with scaled sidelobes */
    float ringdown_strength;
    float boresight_seam_gain;
    float boresight_seam_width_deg;
    float gain_assist_window_m; /* symmetric range half-width, metres */
    float gain_assist_strength; /* nonnegative; zero disables processing */
    float ambient_noise_pressure; /* RMS relative to source pressure, zero for anechoic fixtures */
    float noise_fir_tap; /* adjacent sample weight, unit-energy FIR, [0,1] */
} AcousticAdvancedPhysicsConfig;

/* Optional v2 extension. Keep all existing sizes and entry points. To opt in,
 * zero-initialize the enclosing struct, fill base, set base.struct_size to
 * sizeof(AcousticAdvancedAcquisitionConfig), and pass &base. A base-only
 * upload clears the extension. Omitted effects have a zero bypass. */
typedef struct AcousticLayerSpectrum {
    /* Elastic layers only. Zero grain_ratio selects the original spectrum.
     * Otherwise the median short length is corr_length_m / grain_ratio.
     * The two correlation ratios multiply corr_length_m in object space. */
    float grain_ratio;             /* [1,1024] */
    float short_correlation_ratio; /* [0.001,10] */
    float long_correlation_ratio;  /* [0.001,10] */
    float short_log2_sd;           /* resolved octaves RMS [0,3] */
    float long_log2_sd;            /* resolved octaves RMS [0,3] */
    float unresolved_log2_sd;      /* within-patch short octaves RMS [0,3] */
} AcousticLayerSpectrum;

typedef struct AcousticAcquisition {
    /* Pressure gain (clamp(r,start,end)/reference)^exponent at the
     * elements, before electronics. Nonzero exponent requires the three
     * ordered distances in [0.01,12000] m. */
    float tgc_exponent;             /* [0,2] */
    float tgc_start_m, tgc_reference_m, tgc_end_m;
    float elevation_height_m;       /* [1e-5,1] m, signed sinc Tx/Rx, requires elevation_sidelobe_strength=1 */
    float elevation_steering_rad;   /* Tx/Rx strip, +up in sensor frame, [-pi/2,pi/2], requires height */
    float delay_step_s;             /* DAS clock period [1e-10,1e-6] s */
    float delay_rms_ns;             /* 160-element fixed delay screen [0,100] ns */
    float delay_correlation_m;      /* screen correlation scale [1e-5,0.1] m */
    float iq_full_scale;            /* signed 16-bit complex beam, [1e-6,100] pressure */
    /* [1,1048576] fixed spatial samples per packet. With this option
     * a particle takes one size drawn by number from the full spectrum.
     * Zero keeps legacy summed marks and the surface-dependent budget. */
    uint32_t volume_samples_per_packet;
    AcousticLayerSpectrum layer;
    /* Optional damped transmit response, at the carrier. Causal history
     * starts empty at the first recorded gate. Applies only to physical
     * returns. Do not stack with legacy stochastic range ringing. */
    float resonance_fraction; /* pressure mix in [0,1], 0 bypass */
    float resonance_time_s;   /* e-folding time [1e-8,1e-3] s */
} AcousticAcquisition;

typedef struct AcousticAdvancedAcquisitionConfig {
    AcousticAdvancedPhysicsConfig base;
    AcousticAcquisition acquisition;
} AcousticAdvancedAcquisitionConfig;

int acoustic_set_advanced_physics(AcousticSensorHandle sensor, const AcousticAdvancedPhysicsConfig* cfg);

int acoustic_create_sensor(AcousticSceneHandle scene, const AcousticSonarConfig* cfg, AcousticSensorHandle* out_sensor);
int acoustic_update_sensor_config(AcousticSensorHandle sensor, const AcousticSonarConfig* cfg);
int acoustic_render_ping(AcousticSensorHandle sensor, const AcousticPoseMotion* pose, AcousticRenderOutputs* out_buffers);
int acoustic_destroy_sensor(AcousticSensorHandle sensor);

const char* acoustic_get_last_error(void);

#ifdef __cplusplus
}
#endif

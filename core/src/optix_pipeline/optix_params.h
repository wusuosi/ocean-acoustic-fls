#pragma once
#include "acoustic_c_api.h"
#include "truth.cuh"
#include "scattering14.h"
#include "surface.h"
#include "medium.h"

#include <optix.h>
#include <cuda_runtime.h>
#include <vector_types.h>
#include <stdint.h>

#ifndef ACOUSTIC_OCC_ELEV_BINS_DEFINED
#define ACOUSTIC_OCC_ELEV_BINS_DEFINED
static constexpr uint32_t ACOUSTIC_OCC_ELEV_BINS = 8u;
#endif

/**
 * @brief Acoustic material properties uploaded to device memory.
 */
struct DeviceAcousticMaterial {
    float    acoustic_impedance;
    float    specular_weight;
    float    diffuse_weight;
    float    roughness_rms_m;
    float    corr_length_m;
    float    transmission_loss;
    uint32_t flags;
    float longitudinal_speed_mps;
    uint32_t normal_tex_id = 0;
    uint32_t roughness_tex_id = 0;
    uint32_t impedance_tex_id = 0;
    AcousticStructure structure{};
    float lambert_mu = -1, lambert_power = 2;
    unsigned table_index = 0;
    AC_HD surface::Material material() const {
        return {{acoustic_impedance,longitudinal_speed_mps,structure},
            roughness_rms_m,corr_length_m,diffuse_weight,lambert_mu,lambert_power,transmission_loss};
    }
};

/**
 * @brief Per-mesh hitgroup SBT payload.
 */
struct HitGroupData {
    const float3*   vertices;
    const float3*   vertex_normals;
    const float2*   d_uv0;
    const float4*   d_tangents;
    const uint3*    indices;
    const uint32_t* tri_material_ids;
    uint32_t        semantic_id;
    uint32_t        instance_id;
};

static constexpr uint32_t MAX_SSP_SAMPLES = 64u;


/**
 * @brief OptiX launch parameters for one FLS ping.
 */
struct AcousticLaunchParams {
    AcousticAdvancedPhysicsConfig advanced;
    AcousticAcquisition acquisition;
    OptixTraversableHandle traversable;

    // Sensor pose & motion (sensor-to-world row-major 4x4)
    float  tx_to_world[16];
    float3 tx_pos;
    float  pad0;
    float3 linear_vel_mps;
    float  pad1;
    float3 angular_vel_radps;
    float  pad2;

    // Sonar geometry & waveform parameters
    float    center_freq_hz;
    float    sound_speed_mps;
    float    water_impedance;
    float    absorption_db_per_m; // One-way Francois-Garrison absorption
    float    azimuth_fov_rad;
    float    elevation_fov_rad;
    float    beam_width_rad;
    float    range_min_m;
    float    range_max_m;
    float    source_pressure_scale;
    uint32_t num_beams;
    uint32_t num_range_bins;
    uint32_t rays_per_beam;
    uint32_t max_bounces;
    uint32_t random_seed;
    uint32_t output_mask;
    float    pulse_length_m;      // Transmitted pulse spatial length for sub-bin envelope deposition

    // Sound speed profile (SSP) vs depth below water_surface_z_m
    uint32_t ssp_num_samples;
    float    water_surface_z_m;
    float    ssp_depths_m[MAX_SSP_SAMPLES];
    float    ssp_speeds_mps[MAX_SSP_SAMPLES];

    const cudaTextureObject_t* d_textures;
    uint32_t num_textures;

    // Scene materials
    const DeviceAcousticMaterial* materials;
    uint32_t                      num_materials;

    // Device output accumulators (row-major [num_range_bins, num_beams])
    float* beam_min_range; // [num_beams * ACOUSTIC_OCC_ELEV_BINS] elevation-binned nearest opaque range
    float*    gt_range_normal;       // [num_range_bins * num_beams * 4]
    uint32_t* gt_semantic_instance;  // [num_range_bins * num_beams * 2]
    uint64_t* gt_best_energy_key;    // [num_range_bins * num_beams] packed (energy_bits << 32) | tie
    truth::Record* candidates; // immutable first hits indexed by stable launch ID
    const surface::Table* tables;
    v14::Events events;
    medium::Field field;
    unsigned samples_per_packet;
};

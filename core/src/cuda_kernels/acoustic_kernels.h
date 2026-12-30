#include "acoustic_c_api.h"
#pragma once
#include "array_response.h"
#include "truth.cuh"
#include "scattering14.h"

#include <cuda_runtime.h>
#include <stdint.h>

#ifndef ACOUSTIC_OCC_ELEV_BINS_DEFINED
#define ACOUSTIC_OCC_ELEV_BINS_DEFINED
static constexpr uint32_t ACOUSTIC_OCC_ELEV_BINS = 8u;
#endif

struct KernelSignalParams {
    v14::Events events;
    float delay_ns, delay_corr, knee, am_pm, circuit_rms;
    uint32_t num_beams;
    AcousticAdvancedPhysicsConfig advanced;
    uint32_t num_range_bins;
    uint32_t cartesian_width;
    uint32_t cartesian_height;
    float    range_min_m;
    float    range_max_m;
    float    azimuth_fov_rad;
    float    elevation_fov_rad;
    float    beam_width_rad;
    float    pulse_length_m;
    float    sidelobe_level_db;
    float    center_freq_hz;
    float    absorption_db_per_m;
    float    turbidity_backscatter;
    float    sea_state;
    float    self_noise_level;
    float    ambient_scale;
    uint32_t noise_ping;
    uint32_t noise_seed;
    float* clean; // optional V14 paired capture: 8 component + 3 output planes
    float    gain_db;
    float    tvg_spread_factor;
    float    tvg_absorption_comp;
    float    dynamic_range_db;
    float    gamma;
    float    adc_saturation_level;
    AcousticAcquisition acquisition;
    float    source_pressure_scale;
    uint32_t random_seed;
    float    tx_to_world[16];
    float3   tx_pos;
    uint32_t fractional_delay;
};

cudaError_t launch_clear_sensor_buffers(
    uint32_t  num_beams,
    uint32_t  num_range_bins,
    float     range_max_m,
    float*    d_direct_re,
    float*    d_direct_im,
    float*    d_multipath_re,
    float*    d_multipath_im,
    float*    d_beam_min_range,
    float*    d_gt_range_normal,
    uint32_t* d_gt_semantic_instance,
    uint64_t* d_gt_best_energy_key,
    cudaStream_t stream);

cudaError_t launch_volume_reverb_and_noise_kernel(
    const KernelSignalParams& kp,
    const float*              d_beam_min_range,
    float*                    d_reverb_re,
    float*                    d_reverb_im,
    float*                    d_noise_re,
    float*                    d_noise_im,
    cudaStream_t              stream);

cudaError_t launch_gather_truth(unsigned count, const truth::Record* records,
    const uint64_t* keys, float* rn, uint32_t* labels, cudaStream_t stream, float* surface=nullptr);

cudaError_t launch_range_psf_4comp_kernel(
    const KernelSignalParams& kp,
    const float*              d_direct_in_re,
    const float*              d_direct_in_im,
    const float*              d_mp_in_re,
    const float*              d_mp_in_im,
    const float*              d_reverb_in_re,
    const float*              d_reverb_in_im,
    const float*              d_noise_in_re,
    const float*              d_noise_in_im,
    float*                    d_direct_out_re,
    float*                    d_direct_out_im,
    float*                    d_mp_out_re,
    float*                    d_mp_out_im,
    float*                    d_reverb_out_re,
    float*                    d_reverb_out_im,
    float*                    d_noise_out_re,
    float*                    d_noise_out_im,
    cudaStream_t              stream);

cudaError_t launch_element_beamformer_hq(
    const KernelSignalParams& kp,
    const ArrayResponse&     receiver,
    uint32_t                  num_elements,
    float                     sound_speed_mps,
    const float*              d_direct_in_re,
    const float*              d_direct_in_im,
    const float*              d_mp_in_re,
    const float*              d_mp_in_im,
    const float*              d_reverb_in_re,
    const float*              d_reverb_in_im,
    const float*              d_noise_in_re,
    const float*              d_noise_in_im,
    float*                    d_ch_d_re,
    float*                    d_ch_d_im,
    float*                    d_ch_m_re,
    float*                    d_ch_m_im,
    float*                    d_ch_v_re,
    float*                    d_ch_v_im,
    float*                    d_ch_n_re,
    float*                    d_ch_n_im,
    float*                    d_ch_total_re,
    float*                    d_ch_total_im,
    float*                    d_direct_out_re,
    float*                    d_direct_out_im,
    float*                    d_mp_out_re,
    float*                    d_mp_out_im,
    float*                    d_reverb_out_re,
    float*                    d_reverb_out_im,
    float*                    d_noise_out_re,
    float*                    d_noise_out_im,
    cudaStream_t              stream);

cudaError_t launch_signal_chain_fused_kernel(
    const KernelSignalParams& kp,
    const float*              d_direct_re,
    const float*              d_direct_im,
    const float*              d_mp_re,
    const float*              d_mp_im,
    const float*              d_reverb_re,
    const float*              d_reverb_im,
    const float*              d_noise_re,
    const float*              d_noise_im,
    float*                    d_polar_intensity,
    float*                    d_total_iq_re,
    float*                    d_total_iq_im,
    float*                    d_decomp_direct,
    float*                    d_decomp_multipath,
    float*                    d_decomp_reverb,
    float*                    d_decomp_noise,
    cudaStream_t              stream);

cudaError_t launch_cartesian_fan_kernel(
    const KernelSignalParams& kp,
    const float*              d_polar_intensity,
    uint8_t*                  d_cartesian_rgba,
    cudaStream_t              stream);

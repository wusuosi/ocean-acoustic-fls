#include "acoustic_kernels.h"
#include "acoustics_math.h"

#include <math.h>
#include <stdio.h>

using namespace acoustic_math;

namespace {

__global__ void clear_buffers_kernel(
    uint32_t  num_elements,
    uint32_t  num_occ_bins,
    float     init_range,
    float*    direct_re,
    float*    direct_im,
    float*    multipath_re,
    float*    multipath_im,
    float*    beam_min_range,
    float*    gt_range_normal,
    uint32_t* gt_semantic_instance,
    uint64_t* gt_best_energy_key)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_occ_bins) {
        beam_min_range[idx] = init_range;
    }
    if (idx < num_elements) {
        direct_re[idx] = 0.0f;
        direct_im[idx] = 0.0f;
        multipath_re[idx] = 0.0f;
        multipath_im[idx] = 0.0f;
        if (gt_best_energy_key) gt_best_energy_key[idx] = 0ull;
        if (gt_range_normal) {
            gt_range_normal[idx * 4u + 0u] = 0.0f;
            gt_range_normal[idx * 4u + 1u] = 0.0f;
            gt_range_normal[idx * 4u + 2u] = 0.0f;
            gt_range_normal[idx * 4u + 3u] = 0.0f;
        }
        if (gt_semantic_instance) {
            gt_semantic_instance[idx * 2u + 0u] = 0u;
            gt_semantic_instance[idx * 2u + 1u] = 0u;
        }
    }
}

/**
 * @brief Generates pre-beamformer complex volume reverb (legacy background + ringdown)
 * AND pre-beamformer receiver noise (sea-state-scaled complex Gaussian background + platform radial streaks seam).
 */
__global__ void volume_reverb_and_noise_kernel(
    KernelSignalParams       kp,
    const float*             beam_min_range,
    float*                   reverb_re,
    float*                   reverb_im,
    float*                   noise_re,
    float*                   noise_im)
{
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (b >= kp.num_beams || r >= kp.num_range_bins) return;

    float dr = (kp.range_max_m - kp.range_min_m) / static_cast<float>(kp.num_range_bins);
    float range_m = kp.range_min_m + (static_cast<float>(r) + 0.5f) * dr;
    uint32_t occ_base = b * ACOUSTIC_OCC_ELEV_BINS;
    uint32_t open_bins = 0u;
    for (uint32_t eb = 0u; eb < ACOUSTIC_OCC_ELEV_BINS; ++eb) {
        if (range_m <= beam_min_range[occ_base + eb] + 0.04f) ++open_bins;
    }
    float open_fraction = static_cast<float>(open_bins) / static_cast<float>(ACOUSTIC_OCC_ELEV_BINS);
    uint32_t flat_idx = r * kp.num_beams + b;

    // -------------------------------------------------------------------------
    // 1. Compatibility background (occluded behind opaque targets)
    // -------------------------------------------------------------------------
    float d_az = kp.azimuth_fov_rad / static_cast<float>(kp.num_beams);
    if (open_bins == 0u) {
        reverb_re[flat_idx] = 0.0f;
        reverb_im[flat_idx] = 0.0f;
    } else {
        float r_eff = fmaxf(0.20f, range_m);
        float two_way_len = 2.0f * range_m;
        float atten = powf(10.0f, -0.05f * kp.absorption_db_per_m * two_way_len);

        float vol_factor = sqrtf(fmaxf(1e-6f, r_eff * r_eff * kp.elevation_fov_rad * d_az * dr));
        float global_amp = sqrtf(open_fraction) * kp.source_pressure_scale * kp.turbidity_backscatter * 0.65f * vol_factor * (1.0f / (r_eff * r_eff)) * atten;

        float ringdown_amp = 0.0f;
        if (kp.advanced.ringdown_strength > 0.0f && range_m < 0.42f) {
            float d_ring = fmaxf(0.0f, range_m - kp.range_min_m);
            ringdown_amp = kp.source_pressure_scale * kp.advanced.ringdown_strength * expf(-d_ring * 15.0f);
        }

        uint32_t rng_v[4];
        philox4x32_10(b, r, kp.random_seed ^ 0x9F1C3A7Bu, 0x3311AA55u, 0x9E3779B9u, 0xBB67AE85u, rng_v);
        float u1 = fmaxf(1e-6f, u32_to_unit_float(rng_v[0]));
        float u2 = u32_to_unit_float(rng_v[1]);
        float g_mag = sqrtf(-2.0f * logf(u1)) * 0.70710678f;
        float g_ang = kTwoPi * u2;

        float total_amp = global_amp + ringdown_amp;
        reverb_re[flat_idx] = total_amp * g_mag * cosf(g_ang);
        reverb_im[flat_idx] = total_amp * g_mag * sinf(g_ang);
    }

    // -------------------------------------------------------------------------
    // 2. Pre-Beamformer Receiver Noise (sea-state-scaled complex Gaussian background + self-noise streaks)
    // -------------------------------------------------------------------------
    float ambient_rms = kp.advanced.ambient_noise_pressure * kp.source_pressure_scale * (1.0f + 0.40f * kp.sea_state);

    uint32_t rng_n[4];
    philox4x32_10(b, r, kp.noise_seed ^ 0xA2B4C6D8u, 0x77331199u, 0x9E3779B9u, 0xBB67AE85u, rng_n);
    float u1n = fmaxf(1e-6f, u32_to_unit_float(rng_n[0]));
    float u2n = u32_to_unit_float(rng_n[1]);
    float n_mag = sqrtf(-2.0f * logf(u1n)) * 0.70710678f * ambient_rms;
    float n_ang = kTwoPi * u2n;
    float n_re = n_mag * cosf(n_ang);
    float n_im = n_mag * sinf(n_ang);

    // The platform reference remains the unscaled frozen pressure.
    if (kp.ambient_scale != 1.f) {
        n_re *= kp.ambient_scale;
        n_im *= kp.ambient_scale;
    }

    if (kp.self_noise_level > 0.0f) {
        // Subtle radial streak noise across beams
        uint32_t rng_az[4];
        philox4x32_10(b, kp.noise_seed ^ 0x55AA55AAu, 0u, 0u, 0x9E3779B9u, 0xBB67AE85u, rng_az);
        float streak = 0.25f + 0.75f * u32_to_unit_float(rng_az[0]);
        float streak_amp = ambient_rms * kp.self_noise_level * 1.4f * streak;

        if (kp.advanced.boresight_seam_gain > 0.0f && kp.advanced.boresight_seam_width_deg > 0.0f) {
            float az = .5f * kp.azimuth_fov_rad - (float(b)+.5f)*d_az;
            float normalized_az = az * (180.0f / kPi) / kp.advanced.boresight_seam_width_deg;
            streak_amp += ambient_rms * kp.self_noise_level * kp.advanced.boresight_seam_gain
                        * expf(-0.5f * normalized_az * normalized_az);
        }

        float ph = kTwoPi * u32_to_unit_float(rng_n[2]);
        n_re += streak_amp * cosf(ph);
        n_im += streak_amp * sinf(ph);
    }

    noise_re[flat_idx] = n_re;
    noise_im[flat_idx] = n_im;
}

/**
 * @brief 1D Range PSF complex convolution over all 4 components simultaneously.
 */
constexpr int RANGE_TILE_X = 16;
constexpr int RANGE_TILE_Y = 64;
constexpr int MAX_RANGE_HALO = 16;

__global__ void range_psf_4comp_kernel(
    uint32_t     num_beams,
    uint32_t     num_range_bins,
    float        dr_m,
    float        pulse_length_m,
    float        range_sidelobe_level,
    float ring_decay, float ring_strength, bool fractional_delay,
    const float* in_d_re, const float* in_d_im,
    const float* in_m_re, const float* in_m_im,
    const float* in_v_re, const float* in_v_im,
    const float* in_n_re, const float* in_n_im,
    float*       out_d_re, float* out_d_im,
    float*       out_m_re, float* out_m_im,
    float*       out_v_re, float* out_v_im,
    float*       out_n_re, float* out_n_im)
{
    __shared__ float2 s_d[RANGE_TILE_Y + 2 * MAX_RANGE_HALO][RANGE_TILE_X];
    __shared__ float2 s_m[RANGE_TILE_Y + 2 * MAX_RANGE_HALO][RANGE_TILE_X];
    __shared__ float2 s_v[RANGE_TILE_Y + 2 * MAX_RANGE_HALO][RANGE_TILE_X];
    __shared__ float2 s_n[RANGE_TILE_Y + 2 * MAX_RANGE_HALO][RANGE_TILE_X];

    uint32_t bx = blockIdx.x * RANGE_TILE_X + threadIdx.x;
    int32_t  by_base = static_cast<int32_t>(blockIdx.y * RANGE_TILE_Y);
    int32_t  by = by_base + static_cast<int32_t>(threadIdx.y);

    // P1 rays already include the pulse. Keep RC2 shaping for stochastic inputs.
    // A = exp(-r^2/(2*sigma_m^2)), hence |A|^2 has FWHM
    // pulse_length_m = 2*sqrt(ln(2))*sigma_m. No sampling-width floor.
    // A nonpositive/invalid width becomes a discrete impulse without division by zero.
    float sigma_bins = (isfinite(pulse_length_m) && pulse_length_m > 0.0f &&
                        isfinite(dr_m) && dr_m > 0.0f)
        ? (pulse_length_m / dr_m) / (2.0f * sqrtf(logf(2.0f))) : 0.0f;
    int halo = min(MAX_RANGE_HALO, max(2, static_cast<int>(ceilf(fminf(static_cast<float>(MAX_RANGE_HALO), 3.0f * sigma_bins)))));

    for (int row_s = static_cast<int>(threadIdx.y); row_s < RANGE_TILE_Y + 2 * halo; row_s += RANGE_TILE_Y) {
        int g_r = by_base + row_s - halo;
        float2 dv = make_float2(0, 0), mv = make_float2(0, 0), vv = make_float2(0, 0), nv = make_float2(0, 0);
        if (bx < num_beams && g_r >= 0 && g_r < static_cast<int>(num_range_bins)) {
            uint32_t idx = static_cast<uint32_t>(g_r) * num_beams + bx;
            dv = make_float2(in_d_re[idx], in_d_im[idx]);
            mv = make_float2(in_m_re[idx], in_m_im[idx]);
            vv = make_float2(in_v_re[idx], in_v_im[idx]);
            nv = make_float2(in_n_re[idx], in_n_im[idx]);
        }
        s_d[row_s][threadIdx.x] = dv;
        s_m[row_s][threadIdx.x] = mv;
        s_v[row_s][threadIdx.x] = vv;
        s_n[row_s][threadIdx.x] = nv;
    }
    __syncthreads();

    if (bx >= num_beams || by >= static_cast<int32_t>(num_range_bins)) return;

    float2 ad = make_float2(0, 0), am = make_float2(0, 0), av = make_float2(0, 0), an = make_float2(0, 0);
    float w2_sum = 0.0f;
    float w1_sum = 0.0f;
    int center_s = static_cast<int>(threadIdx.y) + halo;

    for (int k = -halo; k <= halo; ++k) {
        float x = sigma_bins > 0.0f ? static_cast<float>(k) / sigma_bins : 0.0f;
        float w = expf(-0.5f * x * x) + range_sidelobe_level * cosf(3.14159265f*x) * expf(-0.125f*x*x);
        if (!(sigma_bins > 0.0f)) w = k == 0 ? 1.0f : 0.0f;
        ad.x += w * s_d[center_s + k][threadIdx.x].x; ad.y += w * s_d[center_s + k][threadIdx.x].y;
        am.x += w * s_m[center_s + k][threadIdx.x].x; am.y += w * s_m[center_s + k][threadIdx.x].y;
        av.x += w * s_v[center_s + k][threadIdx.x].x; av.y += w * s_v[center_s + k][threadIdx.x].y;
        an.x += w * s_n[center_s + k][threadIdx.x].x; an.y += w * s_n[center_s + k][threadIdx.x].y;
        w1_sum += w;
        w2_sum += w * w;
    }

    // Causal stochastic impulse response. Unit expected energy for uncorrelated IQ;
    // noise is receiver noise and is deliberately not structurally re-radiated.
    if (ring_strength>0.f && ring_decay>1e-4f) {
        float energy=1.f;
        int tail=min(static_cast<int>(num_range_bins)-1, static_cast<int>(ceilf(3.5f*ring_decay/dr_m)));
        for(int k=1;k<=tail;++k) {
            float w=ring_strength*expf(-k*dr_m/ring_decay);
            energy+=w*w;
            if(by<k) continue;
            unsigned h=(bx+1u)*747796405u ^ static_cast<unsigned>(by-k+1)*2891336453u ^ static_cast<unsigned>(k)*277803737u;
            h=(h^(h>>16))*2246822519u; h^=h>>13;
            float phase=6.28318530718f*(static_cast<float>(h>>8)/16777216.f);
            float cr=w*cosf(phase), ci=w*sinf(phase);
            unsigned idx=static_cast<unsigned>(by-k)*num_beams+bx;
            ad.x += (cr*in_d_re[idx]-ci*in_d_im[idx])*w1_sum; ad.y += (cr*in_d_im[idx]+ci*in_d_re[idx])*w1_sum;
            am.x += (cr*in_m_re[idx]-ci*in_m_im[idx])*w1_sum; am.y += (cr*in_m_im[idx]+ci*in_m_re[idx])*w1_sum;
            av.x += (cr*in_v_re[idx]-ci*in_v_im[idx])*sqrtf(w2_sum); av.y += (cr*in_v_im[idx]+ci*in_v_re[idx])*sqrtf(w2_sum);
        }
        float norm=rsqrtf(energy);
        ad.x*=norm; ad.y*=norm; am.x*=norm; am.y*=norm; av.x*=norm; av.y*=norm;
    }

    // The signed sum preserves constant interior pressure. L2 scales noise and reverb.
    float inv_sum = 1.0f / fmaxf(1e-6f, w1_sum);
    float inv_l2 = 1.0f / sqrtf(fmaxf(1e-6f, w2_sum));
    uint32_t out_idx = static_cast<uint32_t>(by) * num_beams + bx;
    if (fractional_delay) {
        out_d_re[out_idx] = in_d_re[out_idx]; out_d_im[out_idx] = in_d_im[out_idx];
        out_m_re[out_idx] = in_m_re[out_idx]; out_m_im[out_idx] = in_m_im[out_idx];
    } else {
        out_d_re[out_idx] = ad.x * inv_sum; out_d_im[out_idx] = ad.y * inv_sum;
        out_m_re[out_idx] = am.x * inv_sum; out_m_im[out_idx] = am.y * inv_sum;
    }
    out_v_re[out_idx] = av.x * inv_l2; out_v_im[out_idx] = av.y * inv_l2;
    out_n_re[out_idx] = an.x * inv_l2; out_n_im[out_idx] = an.y * inv_l2;
}

__device__ __forceinline__ float apply_tvg_saturation_log(
    float mag, float tvg_gain, float sat_level, float gain_db, float dyn_range_db, float gamma, float ref_floor)
{
    float v = mag * tvg_gain;
    if (sat_level > 0.0f) {
        v = sat_level * tanhf(v / sat_level);
    }
    float db = 20.0f * log10f(fmaxf(v, 1e-12f) / fmaxf(1e-12f, ref_floor)) + gain_db;
    float norm = fminf(1.0f, fmaxf(0.0f, db / fmaxf(1.0f, dyn_range_db)));
    // Gentle receiver shoulder preserves weak echoes.
    norm -= 0.10f * powf(fmaxf(0.0f, (norm - 0.6f) / 0.4f), 2.0f);
    return (gamma != 1.0f) ? powf(norm, gamma) : norm;
}

/**
 * @brief Single-pass fused receiver signal chain after 2D bandlimited beamformer PSF.
 */
__global__ void signal_chain_fused_kernel(
    KernelSignalParams kp,
    const float*       direct_re,
    const float*       direct_im,
    const float*       mp_re,
    const float*       mp_im,
    const float*       reverb_re,
    const float*       reverb_im,
    const float*       noise_re,
    const float*       noise_im,
    float*             polar_intensity,
    float*             total_iq_re,
    float*             total_iq_im,
    float*             decomp_direct,
    float*             decomp_multipath,
    float*             decomp_reverb,
    float*             decomp_noise)
{
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (b >= kp.num_beams || r >= kp.num_range_bins) return;

    uint32_t idx = r * kp.num_beams + b;
    float dr = (kp.range_max_m - kp.range_min_m) / static_cast<float>(kp.num_range_bins);
    float range_m = kp.range_min_m + (static_cast<float>(r) + 0.5f) * dr;

    float d_re = direct_re[idx], d_im = direct_im[idx];
    float m_re = mp_re[idx],     m_im = mp_im[idx];
    float v_re = reverb_re[idx], v_im = reverb_im[idx];
    float n_re = noise_re[idx],  n_im = noise_im[idx];

    float tot_re = d_re + m_re + v_re + n_re;
    float tot_im = d_im + m_im + v_im + n_im;

    // Finite word length at the beam output. Apply once to the coherent
    // sum in each branch, upstream of the side chain and both detectors.
    // Component planes retain their pre-quantization pressure convention.
    if (kp.acquisition.iq_full_scale>0.f) {
        float q=kp.acquisition.iq_full_scale*(1.f/32768.f);
        tot_re=q*fminf(32767.f,fmaxf(-32768.f,nearbyintf(tot_re/q)));
        tot_im=q*fminf(32767.f,fmaxf(-32768.f,nearbyintf(tot_im/q)));
    }
    if (total_iq_re) total_iq_re[idx] = tot_re;
    if (total_iq_im) total_iq_im[idx] = tot_im;

    // Real Oculus TVG: gentle spreading curve + soft-clamped absorption compensation
    // Keeps near-field dark (~0.03-0.06) and far-field noise textured (~0.16-0.30) like real captures
    float r_ref = fmaxf(0.35f, range_m);
    float tvg_spread = powf(r_ref, kp.tvg_spread_factor);
    float abs_comp_db = fminf(18.0f, kp.absorption_db_per_m * kp.tvg_absorption_comp * (2.0f * range_m));
    float tvg_abs = powf(10.0f, 0.05f * abs_comp_db);
    float tvg = tvg_spread * tvg_abs;

    // Transmit-pulse near-field blanking transition (real M1200d blind zone):
    // smooth ramp over the first ~12 cm past range_min instead of a hard bright edge.
    float near_gate_t = fminf(1.0f, fmaxf(0.0f, (range_m - kp.range_min_m) / 0.12f));
    float near_gate = near_gate_t * near_gate_t * (3.0f - 2.0f * near_gate_t);

    float ref_floor = 8.5e-5f * kp.source_pressure_scale;
    float e_tot = hypotf(tot_re, tot_im) * near_gate;

    if (polar_intensity) {
        polar_intensity[idx] = apply_tvg_saturation_log(
            e_tot, tvg, kp.adc_saturation_level, kp.gain_db, kp.dynamic_range_db, kp.gamma, ref_floor);
    }
    if (decomp_direct) {
        decomp_direct[idx] = apply_tvg_saturation_log(
            hypotf(d_re, d_im) * near_gate, tvg, kp.adc_saturation_level, kp.gain_db, kp.dynamic_range_db, kp.gamma, ref_floor);
    }
    if (decomp_multipath) {
        decomp_multipath[idx] = apply_tvg_saturation_log(
            hypotf(m_re, m_im) * near_gate, tvg, kp.adc_saturation_level, kp.gain_db, kp.dynamic_range_db, kp.gamma, ref_floor);
    }
    if (decomp_reverb) {
        decomp_reverb[idx] = apply_tvg_saturation_log(
            hypotf(v_re, v_im) * near_gate, tvg, kp.adc_saturation_level, kp.gain_db, kp.dynamic_range_db, kp.gamma, ref_floor);
    }
    if (decomp_noise) {
        decomp_noise[idx] = apply_tvg_saturation_log(
            hypotf(n_re, n_im) * near_gate, tvg, kp.adc_saturation_level, kp.gain_db, kp.dynamic_range_db, kp.gamma, ref_floor);
    }
}


// Snapshot row means before any in-place intensity updates.
__global__ void gain_assist_energy(const float* image, float* energy, uint32_t rows, uint32_t beams) {
    unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float sum = 0;
    for (unsigned b = 0; b < beams; ++b) sum += image[r * beams + b];
    energy[r] = sum / beams;
}

__global__ void gain_assist_apply(float* image, const float* energy,
                                 uint32_t rows, uint32_t beams, int radius, float alpha) {
    unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float reference = 0, local = 0;
    for (unsigned j = 0; j < rows; ++j) reference += energy[j];
    // Reflect at boundaries to preserve the symmetric, zero-phase kernel.
    radius = min(radius, static_cast<int>(rows) - 1);
    for (int d = -radius; d <= radius; ++d) {
        int j = static_cast<int>(r) + d;
        if (j < 0) j = -j - 1;
        if (j >= static_cast<int>(rows)) j = 2 * rows - j - 1;
        local += energy[j];
    }
    local /= 2 * radius + 1;
    reference = fmaxf(reference / rows, 1e-12f);
    float divisor = 1 + alpha * local / reference;
    for (unsigned b = 0; b < beams; ++b) {
        unsigned i = r * beams + b;
        image[i] = fminf(1, fmaxf(0, image[i] / divisor));
    }
}

[[maybe_unused]] __device__ __forceinline__ uchar4 oculus_inferno_colormap(float v) {
    v = fminf(1.0f, fmaxf(0.0f, v));
    // Matches Oculus ViewPoint / ROS DeeperSense purple-magenta-amber-gold aesthetic
    // 0.00 -> deep black, 0.20 -> dark indigo/purple, 0.50 -> magenta/crimson, 0.80 -> amber/orange, 1.0 -> bright yellow-white
    float r, g, b;
    if (v < 0.25f) {
        float t = v / 0.25f;
        r = 0.26f * t;
        g = 0.03f * t;
        b = 0.42f * t;
    } else if (v < 0.55f) {
        float t = (v - 0.25f) / 0.30f;
        r = 0.26f + 0.54f * t;
        g = 0.03f + 0.16f * t;
        b = 0.42f - 0.04f * t;
    } else if (v < 0.82f) {
        float t = (v - 0.55f) / 0.27f;
        r = 0.80f + 0.18f * t;
        g = 0.19f + 0.45f * t;
        b = 0.38f - 0.28f * t;
    } else {
        float t = (v - 0.82f) / 0.18f;
        r = 0.98f + 0.02f * t;
        g = 0.64f + 0.34f * t;
        b = 0.10f + 0.72f * t;
    }
    return make_uchar4(
        static_cast<uint8_t>(fminf(1.0f, r) * 255.0f + 0.5f),
        static_cast<uint8_t>(fminf(1.0f, g) * 255.0f + 0.5f),
        static_cast<uint8_t>(fminf(1.0f, b) * 255.0f + 0.5f),
        255u
    );
}

/**
 * @brief Authentic Oculus ViewPoint "Copper" sonar LUT:
 * black -> deep bronze -> copper -> bright orange -> pale gold-white.
 * Default display palette for M1200d-style fan imagery.
 */
__device__ __forceinline__ uchar4 oculus_copper_colormap(float v) {
    v = fminf(1.0f, fmaxf(0.0f, v));
    float r, g, b;
    if (v < 0.22f) {
        float t = v / 0.22f;
        r = 0.18f * t; g = 0.09f * t; b = 0.04f * t;
    } else if (v < 0.52f) {
        float t = (v - 0.22f) / 0.30f;
        r = 0.18f + 0.50f * t; g = 0.09f + 0.26f * t; b = 0.04f + 0.08f * t;
    } else if (v < 0.82f) {
        float t = (v - 0.52f) / 0.30f;
        r = 0.68f + 0.30f * t; g = 0.35f + 0.37f * t; b = 0.12f + 0.20f * t;
    } else {
        float t = (v - 0.82f) / 0.18f;
        r = 0.98f + 0.02f * t; g = 0.72f + 0.26f * t; b = 0.32f + 0.58f * t;
    }
    return make_uchar4(
        static_cast<uint8_t>(fminf(1.0f, r) * 255.0f + 0.5f),
        static_cast<uint8_t>(fminf(1.0f, g) * 255.0f + 0.5f),
        static_cast<uint8_t>(fminf(1.0f, b) * 255.0f + 0.5f),
        255u
    );
}

__global__ void cartesian_fan_kernel(
    KernelSignalParams kp,
    const float*       polar_intensity,
    uint8_t*           cartesian_rgba)
{
    uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= kp.cartesian_width || py >= kp.cartesian_height) return;

    uint32_t out_idx = (py * kp.cartesian_width + px) * 4u;

    float half_hfov = 0.5f * kp.azimuth_fov_rad;
    float sin_half = sinf(fminf(0.5f * kPi, half_hfov));
    float max_x_span = fmaxf(0.5f, 2.0f * kp.range_max_m * sin_half);

    float scale_x = static_cast<float>(kp.cartesian_width - 16) / max_x_span;
    float scale_y = static_cast<float>(kp.cartesian_height - 16) / fmaxf(0.5f, kp.range_max_m);
    float px_per_m = fminf(scale_x, scale_y);

    float origin_px_x = 0.5f * static_cast<float>(kp.cartesian_width);
    float origin_px_y = static_cast<float>(kp.cartesian_height) - 8.0f;

    float fwd_m  = (origin_px_y - static_cast<float>(py)) / px_per_m;
    float left_m = (origin_px_x - static_cast<float>(px)) / px_per_m;

    float range_m = hypotf(fwd_m, left_m);
    float az_rad  = atan2f(left_m, fwd_m);

    if (fwd_m <= 0.0f || range_m < kp.range_min_m || range_m >= kp.range_max_m || fabsf(az_rad) > half_hfov) {
        cartesian_rgba[out_idx + 0] = 0u;
        cartesian_rgba[out_idx + 1] = 0u;
        cartesian_rgba[out_idx + 2] = 0u;
        cartesian_rgba[out_idx + 3] = 255u;
        return;
    }

    float r_f = ((range_m - kp.range_min_m) / fmaxf(1e-4f, kp.range_max_m - kp.range_min_m))
                * static_cast<float>(kp.num_range_bins) - 0.5f;
    float b_f = ((half_hfov - az_rad) / fmaxf(1e-5f, kp.azimuth_fov_rad))
                * static_cast<float>(kp.num_beams) - 0.5f;

    int r0 = max(0, min(static_cast<int>(kp.num_range_bins) - 1, static_cast<int>(floorf(r_f))));
    int r1 = min(static_cast<int>(kp.num_range_bins) - 1, r0 + 1);
    int b0 = max(0, min(static_cast<int>(kp.num_beams) - 1, static_cast<int>(floorf(b_f))));
    int b1 = min(static_cast<int>(kp.num_beams) - 1, b0 + 1);

    float tr = fminf(1.0f, fmaxf(0.0f, r_f - static_cast<float>(r0)));
    float tb = fminf(1.0f, fmaxf(0.0f, b_f - static_cast<float>(b0)));

    float v00 = polar_intensity[r0 * kp.num_beams + b0];
    float v01 = polar_intensity[r0 * kp.num_beams + b1];
    float v10 = polar_intensity[r1 * kp.num_beams + b0];
    float v11 = polar_intensity[r1 * kp.num_beams + b1];

    float val = (1.0f - tr) * ((1.0f - tb) * v00 + tb * v01)
              + tr          * ((1.0f - tb) * v10 + tb * v11);

    uchar4 rgba = oculus_copper_colormap(val);
    cartesian_rgba[out_idx + 0] = rgba.x;
    cartesian_rgba[out_idx + 1] = rgba.y;
    cartesian_rgba[out_idx + 2] = rgba.z;
    cartesian_rgba[out_idx + 3] = rgba.w;
}

} // namespace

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
    cudaStream_t stream)
{
    uint32_t total = num_beams * num_range_bins;
    uint32_t total_occ = num_beams * ACOUSTIC_OCC_ELEV_BINS;
    uint32_t n = (total > total_occ) ? total : total_occ;
    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);
    clear_buffers_kernel<<<grid, block, 0, stream>>>(
        total, total_occ, range_max_m * 1.35f,
        d_direct_re, d_direct_im, d_multipath_re, d_multipath_im,
        d_beam_min_range, d_gt_range_normal, d_gt_semantic_instance, d_gt_best_energy_key
    );
    return cudaGetLastError();
}

cudaError_t launch_volume_reverb_and_noise_kernel(
    const KernelSignalParams& kp,
    const float*              d_beam_min_range,
    float*                    d_reverb_re,
    float*                    d_reverb_im,
    float*                    d_noise_re,
    float*                    d_noise_im,
    cudaStream_t              stream)
{
    dim3 block(16, 16);
    dim3 grid((kp.num_beams + block.x - 1) / block.x,
              (kp.num_range_bins + block.y - 1) / block.y);
    volume_reverb_and_noise_kernel<<<grid, block, 0, stream>>>(
        kp, d_beam_min_range,
        d_reverb_re, d_reverb_im, d_noise_re, d_noise_im);
    return cudaGetLastError();
}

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
    cudaStream_t              stream)
{
    float dr = (kp.range_max_m - kp.range_min_m) / static_cast<float>(kp.num_range_bins);
    dim3 r_block(RANGE_TILE_X, RANGE_TILE_Y);
    dim3 r_grid((kp.num_beams + RANGE_TILE_X - 1) / RANGE_TILE_X,
                (kp.num_range_bins + RANGE_TILE_Y - 1) / RANGE_TILE_Y);
    range_psf_4comp_kernel<<<r_grid, r_block, 0, stream>>>(
        kp.num_beams, kp.num_range_bins, dr, kp.pulse_length_m, kp.advanced.range_sidelobe_level, kp.advanced.range_ring_decay_m, kp.advanced.range_ring_strength, kp.fractional_delay,
        d_direct_in_re, d_direct_in_im, d_mp_in_re, d_mp_in_im,
        d_reverb_in_re, d_reverb_in_im, d_noise_in_re, d_noise_in_im,
        d_direct_out_re, d_direct_out_im, d_mp_out_re, d_mp_out_im,
        d_reverb_out_re, d_reverb_out_im, d_noise_out_re, d_noise_out_im
    );
    return cudaGetLastError();
}

static __global__ void gather_truth(unsigned count, const truth::Record* records,
    const uint64_t* keys, float* rn, uint32_t* labels, float* surface) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) truth::gather(records,keys[i],i,rn,labels,surface);
}

cudaError_t launch_gather_truth(unsigned count, const truth::Record* records,
    const uint64_t* keys, float* rn, uint32_t* labels, cudaStream_t stream, float* surface) {
    gather_truth<<<(count+255)/256,256,0,stream>>>(count,records,keys,rn,labels,surface);
    return cudaGetLastError();
}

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
    cudaStream_t              stream)
{
    dim3 block(16, 16);
    dim3 grid((kp.num_beams + block.x - 1) / block.x,
              (kp.num_range_bins + block.y - 1) / block.y);
    signal_chain_fused_kernel<<<grid, block, 0, stream>>>(
        kp, d_direct_re, d_direct_im, d_mp_re, d_mp_im,
        d_reverb_re, d_reverb_im, d_noise_re, d_noise_im,
        d_polar_intensity, d_total_iq_re, d_total_iq_im,
        d_decomp_direct, d_decomp_multipath, d_decomp_reverb, d_decomp_noise
    );
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess || !d_polar_intensity || kp.advanced.gain_assist_strength <= 0) return error;
    float* energy = nullptr;
    error = cudaMallocAsync(reinterpret_cast<void**>(&energy), kp.num_range_bins * sizeof(float), stream);
    if (error != cudaSuccess) return error;
    unsigned threads = 128;
    unsigned blocks = (kp.num_range_bins + threads - 1) / threads;
    gain_assist_energy<<<blocks, threads, 0, stream>>>(d_polar_intensity, energy, kp.num_range_bins, kp.num_beams);
    error = cudaGetLastError();
    if (error == cudaSuccess) {
        float dr = (kp.range_max_m - kp.range_min_m) / kp.num_range_bins;
        int radius = static_cast<int>(ceilf(kp.advanced.gain_assist_window_m / dr));
        gain_assist_apply<<<blocks, threads, 0, stream>>>(d_polar_intensity, energy, kp.num_range_bins, kp.num_beams, radius, kp.advanced.gain_assist_strength);
        error = cudaGetLastError();
    }
    cudaError_t cleanup = cudaFreeAsync(energy, stream);
    return error == cudaSuccess ? cleanup : error;
}

cudaError_t launch_cartesian_fan_kernel(
    const KernelSignalParams& kp,
    const float*              d_polar_intensity,
    uint8_t*                  d_cartesian_rgba,
    cudaStream_t              stream)
{
    dim3 block(16, 16);
    dim3 grid((kp.cartesian_width + block.x - 1) / block.x,
              (kp.cartesian_height + block.y - 1) / block.y);
    cartesian_fan_kernel<<<grid, block, 0, stream>>>(kp, d_polar_intensity, d_cartesian_rgba);
    return cudaGetLastError();
}

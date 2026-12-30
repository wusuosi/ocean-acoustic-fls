#include "acoustic_c_api.h"
#include <vector>
#include "optix_scene.h"
#include "optix_params.h"
#include "acoustic_kernels.h"
#include "receiver.h"
#include "acoustics_math.h"
#include "propagation.h"

#include <optix_stubs.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>

namespace {

std::mutex  g_err_mutex;
std::string g_last_error;

void set_last_error(const std::string& msg) {
    std::lock_guard<std::mutex> lk(g_err_mutex);
    g_last_error = msg;
}

bool valid_acquisition(const AcousticAcquisition& a, unsigned elements,
                       const AcousticAdvancedPhysicsConfig& base) {
    const auto in=[](float x, float lo, float hi) { return x>=lo && x<=hi; };
    const auto& l=a.layer;
    // All comparisons reject NaN, including unused options. Validate before
    // publishing either half of the configuration to the live sensor.
    return in(a.tgc_exponent,0,2) &&
        ((!a.tgc_exponent && !a.tgc_start_m && !a.tgc_reference_m && !a.tgc_end_m) ||
         (in(a.tgc_start_m,.01f,a.tgc_reference_m) &&
          in(a.tgc_reference_m,a.tgc_start_m,a.tgc_end_m) && a.tgc_end_m<=12000.f)) &&
        (!a.elevation_height_m || (in(a.elevation_height_m,1.e-5f,1.f) &&
                                   base.elevation_sidelobe_strength==1.f)) &&
        (!a.elevation_steering_rad || (a.elevation_height_m>0.f &&
            in(a.elevation_steering_rad,-1.57079633f,1.57079633f))) &&
        (!a.delay_step_s || in(a.delay_step_s,1.e-10f,1.e-6f)) &&
        ((!a.delay_rms_ns && !a.delay_correlation_m) ||
         (elements==160 && in(a.delay_rms_ns,0,100) && in(a.delay_correlation_m,1.e-5f,.1f))) &&
        (!a.iq_full_scale || in(a.iq_full_scale,1.e-6f,100)) &&
        a.volume_samples_per_packet<=1048576u &&
        ((!a.resonance_fraction && !a.resonance_time_s) ||
         (in(a.resonance_fraction,0,1) && in(a.resonance_time_s,1.e-8f,1.e-3f) &&
          !base.range_ring_strength)) &&
        ((!l.grain_ratio && !l.short_correlation_ratio && !l.long_correlation_ratio &&
          !l.short_log2_sd && !l.long_log2_sd && !l.unresolved_log2_sd) ||
         (in(l.grain_ratio,1,1024) && in(l.short_correlation_ratio,.001f,10) &&
          in(l.long_correlation_ratio,.001f,10) && in(l.short_log2_sd,0,3) &&
          in(l.long_log2_sd,0,3) && in(l.unresolved_log2_sd,0,3)));
}

std::string resolve_ptx_path() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&acoustic_create_scene_v2), &info) && info.dli_fname) {
        std::filesystem::path so_dir = std::filesystem::path(info.dli_fname).parent_path();
        std::filesystem::path cand = so_dir / "optix_acoustic_trace.ptx";
        if (std::filesystem::exists(cand)) return cand.string();
    }
    return {};
}

AcousticSonarConfig normalize_config(const AcousticSonarConfig& in) {
    AcousticSonarConfig cfg = in;
    if (cfg.mode == ACOUSTIC_MODE_M1200D_LF_1200KHZ) {
        cfg.center_freq_hz    = 1.2e6f;
        cfg.azimuth_fov_deg   = 130.0f;
        cfg.elevation_fov_deg = 20.0f;
        cfg.beam_width_deg    = 0.6f;
        if (cfg.range_min_m <= 0.0f) cfg.range_min_m = 0.1f;
        if (cfg.range_max_m <= cfg.range_min_m) cfg.range_max_m = 20.0f;
        if (cfg.range_max_m > 40.0f) cfg.range_max_m = 40.0f;
    } else if (cfg.mode == ACOUSTIC_MODE_M1200D_HF_2100KHZ) {
        cfg.center_freq_hz    = 2.1e6f;
        cfg.azimuth_fov_deg   = 60.0f;
        cfg.elevation_fov_deg = 12.0f;
        cfg.beam_width_deg    = 0.4f;
        if (cfg.range_min_m <= 0.0f) cfg.range_min_m = 0.1f;
        if (cfg.range_max_m <= cfg.range_min_m) cfg.range_max_m = 10.0f;
        if (cfg.range_max_m > 30.0f) cfg.range_max_m = 30.0f;
    } else {
        if (cfg.center_freq_hz <= 0.0f)    cfg.center_freq_hz = 1.2e6f;
        if (cfg.azimuth_fov_deg <= 0.0f)   cfg.azimuth_fov_deg = 130.0f;
        if (cfg.elevation_fov_deg <= 0.0f) cfg.elevation_fov_deg = 20.0f;
        if (cfg.beam_width_deg <= 0.0f)    cfg.beam_width_deg = 0.6f;
        // Custom grids can include the origin. Keep the dead zone of the device presets above.
        if (cfg.range_min_m < 0.0f)        cfg.range_min_m = 0.1f;
        if (cfg.range_max_m <= cfg.range_min_m) cfg.range_max_m = 20.0f;
    }

    if (cfg.num_beams == 0) cfg.num_beams = 512;
    if (cfg.num_beams > 1024) cfg.num_beams = 1024;
    if (cfg.num_range_bins == 0) cfg.num_range_bins = 512;
    if (cfg.rays_per_beam == 0) cfg.rays_per_beam = 512;
    if (cfg.max_bounces == 0) cfg.max_bounces = 3;
    if (cfg.max_bounces > 4) cfg.max_bounces = 4;
    const bool hf = cfg.mode == ACOUSTIC_MODE_M1200D_HF_2100KHZ;
    if (cfg.num_elements == 0) cfg.num_elements = hf ? 160 : 256;
    if (cfg.num_elements < 16) cfg.num_elements = 16;
    if (cfg.num_elements > 512) cfg.num_elements = 512;
    if (cfg.pulse_length_m <= 0.0f) cfg.pulse_length_m = hf ? 0.00225f : 0.0045f;
    if (cfg.sidelobe_level_db >= 0.0f || cfg.sidelobe_level_db < -60.0f) cfg.sidelobe_level_db = -30.0f;
    if (cfg.tvg_spread_factor <= 0.0f) cfg.tvg_spread_factor = 1.8f;
    if (cfg.dynamic_range_db <= 1.0f) cfg.dynamic_range_db = 55.0f;
    if (cfg.gamma <= 0.0f) cfg.gamma = 1.0f;
    if (cfg.adc_saturation_level <= 0.0f) cfg.adc_saturation_level = 0.45f;
    if (cfg.cartesian_width == 0) cfg.cartesian_width = 1024;
    if (cfg.cartesian_height == 0) cfg.cartesian_height = 512;
    if (cfg.output_mask == 0) cfg.output_mask = ACOUSTIC_OUT_POLAR_INTENSITY | ACOUSTIC_OUT_CARTESIAN_RGBA;
    return cfg;
}

// Generic ABI defaults. Calibrated clients install the full device profile
// after create or a frequency change. Never carry an old aperture into a new mode.
AcousticAdvancedPhysicsConfig default_frontend(const AcousticSonarConfig& cfg) {
    AcousticAdvancedPhysicsConfig x{};
    x.struct_size = sizeof(x);
    x.gain_assist_window_m = 0.05f;
    x.ambient_noise_pressure = 1.2e-4f;
    x.kaiser_beta = -1.f;
    x.elem_gain_mismatch_std = 0.015f;
    x.elem_phase_mismatch_rad = 0.035f;
    x.phase_aberration_rad = 0.18f;
    x.range_sidelobe_level = 0.06f;
    x.fractional_bandwidth = 0.18f;
    x.num_subbands = 5u;
    x.boresight_seam_width_deg = 0.55f;
    x.pulse_length_m = cfg.pulse_length_m;
    return x;
}

bool valid_config(const AcousticSonarConfig& c) {
    if (c.struct_size!=sizeof(c) || c.api_version!=ACOUSTIC_API_VERSION ||
        c.backend!=ACOUSTIC_BACKEND_ELEMENT_HQ ||
        !std::isfinite(c.pulse_length_m) || !std::isfinite(c.center_freq_hz) ||
        !std::isfinite(c.range_min_m) || !std::isfinite(c.range_max_m) ||
        !std::isfinite(c.azimuth_fov_deg) || !std::isfinite(c.elevation_fov_deg) ||
        !std::isfinite(c.beam_width_deg) || !std::isfinite(c.element_pitch_m) || c.element_pitch_m<0) {
        set_last_error("Expected ABI v2 ELEMENT_HQ config, nonnegative pitch");
        return false;
    }
    auto cfg=normalize_config(c);
    if (!Receiver::valid(cfg)) {
        set_last_error("Invalid receiver or missing R2 range coverage");
        return false;
    }
    // Launch indices, event counters and CUDA grid dimensions must all fit.
    if (cfg.range_max_m<=cfg.range_min_m || cfg.num_range_bins>65535 || cfg.rays_per_beam>65535 ||
        uint64_t(cfg.num_beams)*cfg.rays_per_beam*cfg.max_bounces>INT32_MAX ||
        uint64_t(cfg.cartesian_width)*cfg.cartesian_height>INT32_MAX ||
        (c.num_elements && (c.num_elements<16 || c.num_elements>512))) {
        set_last_error("Invalid grid or array size");
        return false;
    }
    return true;
}

} // namespace

struct AcousticScene_t {
    OptiXScene core;
};

struct AcousticSensor_t {
    v14::Events events{};
    medium::Cell* cells=nullptr;
    medium::Mark* marks=nullptr;
    size_t cells_cap=0, marks_cap=0;

    template<class T>
    static bool upload(T*& dst,size_t& cap,const std::vector<T>& src) {
        if (src.empty()) return true;
        size_t bytes=src.size()*sizeof(T);
        if (cap<src.size()) {
            cudaFree(dst);
            dst=nullptr;
            cap=0;
            if (cudaMalloc(&dst,bytes)!=cudaSuccess) return false;
            cap=src.size();
        }
        return cudaMemcpy(dst,src.data(),bytes,cudaMemcpyHostToDevice)==cudaSuccess;
    }

    bool prepare_medium(AcousticLaunchParams& lp,const OptiXScene& core) {
        unsigned bands=surface::bands(lp.advanced.fractional_bandwidth,lp.advanced.num_subbands);
        double hz[7];
        for (unsigned j=0;j<bands;++j)
            hz[j]=lp.center_freq_hz*(1.+lp.advanced.fractional_bandwidth*surface::offset(j,bands));
        std::vector<medium::Cell> volumes;
        std::vector<medium::Mark> amplitudes;
        propagation::Profile profile{core.ssp_depths().data(),core.ssp_speeds().data(),
            unsigned(core.ssp_depths().size()),core.water_surface_z_m(),core.sound_speed_mps()};
        auto append=[&](const medium::Packet& packet) {
            double gradient;
            medium::append(packet,profile.sample(packet.center.z,gradient),hz,bands,volumes,amplitudes);
        };
        if (core.explicit_medium()) {
            for (const auto& packet:core.snapshot().packets) append(packet);
        } else {
            for (auto& entry:core.legacy_clouds())
                for (auto& packet:entry.second) append(packet);
        }
        if (!upload(cells,cells_cap,volumes) || !upload(marks,marks_cap,amplitudes)) return false;
        lp.field={cells,marks,unsigned(volumes.size()),bands};
        // A fixed volume budget keeps discrete scatterers in place when
        // refining surface quadrature. Legacy callers follow the ray budget.
        lp.samples_per_packet=acquisition.volume_samples_per_packet ?
            acquisition.volume_samples_per_packet : std::clamp(lp.rays_per_beam,512u,4096u);
        return true;
    }
    surface::Table* tables=nullptr;
    surface::Node* nodes=nullptr;
    unsigned cached_revision=0,cached_bands=0;
    float cached_hz=0,cached_width=0,cached_speed=0,cached_impedance=0;

    bool prepare_tables(const AcousticLaunchParams& lp, const OptiXScene& core) {
        const float width=lp.advanced.fractional_bandwidth;
        unsigned bands=surface::bands(width,lp.advanced.num_subbands);
        if (tables && cached_revision==core.material_revision && cached_bands==bands &&
            cached_hz==lp.center_freq_hz && cached_width==width &&
            cached_speed==lp.sound_speed_mps && cached_impedance==lp.water_impedance) return true;
        cudaFree(tables); tables=nullptr;
        cudaFree(nodes); nodes=nullptr;
        std::vector<surface::Node> samples;
        std::vector<surface::Table> slots(core.materials().size()*bands);
        for (const auto& mat:core.materials()) {
            if (&mat!=&core.materials()[mat.table_index]) continue;
            for (unsigned j=0;j<bands;++j) {
                double hz=lp.center_freq_hz*(1.+double(width)*surface::offset(j,bands));
                surface::Band band{mat.material(),hz,lp.sound_speed_mps,lp.water_impedance,{}};
                band.build(samples);
                slots[mat.table_index*bands+j].intervals=band.table.intervals;
            }
        }
        size_t bytes=samples.size()*sizeof(surface::Node);
        if (cudaMalloc(&nodes,bytes)!=cudaSuccess ||
            cudaMemcpy(nodes,samples.data(),bytes,cudaMemcpyHostToDevice)!=cudaSuccess) return false;
        auto cursor=nodes;
        for (auto& slot:slots) if (slot.intervals) {
            slot.node=cursor;
            cursor+=slot.intervals+1;
        }
        bytes=slots.size()*sizeof(surface::Table);
        if (cudaMalloc(&tables,bytes)!=cudaSuccess ||
            cudaMemcpy(tables,slots.data(),bytes,cudaMemcpyHostToDevice)!=cudaSuccess) {
            cudaFree(tables); tables=nullptr;
            return false;
        }
        cached_revision=core.material_revision;
        cached_bands=bands;
        cached_hz=lp.center_freq_hz;
        cached_width=width;
        cached_speed=lp.sound_speed_mps;
        cached_impedance=lp.water_impedance;
        return true;
    }
    truth::Record* candidates=nullptr;
    size_t candidate_capacity=0;
    AcousticScene_t*    scene = nullptr;
    AcousticSonarConfig cfg{};
    std::unique_ptr<Receiver> rx;

    bool configure_receiver(std::string& err) {
        std::unique_ptr<Receiver> pending;
        if (cfg.receiver) {
            pending=std::make_unique<Receiver>();
            if (!pending->initialize(cfg)) {
                err="Receiver initialization failed";
                return false;
            }
            pending->seed=cfg.random_seed;
            cfg.receiver=&pending->cal;
        }
        rx=std::move(pending);
        return true;
    }

    AcousticAdvancedPhysicsConfig advanced{};
    AcousticAcquisition acquisition{};

    cudaStream_t stream = nullptr;
    cudaEvent_t  ev_start = nullptr;
    cudaEvent_t  ev_after_trace = nullptr;
    cudaEvent_t  ev_after_reverb = nullptr;
    cudaEvent_t  ev_after_psf = nullptr;
    cudaEvent_t  ev_after_signal = nullptr;
    cudaEvent_t  ev_after_cart = nullptr;
    cudaEvent_t  ev_end = nullptr;

    // Static device memory pool
    size_t polar_cap_elems = 0;
    size_t cart_cap_pixels = 0;
    size_t beams_cap = 0;
    size_t elem_cap_elems = 0;

    float*    d_ch_d_re = nullptr;
    float*    d_ch_d_im = nullptr;
    float*    d_ch_m_re = nullptr;
    float*    d_ch_m_im = nullptr;
    float*    d_ch_v_re = nullptr;
    float*    d_ch_v_im = nullptr;
    float*    d_ch_n_re = nullptr;
    float*    d_ch_n_im = nullptr;
    float*    d_ch_tot_re = nullptr;
    float*    d_ch_tot_im = nullptr;

    float*    d_direct_re = nullptr;
    float*    d_direct_im = nullptr;
    float*    d_mp_re = nullptr;
    float*    d_mp_im = nullptr;
    float*    d_direct_tmp_re = nullptr;
    float*    d_direct_tmp_im = nullptr;
    float*    d_mp_tmp_re = nullptr;
    float*    d_mp_tmp_im = nullptr;
    float*    d_direct_psf_re = nullptr;
    float*    d_direct_psf_im = nullptr;
    float*    d_mp_psf_re = nullptr;
    float*    d_mp_psf_im = nullptr;
    float*    d_reverb_re = nullptr;
    float*    d_reverb_im = nullptr;
    float*    d_reverb_tmp_re = nullptr;
    float*    d_reverb_tmp_im = nullptr;
    float*    d_reverb_psf_re = nullptr;
    float*    d_reverb_psf_im = nullptr;
    float*    d_clean = nullptr;
    float*    d_noise_re = nullptr;
    float*    d_noise_im = nullptr;
    float*    d_noise_tmp_re = nullptr;
    float*    d_noise_tmp_im = nullptr;
    float*    d_noise_psf_re = nullptr;
    float*    d_noise_psf_im = nullptr;
    float*    d_total_iq_re = nullptr;
    float*    d_total_iq_im = nullptr;
    float*    d_polar_intensity = nullptr;
    float*    d_decomp_direct = nullptr;
    float*    d_decomp_mp = nullptr;
    float*    d_decomp_reverb = nullptr;
    float*    d_decomp_noise = nullptr;

    float*    d_beam_min_range = nullptr;
    float*    d_gt_range_normal = nullptr;
    uint32_t* d_gt_semantic_instance = nullptr;
    uint64_t* d_gt_best_energy_key = nullptr;

    uint8_t*  d_cartesian_rgba = nullptr;
    CUdeviceptr d_launch_params = 0;

    void free_buffers() {
        auto safe_free = [](auto*& p) {
            if (p) { cudaFree(p); p = nullptr; }
        };
        safe_free(d_direct_re); safe_free(d_direct_im);
        safe_free(d_mp_re); safe_free(d_mp_im);
        safe_free(d_direct_tmp_re); safe_free(d_direct_tmp_im);
        safe_free(d_mp_tmp_re); safe_free(d_mp_tmp_im);
        safe_free(d_direct_psf_re); safe_free(d_direct_psf_im);
        safe_free(d_mp_psf_re); safe_free(d_mp_psf_im);
        safe_free(d_reverb_re); safe_free(d_reverb_im);
        safe_free(d_reverb_tmp_re); safe_free(d_reverb_tmp_im);
        safe_free(d_reverb_psf_re); safe_free(d_reverb_psf_im);
        safe_free(cells);
        safe_free(marks);
        cells_cap=marks_cap=0;
        safe_free(events.data);
        safe_free(tables);
        safe_free(nodes);
        safe_free(events.count);
        events.capacity = 0;
        safe_free(d_clean);
        safe_free(candidates);
        candidate_capacity=0;
        safe_free(d_noise_re); safe_free(d_noise_im);
        safe_free(d_noise_tmp_re); safe_free(d_noise_tmp_im);
        safe_free(d_noise_psf_re); safe_free(d_noise_psf_im);
        safe_free(d_total_iq_re); safe_free(d_total_iq_im);
        safe_free(d_polar_intensity);
        safe_free(d_decomp_direct); safe_free(d_decomp_mp);
        safe_free(d_decomp_reverb); safe_free(d_decomp_noise);
        safe_free(d_beam_min_range);
        safe_free(d_gt_range_normal);
        safe_free(d_gt_semantic_instance);
        safe_free(d_gt_best_energy_key);
        safe_free(d_cartesian_rgba);
        safe_free(d_ch_d_re); safe_free(d_ch_d_im);
        safe_free(d_ch_m_re); safe_free(d_ch_m_im);
        safe_free(d_ch_v_re); safe_free(d_ch_v_im);
        safe_free(d_ch_n_re); safe_free(d_ch_n_im);
        safe_free(d_ch_tot_re); safe_free(d_ch_tot_im);
        if (d_launch_params) {
            cudaFree(reinterpret_cast<void*>(d_launch_params));
            d_launch_params = 0;
        }
        polar_cap_elems = 0;
        cart_cap_pixels = 0;
        beams_cap = 0;
        elem_cap_elems = 0;
    }

    bool ensure_buffers(std::string& err) {
        cudaSetDevice(scene->core.cuda_device_id());
        size_t need_polar = static_cast<size_t>(cfg.num_beams) * cfg.num_range_bins;
        size_t need_cart  = static_cast<size_t>(cfg.cartesian_width) * cfg.cartesian_height;
        size_t need_beams = cfg.num_beams;

        if (!stream) {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                err = "cudaStreamCreateWithFlags failed";
                return false;
            }
            cudaEventCreate(&ev_start);
            cudaEventCreate(&ev_after_trace);
            cudaEventCreate(&ev_after_reverb);
            cudaEventCreate(&ev_after_psf);
            cudaEventCreate(&ev_after_signal);
            cudaEventCreate(&ev_after_cart);
            cudaEventCreate(&ev_end);
        }

        if (!d_launch_params) {
            if (cudaMalloc(reinterpret_cast<void**>(&d_launch_params), sizeof(AcousticLaunchParams)) != cudaSuccess) {
                err = "cudaMalloc launch_params failed";
                return false;
            }
        }

        if (need_polar > polar_cap_elems || need_beams > beams_cap || need_cart > cart_cap_pixels) {
            // Reallocate static pool cleanly
            CUdeviceptr keep_lp = d_launch_params;
            d_launch_params = 0;
            free_buffers();
            d_launch_params = keep_lp;

            auto alloc_f = [&](float*& ptr, size_t n) -> bool {
                return cudaMalloc(&ptr, n * sizeof(float)) == cudaSuccess;
            };

            bool ok = true;
            ok &= alloc_f(d_direct_re, need_polar) && alloc_f(d_direct_im, need_polar);
            ok &= alloc_f(d_mp_re, need_polar) && alloc_f(d_mp_im, need_polar);
            ok &= alloc_f(d_direct_tmp_re, need_polar) && alloc_f(d_direct_tmp_im, need_polar);
            ok &= alloc_f(d_mp_tmp_re, need_polar) && alloc_f(d_mp_tmp_im, need_polar);
            ok &= alloc_f(d_direct_psf_re, need_polar) && alloc_f(d_direct_psf_im, need_polar);
            ok &= alloc_f(d_mp_psf_re, need_polar) && alloc_f(d_mp_psf_im, need_polar);
            ok &= alloc_f(d_reverb_re, need_polar) && alloc_f(d_reverb_im, need_polar);
            ok &= alloc_f(d_reverb_tmp_re, need_polar) && alloc_f(d_reverb_tmp_im, need_polar);
            ok &= alloc_f(d_reverb_psf_re, need_polar) && alloc_f(d_reverb_psf_im, need_polar);
            ok &= alloc_f(d_noise_re, need_polar) && alloc_f(d_noise_im, need_polar);
            ok &= alloc_f(d_noise_tmp_re, need_polar) && alloc_f(d_noise_tmp_im, need_polar);
            ok &= alloc_f(d_noise_psf_re, need_polar) && alloc_f(d_noise_psf_im, need_polar);
            ok &= alloc_f(d_total_iq_re, need_polar) && alloc_f(d_total_iq_im, need_polar);
            ok &= alloc_f(d_polar_intensity, need_polar);
            ok &= alloc_f(d_decomp_direct, need_polar) && alloc_f(d_decomp_mp, need_polar);
            ok &= alloc_f(d_decomp_reverb, need_polar) && alloc_f(d_decomp_noise, need_polar);
            ok &= alloc_f(d_beam_min_range, need_beams * ACOUSTIC_OCC_ELEV_BINS);
            ok &= alloc_f(d_gt_range_normal, need_polar * 4);
            ok &= (cudaMalloc(&d_gt_semantic_instance, need_polar * 2 * sizeof(uint32_t)) == cudaSuccess);
            ok &= (cudaMalloc(&d_gt_best_energy_key, need_polar * sizeof(uint64_t)) == cudaSuccess);
            ok &= (cudaMalloc(&d_cartesian_rgba, need_cart * 4 * sizeof(uint8_t)) == cudaSuccess);

            if (!ok) {
                err = "cudaMalloc static sensor pool failed";
                free_buffers();
                return false;
            }
            polar_cap_elems = need_polar;
            cart_cap_pixels = need_cart;
            beams_cap = need_beams;
        }

        {
            size_t need_elem = static_cast<size_t>(cfg.num_elements) * cfg.num_range_bins;
            if (need_elem > elem_cap_elems) {
                auto free_f = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
                free_f(d_ch_d_re); free_f(d_ch_d_im);
                free_f(d_ch_m_re); free_f(d_ch_m_im);
                free_f(d_ch_v_re); free_f(d_ch_v_im);
                free_f(d_ch_n_re); free_f(d_ch_n_im);
                free_f(d_ch_tot_re); free_f(d_ch_tot_im);
                auto alloc_f = [&](float*& ptr, size_t n) -> bool {
                    return cudaMalloc(&ptr, n * sizeof(float)) == cudaSuccess;
                };
                bool ok = true;
                ok &= alloc_f(d_ch_d_re, need_elem) && alloc_f(d_ch_d_im, need_elem);
                ok &= alloc_f(d_ch_m_re, need_elem) && alloc_f(d_ch_m_im, need_elem);
                ok &= alloc_f(d_ch_v_re, need_elem) && alloc_f(d_ch_v_im, need_elem);
                ok &= alloc_f(d_ch_n_re, need_elem) && alloc_f(d_ch_n_im, need_elem);
                ok &= alloc_f(d_ch_tot_re, need_elem) && alloc_f(d_ch_tot_im, need_elem);
                if (!ok) {
                    err = "cudaMalloc element_hq pool failed";
                    free_f(d_ch_d_re); free_f(d_ch_d_im);
                    free_f(d_ch_m_re); free_f(d_ch_m_im);
                    free_f(d_ch_v_re); free_f(d_ch_v_im);
                    free_f(d_ch_n_re); free_f(d_ch_n_im);
                    free_f(d_ch_tot_re); free_f(d_ch_tot_im);
                    elem_cap_elems = 0;
                    return false;
                }
                elem_cap_elems = need_elem;
            }
        }
        return true;
    }

    ~AcousticSensor_t() {
        if (scene) cudaSetDevice(scene->core.cuda_device_id());
        free_buffers();
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_after_trace) cudaEventDestroy(ev_after_trace);
        if (ev_after_reverb) cudaEventDestroy(ev_after_reverb);
        if (ev_after_psf) cudaEventDestroy(ev_after_psf);
        if (ev_after_signal) cudaEventDestroy(ev_after_signal);
        if (ev_after_cart) cudaEventDestroy(ev_after_cart);
        if (ev_end) cudaEventDestroy(ev_end);
        if (stream) cudaStreamDestroy(stream);
    }
};

extern "C" {

int acoustic_create_scene_v2(int cuda_device_id, AcousticSceneHandle* out_scene) {
    if (!out_scene) { set_last_error("out_scene is null"); return -1; }
    auto scene = std::make_unique<AcousticScene_t>();
    std::string err;
    if (!scene->core.initialize(cuda_device_id, resolve_ptx_path(), err)) {
        set_last_error(err);
        return -2;
    }
    *out_scene = scene.release();
    return 0;
}

int acoustic_destroy_scene(AcousticSceneHandle scene) {
    if (!scene) return 0;
    delete scene;
    return 0;
}

int acoustic_register_materials(AcousticSceneHandle scene, const AcousticMaterialDesc* mats, uint32_t count) {
    if (!scene) { set_last_error("scene is null"); return -1; }
    std::string err;
    if (!scene->core.register_materials(mats, count, err)) {
        set_last_error(err);
        return -2;
    }
    return 0;
}

int acoustic_upsert_texture(AcousticSceneHandle scene, uint32_t id, uint32_t width, uint32_t height, uint32_t format, const uint8_t* data) {
    if (!scene) { set_last_error("scene is null"); return -1; }
    std::string err;
    if (!scene->core.upsert_texture(id, width, height, format, data, err)) { set_last_error(err); return -2; }
    return 0;
}

int acoustic_upsert_mesh(AcousticSceneHandle scene, const AcousticMeshDesc* mesh) {
    if (!scene) { set_last_error("scene is null"); return -1; }
    std::string err;
    if (!scene->core.upsert_mesh(mesh, err)) {
        set_last_error(err);
        return -2;
    }
    return 0;
}

int acoustic_upsert_instance(AcousticSceneHandle scene, uint32_t instance_id, uint32_t mesh_id, uint32_t semantic_id, const float* transform_4x4) {
    if (!scene) { set_last_error("scene is null"); return -1; }
    std::string err;
    if (!scene->core.upsert_instance(instance_id, mesh_id, semantic_id, transform_4x4, err)) {
        set_last_error(err);
        return -2;
    }
    return 0;
}

int acoustic_update_instance_transforms(AcousticSceneHandle scene, const uint32_t* instance_ids, const float* transforms_4x4, uint32_t count) {
    if (!scene) { set_last_error("scene is null"); return -1; }
    std::string err;
    if (!scene->core.update_instance_transforms(instance_ids, transforms_4x4, count, err)) {
        set_last_error(err);
        return -2;
    }
    return 0;
}

int acoustic_update_deformable_vertices(AcousticSceneHandle scene, uint32_t mesh_id, const float* vertices_xyz, uint32_t num_vertices) {
    if (!scene) { set_last_error("scene is null"); return -1; }
    std::string err;
    if (!scene->core.update_deformable_vertices(mesh_id, vertices_xyz, num_vertices, err)) {
        set_last_error(err);
        return -2;
    }
    return 0;
}

int acoustic_update_volume_clouds(AcousticSceneHandle scene, const AcousticVolumeCloudDesc* clouds, uint32_t count) {
    if (!scene) { set_last_error("scene is null"); return -1; }
    std::string err;
    if (!scene->core.update_volume_clouds(clouds, count, err)) {
        set_last_error(err);
        return -2;
    }
    return 0;
}

int acoustic_set_environment(AcousticSceneHandle scene, const AcousticSSPProfile* ssp, const AcousticWaterSurfaceDesc* water) {
    if (!scene) { set_last_error("scene is null"); return -1; }
    std::string err;
    if (!scene->core.set_environment(ssp, water, err)) {
        set_last_error(err);
        return -2;
    }
    return 0;
}

int acoustic_create_sensor(AcousticSceneHandle scene, const AcousticSonarConfig* cfg, AcousticSensorHandle* out_sensor) {
    if (!scene || !cfg || !out_sensor) { set_last_error("invalid argument"); return -1; }
    if (!valid_config(*cfg)) return -3;
    auto sensor = std::make_unique<AcousticSensor_t>();
    sensor->scene = scene;
    sensor->cfg = normalize_config(*cfg);
    sensor->advanced = default_frontend(sensor->cfg);
    std::string err;
    if (!sensor->ensure_buffers(err) || !sensor->configure_receiver(err)) {
        set_last_error(err);
        return -2;
    }
    *out_sensor = sensor.release();
    return 0;
}

int acoustic_set_advanced_physics(AcousticSensorHandle sensor, const AcousticAdvancedPhysicsConfig* cfg) {
    if (!sensor || !cfg || (cfg->struct_size!=sizeof(*cfg) &&
                            cfg->struct_size!=sizeof(AcousticAdvancedAcquisitionConfig))) {
        set_last_error("Expected complete advanced physics config");
        return -1;
    }
    const auto& next=*cfg;
    for (float x : {next.elem_gain_mismatch_std,next.elem_phase_mismatch_rad,
            next.phase_aberration_rad,next.range_sidelobe_level,next.fractional_bandwidth,
            next.elem_crosstalk_coeff,next.range_ring_decay_m,next.range_ring_strength,
            next.elevation_sidelobe_strength,next.ringdown_strength,next.boresight_seam_gain,
            next.gain_assist_window_m,next.gain_assist_strength,next.ambient_noise_pressure,next.noise_fir_tap}) {
        if (!std::isfinite(x) || x<0) {
            set_last_error("Expected finite nonnegative advanced parameters");
            return -1;
        }
    }
    if (!std::isfinite(next.kaiser_beta) || next.kaiser_beta < -1 || next.kaiser_beta>20 ||
        !std::isfinite(next.pulse_length_m) || next.pulse_length_m<=0 ||
        !std::isfinite(next.boresight_seam_width_deg) ||
        (next.boresight_seam_gain>0 && next.boresight_seam_width_deg<=0) ||
        next.fractional_bandwidth>1 || next.elem_crosstalk_coeff>.45f || next.noise_fir_tap>1 ||
        next.num_subbands>7 || !(next.num_subbands%2)) {
        set_last_error("Invalid array, bandwidth, pulse or receiver parameters");
        return -1;
    }
    AcousticAcquisition acquisition{};
    if (cfg->struct_size==sizeof(AcousticAdvancedAcquisitionConfig)) {
        static_assert(offsetof(AcousticAdvancedAcquisitionConfig,base)==0);
        acquisition=reinterpret_cast<const AcousticAdvancedAcquisitionConfig*>(cfg)->acquisition;
        if (!valid_acquisition(acquisition,sensor->cfg.num_elements,next)) {
            set_last_error("Invalid acquisition, array or surface spectrum parameters");
            return -1;
        }
    }
    sensor->acquisition=acquisition;
    sensor->advanced=next;
    sensor->advanced.struct_size=sizeof(next);
    return 0;
}

int acoustic_update_sensor_config(AcousticSensorHandle sensor, const AcousticSonarConfig* cfg) {
    if (!sensor || !cfg) { set_last_error("invalid argument"); return -1; }
    if (!valid_config(*cfg)) return -3;
    const auto old=sensor->cfg;
    sensor->cfg = normalize_config(*cfg);
    std::string err;
    if (!sensor->ensure_buffers(err) || !sensor->configure_receiver(err)) {
        sensor->cfg=old;
        set_last_error(err);
        return -2;
    }
    // Preserve explicit advanced overrides on unrelated changes such as gain.
    if (old.mode != sensor->cfg.mode || old.center_freq_hz != sensor->cfg.center_freq_hz) {
        sensor->advanced = default_frontend(sensor->cfg);
        sensor->acquisition = {};
    } else if (old.pulse_length_m!=sensor->cfg.pulse_length_m)
        sensor->advanced.pulse_length_m=sensor->cfg.pulse_length_m;
    if (old.num_elements!=sensor->cfg.num_elements) {
        sensor->acquisition.delay_rms_ns=0.f;
        sensor->acquisition.delay_correlation_m=0.f;
    }
    return 0;
}

int acoustic_render_ping(AcousticSensorHandle sensor, const AcousticPoseMotion* pose, AcousticRenderOutputs* out_buffers) {
    if (!sensor || !pose || !out_buffers) { set_last_error("invalid argument"); return -1; }
    auto& core = sensor->scene->core;
    cudaSetDevice(core.cuda_device_id());

    std::string err;
    if (!core.ensure_tlas_and_sbt(err)) {
        set_last_error(err);
        return -2;
    }
    if (!sensor->ensure_buffers(err)) {
        set_last_error(err);
        return -2;
    }

    const auto& cfg = sensor->cfg;
    float abs_db_m = acoustic_math::francois_garrison_absorption_db_per_m(
        cfg.center_freq_hz, core.temperature_c(), core.salinity_psu(), 5.0f);

    float3 tx_pos = make_float3(pose->transform_4x4[3], pose->transform_4x4[7], pose->transform_4x4[11]);

    AcousticLaunchParams lp{};
    lp.traversable = core.tlas_handle();
    std::memcpy(lp.tx_to_world, pose->transform_4x4, sizeof(float) * 16);
    lp.tx_pos = tx_pos;
    lp.linear_vel_mps = make_float3(pose->linear_vel_mps[0], pose->linear_vel_mps[1], pose->linear_vel_mps[2]);
    lp.angular_vel_radps = make_float3(pose->angular_vel_radps[0], pose->angular_vel_radps[1], pose->angular_vel_radps[2]);
    lp.center_freq_hz = cfg.center_freq_hz;
    lp.sound_speed_mps = core.sound_speed_mps();
    lp.water_impedance = core.water_impedance();
    lp.absorption_db_per_m = abs_db_m;
    lp.azimuth_fov_rad = cfg.azimuth_fov_deg * acoustic_math::kDeg2Rad;
    lp.elevation_fov_rad = cfg.elevation_fov_deg * acoustic_math::kDeg2Rad;
    lp.beam_width_rad = cfg.beam_width_deg * acoustic_math::kDeg2Rad;
    lp.range_min_m = cfg.range_min_m;
    lp.range_max_m = cfg.range_max_m;
    lp.source_pressure_scale = 1.0f;
    lp.num_beams = cfg.num_beams;
    lp.num_range_bins = cfg.num_range_bins;
    lp.rays_per_beam = cfg.rays_per_beam;
    lp.max_bounces = cfg.max_bounces;
    lp.random_seed = cfg.random_seed;
    const auto* fork=out_buffers->noise_fork;
    auto rx=sensor->rx.get();
    if (fork && (fork->enable_clean>(rx ? 3u : 1u) || (!(fork->enable_clean&1) &&
        (fork->clean_iq_re || fork->clean_iq_im || fork->clean_polar)))) {
        set_last_error("Invalid noise fork");
        return -1;
    }
    const bool pair=fork && (fork->enable_clean&1);
    auto io=fork && (fork->enable_clean&2) ? reinterpret_cast<const AcousticReceiverIO*>(fork) : nullptr;
    unsigned seed=fork ? fork->noise_seed : rx ? rx->seed : cfg.random_seed;
    unsigned ping=0;
    if (rx && !rx->begin(io,pose->timestamp_sec,seed,ping)) {
        set_last_error("Invalid receiver buffers, state, counter or non-monotonic time");
        return -1;
    }
    float* surface=io && io->gt_surface ? rx->surface : nullptr;
    const size_t bins=size_t(cfg.num_beams)*cfg.num_range_bins;
    const size_t rays=size_t(cfg.num_beams)*cfg.rays_per_beam;
    lp.advanced=sensor->advanced;
    lp.acquisition=sensor->acquisition;
    if (!core.snapshot().packets.empty() &&
        !(std::abs(core.snapshot().time-pose->timestamp_sec)<=1.e-9)) {
        set_last_error("Stale medium snapshot");
        return -1;
    }
    if (!sensor->prepare_medium(lp,core)) {
        set_last_error("Medium upload failed");
        return -2;
    }
    size_t capacity=rays*cfg.max_bounces+size_t(lp.field.count)*lp.samples_per_packet;
    if (capacity>INT32_MAX) {
        set_last_error("Too many surface and volume arrivals");
        return -1;
    }
    const unsigned n=unsigned(capacity);
    if (!sensor->prepare_tables(lp,core)) {
        set_last_error("Failed to upload angular surface tables");
        return -2;
    }
    lp.tables=sensor->tables;
    ArrayResponse receiver;
    if (cfg.element_pitch_m>0.f)
        receiver.pitch_lambda=cfg.element_pitch_m*cfg.center_freq_hz/lp.sound_speed_mps;
    auto& events=sensor->events;
    if (n>events.capacity) {
        cudaFree(events.data);
        events.data=nullptr;
        events.capacity=0;
        if (cudaMalloc(&events.data,size_t(n)*sizeof(v14::Return))!=cudaSuccess) {
            set_last_error("Arrival allocation failed");
            return -2;
        }
        events.capacity=n;
    }
    if ((!events.count && cudaMalloc(&events.count,sizeof(unsigned))!=cudaSuccess) ||
        cudaMemsetAsync(events.count,0,sizeof(unsigned),sensor->stream)!=cudaSuccess) {
        set_last_error("Arrival counter failed");
        return -2;
    }
    lp.events=events;
    lp.events.capacity=n;
    lp.output_mask = cfg.output_mask;
    lp.pulse_length_m = sensor->advanced.pulse_length_m;
    lp.water_surface_z_m = core.water_surface_z_m();
    {
        const auto& sd = core.ssp_depths();
        const auto& sc = core.ssp_speeds();
        uint32_t n_ssp = static_cast<uint32_t>(std::min<size_t>(sd.size(), MAX_SSP_SAMPLES));
        lp.ssp_num_samples = (n_ssp >= 2u && sc.size() >= n_ssp) ? n_ssp : 0u;
        for (uint32_t i = 0; i < lp.ssp_num_samples; ++i) {
            lp.ssp_depths_m[i] = sd[i];
            lp.ssp_speeds_mps[i] = sc[i];
        }
    }
    lp.d_textures = core.device_textures();
    lp.num_textures = core.num_textures();
    lp.materials = core.device_materials();
    lp.num_materials = core.num_materials();
    lp.beam_min_range = sensor->d_beam_min_range;
    lp.gt_range_normal = out_buffers->gt_range_normal ? sensor->d_gt_range_normal : nullptr;
    lp.gt_semantic_instance = out_buffers->gt_semantic_instance ? sensor->d_gt_semantic_instance : nullptr;
    lp.gt_best_energy_key = (surface || out_buffers->gt_range_normal || out_buffers->gt_semantic_instance)
                                ? sensor->d_gt_best_energy_key
                                : nullptr;

    if (lp.gt_best_energy_key) {
        if (rays>sensor->candidate_capacity) {
            cudaFree(sensor->candidates);
            sensor->candidates=nullptr;
            sensor->candidate_capacity=0;
            if (cudaMalloc(&sensor->candidates,rays*sizeof(truth::Record))!=cudaSuccess) {
                set_last_error("SceneGT candidate allocation failed");
                return -2;
            }
            sensor->candidate_capacity=rays;
        }
        lp.candidates=sensor->candidates;
    }
    cudaMemcpyAsync(reinterpret_cast<void*>(sensor->d_launch_params), &lp,
                    sizeof(AcousticLaunchParams), cudaMemcpyHostToDevice, sensor->stream);

    cudaEventRecord(sensor->ev_start, sensor->stream);

    // 1. Clear buffers
    launch_clear_sensor_buffers(
        cfg.num_beams, cfg.num_range_bins, cfg.range_max_m,
        sensor->d_direct_re, sensor->d_direct_im,
        sensor->d_mp_re, sensor->d_mp_im,
        sensor->d_beam_min_range,
        lp.gt_range_normal, lp.gt_semantic_instance, lp.gt_best_energy_key,
        sensor->stream);

    // 2. OptiX multipath trace (if scene has geometry)
    if (core.tlas_handle() != 0) {
        OptixResult res = optixLaunch(
            core.pipeline(),
            sensor->stream,
            sensor->d_launch_params,
            sizeof(AcousticLaunchParams),
            &core.sbt(),
            cfg.num_beams,
            lp.rays_per_beam,
            1
        );
        if (res != OPTIX_SUCCESS) {
            set_last_error(std::string("optixLaunch failed: ") + optixGetErrorString(res));
            return -4;
        }
    }
    // The second launch uses the same raygen with a disjoint launch depth.
    // A particle can return even in a scene without a single mesh.
    if (lp.field.count) {
        OptixResult res=optixLaunch(core.pipeline(),sensor->stream,sensor->d_launch_params,
            sizeof(AcousticLaunchParams),&core.sbt(),lp.samples_per_packet,lp.field.count,2);
        if (res!=OPTIX_SUCCESS) {
            set_last_error(std::string("Volume launch failed: ")+optixGetErrorString(res));
            return -4;
        }
    }
    // Same stream as OptiX: all candidate stores and key elections are
    // complete before the unique writer of each cell reads its winner.
    if (lp.gt_best_energy_key && launch_gather_truth(unsigned(bins),lp.candidates,
        lp.gt_best_energy_key,lp.gt_range_normal,lp.gt_semantic_instance,sensor->stream,surface)!=cudaSuccess) {
        set_last_error("SceneGT gather failed");
        return -4;
    }
    cudaEventRecord(sensor->ev_after_trace, sensor->stream);

    // Build KernelSignalParams
    KernelSignalParams kp{};
    kp.events = lp.events;
    kp.num_beams = cfg.num_beams;
    kp.num_range_bins = cfg.num_range_bins;
    kp.cartesian_width = cfg.cartesian_width;
    kp.cartesian_height = cfg.cartesian_height;
    kp.range_min_m = cfg.range_min_m;
    kp.range_max_m = cfg.range_max_m;
    kp.azimuth_fov_rad = lp.azimuth_fov_rad;
    kp.elevation_fov_rad = lp.elevation_fov_rad;
    kp.beam_width_rad = lp.beam_width_rad;
    kp.advanced = sensor->advanced;
    kp.acquisition = sensor->acquisition;
    kp.delay_ns = sensor->acquisition.delay_rms_ns;
    kp.delay_corr = sensor->acquisition.delay_correlation_m;
    kp.pulse_length_m = sensor->advanced.pulse_length_m;
    kp.sidelobe_level_db = cfg.sidelobe_level_db;
    kp.center_freq_hz = cfg.center_freq_hz;
    kp.absorption_db_per_m = abs_db_m;
    kp.turbidity_backscatter = core.explicit_medium() || lp.field.count ? 0.f : core.turbidity_backscatter();
    kp.sea_state = core.sea_state();
    kp.self_noise_level = cfg.self_noise_level;
    kp.ambient_scale = 1.f;
    kp.gain_db = cfg.gain_db;
    kp.fractional_delay = true;
    kp.tvg_spread_factor = cfg.tvg_spread_factor;
    kp.tvg_absorption_comp = cfg.tvg_absorption_comp;
    kp.dynamic_range_db = cfg.dynamic_range_db;
    kp.gamma = cfg.gamma;
    kp.adc_saturation_level = cfg.adc_saturation_level;
    kp.source_pressure_scale = lp.source_pressure_scale;
    kp.random_seed=cfg.random_seed;
    kp.noise_seed=seed;
    kp.noise_ping=ping;
    if (rx) {
        kp.circuit_rms=rx->cal.noise_rms;
        kp.knee=rx->cal.lna_knee;
    }
    if (pair || rx) {
        if (!sensor->d_clean && cudaMalloc(&sensor->d_clean,11*sensor->polar_cap_elems*sizeof(float))!=cudaSuccess) {
            set_last_error("Clean buffer allocation failed");
            return -2;
        }
        kp.clean=sensor->d_clean;
    }
    std::memcpy(kp.tx_to_world, pose->transform_4x4, sizeof(float) * 16);
    kp.tx_pos = tx_pos;

    // 3. Compatibility background, ringdown & pre-beamformer noise
    launch_volume_reverb_and_noise_kernel(
        kp, sensor->d_beam_min_range,
        sensor->d_reverb_re, sensor->d_reverb_im,
        sensor->d_noise_re, sensor->d_noise_im,
        sensor->stream);
    cudaEventRecord(sensor->ev_after_reverb, sensor->stream);

    // 4. Wideband element synthesis and Kaiser DAS
    {
        launch_range_psf_4comp_kernel(
            kp,
            sensor->d_direct_re, sensor->d_direct_im,
            sensor->d_mp_re, sensor->d_mp_im,
            sensor->d_reverb_re, sensor->d_reverb_im,
            sensor->d_noise_re, sensor->d_noise_im,
            sensor->d_direct_tmp_re, sensor->d_direct_tmp_im,
            sensor->d_mp_tmp_re, sensor->d_mp_tmp_im,
            sensor->d_reverb_tmp_re, sensor->d_reverb_tmp_im,
            sensor->d_noise_tmp_re, sensor->d_noise_tmp_im,
            sensor->stream);
        auto das_status = launch_element_beamformer_hq(
            kp, receiver,
            cfg.num_elements,
            core.sound_speed_mps(),
            sensor->d_direct_tmp_re, sensor->d_direct_tmp_im,
            sensor->d_mp_tmp_re, sensor->d_mp_tmp_im,
            sensor->d_reverb_tmp_re, sensor->d_reverb_tmp_im,
            sensor->d_noise_tmp_re, sensor->d_noise_tmp_im,
            sensor->d_ch_d_re, sensor->d_ch_d_im,
            sensor->d_ch_m_re, sensor->d_ch_m_im,
            sensor->d_ch_v_re, sensor->d_ch_v_im,
            sensor->d_ch_n_re, sensor->d_ch_n_im,
            sensor->d_ch_tot_re, sensor->d_ch_tot_im,
            sensor->d_direct_psf_re, sensor->d_direct_psf_im,
            sensor->d_mp_psf_re, sensor->d_mp_psf_im,
            sensor->d_reverb_psf_re, sensor->d_reverb_psf_im,
            sensor->d_noise_psf_re, sensor->d_noise_psf_im,
            sensor->stream);
        if (das_status != cudaSuccess) {
            set_last_error(cudaGetErrorString(das_status));
            return -4;
        }
    }
    cudaEventRecord(sensor->ev_after_psf, sensor->stream);

    // 5. Fused receiver signal chain
    bool need_polar = (out_buffers->polar_intensity != nullptr) || (out_buffers->cartesian_rgba != nullptr);
    auto signal_status=launch_signal_chain_fused_kernel(
        kp,
        sensor->d_direct_psf_re, sensor->d_direct_psf_im,
        sensor->d_mp_psf_re, sensor->d_mp_psf_im,
        sensor->d_reverb_psf_re, sensor->d_reverb_psf_im,
        sensor->d_noise_psf_re, sensor->d_noise_psf_im,
        need_polar && !rx ? sensor->d_polar_intensity : nullptr,
        rx || out_buffers->beam_iq_re ? sensor->d_total_iq_re : nullptr,
        rx || out_buffers->beam_iq_im ? sensor->d_total_iq_im : nullptr,
        out_buffers->decomp_direct ? sensor->d_decomp_direct : nullptr,
        out_buffers->decomp_multipath ? sensor->d_decomp_mp : nullptr,
        out_buffers->decomp_reverb ? sensor->d_decomp_reverb : nullptr,
        out_buffers->decomp_noise ? sensor->d_decomp_noise : nullptr,
        sensor->stream);
    if (signal_status!=cudaSuccess) {
        set_last_error(cudaGetErrorString(signal_status));
        return -4;
    }
    if (kp.clean) {
        auto clean=kp;
        float* p=kp.clean;
        auto status=launch_signal_chain_fused_kernel(clean,
            p,p+bins,p+2*bins,p+3*bins,p+4*bins,p+5*bins,p+6*bins,p+7*bins,
            rx ? nullptr : p+8*bins,p+9*bins,p+10*bins,nullptr,nullptr,nullptr,nullptr,sensor->stream);
        if (status==cudaSuccess && rx)
            status=rx->render(io,seed,ping,pose->timestamp_sec,sensor->d_total_iq_re,
                sensor->d_total_iq_im,sensor->d_polar_intensity,p,sensor->stream);
        if (status!=cudaSuccess) {
            set_last_error(cudaGetErrorString(status));
            return -4;
        }
    }
    cudaEventRecord(sensor->ev_after_signal, sensor->stream);

    // 6. Cartesian fan resampling
    if (out_buffers->cartesian_rgba) {
        launch_cartesian_fan_kernel(kp, sensor->d_polar_intensity, sensor->d_cartesian_rgba, sensor->stream);
    }
    cudaEventRecord(sensor->ev_after_cart, sensor->stream);

    // 7. Readback requested buffers
    size_t polar_bytes = static_cast<size_t>(cfg.num_beams) * cfg.num_range_bins * sizeof(float);
    if (out_buffers->polar_intensity) {
        cudaMemcpyAsync(out_buffers->polar_intensity, sensor->d_polar_intensity, polar_bytes, cudaMemcpyDeviceToHost, sensor->stream);
    }
    if (out_buffers->cartesian_rgba) {
        size_t cart_bytes = static_cast<size_t>(cfg.cartesian_width) * cfg.cartesian_height * 4;
        cudaMemcpyAsync(out_buffers->cartesian_rgba, sensor->d_cartesian_rgba, cart_bytes, cudaMemcpyDeviceToHost, sensor->stream);
    }
    if (out_buffers->beam_iq_re && out_buffers->beam_iq_im) {
        cudaMemcpyAsync(out_buffers->beam_iq_re, sensor->d_total_iq_re, polar_bytes, cudaMemcpyDeviceToHost, sensor->stream);
        cudaMemcpyAsync(out_buffers->beam_iq_im, sensor->d_total_iq_im, polar_bytes, cudaMemcpyDeviceToHost, sensor->stream);
    }
    if (out_buffers->gt_range_normal) {
        cudaMemcpyAsync(out_buffers->gt_range_normal, sensor->d_gt_range_normal, polar_bytes * 4, cudaMemcpyDeviceToHost, sensor->stream);
    }
    if (out_buffers->gt_semantic_instance) {
        size_t gt_si_bytes = static_cast<size_t>(cfg.num_beams) * cfg.num_range_bins * 2 * sizeof(uint32_t);
        cudaMemcpyAsync(out_buffers->gt_semantic_instance, sensor->d_gt_semantic_instance, gt_si_bytes, cudaMemcpyDeviceToHost, sensor->stream);
    }
    if (out_buffers->decomp_direct) {
        cudaMemcpyAsync(out_buffers->decomp_direct, sensor->d_decomp_direct, polar_bytes, cudaMemcpyDeviceToHost, sensor->stream);
    }
    if (out_buffers->decomp_multipath) {
        cudaMemcpyAsync(out_buffers->decomp_multipath, sensor->d_decomp_mp, polar_bytes, cudaMemcpyDeviceToHost, sensor->stream);
    }
    if (out_buffers->decomp_reverb) {
        cudaMemcpyAsync(out_buffers->decomp_reverb, sensor->d_decomp_reverb, polar_bytes, cudaMemcpyDeviceToHost, sensor->stream);
    }
    if (out_buffers->decomp_noise) {
        cudaMemcpyAsync(out_buffers->decomp_noise, sensor->d_decomp_noise, polar_bytes, cudaMemcpyDeviceToHost, sensor->stream);
    }
    if (out_buffers->channel_iq_re && out_buffers->channel_iq_im) {
        size_t elem_bytes = static_cast<size_t>(cfg.num_elements) * cfg.num_range_bins * sizeof(float);
        cudaMemcpyAsync(out_buffers->channel_iq_re, sensor->d_ch_tot_re, elem_bytes, cudaMemcpyDeviceToHost, sensor->stream);
        cudaMemcpyAsync(out_buffers->channel_iq_im, sensor->d_ch_tot_im, elem_bytes, cudaMemcpyDeviceToHost, sensor->stream);
    }

    if (pair) {
        float* dest[]={fork->clean_polar,fork->clean_iq_re,fork->clean_iq_im};
        for (size_t i=0;i<3;++i)
            if (dest[i] && cudaMemcpyAsync(dest[i],kp.clean+(8+i)*bins,polar_bytes,
                    cudaMemcpyDeviceToHost,sensor->stream)!=cudaSuccess) {
                set_last_error("Clean readback failed");
                return -5;
            }
    }
    cudaEventRecord(sensor->ev_end, sensor->stream);
    cudaError_t sync_err = cudaStreamSynchronize(sensor->stream);
    if (sync_err != cudaSuccess) {
        set_last_error(std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(sync_err));
        return -5;
    }

    if (rx) rx->commit(seed,ping,pose->timestamp_sec);
    if (out_buffers->stats) {
        auto* st = out_buffers->stats;
        cudaEventElapsedTime(&st->optix_trace_ms, sensor->ev_start, sensor->ev_after_trace);
        cudaEventElapsedTime(&st->reverb_ms, sensor->ev_after_trace, sensor->ev_after_reverb);
        cudaEventElapsedTime(&st->psf_ms, sensor->ev_after_reverb, sensor->ev_after_psf);
        cudaEventElapsedTime(&st->signal_chain_ms, sensor->ev_after_psf, sensor->ev_after_signal);
        cudaEventElapsedTime(&st->cartesian_ms, sensor->ev_after_signal, sensor->ev_after_cart);
        cudaEventElapsedTime(&st->readback_ms, sensor->ev_after_cart, sensor->ev_end);
        cudaEventElapsedTime(&st->total_frame_ms, sensor->ev_start, sensor->ev_end);
        st->primary_rays = cfg.num_beams * lp.rays_per_beam;
        st->active_beams = cfg.num_beams;
    }

    return 0;
}

int acoustic_destroy_sensor(AcousticSensorHandle sensor) {
    if (!sensor) return 0;
    delete sensor;
    return 0;
}

const char* acoustic_get_last_error(void) {
    std::lock_guard<std::mutex> lk(g_err_mutex);
    return g_last_error.c_str();
}

} // extern "C"

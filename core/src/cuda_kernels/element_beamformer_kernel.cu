#include "acoustic_kernels.h"
#include "acoustics_math.h"
#include "fractional_delay.h"
#include "continuous14.cuh"
#include "surface.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <mutex>
#include <map>

using namespace acoustic_math;

namespace {

constexpr uint32_t MAX_ELEM_BEAMS = 1024u;
constexpr uint32_t MAX_ELEMENTS = 512u;

__constant__ float c_kaiser_win[MAX_ELEMENTS];
__constant__ float c_kaiser_w1_sum;

__host__ float bessel_i0(float x) {
    float sum=1.f, term=1.f;
    for(int j=1;j<=32;++j){term *= x*x/(4.f*j*j);sum+=term;}
    return sum;
}

// Passed by value in the kernel parameter block. A band never overwrites
// the legacy constant-memory window (including when sensors share a device).
struct ReceiveWindow {
    float w[160];
    float sum;
};

__host__ ReceiveWindow receive_window(unsigned active, float beta) {
    ReceiveWindow window{};
    const float denom = bessel_i0(beta);
    for (unsigned j = 0; j < active; ++j) {
        const float x = 2.f * float(j) / float(active - 1) - 1.f;
        const float w = bessel_i0(beta * sqrtf(fmaxf(0.f, 1.f - x*x))) / denom;
        window.w[(160-active)/2 + j] = w;
        window.sum += w;
    }
    return window;
}

// Shared complex fractional delay for every input component.
template<int N>
__device__ __forceinline__ void delayed_signal(const float* const (&a)[N], int stride,
        int beam, int nr, float f, float (&out)[N]) {
    int start = int(floorf(f)) - 2;
    float sum = 0.f;
    #pragma unroll
    for (int c = 0; c < N; ++c) out[c] = 0.f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int r = start + j;
        const float w = fractional::windowed_sinc(f - r);
        sum += w;
        if (r < 0 || r >= nr) continue;
        #pragma unroll
        for (int c = 0; c < N; ++c) out[c] += w * __ldg(a[c] + r * stride + beam);
    }
    #pragma unroll
    for (int c = 0; c < N; ++c) out[c] /= sum;
}

template<int N>
__device__ __forceinline__ void sample_components(const float* const (&a)[N], int stride,
    int beam, int nr, float f, float (&out)[N]) {
    int i = static_cast<int>(floorf(f));
    float t = f-i;
    if (i >= 0 && i+1 < nr) {
        #pragma unroll
        for(int c=0;c<N;++c) {
            const float* p = a[c]+i*stride+beam;
            out[c]=__ldg(p)*(1.f-t)+__ldg(p+stride)*t;
        }
        return;
    }
    bool v0 = i >= 0 && i < nr;
    bool v1 = i+1 >= 0 && i+1 < nr;
    #pragma unroll
    for(int c=0;c<N;++c) {
        float x=v0 ? __ldg(a[c]+i*stride+beam) : 0.f;
        float y=v1 ? __ldg(a[c]+(i+1)*stride+beam) : 0.f;
        out[c]=x*(1.f-t)+y*t;
    }
}
__device__ __forceinline__ void sample_range_3comp(const float* const (&a)[6], int stride,
    int beam,int nr,float f,float (&out)[6]) { sample_components(a,stride,beam,nr,f,out); }
__device__ __forceinline__ void sample_range_4comp(const float* const (&a)[8], int stride,
    int beam,int nr,float f,float (&out)[8]) { sample_components(a,stride,beam,nr,f,out); }

__global__ void precompute_beam_l1_kernel(unsigned nb,unsigned nr,
    const float* dr,const float* di,const float* mr,const float* mi,
    const float* vr,const float* vi,float* l1) {
    unsigned b=blockIdx.x*32+threadIdx.x,r=blockIdx.y*8+threadIdx.y;
    if(b>=nb || r>=nr)return;
    unsigned i=r*nb+b;
    float a=dr[i],c=di[i],d=mr[i],e=mi[i],f=vr[i],g=vi[i];
    l1[i]=fabsf(a)+fabsf(c)+fabsf(d)+fabsf(e)+fabsf(f)+fabsf(g);
}

// Fixed fabrication error in seconds. Gaussian smoothing of one realization
// of spatial white noise gives covariance exp(-dx^2/(2*correlation^2)) away
// from the ends. Remove piston and tilt, then set the aperture RMS once.
// This is independent of ping, band, range, steering direction and taper.
struct DelayScreen {
    float seconds[160];
};
static DelayScreen delay_screen(float pitch, float rms_ns, float correlation, unsigned seed=0xa829u) {
    DelayScreen result{};
    if (rms_ns<=0.f) return result;
    double mean=0., tilt=0., inertia=0., norm=0.;
    for (int i=0; i<160; ++i) {
        double y=0.;
        for (int j=-160; j<320; ++j) {
            double u=(i-j)*pitch/correlation;
            y+=exp(-u*u)*(u32_to_unit_float(hash3_u32(j,0,0,seed))-.5f);
        }
        result.seconds[i]=float(y);
        double x=i-79.5;
        mean+=y; tilt+=y*x; inertia+=x*x;
    }
    for (int i=0; i<160; ++i) {
        float& y=result.seconds[i];
        y-=float(mean/160.+tilt*(i-79.5)/inertia);
        norm+=double(y)*y;
    }
    // A sub-resolution aperture can collapse to a constant screen.
    // Nothing remains after removing piston and tilt in that case.
    if (!(norm>0.)) return {};
    for (float& y : result.seconds) y*=float(rms_ns*1.e-9*sqrt(160./norm));
    return result;
}

// Platform pickup at an end bank of sixteen channels. Complex
// Gaussian innovations have unit RMS. Overlapping quadrature weights
// preserve variance, with an independent epoch offset per gate. Sixteen
// channels and twelve pings are priors, not changes to the DAS window.
// The key and ping counter are already part of the receiver snapshot.
__device__ float2 pickup(unsigned channel, unsigned gate, unsigned key, unsigned ping) {
    constexpr unsigned span=12;
    unsigned offset=hash3_u32(gate,key,0,0x35bc341au)%span;
    unsigned tick=ping%span+offset;
    unsigned epoch=ping/span+tick/span;
    float angle=.5f*kPi*float(tick%span)/span;
    float2 z{};
    for (unsigned j=0;j<2;++j) {
        unsigned u[4];
        philox4x32_10(channel,gate,key,epoch+j,0x04fadd19u,0xd401e581u,u);
        float a=sqrtf(-logf(fmaxf(1.e-9f,u32_to_unit_float(u[0]))))*
            (j ? sinf(angle) : cosf(angle));
        float phase=kTwoPi*u32_to_unit_float(u[1]);
        z.x+=a*cosf(phase);
        z.y+=a*sinf(phase);
    }
    return z;
}

/**
 * @brief Synthesize per-element hydrophone Channel_IQ[num_elements, num_range_bins] via
 * exact spherical wavefront delays from sparse active scatterer bins in each range gate.
 */
__global__ void element_channel_synth_kernel(
    DelayScreen screen, float omega,
    bool continuous,
    bool fractional_delay, float cosine_power,
    AcousticAdvancedPhysicsConfig advanced,
    uint32_t     num_beams,
    uint32_t     num_range_bins,
    uint32_t     num_elements,
    float        range_min_m,
    float        range_max_m,
    float        azimuth_fov_rad,
    float        wavenumber_k,
    float        element_pitch_m,
    uint32_t     random_seed, uint32_t noise_ping, float circuit_rms,
    const float* d_in_re, const float* d_in_im,
    const float* m_in_re, const float* m_in_im,
    const float* v_in_re, const float* v_in_im,
    const float* n_in_re, const float* n_in_im,
    const float* bin_l1,
    float*       ch_d_re, float* ch_d_im,
    float*       ch_m_re, float* ch_m_im,
    float*       ch_v_re, float* ch_v_im,
    float*       ch_n_re, float* ch_n_im,
    float*       ch_tot_re, float* ch_tot_im, double offset_k=0., float platform=0.f,
    AcousticAcquisition acq={})
{
    __shared__ uint32_t s_beam[MAX_ELEM_BEAMS];
    __shared__ float    s_cos_az[MAX_ELEM_BEAMS];
    __shared__ float    s_sin_az[MAX_ELEM_BEAMS];
    __shared__ uint32_t s_num_active;
    __shared__ float    noise_power[256];
    __shared__ bool     active[MAX_ELEM_BEAMS];

    uint32_t r = blockIdx.x;
    if (r >= num_range_bins) return;

    float dr = (range_max_m - range_min_m) / static_cast<float>(num_range_bins);
    float range_m = range_min_m + (static_cast<float>(r) + 0.5f) * dr;
    float half_hfov = 0.5f * azimuth_fov_rad;
    float d_az = azimuth_fov_rad / static_cast<float>(num_beams);
    uint32_t row_base = r * num_beams;

    float local_n_pow = 0.0f;
    for (uint32_t b = threadIdx.x; b < num_beams; b += blockDim.x) {
        uint32_t idx = row_base + b;
        float dre = d_in_re[idx], dim = d_in_im[idx];
        float mre = m_in_re[idx], mim = m_in_im[idx];
        float vre = v_in_re[idx], vim = v_in_im[idx];
        float nre = n_in_re[idx], nim = n_in_im[idx];
        local_n_pow += nre * nre + nim * nim;

        // Scan the receive-delay neighborhood before compacting active beams.
        int radius = static_cast<int>(ceilf(.25f * (num_elements-1) * element_pitch_m / dr)) + (fractional_delay ? 4 : 2);
        float amp2 = dre*dre + dim*dim + mre*mre + mim*mim + vre*vre + vim*vim;
        for (int rr = max(0, int(r)-radius); rr <= min(int(num_range_bins)-1, int(r)+radius); ++rr) {
            int j = rr*num_beams+b;
            amp2 += __ldg(bin_l1+j);
        }
        active[b]=amp2>1e-22f;
    }
    noise_power[threadIdx.x]=local_n_pow;
    __syncthreads();
    // Stable beam order and fixed noise reduction even when warp scheduling
    // changes after a different packet count or event allocation.
    if (threadIdx.x==0) {
        unsigned count=0;
        for (unsigned b=0;b<num_beams;++b) if (active[b]) s_beam[count++]=b;
        s_num_active=count;
        for (unsigned j=1;j<blockDim.x;++j) noise_power[0]+=noise_power[j];
    }
    __syncthreads();
    uint32_t n_act=s_num_active;
    for (unsigned j=threadIdx.x;j<n_act;j+=blockDim.x) {
        float az=half_hfov-(float(s_beam[j])+.5f)*d_az;
        sincosf(az,&s_sin_az[j],&s_cos_az[j]);
    }
    __syncthreads();
    // The element preamp compensates all incident acoustic pressure,
    // including ambient noise. Internal noise enters after this stage.
    float tgc=1.f;
    if (acq.tgc_exponent>0.f) {
        float r=fminf(acq.tgc_end_m,fmaxf(range_m,acq.tgc_start_m));
        tgc=powf(r/acq.tgc_reference_m,acq.tgc_exponent);
    }
    float noise_rms=hypotf(tgc*sqrtf(noise_power[0]*num_elements/float(num_beams)),circuit_rms);
    float half_arr = 0.5f * static_cast<float>(num_elements - 1u);

    uint32_t tpe = num_elements <= 16u ? 16u : num_elements <= 32u ? 8u :
        num_elements <= 64u ? 4u : num_elements <= 128u ? 2u : 1u;
    uint32_t elems_per_pass=blockDim.x/tpe, elem_local=threadIdx.x/tpe, sub_tid=threadIdx.x%tpe;
    for (uint32_t elem = elem_local; elem < num_elements; elem += elems_per_pass) {
        float y_m = (static_cast<float>(elem) - half_arr) * element_pitch_m;
        float2 ad = make_float2(0.0f, 0.0f);
        float2 am = make_float2(0.0f, 0.0f);
        float2 av = make_float2(0.0f, 0.0f);

        for (uint32_t k = sub_tid; k < n_act; k += tpe) {
            // Invert 2*r_chan = r_src + |r_src*u - element| exactly.
            float denom = 4.f*range_m - 2.f*y_m*s_sin_az[k];
            float r_src = (4.f*range_m*range_m-y_m*y_m)/fmaxf(denom,1e-12f);
            if (r_src <= 0.f) continue;
            float f = (r_src-range_min_m)/dr-.5f;
            float xs = r_src*s_cos_az[k];
            float dy = r_src * s_sin_az[k] - y_m;
            float r_m = hypotf(xs, dy);
            float phi = wavenumber_k*(r_m-r_src);
            float envelope = fmaxf(.25f,xs/fmaxf(r_m,1e-6f));
            if (cosine_power != 1.f) envelope = powf(envelope, cosine_power);
            // Preserve baseline argument reduction and phase evaluation.
            float cp = envelope*cosf(phi);
            float sp = envelope*sinf(phi);

            const float* a[6]={d_in_re,d_in_im,m_in_re,m_in_im,v_in_re,v_in_im};
            float samples[6];
            if (fractional_delay) delayed_signal(a,num_beams,s_beam[k],num_range_bins,f,samples);
            else sample_range_3comp(a,num_beams,s_beam[k],num_range_bins,f,samples);
            float2 sd = make_float2(samples[0], samples[1]);
            ad.x += sd.x * cp - sd.y * sp;
            ad.y += sd.x * sp + sd.y * cp;

            float2 sm = make_float2(samples[2], samples[3]);
            am.x += sm.x * cp - sm.y * sp;
            am.y += sm.x * sp + sm.y * cp;

            float2 sv = make_float2(samples[4], samples[5]);
            av.x += sv.x * cp - sv.y * sp;
            av.y += sv.x * sp + sv.y * cp;
        }

        for (uint32_t offset=tpe>>1; offset>0u; offset>>=1) {
            ad.x += __shfl_down_sync(__activemask(), ad.x, offset, tpe);
            ad.y += __shfl_down_sync(__activemask(), ad.y, offset, tpe);
            am.x += __shfl_down_sync(__activemask(), am.x, offset, tpe);
            am.y += __shfl_down_sync(__activemask(), am.y, offset, tpe);
            av.x += __shfl_down_sync(__activemask(), av.x, offset, tpe);
            av.y += __shfl_down_sync(__activemask(), av.y, offset, tpe);
        }
        if(sub_tid != 0u) continue;

        if (continuous) {
            // Ringdown and compatibility background are supplied at the
            // centre carrier. Restore their gate phase before mixing with
            // physical arrivals. The focus convention never depends on
            // whether a packet happens to be in the scene.
            if (av.x!=0 || av.y!=0) {
                float sn,cs;
                sincosf(float(remainder(2.*offset_k*(range_min_m+(r+.5)*dr),2.*surface::pi)),&sn,&cs);
                av=make_float2(av.x*cs-av.y*sn,av.x*sn+av.y*cs);
            }
            unsigned j = elem*num_range_bins+r;
            ad = make_float2(ch_d_re[j],ch_d_im[j]);
            am = make_float2(ch_m_re[j],ch_m_im[j]);
            av.x += ch_v_re[j];
            av.y += ch_v_im[j];
        }
        // Deterministic hardware residual, fixed across ranges and pings.
        // Independent deterministic integer-hash mismatch; no spatial ripple.
        uint32_t h = static_cast<uint32_t>(elem) ^ 0xa511e9b3u;
        h ^= h >> 16; h *= 0x7feb352du;
        h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
        float gain = 1.0f + 1.7320508f * advanced.elem_gain_mismatch_std * (2.0f * float(h >> 8) / 16777216.0f - 1.0f);
        h ^= 0x63d83595u;
        h ^= h >> 16; h *= 0x7feb352du;
        h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
        float phase = 1.7320508f * advanced.elem_phase_mismatch_rad * (2.0f * float(h >> 8) / 16777216.0f - 1.0f);
        // Quadratic wavefront error (residual curvature). Remove piston;
        // symmetry cancels steering tilt. Normalize over the discrete array.
        if (num_elements > 2u) {
            float n = float(num_elements);
            float x = 2.f * float(elem) - (n - 1.f);
            float variance = (4.f/45.f) * (n*n-1.f) * (n*n-4.f);
            phase += advanced.phase_aberration_rad * (x*x - (n*n-1.f)/3.f) * rsqrtf(variance);
        }
        // Apply the same physical delay to all acoustic arrivals before DAS.
        if (omega>0.f) phase += omega*screen.seconds[elem];
        float gc = gain * cosf(phase), gs = gain * sinf(phase);
        ad=make_float2(tgc*ad.x,tgc*ad.y);
        am=make_float2(tgc*am.x,tgc*am.y);
        av=make_float2(tgc*av.x,tgc*av.y);
        ad = make_float2(ad.x * gc - ad.y * gs, ad.x * gs + ad.y * gc);
        am = make_float2(am.x * gc - am.y * gs, am.x * gs + am.y * gc);
        av = make_float2(av.x * gc - av.y * gs, av.x * gs + av.y * gc);

        // Independent counter for noise only. Never advance geometry/array seeds.
        uint32_t rng_e[4];
        philox4x32_10(elem, r, random_seed ^ 0xE1E3A77Bu, 0x13579BDFu ^ noise_ping, 0x9E3779B9u, 0xBB67AE85u, rng_e);
        float u1 = fmaxf(1e-6f, u32_to_unit_float(rng_e[0]));
        float u2 = u32_to_unit_float(rng_e[1]);
        float g_mag = sqrtf(-2.0f * logf(u1)) * 0.70710678f * noise_rms;
        float g_ang = kTwoPi * u2;
        float n_re = g_mag * cosf(g_ang);
        float n_im = g_mag * sinf(g_ang);

        // Correlate receiver noise in fast time only, leaving target IQ untouched.
        const float tap = advanced.noise_fir_tap;
        if (tap > 0.f && r > 0u) {
            philox4x32_10(elem, r-1u, random_seed ^ 0xE1E3A77Bu, 0x13579BDFu ^ noise_ping, 0x9E3779B9u, 0xBB67AE85u, rng_e);
            const float prev = sqrtf(-logf(fmaxf(1e-6f,u32_to_unit_float(rng_e[0])))) * noise_rms;
            // The tap is specified in baseband. focus_band removes 2*dk*r
            // at each gate, so carry the previous sample forward by one
            // gate in the current subband before adding it. Otherwise the
            // lag-one covariance cancels across the band at some spacings.
            const float step = float(remainder(2.*offset_k*dr, 2.*surface::pi));
            const float angle = kTwoPi * u32_to_unit_float(rng_e[1]) + step;
            const float scale = rsqrtf(1.f + tap*tap);
            n_re = (n_re + tap*prev*cosf(angle))*scale;
            n_im = (n_im + tap*prev*sinf(angle))*scale;
        }
        // Separate from the broadband electronic FIR. A small shared
        // voltage produces a broadside component, while the channel-local
        // terms retain independent phases. Normalize integrated bank power
        // to platform^2 times the array's electronic noise power.
        if (platform>0.f && circuit_rms>0.f && elem<16u) {
            float2 local=pickup(elem,r,random_seed,noise_ping);
            float2 common=pickup(0xffffffffu,r,random_seed,noise_ping);
            // The platform and electronic noises see the same baseband
            // bandwidth. Carry the previous gate into this band's phase.
            if (tap>0.f && r>0u) {
                float2 l=pickup(elem,r-1,random_seed,noise_ping);
                float2 c=pickup(0xffffffffu,r-1,random_seed,noise_ping);
                float step=float(remainder(2.*offset_k*dr,2.*surface::pi));
                float u=tap*cosf(step), v=tap*sinf(step);
                float norm=rsqrtf(1.f+tap*tap);
                local=make_float2(norm*(local.x+u*l.x-v*l.y),norm*(local.y+u*l.y+v*l.x));
                common=make_float2(norm*(common.x+u*c.x-v*c.y),norm*(common.y+u*c.y+v*c.x));
            }
            float a=platform*circuit_rms*sqrtf(float(num_elements)/16.f);
            n_re+=a*(sqrtf(.875f)*local.x+sqrtf(.125f)*common.x);
            n_im+=a*(sqrtf(.875f)*local.y+sqrtf(.125f)*common.y);
        }
        float nx=n_re*gc-n_im*gs, ny=n_re*gs+n_im*gc;
        n_re = noise_rms>0.f ? nx : 0.f;
        n_im = noise_rms>0.f ? ny : 0.f;
        uint32_t ch_idx = elem * num_range_bins + r;
        ch_d_re[ch_idx] = ad.x; ch_d_im[ch_idx] = ad.y;
        ch_m_re[ch_idx] = am.x; ch_m_im[ch_idx] = am.y;
        ch_v_re[ch_idx] = av.x; ch_v_im[ch_idx] = av.y;
        ch_n_re[ch_idx] = n_re; ch_n_im[ch_idx] = n_im;
        if (ch_tot_re && ch_tot_im) {
            ch_tot_re[ch_idx] = ad.x + am.x + av.x + n_re;
            ch_tot_im[ch_idx] = ad.y + am.y + av.y + n_im;
        }
    }
}

/**
 * @brief Focused near-field Delay-and-Sum (DAS) beamformer with Kaiser (beta=0 is rectangular) aperture shading.
 */
__global__ void element_das_beamform_kernel(
    bool fractional_delay, float cosine_power, ReceiveWindow window,
    AcousticAdvancedPhysicsConfig advanced,
    uint32_t     num_beams,
    uint32_t     num_range_bins,
    uint32_t     num_elements,
    float        range_min_m,
    float        range_max_m,
    float        azimuth_fov_rad,
    float        wavenumber_k,
    float        element_pitch_m,
    float        sidelobe_level_db,
    const float* ch_d_re, const float* ch_d_im,
    const float* ch_m_re, const float* ch_m_im,
    const float* ch_v_re, const float* ch_v_im,
    const float* ch_n_re, const float* ch_n_im,
    float*       out_d_re, float* out_d_im,
    float*       out_m_re, float* out_m_im,
    float*       out_v_re, float* out_v_im,
    float*       out_n_re, float* out_n_im, float delay_step_m=0.f)
{
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = blockIdx.y;
    if (b >= num_beams || r >= num_range_bins) return;

    float dr = (range_max_m - range_min_m) / static_cast<float>(num_range_bins);
    float range_m = range_min_m + (static_cast<float>(r) + 0.5f) * dr;
    float half_hfov = 0.5f * azimuth_fov_rad;
    float d_az = azimuth_fov_rad / static_cast<float>(num_beams);
    float half_arr = 0.5f * static_cast<float>(num_elements - 1u);

    // Unity gain on a coherent wave for every component, including noise.
    const bool custom = window.sum > 0.f;
    float scale_sig = 1.0f / (custom ? window.sum : c_kaiser_w1_sum);
    uint32_t row_base = r * num_beams;

    float az = half_hfov - (static_cast<float>(b) + 0.5f) * d_az;
    float cos_az, sin_az;
    sincosf(az, &sin_az, &cos_az);
    float xb = range_m * cos_az;
    float yb = range_m * sin_az;

    float2 bd = make_float2(0.0f, 0.0f);
    float2 bm = make_float2(0.0f, 0.0f);
    float2 bv = make_float2(0.0f, 0.0f);
    float2 bn = make_float2(0.0f, 0.0f);

    #pragma unroll 4
    for (uint32_t e = 0u; e < num_elements; ++e) {
        float y_m = (static_cast<float>(e) - half_arr) * element_pitch_m;
        float dy = yb - y_m;
        float r_m = hypotf(xb, dy);
        // One true delay on the steering clock, shared across subbands.
        // The carrier and the two-way gate must use the same rounding.
        float delay = r_m-range_m;
        if (delay_step_m>0) delay=nearbyintf(delay/delay_step_m)*delay_step_m;
        float phi = -wavenumber_k * delay;
        float f = (range_m + .5f*delay-range_min_m)/dr-.5f;
        float envelope = fmaxf(0.25f,xb/fmaxf(r_m,1e-6f));
        if (cosine_power != 1.f) envelope = powf(envelope, cosine_power);
        // Preserve baseline argument reduction and phase evaluation.
        float cp = envelope*cosf(phi);
        float sp = envelope*sinf(phi);

        const float* a[8]={ch_d_re+e*num_range_bins,ch_d_im+e*num_range_bins,ch_m_re+e*num_range_bins,ch_m_im+e*num_range_bins,ch_v_re+e*num_range_bins,ch_v_im+e*num_range_bins,ch_n_re+e*num_range_bins,ch_n_im+e*num_range_bins};
        float samples[8];
        if (fractional_delay) delayed_signal(a,1,0,num_range_bins,f,samples);
        else sample_range_4comp(a,1,0,num_range_bins,f,samples);
        const float weight = custom ? window.w[e] : c_kaiser_win[e];
        float2 sd = make_float2(weight*samples[0], weight*samples[1]);
        bd.x += sd.x * cp - sd.y * sp;
        bd.y += sd.x * sp + sd.y * cp;

        float2 sm = make_float2(weight*samples[2], weight*samples[3]);
        bm.x += sm.x * cp - sm.y * sp;
        bm.y += sm.x * sp + sm.y * cp;

        float2 sv = make_float2(weight*samples[4], weight*samples[5]);
        bv.x += sv.x * cp - sv.y * sp;
        bv.y += sv.x * sp + sv.y * cp;

        float2 sn = make_float2(weight*samples[6], weight*samples[7]);
        bn.x += sn.x * cp - sn.y * sp;
        bn.y += sn.x * sp + sn.y * cp;
    }

    uint32_t out_idx = row_base + b;
    out_d_re[out_idx] = bd.x * scale_sig; out_d_im[out_idx] = bd.y * scale_sig;
    out_m_re[out_idx] = bm.x * scale_sig; out_m_im[out_idx] = bm.y * scale_sig;
    out_v_re[out_idx] = bv.x * scale_sig; out_v_im[out_idx] = bv.y * scale_sig;
    out_n_re[out_idx] = bn.x * scale_sig; out_n_im[out_idx] = bn.y * scale_sig;
}

} // namespace

// Pairwise unitary acoustic mixing conserves sum |IQ|^2 exactly.
__global__ void couple_neighbors(float* re, float* im, unsigned nr, unsigned ne, float theta, unsigned parity) {
 unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
 unsigned pairs=(ne-parity)/2;
 if(j>=nr*pairs)return;
 unsigned row=j/pairs, e=2*(j%pairs)+parity;
 unsigned a=e*nr+row,b=(e+1)*nr+row;
 float ar=re[a],ai=im[a],br=re[b],bi=im[b];
 float c=cosf(theta),s=sinf(theta);
 re[a]=c*ar-s*bi; im[a]=c*ai+s*br;
 re[b]=c*br-s*ai; im[b]=c*bi+s*ar;
}

// Memoryless complex-envelope LNA per subband. A common complex gain
// is determined by the *sum* of all arrivals and noise. The four outputs
// remain additive, including in cancellation nulls. The AM/PM residual is
// a fixed spatial variation in overload group delay across the electronics.
__global__ void front_end(DelayScreen overload, float omega, float knee,
        unsigned nr, unsigned n, float* dr, float* di, float* mr, float* mi,
        float* vr, float* vi, float* xr, float* xi, float* tr, float* ti) {
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float* re[] = {dr,mr,vr,xr};
    float* im[] = {di,mi,vi,xi};
    float x=dr[i]+mr[i]+vr[i]+xr[i], y=di[i]+mi[i]+vi[i]+xi[i];
    float a=hypotf(x,y);
    // Rapp compression with smoothness 2, evaluated without large powers.
    float r=fminf(a,knee)/fmaxf(a,knee);
    float g=(knee/fmaxf(a,knee))*rsqrtf(sqrtf(1.f+r*r*r*r));
    float drive = a>knee ? 1.f/(1.f+r*r) : r*r/(1.f+r*r);
    float s,c;
    sincosf(omega>0.f ? omega*overload.seconds[i/nr]*drive : 0.f,&s,&c);
    float u=0, v=0;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        float real=re[j][i], imag=im[j][i];
        re[j][i]=g*(real*c-imag*s);
        im[j][i]=g*(real*s+imag*c);
        u+=re[j][i]; v+=im[j][i];
    }
    if (tr && ti) { tr[i]=u; ti[i]=v; }
}

// Transmit pressure = direct pulse plus a damped resonance. Linearity
// lets us apply the same envelope to each element's complex arrivals
// before the preamp, without filtering electronic or ambient noise.
// focus_band later removes 2*dk*r. Advance the history by +2*dk*dr
// here so a single carrier-referenced pole is shared by all subbands.
static __global__ void resonance(unsigned ne, unsigned nr, float q, float phase, float mix,
        float* dre, float* dim, float* mre, float* mim, float* vre, float* vim) {
    unsigned e=blockIdx.x*blockDim.x+threadIdx.x;
    if (e>=ne) return;
    float* re=blockIdx.y==0 ? dre : blockIdx.y==1 ? mre : vre;
    float* im=blockIdx.y==0 ? dim : blockIdx.y==1 ? mim : vim;
    float s,c;
    sincosf(phase,&s,&c);
    float2 z{0.f,0.f};
    for (unsigned row=0; row<nr; ++row) {
        unsigned i=e*nr+row;
        float x=re[i], y=im[i];
        float r=(1.f-q)*x+q*(c*z.x-s*z.y);
        float j=(1.f-q)*y+q*(s*z.x+c*z.y);
        z={r,j};
        re[i]=x+mix*(r-x);
        im[i]=y+mix*(j-y);
    }
}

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
    cudaStream_t              stream)
{
    uint32_t elems = min(MAX_ELEMENTS, max(16u, num_elements));
    float c0 = fmaxf(1000.0f, sound_speed_mps);
    float f0 = fmaxf(1e4f, kp.center_freq_hz);
    float lambda_m = c0 / f0;
    // Keep the same phase centres for propagation, correlated time errors,
    // fractional delay sampling and focusing across every subband.
    float d_elem = receiver.pitch_lambda * lambda_m;
    float k = kTwoPi / lambda_m;

    unsigned bands=surface::bands(kp.advanced.fractional_bandwidth,kp.advanced.num_subbands);
    unsigned n=kp.num_beams*kp.num_range_bins;
    float* scratch=nullptr;
    float* outs[8]={d_direct_out_re,d_direct_out_im,d_mp_out_re,d_mp_out_im,d_reverb_out_re,d_reverb_out_im,d_noise_out_re,d_noise_out_im};
    // Serialize shared buffers and constant symbols across streams. The event also
    // keeps asynchronous consumers alive until the next caller may reuse storage.
    struct DeviceCache {
        std::mutex lock;
        cudaEvent_t done=nullptr;
        float* bin=nullptr;
        float* scratch=nullptr;
        v14::Sum* deposits=nullptr;
        size_t bin_capacity=0, scratch_capacity=0, deposit_capacity=0;
        uint32_t elements=0;
        float beta=-1.f;
    };
    static std::mutex registry;
    static std::map<int,DeviceCache> caches;
    int device;
    auto device_status=cudaGetDevice(&device);
    if(device_status!=cudaSuccess)return device_status;
    DeviceCache* cache;
    {
        std::lock_guard<std::mutex> guard(registry);
        cache=&caches[device];
    }
    std::lock_guard<std::mutex> guard(cache->lock);
    auto& done=cache->done;
    if(!done) { auto e=cudaEventCreateWithFlags(&done,cudaEventDisableTiming); if(e!=cudaSuccess)return e; }
    auto status=cudaStreamWaitEvent(stream,done,0); if(status!=cudaSuccess)return status;
    struct Completion {
        cudaEvent_t event; cudaStream_t stream;
        ~Completion(){ cudaEventRecord(event,stream); }
    } completion{done,stream};
    auto& d_bin_l1=cache->bin;
    auto& bin_cap=cache->bin_capacity;
    auto& s_scratch=cache->scratch;
    auto& s_scratch_cap=cache->scratch_capacity;
    auto grow=[done](auto*& ptr,size_t& cap,size_t need)->cudaError_t {
        if(need<=cap)return cudaSuccess;
        auto next=ptr;
        auto e=cudaMalloc(&next,need*sizeof(*ptr)); if(e!=cudaSuccess)return e;
        if(ptr){e=cudaEventSynchronize(done);if(e!=cudaSuccess){cudaFree(next);return e;}
            e=cudaFree(ptr);if(e!=cudaSuccess){cudaFree(next);return e;}}
        ptr=next;cap=need;return cudaSuccess;
    };
    status=grow(d_bin_l1,bin_cap,n); if(status!=cudaSuccess)return status;
    auto& s_cached_elems=cache->elements;
    auto& s_cached_beta=cache->beta;
    float attenuation=fabsf(kp.sidelobe_level_db);
    float beta=kp.advanced.kaiser_beta>=0.f ? kp.advanced.kaiser_beta :
        (attenuation>50.f ? .1102f*(attenuation-8.7f) : attenuation>21.f ?
         .5842f*powf(attenuation-21.f,.4f)+.07886f*(attenuation-21.f) : 0.f);
    if(elems!=s_cached_elems || beta!=s_cached_beta) {
        float host_win[MAX_ELEMENTS],w1=0.f;
        float inv=elems>1u ? 1.f/float(elems-1u) : 0.f;
        for(unsigned e=0;e<elems;++e){
            float coordinate=2.f*float(e)*inv-1.f;
            float w=bessel_i0(beta*sqrtf(fmaxf(0.f,1.f-coordinate*coordinate)))/bessel_i0(beta);
            host_win[e]=w;w1+=w;
        }
        w1=fmaxf(1e-6f,w1);
        status=cudaMemcpyToSymbolAsync(c_kaiser_win,host_win,elems*sizeof(float),0,cudaMemcpyHostToDevice,stream);
        if(status!=cudaSuccess)return status;
        status=cudaMemcpyToSymbolAsync(c_kaiser_w1_sum,&w1,sizeof(float),0,cudaMemcpyHostToDevice,stream);
        if(status!=cudaSuccess)return status;
        status=cudaStreamSynchronize(stream); if(status!=cudaSuccess)return status;
        s_cached_elems=elems;s_cached_beta=beta;
    }
    const bool integrate = bands > 1 || kp.clean;
    const unsigned channels = elems*kp.num_range_bins;
    if (kp.events.data) {
        status=grow(cache->deposits,cache->deposit_capacity,6ull*channels);
        if (status!=cudaSuccess) return status;
    }
    if(integrate){
        const size_t sums = (kp.clean ? 16u : 8u)*n;
        status=grow(s_scratch,s_scratch_cap,sums+(kp.clean ? 8u*channels : 0u));if(status!=cudaSuccess)return status;
        scratch=s_scratch;
        status=cudaMemsetAsync(scratch,0,sums*sizeof(float),stream);if(status!=cudaSuccess)return status;
    }
    precompute_beam_l1_kernel<<<dim3((kp.num_beams+31)/32,(kp.num_range_bins+7)/8),dim3(32,8),0,stream>>>(
        kp.num_beams,kp.num_range_bins,d_direct_in_re,d_direct_in_im,d_mp_in_re,d_mp_in_im,d_reverb_in_re,d_reverb_in_im,d_bin_l1);
    status=cudaGetLastError();if(status!=cudaSuccess)return status;
    if ((kp.delay_ns>0.f || kp.am_pm>0.f) && elems!=160) return cudaErrorInvalidValue;
    const auto screen=delay_screen(d_elem,kp.delay_ns,kp.delay_corr);
    const auto overload=delay_screen(d_elem,kp.am_pm,.002f,0x336ffu);
    float k_center=k;
    float weight_sum=0.f;
    for(unsigned m=0;m<bands;++m){float t=bands>1?float(m)/float(bands-1)-0.5f:0.f;weight_sum+=expf(-8.f*t*t);}
    // Leave exported Channel IQ at the centre frequency after band integration.
    for(unsigned pass=0;pass<bands;++pass){
    const unsigned band = pass==bands-1 ? bands/2 : pass+(pass>=bands/2);
    double offset=surface::offset(band,bands);
    k=k_center*(1.f+offset*kp.advanced.fractional_bandwidth);
    double offset_k=kp.events.compressed ? 0. : 2.*surface::pi*f0/c0*offset*kp.advanced.fractional_bandwidth;
    auto physics = kp.advanced;
    float cosine_power = 1.f;
    ReceiveWindow window{};
    if (receiver.aperture) {
        if (elems != 160 || bands != 5) return cudaErrorInvalidValue;
        window = receive_window(unsigned(receiver.active[band]), receiver.beta[band]);
        // Constant time errors produce phase residuals proportional to frequency.
        physics.elem_phase_mismatch_rad *= receiver.phase[band];
        physics.phase_aberration_rad *= receiver.phase[band];
        cosine_power = receiver.cosine[band];
    } else {
        // A fixed path error has phase proportional to acoustic frequency.
        physics.phase_aberration_rad *= k / k_center;
    }
    if (kp.events.data) {
        status=cudaMemsetAsync(cache->deposits,0,6ull*channels*sizeof(v14::Sum),stream);
        if (status!=cudaSuccess) return status;
        float dr = (kp.range_max_m-kp.range_min_m)/kp.num_range_bins;
        v14::synthesize<<<kp.events.capacity,elems,0,stream>>>(
            kp.events,elems,kp.num_range_bins,dr,kp.range_min_m,d_elem,k_center,k,
            cosine_power,kp.pulse_length_m/dr,physics.range_sidelobe_level,
            nullptr,nullptr,nullptr,nullptr,band,cache->deposits);
        status=cudaGetLastError();
        if (status!=cudaSuccess) return status;
        v14::resolve<<<(channels+255)/256,256,0,stream>>>(cache->deposits,channels,
            d_ch_d_re,d_ch_d_im,d_ch_m_re,d_ch_m_im,d_ch_v_re,d_ch_v_im);
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        if (kp.acquisition.resonance_fraction>0.f) {
            float length=.5f*c0*kp.acquisition.resonance_time_s;
            resonance<<<dim3((elems+31)/32,3),32,0,stream>>>(elems,kp.num_range_bins,
                expf(-dr/length),float(2.*offset_k*dr),kp.acquisition.resonance_fraction,
                d_ch_d_re,d_ch_d_im,d_ch_m_re,d_ch_m_im,d_ch_v_re,d_ch_v_im);
            status=cudaGetLastError();
            if (status!=cudaSuccess) return status;
        }
    }
    element_channel_synth_kernel<<<kp.num_range_bins, 256, 0, stream>>>(
        screen, kp.delay_ns>0.f ? k*c0 : 0.f,
        kp.events.data != nullptr,
        receiver.fractional, cosine_power, physics, kp.num_beams, kp.num_range_bins, elems,
        kp.range_min_m, kp.range_max_m, kp.azimuth_fov_rad,
        k, d_elem, kp.noise_seed ^ (band * 0x9e3779b9u), kp.noise_ping, kp.circuit_rms,
        d_direct_in_re, d_direct_in_im, d_mp_in_re, d_mp_in_im,
        d_reverb_in_re, d_reverb_in_im, d_noise_in_re, d_noise_in_im, d_bin_l1,
        d_ch_d_re, d_ch_d_im, d_ch_m_re, d_ch_m_im,
        d_ch_v_re, d_ch_v_im, d_ch_n_re, d_ch_n_im,
        d_ch_total_re, d_ch_total_im, offset_k, fminf(1.f,fmaxf(0.f,kp.self_noise_level)), kp.acquisition
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if(kp.advanced.elem_crosstalk_coeff>0.f) {
        float* cr[]={d_ch_d_re,d_ch_m_re,d_ch_v_re,d_ch_n_re,d_ch_total_re};
        float* ci[]={d_ch_d_im,d_ch_m_im,d_ch_v_im,d_ch_n_im,d_ch_total_im};
        for(unsigned parity=0;parity<2;++parity)for(unsigned c=0;c<5;++c)
            if (cr[c] && ci[c]) couple_neighbors<<<(kp.num_range_bins*((elems-parity)/2)+255)/256,256,0,stream>>>(cr[c],ci[c],kp.num_range_bins,elems,asinf(fminf(.45f,kp.advanced.elem_crosstalk_coeff)),parity);
    }
    // Signal and noise still occupy separate linear channels. Fork here,
    // before their first joint operation (LNA drive). The clean inputs never include receiver noise.
    float* signal[8]={d_ch_d_re,d_ch_d_im,d_ch_m_re,d_ch_m_im,
                      d_ch_v_re,d_ch_v_im,d_ch_n_re,d_ch_n_im};
    for (int clean=kp.clean!=nullptr; clean>=0; --clean) {
        float* inputs[8];
        float* outputs[8];
        float* sums=clean ? scratch+8*n : scratch;
        for (unsigned j=0;j<8;++j) {
            inputs[j]=clean ? scratch+16*n+j*channels : signal[j];
            outputs[j]=clean ? kp.clean+j*n : outs[j];
            if (!clean) continue;
            status = j<6 ? cudaMemcpyAsync(inputs[j],signal[j],channels*sizeof(float),
                                           cudaMemcpyDeviceToDevice,stream)
                         : cudaMemsetAsync(inputs[j],0,channels*sizeof(float),stream);
            if (status!=cudaSuccess) return status;
        }
        if (kp.knee>0.f) {
            unsigned count=channels;
            front_end<<<(count+255)/256,256,0,stream>>>(overload,kp.am_pm>0.f ? k*c0 : 0.f,kp.knee,
                kp.num_range_bins,count,inputs[0],inputs[1],inputs[2],inputs[3],
                inputs[4],inputs[5],inputs[6],inputs[7],clean ? nullptr : d_ch_total_re,clean ? nullptr : d_ch_total_im);
            err=cudaGetLastError();
            if (err!=cudaSuccess) return err;
        }
        dim3 das_block(128u);
        dim3 das_grid((kp.num_beams + 127u) / 128u, kp.num_range_bins);
        element_das_beamform_kernel<<<das_grid, das_block, 0, stream>>>(
            receiver.fractional, cosine_power, window, physics, kp.num_beams, kp.num_range_bins, elems,
            kp.range_min_m, kp.range_max_m, kp.azimuth_fov_rad,
            k, d_elem, kp.sidelobe_level_db,
            inputs[0], inputs[1], inputs[2], inputs[3],
            inputs[4], inputs[5], inputs[6], inputs[7],
            outputs[0], outputs[1], outputs[2], outputs[3],
            outputs[4], outputs[5], outputs[6], outputs[7], kp.acquisition.delay_step_s*c0
        );
        if (integrate) {
            float weight = expf(-8.f*offset*offset)/weight_sum;
            for (unsigned c=0; c<4; ++c) {
                v14::focus_band<<<(n+255)/256,256,0,stream>>>(outputs[2*c],outputs[2*c+1],
                    sums+2*c*n,n,kp.num_beams,(kp.range_max_m-kp.range_min_m)/kp.num_range_bins,
                    offset_k,weight,kp.range_min_m);
            }
        }
    }
    }
    if (integrate) {
        for (unsigned j=0;j<8;++j) {
            status=cudaMemcpyAsync(outs[j],scratch+j*n,n*sizeof(float),cudaMemcpyDeviceToDevice,stream);
            if (status!=cudaSuccess) return status;
        }
        if (kp.clean) {
            status=cudaMemcpyAsync(kp.clean,scratch+8*n,8*n*sizeof(float),cudaMemcpyDeviceToDevice,stream);
            if (status!=cudaSuccess) return status;
        }
    }
    return cudaGetLastError();
}

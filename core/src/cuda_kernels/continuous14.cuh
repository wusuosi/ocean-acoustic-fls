#pragma once
#include "scattering14.h"
#include "fractional_delay.h"

namespace v14 {
// The reference pressure already contains exp(i k0 L). Propagate the final
// leg to the actual element, including elevation, before sampling fast time.
__device__ inline Pressure element(const Return& h, float y, float k0, float k,
                                   float power, float& range) {
    float r = h.distance;
    float delta2 = y*(y-2.f*r*h.uy);
    float d = sqrtf(fmaxf(1e-12f,r*r+delta2));
    float delta = delta2/(d+r); // stable at broadside and long range
    range = h.range + .5f*delta;
    float g = powf(unit(h.ux*r/d), power) * (r/d);
    float s,c;
    sincosf(k*delta + (k-k0)*(2.f*h.range), &s, &c);
    return {g*(h.re*c-h.im*s),g*(h.im*c+h.re*s)};
}

// OptiX appends in arbitrary order. Deposit finite FP32 pressures as signed
// integer multiples of 2^-149, split across nine base-2^32 digits. Each
// event touches at most two digits, once per gate/component. Even INT32_MAX
// arrivals of the same sign fit a signed 64-bit digit. Unsigned atomicAdd
// implements two's complement addition. Fold once in a fixed order.
struct Sum {
    unsigned long long digit[9];
    __device__ void add(float x) {
        unsigned bits=__float_as_uint(x);
        unsigned exponent=(bits>>23)&255u;
        unsigned mantissa=(bits&0x7fffffu)|(exponent ? 0x800000u : 0u);
        if (!mantissa) return;
        unsigned shift=exponent ? exponent-1 : 0;
        unsigned i=shift/32;
        auto pair=static_cast<unsigned long long>(mantissa)<<(shift%32);
        long long sign=bits>>31 ? -1ll : 1ll;
        atomicAdd(digit+i,static_cast<unsigned long long>(sign*unsigned(pair)));
        if (pair>>32) atomicAdd(digit+i+1,static_cast<unsigned long long>(sign*unsigned(pair>>32)));
    }
    __device__ float value() const {
        double x=0;
        for (int i=8;i>=0;--i) x=x*0x1p32+double(static_cast<long long>(digit[i]));
        return float(x*0x1p-149);
    }
};

static __global__ void resolve(const Sum* sums, unsigned n, float* dr, float* di,
        float* mr, float* mi, float* vr, float* vi) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float* dst[]={dr,di,mr,mi,vr,vi};
    for (unsigned c=0;c<6;++c) dst[c][i]=sums[c*n+i].value();
}

// One lane per element and return. Time deposition and the subsequent DAS
// operate on complex pressure. No azimuth image exists at this stage.
static __global__ void synthesize(Events events, int ne, int nr, float dr, float r0,
        float pitch, float k0, float k, float power, float width, float sidelobe,
        float* dre, float* dim, float* mre, float* mim, unsigned band=0,
        Sum* sums=nullptr) {
    unsigned i = blockIdx.x;
    int e = threadIdx.x;
    if (i >= *events.count || e >= ne) return;
    Return h = events.data[i];
    float range;
    // A compressed pulse already includes the fast-time spectrum.
    // Keep the common carrier and evaluate only the differential
    // array phase at k. The focus rotation must use the same reference.
    if (h.count) {
        h.re=h.band[band].re;
        h.im=h.band[band].im;
    }
    float reference = events.compressed || h.count ? k : k0;
    auto p = element(h,(e-.5f*(ne-1))*pitch,reference,k,power,range);
    float f = (range-r0)/dr-.5f;
    int start = int(floorf(f))-2;
    float taps[6], sum = 0.f;
    #pragma unroll
    for (int j=0; j<6; ++j) {
        float x = (start+j-f)*1.665109222f/width;
        taps[j] = expf(-.5f*x*x) + sidelobe*cosf(kPi*x)*expf(-.125f*x*x);
        sum += taps[j];
    }
    if (fabsf(sum)<1e-20f) { taps[2]=taps[3]=.5f; sum=1.f; }
    // Outside the recording window the physical pulse is lost, not folded.
    #pragma unroll
    for (int j=0; j<6; ++j) {
        int r = start+j;
        if (r<0 || r>=nr) continue;
        float w = taps[j]/sum;
        if (sums) {
            unsigned base=2*h.indirect*ne*nr+e*nr+r;
            sums[base].add(p.re*w);
            sums[base+ne*nr].add(p.im*w);
        } else {
            // Monochromatic D/M kernel fixtures only.
            atomicAdd((h.indirect ? mre : dre)+e*nr+r,p.re*w);
            atomicAdd((h.indirect ? mim : dim)+e*nr+r,p.im*w);
        }
    }
}
}

namespace v14 {
// Matched-delay synthesis. Remove the subband offset at the focus time,
// retaining phase differences between returns, including across D and M.
// The source model for compatibility background and receiver noise is still power calibrated.
static __global__ void focus_band(const float* re, const float* im, float* sum,
        unsigned n, unsigned beams, float dr, double k_offset, float weight, float r0=0.f) {
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float s,c;
    sincosf(float(remainder(-2.*k_offset*(r0+(i/beams+.5)*dr),6.283185307179586)),&s,&c);
    sum[i] += weight*(re[i]*c-im[i]*s);
    sum[n+i] += weight*(re[i]*s+im[i]*c);
}
}

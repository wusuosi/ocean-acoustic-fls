#pragma once
#include <cmath>

namespace fractional {
#ifdef __CUDACC__
#define FLS_INLINE __host__ __device__ __forceinline__
#else
#define FLS_INLINE inline
#endif

FLS_INLINE float sinc(float x) {
    const float u = 3.141592653589793f * x;
    return fabsf(u) < 1e-4f ? 1.f : sinf(u) / u;
}

// Finite approximation to a band-limited delay. Six taps, floor(t)-2 .. +3.
// Sum normalization is for coherent pressure. The receiver zero pads beyond
// the record, whereas an in-record scatterer conserves its pressure at edges.
FLS_INLINE float windowed_sinc(float x) {
    return sinc(.94f * x) * expf(-1.5f * x * x);
}

// Interpolate the five samples used by RC2 at the fixed 1.02 m / 352 grid.
// Here the cardinal sinc preserves the samples at integral ray delays.
// The same Gaussian taper in both delay stages trades ideal
// interpolation bandwidth for reduced ringing on this coarse range grid.
FLS_INLINE float pulse(float x, float width_bins, float sidelobe) {
    const float sigma = width_bins / 1.665109222f;
    float w = 0.f;
    for (int i = -2; i <= 2; ++i) {
        const float z = i / sigma;
        const float sample = expf(-.5f*z*z) + sidelobe * cosf(3.14159265f*z) * expf(-.125f*z*z);
        const float t = x - i;
        w += sample * sinc(t) * expf(-1.5f*t*t);
    }
    return w;
}

// Transfer d from h[2] to h[3] without changing coherent pressure.
// y is the predicted received pulse, g its response to a unit transfer.
// Solve sum((j-center)*(y+d*g)^2) = 0 using the small root. The rational
// form also works for a linear equation at half phase.
FLS_INLINE float balance(const float (&h)[6], float center, float k) {
    const float g[6] = {0.f, -k, 3.f*k-1.f, 1.f-3.f*k, k, 0.f};
    float a = 0.f, b = 0.f, c = 0.f;
    for (int i = 0; i < 6; ++i) {
        const float x = float(i - 2) - center;
        const float neighbors = (i ? h[i-1] : 0.f) + (i < 5 ? h[i+1] : 0.f);
        const float y = h[i] + k*(neighbors - 2.f*h[i]);
        a += x*g[i]*g[i];
        b += x*y*g[i];
        c += x*y*y;
    }
    const float denom = b + sqrtf(fmaxf(0.f, b*b-a*c));
    return denom > 1e-8f ? -c / denom : 0.f;
}

// t is measured from floor(range/dr - 0.5). Only the fixed P1 fixture
// uses these coefficients. Correct the full pulse before edge truncation.
FLS_INLINE void pulse_taps(float t, float width, float sidelobe, float span,
                           float curvature, float (&h)[6]) {
    for (int i = 0; i < 6; ++i)
        h[i] = pulse(float(i - 2) - t, width, sidelobe);
    if (t == 0.f || t == 1.f) return;

    // Opposite synthesis and DAS delays have an approximately symmetric
    // autocorrelation. Its mean adjacent coefficient over one phase is
    // 0.132. Model extra spreading by a first harmonic that vanishes on
    // axis, averaged over the aperture delay interval [-span, span].
    // Precompensate its moment only. No extra convolution is applied.
    const float k = .13f * (1.f - sinc(2.f*span));

    // Relax the correction symmetrically towards half phase, where full
    // power centering would put both samples above half height too early.
    const float u = 4.f*t*(1.f-t);
    const float u2 = u*u;
    // Vanish quadratically at grid crossings so the two bracketing
    // stencils meet with the original pulse slope.
    const float v = 1.f-u;
    // The plane-wave span misses the quadratic edge delay on short
    // ranges. Relax less when that term contributes appreciable variance.
    // Bound this empirical near-field adjustment to avoid extrapolating
    // the paraxial model at very small ranges.
    const float near = fminf(.15f, 3.f*curvature*curvature / (1.f + span*span));
    // Restore more moment at small fractional delays where the two
    // receiver interpolations attenuate the pressure difference most.
    const float weight = (1.f - v*v*v) * (1.f + 2.f*k*v) * (1.f - (.50f-near)*u2*u2);
    const float transfer = weight * balance(h, t, 0.f);
    h[2] -= transfer;
    h[3] += transfer;

    float energy = 0.f, moment = 0.f;
    for (int i = 0; i < 6; ++i) {
        energy += h[i]*h[i];
        moment += float(i-2)*h[i]*h[i];
    }
    const float correction = balance(h, moment / energy, k);
    h[2] -= correction;
    h[3] += correction;
}
#undef FLS_INLINE
}

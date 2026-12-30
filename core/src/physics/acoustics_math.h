#pragma once

#include <math.h>
#include <stdint.h>

#ifdef __CUDACC__
#define AC_HD __host__ __device__ __forceinline__
#else
#define AC_HD inline
#endif

namespace acoustic_math {

constexpr float kPi     = 3.14159265358979323846f;
constexpr float kTwoPi  = 6.28318530717958647692f;
constexpr float kDeg2Rad = 0.01745329251994329577f;

// -----------------------------------------------------------------------------
// Vector helpers (compatible with CUDA float3 and plain host builds)
// -----------------------------------------------------------------------------
struct Vec3 {
    float x, y, z;
};

AC_HD Vec3 make_v3(float x, float y, float z) { return {x, y, z}; }
AC_HD Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
AC_HD Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
AC_HD Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
AC_HD Vec3 operator*(float s, Vec3 a) { return {a.x * s, a.y * s, a.z * s}; }
AC_HD float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
AC_HD Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
AC_HD float len3(Vec3 a) { return sqrtf(dot3(a, a)); }
AC_HD Vec3 normalize3(Vec3 a) {
    float l = len3(a);
    return (l > 1e-12f) ? (a * (1.0f / l)) : make_v3(0.0f, 0.0f, 1.0f);
}
AC_HD Vec3 reflect3(Vec3 v, Vec3 n) {
    // v points incoming toward surface, n points outward
    return v - (2.0f * dot3(v, n)) * n;
}

// -----------------------------------------------------------------------------
// Philox 4x32-10 stateless counter-based RNG (deterministic across threads)
// -----------------------------------------------------------------------------
AC_HD void philox4x32_round(uint32_t ctr[4], const uint32_t key[2]) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    uint64_t p0 = static_cast<uint64_t>(kM0) * ctr[0];
    uint64_t p1 = static_cast<uint64_t>(kM1) * ctr[2];
    uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    uint32_t lo0 = static_cast<uint32_t>(p0);
    uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    uint32_t lo1 = static_cast<uint32_t>(p1);
    ctr[0] = hi1 ^ ctr[1] ^ key[0];
    ctr[1] = lo1;
    ctr[2] = hi0 ^ ctr[3] ^ key[1];
    ctr[3] = lo0;
}

AC_HD void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                         uint32_t k0, uint32_t k1, uint32_t out[4]) {
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
    uint32_t key[2] = {k0, k1};
    for (int i = 0; i < 10; ++i) {
        philox4x32_round(out, key);
        key[0] += 0x9E3779B9u;
        key[1] += 0xBB67AE85u;
    }
}

AC_HD float u32_to_unit_float(uint32_t u) {
    return (static_cast<float>(u >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

// -----------------------------------------------------------------------------
// Halton / Radical Inverse QMC sampling
// -----------------------------------------------------------------------------
AC_HD float radical_inverse_base2(uint32_t bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return static_cast<float>(bits) * 2.3283064365386963e-10f;
}

AC_HD float radical_inverse_base3(uint32_t n) {
    float inv = 1.0f / 3.0f;
    float f = inv;
    float r = 0.0f;
    while (n > 0u) {
        uint32_t q = n / 3u;
        uint32_t rem = n - q * 3u;
        r += static_cast<float>(rem) * f;
        n = q;
        f *= inv;
    }
    return r;
}

// -----------------------------------------------------------------------------
// Underwater Acoustic Physics Models
// -----------------------------------------------------------------------------

/**
 * @brief Mackenzie (1981) nine-term sound speed equation (m/s).
 */
AC_HD float mackenzie_sound_speed(float temp_c, float salinity_psu, float depth_m) {
    float T = temp_c;
    float S = salinity_psu;
    float D = depth_m;
    return 1448.96f
         + 4.591f * T
         - 5.304e-2f * T * T
         + 2.374e-4f * T * T * T
         + 1.340f * (S - 35.0f)
         + 1.630e-2f * D
         + 1.675e-7f * D * D
         - 1.025e-2f * T * (S - 35.0f)
         - 7.139e-13f * T * D * D * D;
}

/**
 * @brief Francois & Garrison (1982) seawater sound absorption in dB/m (one-way).
 * At 15 C, 35 PSU, 5 m the 1.2/2.1 MHz extrapolations are 0.4424/1.2134 dB/m.
 */
AC_HD float francois_garrison_absorption_db_per_m(float freq_hz, float temp_c, float salinity_psu, float depth_m) {
    float f = freq_hz * 1e-3f; // kHz
    float T = temp_c;
    float S = salinity_psu;
    float D = depth_m;
    float pH = 8.0f;

    float c = 1412.0f + 3.21f * T + 1.19f * S + 0.0167f * D;

    // Boric acid
    float A1 = (8.86f / c) * powf(10.0f, 0.78f * pH - 5.0f);
    float P1 = 1.0f;
    float f1 = 2.8f * sqrtf(fmaxf(S, 0.1f) / 35.0f) * powf(10.0f, 4.0f - 1245.0f / (T + 273.0f));
    float term1 = A1 * P1 * (f1 * f * f) / (f1 * f1 + f * f);

    // Magnesium sulfate
    float A2 = 21.44f * (S / c) * (1.0f + 0.025f * T);
    float P2 = 1.0f - 1.37e-4f * D + 6.2e-9f * D * D;
    float f2 = (8.17f * powf(10.0f, 8.0f - 1990.0f / (T + 273.0f))) / (1.0f + 0.0018f * (S - 35.0f));
    float term2 = A2 * P2 * (f2 * f * f) / (f2 * f2 + f * f);

    // Pure water viscosity (dominant at 1.2 MHz and 2.1 MHz)
    float A3 = (T <= 20.0f)
        ? (4.937e-4f - 2.59e-5f * T + 9.11e-7f * T * T - 1.50e-8f * T * T * T)
        : (3.964e-4f - 1.146e-5f * T + 1.45e-7f * T * T - 6.50e-10f * T * T * T);
    float P3 = 1.0f - 3.83e-5f * D + 4.9e-10f * D * D;
    float term3 = A3 * P3 * f * f;

    // Total in dB/km -> convert to dB/m
    return (term1 + term2 + term3) * 1e-3f;
}

/**
 * @brief FP64 fractional-cycle carrier phase to eliminate FP32 precision loss at 2.1 MHz / 40 m.
 */
AC_HD float compute_wrapped_carrier_phase(double freq_hz, double tau_sec) {
    double cycles = freq_hz * tau_sec;
    double frac_cycles = cycles - floor(cycles);
    return static_cast<float>(frac_cycles * 6.28318530717958647692);
}

/**
 * @brief Deterministic 3D hash for world/object-space coherent micro-facet speckle field.
 */
AC_HD uint32_t hash3_u32(int32_t ix, int32_t iy, int32_t iz, uint32_t seed) {
    uint32_t h = static_cast<uint32_t>(ix) * 73856093u
               ^ static_cast<uint32_t>(iy) * 19349663u
               ^ static_cast<uint32_t>(iz) * 83492791u
               ^ (seed * 2654435761u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

} // namespace acoustic_math

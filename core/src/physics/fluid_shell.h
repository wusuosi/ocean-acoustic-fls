#pragma once
#include "acoustics_math.h"

namespace acoustic_math {

struct ShellReflection { float re, im; };

// Scalar lossless plane layer with semi-infinite air or incident-water backing.
// Positive propagation phase as in compute_wrapped_carrier_phase. Backing
// and exterior are propagating, while the layer may be evanescent.
// The layer transfer matrix is [C, -i*S/Y; -i*S*Y, C] in pressure and
// normal velocity. Normalize all admittances by incident-water admittance
// at normal incidence. Return pressure reflection at the outer interface.
AC_HD ShellReflection fluid_shell(float ci, float hz, float thickness_m,
                                  float zw, float cw, float zs, float cs,
                                  bool air) {
    ci = fminf(1.f, fmaxf(0.f, ci));
    const float st2 = (1.f-ci)*(1.f+ci);
    const float c2 = 1.f - (cs/cw)*(cs/cw)*st2;
    const float yb = air ? zw/400.f * sqrtf(fmaxf(0.f, 1.f-(343.f/cw)*(343.f/cw)*st2)) : ci;
    const float k = kTwoPi * hz * thickness_m / cs;
    const float c = sqrtf(fabsf(c2));
    // Divide both parts by cosh(k*c) for evanescent waves to avoid overflow.
    // At critical incidence sin(k*c)/c tends to k, including from below.
    const float C = c2 < 0.f ? 1.f : cosf(k*c);
    const float t = c == 0.f ? k : (c2 < 0.f ? tanhf(k*c) : sinf(k*c))/c;
    const float p = ci*yb*t*(zs/zw), q = t*c2*(zw/zs);
    const float nr = C*(ci-yb), ni = q-p;
    const float dr = C*(ci+yb), di = -p-q;
    const float norm = dr*dr + di*di;
    if (norm == 0.f) return {0.f, 0.f}; // identical media at grazing
    return {(nr*dr+ni*di)/norm, (ni*dr-nr*di)/norm};
}

} // namespace acoustic_math

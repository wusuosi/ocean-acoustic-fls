#include "fractional_delay.h"
#include <algorithm>
#include <cassert>
#include <cstdio>

int main() {
    const float width = .00225f * 352 / 1.02f;
    float pressure_bias = 0.f, power_bias = 0.f, old_bias = 0.f;
    for (int step = 0; step <= 1000; ++step) {
        const float t = step / 1000.f;
        float taps[6], mirror[6];
        fractional::pulse_taps(t, width, .06f, 0.f, 0.f, taps);
        fractional::pulse_taps(1.f-t, width, .06f, 0.f, 0.f, mirror);
        for (float curvature : {0.f, .1f, .21f, 5.f}) {
            for (float span : {0.f, .1f, .25f, .5f, .7f, 1.f, 1.8f, 2.4f}) {
                float off[6], reflected[6];
                fractional::pulse_taps(t, width, .06f, span, curvature, off);
                fractional::pulse_taps(1.f-t, width, .06f, -span, curvature, reflected);
                float p = 0, m = 0, power = 0, bias = 0;
                const float k = .13f * (1.f - fractional::sinc(2.f*span));
                for (int i = 0; i < 6; ++i) {
                    assert(fabsf(off[i] - reflected[5-i]) < 2e-6f);
                    const float y = off[i]*(1-2*k) + k*((i ? off[i-1] : 0) + (i<5 ? off[i+1] : 0));
                    p += off[i];
                    m += (i-2-t)*off[i];
                    power += y*y;
                    bias += (i-2-t)*y*y;
                }
                assert(fabsf(off[2]+off[3]-taps[2]-taps[3]) < 1e-6f);
                assert(p > .5f && fabsf(m/p) < .05f && fabsf(bias/power) < .09f);
            }
        }
        float sum = 0, delay = 0, pressure = 0, moment = 0, energy = 0, power_moment = 0;
        float prior = 0, prior_energy = 0, prior_moment = 0;
        for (int i = 0; i < 6; ++i) {
            const float x = i-2-t;
            const float w = fractional::windowed_sinc(x);
            const float h = fractional::pulse(x, width, .06f);
            const float v = taps[i];
            assert(fabsf(v - mirror[5-i]) < 1e-6f);
            if (i < 2 || i > 3 || step == 0 || step == 500 || step == 1000)
                assert(fabsf(v - h) < 1e-6f);
            sum += w;
            delay += x*w;
            prior += h;
            prior_energy += h*h;
            prior_moment += x*h*h;
            pressure += v;
            moment += x*v;
            energy += v*v;
            power_moment += x*v*v;
        }
        assert(sum > .5f && fabsf(delay/sum) < .08f);
        assert(pressure > .5f && fabsf(pressure-prior) < 1e-6f);
        // At either record edge the closer bracketing tap survives clipping.
        assert((t <= .5f ? taps[2] : taps[3]) > .25f);
        pressure_bias = std::max(pressure_bias, fabsf(moment / pressure));
        power_bias = std::max(power_bias, fabsf(power_moment / energy));
        old_bias = std::max(old_bias, fabsf(prior_moment / prior_energy));
    }
    assert(pressure_bias < .05f && power_bias < .09f && old_bias > .19f);
    assert(fractional::windowed_sinc(1.5f) < 0.f);
    assert(fabsf(fractional::pulse(0.f, width, .06f)-1.06f) < 1e-6f);
    printf("PASS switches, symmetry, 1001 phases. Max pressure bias %.6f, power %.6f -> %.6f rows\n",
           pressure_bias, old_bias, power_bias);
}

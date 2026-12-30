#pragma once

// Optional per-band Kaiser windows used by the array regression tests.
// The public path uses the full configured aperture and Kaiser beta.
struct ArrayResponse {
    // Electrical phase-centre spacing in wavelengths at the centre frequency.
    float pitch_lambda = .5f;
    bool aperture = false;
    bool fractional = true;
    float active[5] = {134, 154, 160, 160, 160};
    float beta[5] = {3.5f, 2.6f, 1.9f, 1.6f, 1.2f};
    // Hypothesis: half the residual time error after calibration.
    float phase[5] = {.425f, .4625f, .5f, .5375f, .575f};
    float cosine[5] = {.85f, .925f, 1.f, 1.075f, 1.15f};
};

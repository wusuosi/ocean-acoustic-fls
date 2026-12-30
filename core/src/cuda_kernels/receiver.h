#pragma once
#include "acoustic_c_api.h"
#include <cuda_runtime.h>

// One sensor owns the knots, two banks of AGC memory and all scratch.
// Commit the next bank only after the entire ping has synchronized.
struct Receiver {
    AcousticReceiverCalibration cal{};
    unsigned rows=0, past=0, future=0, beams=0, counter=0, seed=0;
    double time=0;
    float *storage=nullptr, *previous=nullptr, *next=nullptr, *response=nullptr;
    float *surface=nullptr, *reduction=nullptr, *forced=nullptr;
    uint8_t* display=nullptr;
    ~Receiver() { cudaFree(storage); }
    static bool valid(const AcousticSonarConfig& cfg);
    bool initialize(const AcousticSonarConfig& cfg);
    bool begin(const AcousticReceiverIO* io, double timestamp, unsigned& key, unsigned& ping);
    cudaError_t render(const AcousticReceiverIO* io, unsigned key, unsigned ping, double timestamp,
        const float* re, const float* im, float* polar, float* clean, cudaStream_t stream);
    void commit(unsigned key, unsigned ping, double timestamp);
};

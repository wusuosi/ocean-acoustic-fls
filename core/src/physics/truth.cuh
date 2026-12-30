#pragma once
#include <stdint.h>
#include <cuda_runtime.h>

namespace truth {
struct Record {
    float range, nx, ny, nz;
    uint32_t semantic, instance;
    float material, roughness, impedance, peak;
};
#ifdef __CUDACC__
// Each launch index writes at most once. Positive finite float bit patterns
// sort by magnitude. Complementing the ray ID prefers the first on ties.
__device__ inline void offer(Record* records, uint64_t* keys, unsigned cell,
                             unsigned ray, float amplitude, Record hit) {
    if (!(amplitude>0.f && isfinite(amplitude))) return;
    records[ray]=hit;
    uint64_t key=(uint64_t(__float_as_uint(amplitude))<<32) | ~ray;
    atomicMax(reinterpret_cast<unsigned long long*>(keys+cell), (unsigned long long)key);
}
#ifndef __CUDACC_RTC__
__device__ inline void gather(const Record* records, uint64_t key, unsigned i,
                              float* rn, uint32_t* labels, float* surface=nullptr) {
    Record r=key ? records[~uint32_t(key)] : Record{};
    if (rn) {
        rn[4*i]=r.range; rn[4*i+1]=r.nx; rn[4*i+2]=r.ny; rn[4*i+3]=r.nz;
    }
    if (surface) {
        surface[4*i]=r.material; surface[4*i+1]=r.roughness;
        surface[4*i+2]=r.impedance; surface[4*i+3]=r.peak;
    }
    if (labels) {
        labels[2*i]=r.semantic;
        labels[2*i+1]=r.instance;
    }
}
#endif
#endif
} // namespace truth

#include "acoustic_kernels.h"
#include <cassert>
#include <cstdio>
#include <vector>
#include <cmath>

constexpr unsigned cells=257, rays=524288;

__host__ __device__ truth::Record attributes(unsigned j) {
    return {float(j+1),float(j%5),float(j%7),float(j%13),j+160,j+999,
            float(j%23),float(j%11),float(j+2),float(j+3)};
}

__global__ void compete(const float* amplitude, truth::Record* records,
                        uint64_t* keys, unsigned permutation) {
    unsigned j=(blockIdx.x*blockDim.x+threadIdx.x)^permutation;
    if (j<rays)
        truth::offer(records,keys,j%(cells-1),j,amplitude[j],attributes(j));
}

template<class T> T* buffer(unsigned count) {
    T* data;
    assert(cudaMallocManaged(&data,sizeof(T)*count)==cudaSuccess);
    return data;
}

int main() {
    auto keys=buffer<uint64_t>(cells);
    auto records=buffer<truth::Record>(rays);
    auto rn=buffer<float>(cells*4);
    auto surface=buffer<float>(cells*4);
    auto ids=buffer<uint32_t>(cells*2);
    auto amp=buffer<float>(rays);
    std::vector<float> best(cells);
    std::vector<truth::Record> serial(cells);
    for (unsigned j=0;j<rays;++j) {
        const unsigned b=j%(cells-1);
        float a=b==0 ? NAN : b==1 ? INFINITY : b==2 ? -1.f : b==3 ? 0.f :
                b==4 ? 1.f : b==5 ? float(j) : float((j*17u)%97u);
        amp[j]=a;
        if (std::isfinite(a) && a>best[b]) {
            best[b]=a;
            serial[b]=attributes(j);
        }
    }
    for (unsigned mask : {0u,rays-1,0x5321au,0x42u}) {
        assert(cudaMemset(keys,0,cells*sizeof(*keys))==cudaSuccess);
        compete<<<rays/256,256>>>(amp,records,keys,mask);
        assert(cudaGetLastError()==cudaSuccess);
        assert(launch_gather_truth(cells,records,keys,rn,ids,nullptr,surface)==cudaSuccess);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        for (unsigned i=0;i<cells;++i) {
            auto r=serial[i];
            assert((keys[i]!=0)==(best[i]>0));
            assert(rn[4*i]==r.range && rn[4*i+1]==r.nx && rn[4*i+2]==r.ny && rn[4*i+3]==r.nz);
            assert(surface[4*i]==r.material && surface[4*i+1]==r.roughness &&
                   surface[4*i+2]==r.impedance && surface[4*i+3]==r.peak);
            assert(ids[2*i]==r.semantic && ids[2*i+1]==r.instance);
        }
    }
    printf("F08 %u candidates x 4 schedules, %u cells x 10 attributes, 0 mismatches\n",rays,cells);
    cudaFree(keys); cudaFree(records); cudaFree(rn); cudaFree(ids); cudaFree(amp); cudaFree(surface);
}

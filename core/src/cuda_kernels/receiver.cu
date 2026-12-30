#include "receiver.h"
#include "acoustics_math.h"
#include <cmath>
#include <utility>

namespace {
constexpr float min_gain_db = -120.f;
__global__ void interpolate(AcousticReceiverCalibration c, float lo, float step,
                            unsigned rows, float* response) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=rows) return;
    float r=lo+(i+.5f)*step;
    unsigned a=0, b=c.knot_count-1;
    while (b-a>1) {
        unsigned m=(a+b)/2;
        if (r<c.range_m[m]) b=m;
        else a=m;
    }
    float t=(r-c.range_m[a])/(c.range_m[b]-c.range_m[a]);
    response[i]=(1.f-t)*c.gain[a]+t*c.gain[b];
}

__device__ float db(float p) {
    return 20.f*log10f(fmaxf(1.e-30f,p));
}

// Side chain in pressure units. Only the current ping is buffered.
__global__ void sidechain(AcousticReceiverCalibration c, unsigned beams,
        const float* re, const float* im, const float* response, float* reduction) {
    unsigned row=blockIdx.x, t=threadIdx.x;
    // L4 detector referenced to a four-beam footprint. A broad cluster
    // drives more attenuation than an isolated specular flash of equal
    // peak pressure. Accumulate in double to protect both ends of the range.
    __shared__ double fourth[256];
    double sum=0;
    for (unsigned b=t;b<beams;b+=blockDim.x) {
        unsigned i=row*beams+b;
        double power=double(re[i])*re[i]+double(im[i])*im[i];
        sum+=power*power;
    }
    fourth[t]=sum;
    __syncthreads();
    for (unsigned k=blockDim.x/2;k;k/=2) {
        if (t<k) fourth[t]+=fourth[t+k];
        __syncthreads();
    }
    if (!t) {
        float detector=float(sqrt(sqrt(fourth[0]/(beams<4 ? beams : 4))));
        float over=db(detector*response[row])+c.max_gain_db+c.headroom_db-c.display_ceiling_db;
        // 3:1 compression above a 6 dB quadratic soft knee. Finite slope
        // preserves pressure ordering even on initialization and slow scans.
        float knee=over>3.f ? over : over<-3.f ? 0.f : (over+3.f)*(over+3.f)/12.f;
        reduction[row]=(2.f/3.f)*knee;
    }
}

// Couple the VGA over a fixed two-way delay interval. Local overload
// takes priority. Other gates share part of the peak reduction in dB.
// Apply attack/release only once, after computing the requested gain.
__global__ void agc(AcousticReceiverCalibration c, unsigned rows, unsigned past, unsigned future,
        const float* reduction, const float* old, float dt, float* gain, const float* forced) {
    unsigned row=blockDim.x*blockIdx.x+threadIdx.x;
    if (row>=rows) return;
    if (forced) {
        gain[row]=forced[row];
        return;
    }
    float peak=reduction[row];
    unsigned first=row>past ? row-past : 0;
    unsigned last=row+min(future,rows-1-row);
    for (unsigned i=first;i<=last;++i) peak=fmaxf(peak,reduction[i]);
    // A shared overload stage limits differential gain across the gate
    // interval. Below 10 dB of peak reduction keep the half-coupled law.
    // Above it at most 5 dB can be recovered by a quieter neighbour.
    float shared=fmaxf(.5f*peak,peak-5.f);
    // Bound automatic attenuation at the ABI's minimum permitted cap.
    // Forced gain and exact state restoration remain independent of this rail.
    float target=fmaxf(min_gain_db,c.max_gain_db-fmaxf(reduction[row],shared));
    if (old) {
        float prev=db(old[row]);
        float tau=target<prev ? c.attack_s : c.release_s;
        target=prev+(target-prev)*(-expm1f(-dt/tau));
    }
    gain[row]=old && dt==0 ? old[row] : powf(10.f,.05f*target);
}

__global__ void detect(AcousticReceiverCalibration c, unsigned beams, unsigned n,
        const float* re, const float* im, const float* response, const float* gain,
        bool noisy, unsigned key, unsigned ping, uint8_t* out, float* polar) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    unsigned row=i/beams;
    float level=db(hypotf(re[i],im[i])*response[row]*gain[row]);
    // Rapp p=2 overload law on the amplified pressure, evaluated in dB
    // with log-sum-exp to avoid overflow. Unit slope far below full scale.
    const float width=5.f/logf(10.f);
    float top=c.display_ceiling_db;
    level=fminf(level,top)-width*log1pf(expf(-fabsf(level-top)/width));
    // Detector dropout in dB, separate from the pre-LNA complex noise floor.
    if (noisy && c.noise_rms>0 && c.negative_tail_probability>0) {
        unsigned u[4];
        acoustic_math::philox4x32_10(i,ping,key,0x41d229f3u,0x9e3779b9u,0xbb67ae85u,u);
        if (acoustic_math::u32_to_unit_float(u[0])<c.negative_tail_probability)
            level+=c.tail_scale_db*logf(fmaxf(1.e-30f,acoustic_math::u32_to_unit_float(u[1])));
    }
    float x=__saturatef((level-c.display_floor_db)/(c.display_ceiling_db-c.display_floor_db));
    unsigned dn=__float2uint_rn(255.f*powf(x,c.gamma));
    out[i]=uint8_t(dn);
    if (polar) polar[i]=dn/255.f;
}

bool gains(const float* g,unsigned rows) {
    if (!g) return false;
    for (unsigned i=0;i<rows;++i)
        if (!(g[i]>0 && std::isfinite(g[i]))) return false;
    return true;
}
}

bool Receiver::valid(const AcousticSonarConfig& cfg) {
    if (!cfg.receiver) return true;
    if (reinterpret_cast<uintptr_t>(cfg.receiver)%alignof(AcousticReceiverCalibration)) return false;
    const auto& c=*cfg.receiver;
    auto bounded=[](float v,float lo,float hi){return v>=lo && v<=hi;};
    if (!c.range_m || !c.gain || c.knot_count<2 || c.knot_count>65536 ||
        !bounded(c.noise_rms,0,1) || !bounded(c.negative_tail_probability,0,1) ||
        !bounded(c.tail_scale_db,0,120) || !bounded(c.lna_knee,0,1) ||
        !bounded(c.attack_s,1.e-9f,3600) || !bounded(c.release_s,1.e-9f,3600) ||
        !bounded(c.max_gain_db,min_gain_db,120) || !bounded(c.headroom_db,0,120) ||
        !bounded(c.gamma,.001f,100) || !bounded(c.display_floor_db,-500,500) ||
        !bounded(c.display_ceiling_db,-500,500) || c.display_ceiling_db<=c.display_floor_db)
        return false;
    for (unsigned i=0;i<c.knot_count;++i)
        if (!bounded(c.range_m[i],0,12000) || !bounded(c.gain[i],0,1.e6f) ||
            (i && c.range_m[i]<=c.range_m[i-1])) return false;
    return c.range_m[0]<=cfg.range_min_m && c.range_m[c.knot_count-1]>=cfg.range_max_m;
}

bool Receiver::initialize(const AcousticSonarConfig& cfg) {
    cal=*cfg.receiver;
    rows=cfg.num_range_bins;
    beams=cfg.num_beams;
    size_t k=cal.knot_count,n=size_t(rows)*beams;
    if (cudaMalloc(&storage,(2*k+7*rows+4*n)*sizeof(float)+3*n)!=cudaSuccess) return false;
    if (cudaMemcpy(storage,cal.range_m,k*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess ||
        cudaMemcpy(storage+k,cal.gain,k*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
    cal.range_m=storage;
    cal.gain=storage+k;
    response=storage+2*k;
    previous=response+rows;
    next=previous+2*rows;
    forced=next+2*rows;
    reduction=forced+rows;
    surface=reduction+rows;
    double step=(double(cfg.range_max_m)-cfg.range_min_m)/rows;
    past=unsigned(fmin(double(rows-1),floor(.035/step+.5)));
    future=unsigned(fmin(double(rows-1),floor(.029/step+.5)));
    display=reinterpret_cast<uint8_t*>(surface+4*n);
    interpolate<<<(rows+255)/256,256>>>(cal,cfg.range_min_m,
        (cfg.range_max_m-cfg.range_min_m)/rows,rows,response);
    return cudaGetLastError()==cudaSuccess && cudaStreamSynchronize(nullptr)==cudaSuccess;
}

bool Receiver::begin(const AcousticReceiverIO* io, double timestamp, unsigned& key, unsigned& ping) {
    if (!std::isfinite(timestamp)) return false;
    ping=counter;
    double prior=time;
    if (io) {
        if (io->struct_size!=sizeof(*io) || io->reset>1 || (io->restore && io->reset) ||
            (!(io->fork.enable_clean&1) && (io->clean_fixed || io->clean_free))) return false;
        if (io->snapshot && (io->snapshot->rows!=rows || !io->snapshot->noisy_gain ||
                             !io->snapshot->free_gain)) return false;
        if (io->forced_gain && !gains(io->forced_gain,rows)) return false;
        if (io->reset) ping=0;
        if (auto s=io->restore) {
            if (s->rows!=rows || !s->next_ping || !std::isfinite(s->timestamp_sec) ||
                !gains(s->noisy_gain,rows) || !gains(s->free_gain,rows)) return false;
            key=s->seed;
            ping=s->next_ping;
            prior=s->timestamp_sec;
        }
    }
    return ping!=UINT32_MAX && (!ping || timestamp>=prior);
}

cudaError_t Receiver::render(const AcousticReceiverIO* io, unsigned key, unsigned ping,
        double timestamp, const float* re, const float* im, float* polar, float* clean,
        cudaStream_t stream) {
    unsigned n=rows*beams;
    auto restore=io ? io->restore : nullptr;
    auto upload=[&](float* dst,const float* src){
        return cudaMemcpyAsync(dst,src,rows*sizeof(float),cudaMemcpyHostToDevice,stream);
    };
    if (io && io->forced_gain && upload(forced,io->forced_gain)!=cudaSuccess) return cudaErrorInvalidValue;
    float dt=ping ? float(timestamp-(restore ? restore->timestamp_sec : time)) : 0.f;
    for (unsigned j=0;j<2;++j) {
        if (restore && upload(next+j*rows,j ? restore->free_gain : restore->noisy_gain)!=cudaSuccess)
            return cudaErrorInvalidValue;
        const float* old=restore ? next : previous;
        sidechain<<<rows,256,0,stream>>>(cal,beams,j ? clean+9*n : re,j ? clean+10*n : im,
            response,reduction);
        auto status=cudaGetLastError();
        if (status!=cudaSuccess) return status;
        agc<<<(rows+255)/256,256,0,stream>>>(cal,rows,past,future,reduction,
            ping ? old+j*rows : nullptr,dt,next+j*rows,
            !j && io && io->forced_gain ? forced : nullptr);
        auto err=cudaGetLastError();
        if (err!=cudaSuccess) return err;
    }
    for (unsigned j=0;j<3;++j) {
        detect<<<(n+255)/256,256,0,stream>>>(cal,beams,n,j ? clean+9*n : re,j ? clean+10*n : im,
            response,j==2 ? next+rows : next,j==0,key,ping,display+j*n,
            j==0 ? polar : j==1 ? clean+8*n : nullptr);
        auto err=cudaGetLastError();
        if (err!=cudaSuccess) return err;
    }
    if (io) {
        auto copy=[&](void* dst,const void* src,size_t bytes){
            return !dst || cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToHost,stream)==cudaSuccess;
        };
        auto snap=io->snapshot;
        if (!copy(io->noisy_display,display,n) || !copy(io->clean_fixed,display+n,n) ||
            !copy(io->clean_free,display+2*n,n) || !copy(io->response,response,rows*sizeof(float)) ||
            !copy(io->gt_surface,surface,4*n*sizeof(float)) ||
            (snap && (!copy(snap->noisy_gain,next,rows*sizeof(float)) ||
                      !copy(snap->free_gain,next+rows,rows*sizeof(float))))) return cudaErrorInvalidValue;
        if (snap) {
            snap->timestamp_sec=timestamp;
            snap->seed=key;
            snap->next_ping=ping+1;
        }
    }
    return cudaSuccess;
}

void Receiver::commit(unsigned key, unsigned ping, double timestamp) {
    seed=key;
    counter=ping+1;
    time=timestamp;
    std::swap(previous,next);
}

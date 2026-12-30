// Exercise the production CUDA kernels without adding public test entry points.
#include "element_beamformer_kernel.cu"
#include "features14.h"
#include <cassert>
#include <cstdio>
#include <vector>

#define CHECK(x) do { cudaError_t rc = (x); if (rc != cudaSuccess) { \
    fprintf(stderr,"%s: %s\n", #x,cudaGetErrorString(rc)); exit(2); } } while (0)

// Equal solid angle midpoint quadrature. Include pure and mixed lobes,
// constructive rough phase, clipped grazing lobes and full edge diversion.
__global__ void integrate(double* out, Vec3 site) {
    // The second set uses an active floor site at the maximum share.
    unsigned sample=blockIdx.y%540;
    int id = sample%60;
    float grazing = .5f*((sample/60)%3);
    float mi = id%4 == 0 ? 1.f : (id%4 == 1 ? .9f : (id%4 == 2 ? .45f : .005f));
    Vec3 wi{sqrtf(1-mi*mi),0,mi}, n{0,0,1};
    v14::Options o{};
    o.edges=o.mirror=o.rough=1;
    o.edge_share = 1.f;
    o.edge_mix = .5f*(sample/180);
    float alpha = (id/4)%3==0 ? .04f : ((id/4)%3==1 ? .12f : .5f);
    int mode = id/12;
    float ws = mode==0 ? 0.f : (mode<=2 ? 1.f : .64f);
    float edge = mode==2 ? 1.f : (mode>=3 ? .5f : 0.f);
    float mu = (blockIdx.x+.5f)/gridDim.x;
    float phi = kTwoPi*(threadIdx.x+.5f)/blockDim.x;
    float r = sqrtf(1.f-mu*mu);
    Vec3 wo{r*cosf(phi),r*sinf(phi),mu};
    // Independent, fully constructive edge phase is the conservative bound
    // for all intermittent patches and all orientations of the local normal.
    if (mode==3) o.edge_length=.005f;
    auto z = v14::scatter(o,wi,wo,n,edge,ws,1-ws,alpha,
        mode==4 ? v14::Pressure{.6f,.8f} : v14::Pressure{1,0},grazing,{0,-1});
    if (blockIdx.y>=540) z=v14::bottom(z,site,wi,wo,n,8800.f,1,42);
    double v = z.re*z.re+z.im*z.im;
    for (int i=16;i;i/=2) v+=__shfl_down_sync(0xffffffff,v,i);
    if (!(threadIdx.x%32)) atomicAdd(out+blockIdx.y, v*(6.283185307179586/(gridDim.x*blockDim.x)));
}

void energy() {
    Vec3 site{}, n{0,0,1};
    float best=0;
    for (int i=0; i<100000; ++i) {
        Vec3 p{(i%500)*.001f,(i/500)*.001f,0};
        auto z=v14::bottom({},p,n,n,n,8800.f,1,42);
        float share=hypotf(z.re,z.im)/sqrtf(v14::lobe(1,32));
        if (share>best) { site=p; best=share; }
    }
    assert(best>.5f);
    double* sums;
    CHECK(cudaMallocManaged(&sums,1080*sizeof(double)));
    CHECK(cudaMemset(sums,0,1080*sizeof(double)));
    integrate<<<dim3(4096,1080),512>>>(sums,site);
    CHECK(cudaDeviceSynchronize());
    double peak = 0;
    for(int i=0;i<1080;++i) {
        assert(sums[i]>0 && sums[i]<=1.0);
        peak=std::max(peak,sums[i]);
    }
    assert(sums[0]>.99999 && sums[12]>.98 && sums[24]>.95);
    // Pure single-scatter mass is 1-mi*log(1+1/mi).
    assert(fabs(sums[120]-(1.-log(2.))) < 1e-6);
    assert(fabs(sums[123]-(1.-.005*log(201.))) < 1e-6);
    assert(fabs(sums[60]-.5*(sums[0]+sums[120])) < 1e-6);
    printf("1080 hemispheres, max %.9f, narrow mirror %.8f, edge %.8f\n",peak,sums[12],sums[24]);
    CHECK(cudaFree(sums));
}

void spreading() {
    for(float z : {0.f, .25f, 1.f}) {
        float last = 0.f;
        for(float r : {.02f, .2f, .5f, 1.02f}) {
            auto w = [=](unsigned rays, float length) {
                return v14::weight(.004f,1.6f,.1f,rays,r,.00071f,length);
            };
            float ratio = w(512,z)/w(512,0.f);
            assert(ratio >= last && ratio <= 1.f);
            assert(fabsf(ratio-r/hypotf(r,z)) < 1.e-6f);
            assert(w(512,z) == 16.f*w(8192,z));
            last = ratio;
        }
    }
}

void topology() {
    std::vector<float3> v{{0,0,0},{1,0,0},{0,1,0},{1,1,0},{0,1,0}};
    std::vector<uint3> t{{0,1,2},{1,3,4}};
    auto f=v14::features(v,t,{0,0});
    assert(f[0].x==0 && f[1].y==0 && f[0].y==1);
    assert(v14::features(v,t,{0,1})[0].x==1);
    v[3].z=3;
    assert(v14::features(v,t,{0,0})[0].x==1);
}

void point() {
    constexpr int nr=352, ne=160, nb=257, row=205, center=128;
    constexpr float pitch=1500.f/2100000/2, k=kPi/pitch, dr=1.02f/nr;
    constexpr float step=.004f;
    float* buf;
    v14::Return* hit;
    unsigned* count;
    CHECK(cudaMallocManaged(&hit,2*sizeof(*hit)));
    CHECK(cudaMallocManaged(&count,sizeof(*count)));
    CHECK(cudaMallocManaged(&buf,16*nr*nb*sizeof(float)));
    auto a=[&](int j){return buf+nr*nb*j;};
    auto render=[&](float beam, bool cancel=false) {
        float u=-sinf(step*beam), r=(row+.5f)*dr;
        hit[0]={r,r,u,cosf(step*beam),1,0,0};
        hit[1]=hit[0]; hit[1].re=-1;
        *count=cancel ? 2 : 1;
        CHECK(cudaMemset(buf,0,16*nr*nb*sizeof(float)));
        v14::synthesize<<<2,ne>>>({hit,count,2},ne,nr,dr,0,pitch,k,k,1,
                                   .00225f/dr,.06f,a(0),a(1),a(2),a(3));
        element_das_beamform_kernel<<<dim3(3,row+1),128>>>(
            true,1,receive_window(ne,0),{},nb,nr,ne,0,1.02f,nb*step,k,pitch,-30,
            a(0),a(1),a(2),a(3),a(4),a(5),a(6),a(7),a(8),a(9),a(10),a(11),
            a(12),a(13),a(14),a(15));
        CHECK(cudaDeviceSynchronize());
        std::vector<float> profile;
        for(int b=0;b<nb;++b) {
            int j=row*nb+b;
            profile.push_back(hypotf(a(8)[j],a(9)[j]));
        }
        return profile;
    };
    auto p=render(0);
    float null=p[center+3]/p[center], side=p[center+5]/p[center];
    printf("point main %.6f, first null/main %.6f, sidelobe/main %.6f\n",p[center],null,side);
    assert(p[center]>.5f && null<.1f && side>.1f && side<.3f);
    for(int j=1;j<16;++j) assert(fabsf(p[center-j]-p[center+j])<.001f);
    float previous=-1, max_step=0;
    for(int i=0;i<=16;++i) {
        auto m=render(i/16.f);
        float v=m[center+1]/(m[center]+m[center+1]);
        assert(v>previous);
        if(i) max_step=fmaxf(max_step,v-previous);
        previous=v;
    }
    printf("1/16 beam max adjacent amplitude share change %.6f\n",max_step);
    assert(max_step<.02f && previous>.53f);
    auto dark=render(.5f,true);
    assert(*std::max_element(dark.begin(),dark.end())<1e-6);
    CHECK(cudaFree(buf)); CHECK(cudaFree(count)); CHECK(cudaFree(hit));
}

// Full-band near-field point test. Elevation projects onto the array axis
// via uy, not azimuth alone. The two ranges below use exactly the replay grid.
void wideband() {
    constexpr unsigned nr=352, ne=160, nb=256, n=nr*nb;
    constexpr float pitch=1500.f/2100000/2, k0=kPi/pitch, dr=1.02f/nr;
    const float fov=58.6f*kDeg2Rad, step=fov/nb;
    float* buf;
    v14::Return* hit;
    unsigned* count;
    CHECK(cudaMallocManaged(&hit,sizeof(*hit)));
    CHECK(cudaMallocManaged(&count,sizeof(*count)));
    CHECK(cudaMallocManaged(&buf,18*n*sizeof(float)));
    *count=1;
    auto a=[&](int j){return buf+n*j;};
    float max_error[2]={}, min_ratio[2]={1.f,1.f};
    for (unsigned mode : {0u,1u}) for (int row : {110,285}) for (int b : {32,128,225}) {
        const float az=(127.5f-b)*step, el=.20f;
        const float uy=sinf(az)*cosf(el), beam=127.5f-asinf(uy)/step;
        float ref=0.f;
        for (int j=0;j<=8;++j) {
            float r=(row+.5f+j/8.f)*dr;
            *hit={r,r,uy,cosf(az)*cosf(el),1,0,0};
            CHECK(cudaMemset(a(16),0,2*n*sizeof(float)));
            for (int band=-2;band<=2;++band) {
                float k=k0*(1+.075f*band), w=expf(-.5f*band*band);
                CHECK(cudaMemset(buf,0,16*n*sizeof(float)));
                v14::synthesize<<<1,ne>>>({hit,count,1,mode},ne,nr,dr,0,pitch,k0,k,1,
                                           .00225f/dr,.06f,a(0),a(1),a(2),a(3));
                element_das_beamform_kernel<<<dim3(2,row+5),128>>>(
                    true,1,receive_window(ne,2.1f),{},nb,nr,ne,0,1.02f,fov,k,pitch,-30,
                    a(0),a(1),a(2),a(3),a(4),a(5),a(6),a(7),a(8),a(9),a(10),a(11),
                    a(12),a(13),a(14),a(15));
                v14::focus_band<<<nr,nb>>>(a(8),a(9),a(16),n,nb,dr,mode?0.f:k-k0,w);
            }
            CHECK(cudaDeviceSynchronize());
            double power=0., moment=0., peak=0.;
            int at=-1;
            for (int y=row-3;y<=row+4;++y) for (int x=0;x<int(nb);++x) {
                int i=y*nb+x;
                double p=a(16)[i]*a(16)[i]+a(17)[i]*a(17)[i];
                if (p>peak) { peak=p; at=x; }
                if (fabsf(x-beam)<4.f) { power+=p; moment+=y*p; }
            }
            assert(power>0.);
            if (!j) ref=power;
            max_error[mode]=fmaxf(max_error[mode],fabs(moment/power-(row+j/8.f)));
            min_ratio[mode]=fminf(min_ratio[mode],power/ref);
            if (mode) assert(fabsf(at-beam)<.6f);
        }
    }
    printf("wideband delay sweep: max centroid error %.4f -> %.4f rows, "
           "minimum relative power %.4f -> %.4f\n",max_error[0],max_error[1],min_ratio[0],min_ratio[1]);
    assert(max_error[1]<.25f && min_ratio[1]>.5f);
    assert(max_error[1]<max_error[0] && min_ratio[1]>min_ratio[0]);
    CHECK(cudaFree(buf)); CHECK(cudaFree(count)); CHECK(cudaFree(hit));
}

void stationarity() {
    // Sweep a unit cell on a body diagonal and average independent surfaces.
    // A uniform height in [-lambda/2,lambda/2] gives exactly zero mean phasors.
    float lo[2]={1,1}, hi[2]={};
    for (int j=0; j<=16; ++j) {
        float u=j/16.f;
        Vec3 point{u,u,u};
        double power[2]={};
        for (int i=0; i<16384; ++i) {
            float rms=.5f/sqrtf(3.f);
            v14::Pressure z[]={v14::centres(point,{},1,rms,kTwoPi,1,i),
                               v14::stationary(v14::frame(point),{},1,rms,kTwoPi,1,i)};
            for (int m=0; m<2; ++m) {
                float p=z[m].re*z[m].re+z[m].im*z[m].im;
                assert(p<=1.000001f);
                power[m]+=p/16384.;
            }
        }
        for (int m=0; m<2; ++m) {
            lo[m]=fminf(lo[m],power[m]);
            hi[m]=fmaxf(hi[m],power[m]);
        }
    }
    printf("cell variance span %.4f -> %.4f dB\n",10*log10(hi[0]/lo[0]),10*log10(hi[1]/lo[1]));
    assert(hi[0]>7.5f*lo[0] && hi[1]<1.06f*lo[1]);
    assert(lo[1]>.19f && hi[1]<.21f);
    // Check spatial correlation across cells, along lattice axes, face
    // diagonals and a body diagonal. For the old separable cosine basis
    // the axis ACF is (1-u/2) cos(pi u/2) + sin(pi u/2)/pi, u in [0,1].
    constexpr unsigned samples=32768;
    Vec3 axes[]={{1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,0,1},{0,1,1},{1,1,1}};
    for (float lag : {.5f,1.f}) {
        double low=1, high=0;
        for (auto dir : axes) {
            double xx=0, yy=0, xy=0;
            for (unsigned i=0;i<samples;++i) {
                unsigned h[4];
                philox4x32_10(i,31,37,41,43,47,h);
                Vec3 q{u32_to_unit_float(h[0]),u32_to_unit_float(h[1]),u32_to_unit_float(h[2])};
                Vec3 p=v14::frame(q*1.17f);
                Vec3 d=v14::frame(normalize3(dir))*lag;
                float rms=.5f/sqrtf(3.f);
                auto x=v14::stationary(p,{},1,rms,kTwoPi,1,h[3]);
                auto y=v14::stationary(p+d,{},1,rms,kTwoPi,1,h[3]);
                auto coherent=v14::stationary(p,{},1,0,kTwoPi,1,h[3]);
                assert(coherent.re<=1 && coherent.re>.99999f && coherent.im==0);
                assert(hypotf(x.re,x.im)<=1 && hypotf(y.re,y.im)<=1);
                xx+=x.re*x.re+x.im*x.im; yy+=y.re*y.re+y.im*y.im;
                xy+=x.re*y.re+x.im*y.im;
            }
            double rho=xy/sqrt(xx*yy);
            low=fmin(low,rho); high=fmax(high,rho);
        }
        double ref=(1-lag/2)*cos(kPi*lag/2)+sin(kPi*lag/2)/kPi;
        printf("lattice lag %.1f ACF %.5f..%.5f reference %.5f\n",lag,low,high,ref);
        assert(high-low<.03 && low>ref-.04 && high<ref+.04);
    }
}

void materials() {
    Vec3 t{1,0,0};
    v14::Options o{};
    o.macro_scale=.012f;
    o.slope=.4f;
    o.coverage=.3f;
    float peak=0.f;
    for (int i=-100; i<=100; ++i) {
        Vec3 point{i*.0005f,.023f,.01f};
        Vec3 g=v14::slope_field(point,o,160);
        peak=fmaxf(peak,len3(g));
        assert(len3(g-v14::slope_field(point,o,160))==0.f);
        auto a=v14::crease(point,t,t,.005f,8800.f,160);
        auto b=v14::crease(point,t*(-1.f),t,.005f,8800.f,160);
        assert(a.re==b.re && a.im==b.im && hypotf(a.re,a.im)<=1.f);
    }
    assert(peak>.05f);
    assert(v14::edge_response(t,{0,1,0},10.f)==1.f);
    assert(v14::edge_response(t,t,0.f)==1.f);
    for (float sigma : {0.f,.2f,1.f,10.f}) for (int i=0;i<=100;++i) {
        float u=i*.01f;
        Vec3 ray{u,sqrtf(1-u*u),0};
        float r=v14::edge_response(t,ray,sigma);
        assert(r>=0.f && r<=1.f && r==v14::edge_response(t,ray*-1.f,sigma));
        for (float mix : {0.f,.5f,1.f}) {
            float ws=.5f, wd=.4f;
            v14::redistribute(ws,wd,mix,sigma,u);
            assert(ws>=0.f && ws<=.5f && wd>=.4f && fabsf(ws+wd-.9f)<1.e-6f);
        }
    }
}

// Propagate one return through the production per-channel electronics and
// DAS at all five frequencies. No display or receiver is involved.
void aperture(float taper) {
    printf("point beta scale %.5f\n", taper);
    constexpr int nr=352, ne=160, nb=257, row=206, mid=128, n=nr*nb;
    constexpr float pitch=1500.f/2100000/2, k0=kPi/pitch, dr=1.02f/nr;
    float* buf;
    v14::Return* hit;
    unsigned* count;
    CHECK(cudaMallocManaged(&hit,sizeof(*hit)));
    CHECK(cudaMallocManaged(&count,sizeof(*count)));
    CHECK(cudaMallocManaged(&buf,17*n*sizeof(float)));
    *count=1;
    *hit={(row+.5f)*dr,(row+.5f)*dr,0,1,1,0,0};
    auto a=[&](int j){return buf+n*j;};
    const int active[]={134,154,160,160,160};
    const float beta[]={3.5f,2.6f,1.9f,1.6f,1.2f};
    double ref[4]={};
    // A fully correlated aperture has no residual delay after detrending.
    auto flat=delay_screen(1.e-14f,7.f,.1f);
    for (float t : flat.seconds) assert(t==0.f);
    for (float ns : {0.f,7.f,12.f,20.f,28.f,36.f}) {
        auto screen=delay_screen(pitch,ns,.006f);
        auto again=delay_screen(pitch,ns,.006f);
        double sum=0;
        for (int i=0;i<ne;++i) {
            assert(screen.seconds[i]==again.seconds[i]);
            sum+=pow(screen.seconds[i]*1.e9,2);
        }
        assert(fabs(sqrt(sum/ne)-ns)<1.e-4);
        double re[nb]={}, im[nb]={};
        for (int b=0; b<5; ++b) {
            float k=k0*(1+.075f*(b-2)), weight=expf(-.5f*(b-2)*(b-2));
            CHECK(cudaMemset(buf,0,17*n*sizeof(float)));
            v14::synthesize<<<1,ne>>>({hit,count,1,1},ne,nr,dr,0,pitch,k0,k,1,
                                      .00225f/dr,.06f,a(0),a(1),a(2),a(3));
            auto z=a(16);
            element_channel_synth_kernel<<<nr,256>>>(
                screen,k*1500.f,true,true,1,{},nb,nr,ne,0,1.02f,nb*.004f,
                k,pitch,42,0,0.f,z,z,z,z,z,z,z,z,z,a(0),a(1),a(2),a(3),a(4),a(5),a(6),a(7),nullptr,nullptr);
            element_das_beamform_kernel<<<dim3(3,row+1),128>>>(
                true,1,receive_window(active[b],beta[b]*taper),{},nb,nr,ne,0,1.02f,nb*.004f,k,pitch,-30,
                a(0),a(1),a(2),a(3),a(4),a(5),a(6),a(7),a(8),a(9),a(10),a(11),
                a(12),a(13),a(14),a(15));
            CHECK(cudaDeviceSynchronize());
            for (int i=0;i<nb;++i) {
                re[i]+=weight*a(8)[row*nb+i];
                im[i]+=weight*a(9)[row*nb+i];
            }
        }
        auto power=[&](int j){return re[mid+j]*re[mid+j]+im[mid+j]*im[mid+j];};
        double main=power(0), width=0, wings[]={0,0};
        for (int sign : {-1,1}) {
            for (int j=3;j<=6;++j) wings[sign>0]+=power(sign*j)/4;
            int h=1;
            while (h<10 && power(sign*h)>.5*main) ++h;
            double high=power(sign*(h-1));
            width+=h-1+(high-.5*main)/(high-power(sign*h));
        }
        if (!ns) {ref[0]=main;ref[1]=width;ref[2]=wings[0];ref[3]=wings[1];}
        printf("delay %.1f ns, main %.4f dB, power FWHM %.4f, shoulder L/R %.4f %.4f dB vs ideal\n",
               ns,10*log10(main/ref[0]),width,10*log10(wings[0]/ref[2]),10*log10(wings[1]/ref[3]));
        if (ns>=20.f) {
            assert(main>.75*ref[0] && width<1.1*ref[1]);
            assert(wings[0]>ref[2] && wings[1]>ref[3]);
        }
    }
    CHECK(cudaFree(buf)); CHECK(cudaFree(count)); CHECK(cudaFree(hit));
}

// Measure absolute pressure power relative to the incident pulse. Probe
// the full five-band launch, including neighbor coupling and channel IQ.
void point_levels(float ns, float corr, float knee, float overload, float coupling, float taper,
                  bool paired_test=false, int r=206, bool profile=false, float pitch_lambda=.5f) {
    constexpr int nr=352, nb=256, ne=160, n=nr*nb, mid=128;
    float* buf;
    v14::Return* hit;
    unsigned* count;
    CHECK(cudaMallocManaged(&buf,28*n*sizeof(float)));
    CHECK(cudaMallocManaged(&hit,sizeof(*hit)));
    CHECK(cudaMallocManaged(&count,sizeof(*count)));
    *count=1;
    auto a=[&](int i){ return buf+i*n; };
    KernelSignalParams p{};
    p.num_beams=nb; p.num_range_bins=nr; p.range_max_m=1.02f;
    p.center_freq_hz=2100000.f; p.azimuth_fov_rad=58.6f*kDeg2Rad;
    p.pulse_length_m=.00225f; p.random_seed=42;
    p.events={hit,count,1,1};
    p.advanced.fractional_bandwidth=.3f; p.advanced.num_subbands=5;
    p.advanced.elem_phase_mismatch_rad=.035f;
    p.advanced.elem_gain_mismatch_std=.015f;
    p.advanced.phase_aberration_rad=.18f;
    p.advanced.range_sidelobe_level=.06f;
    float range=(r+.5f)*p.range_max_m/nr, az=-.5f*p.azimuth_fov_rad/nb;
    for (float pressure : {.001f,.04f,.10f}) {
        for (int mode=0; mode<2; ++mode) {
            *hit={range,range,sinf(az),cosf(az),pressure,0,0};
            p.delay_ns=mode ? ns : 28.f;
            p.delay_corr=mode ? corr : .006f;
            p.knee=mode ? knee : 0.f;
            p.am_pm=mode ? overload : 0.f;
            p.advanced.elem_crosstalk_coeff=mode ? coupling : 0.f;
            ArrayResponse receiver;
            receiver.aperture=receiver.fractional=true;
            if (mode) receiver.pitch_lambda=pitch_lambda;
            for (auto& b : receiver.beta) b*=mode ? taper : .2f;
            CHECK(cudaMemset(buf,0,28*n*sizeof(float)));
            auto z=a(18);
            auto beamform = [&] {
                CHECK(launch_element_beamformer_hq(p,receiver,ne,1500.f,
                    z,z,z,z,z,z,a(27),a(27),a(0),a(1),a(2),a(3),a(4),a(5),a(6),a(7),a(8),a(9),
                    a(10),a(11),a(12),a(13),a(14),a(15),a(16),a(17),nullptr));
                CHECK(cudaDeviceSynchronize());
            };
            beamform();
            for (int j=0;j<nr*ne;j++) {
                assert(fabsf(a(0)[j]-a(8)[j])+fabsf(a(1)[j]-a(9)[j])<1.e-6f);
                assert(!p.knee || hypotf(a(8)[j],a(9)[j])<=p.knee+1.e-6f);
            }
            auto power=[&](int j){
                int i=r*nb+mid+j;
                return (pow(a(10)[i],2)+pow(a(11)[i],2))/(pressure*pressure);
            };
            auto wing=[&](int lo,int hi){
                double s=0.;
                for (int j=lo;j<=hi;j++) s+=power(j)+power(-j);
                return s/(2*(hi-lo+1));
            };
            assert(power(0)>0 && wing(3,6)>0 && wing(7,16)>0);
            printf("pulse %.3f %s main %.7f shoulders %.7f tails %.7f\n",
                pressure,mode?"candidate":"cand04",power(0),wing(3,6),wing(7,16));
            if (profile) {
                double width=0;
                for (int sign : {-1,1}) {
                    int j=1;
                    double half=.5*power(0);
                    while (j<16 && power(sign*j)>half) ++j;
                    double high=power(sign*(j-1));
                    width+=j-1+(high-half)/(high-power(sign*j));
                }
                printf("profile %d %.3f %s %.6f %.6f %.6f %.6f %.6f %.6f\n",r,pressure,
                    mode?"candidate":"cand04",power(0),wing(3,6),wing(7,16),
                    wing(3,6)/power(0),wing(7,16)/power(0),width);
            }
            if (paired_test && mode && pressure==.10f) {
                // Compare the paired branch to a standalone noise-off LNA+DAS.
                std::vector<float> reference(a(10),a(18));
                p.clean=a(19);
                for (auto seed : {0u,1u,2u}) {
                    p.noise_seed=seed;
                    for (unsigned j=0;j<n;++j) a(27)[j]=seed ? .001f : 0.f;
                    beamform();
                    assert(!memcmp(reference.data(),p.clean,8*n*sizeof(float)));
                    assert((memcmp(p.clean,a(10),8*n*sizeof(float))==0)==(seed==0));
                }
                p.clean=nullptr;
                // Total real component for S+N. A second run with the same
                // innovations and no arrival gives F(N), not the additive
                // noise in the overloaded run.
                std::vector<float> mixed(n);
                for (int j=0;j<n;++j) mixed[j]=a(10)[j]+a(16)[j];
                *count=0;
                beamform();
                double diff=0, norm=0;
                for (int j=0;j<n;++j) {
                    double delta=mixed[j]-a(16)[j]-reference[j];
                    diff+=delta*delta;
                    norm+=reference[j]*reference[j];
                }
                printf("paired clean exact, false subtraction relative L2 %.6g\n",sqrt(diff/norm));
                assert(norm>0 && diff>1.e-6*norm);
                *count=1;
            }
        }
    }
    CHECK(cudaFree(buf)); CHECK(cudaFree(hit)); CHECK(cudaFree(count));
}

// Exercise the physical Return, where every band already carries its
// absolute propagation phase. Compressed/monochromatic point fixtures
// cannot detect a cancellation between adjacent fast-time samples.
void sampled_pulse() {
    constexpr unsigned nr=352, nb=256, ne=160, n=nr*nb;
    float* buf;
    v14::Return* hit;
    unsigned* count;
    CHECK(cudaMallocManaged(&buf,28*n*sizeof(float)));
    CHECK(cudaMallocManaged(&hit,sizeof(*hit)));
    CHECK(cudaMallocManaged(&count,sizeof(*count)));
    *count=1;
    auto a=[&](unsigned i){ return buf+i*n; };
    KernelSignalParams p{};
    p.num_beams=nb; p.num_range_bins=nr; p.range_max_m=1.02f;
    p.center_freq_hz=2100000.f; p.azimuth_fov_rad=58.6f*kDeg2Rad;
    p.pulse_length_m=.0043f;
    p.events={hit,count,1,0};
    p.advanced.fractional_bandwidth=.118f;
    p.advanced.num_subbands=5;
    p.advanced.kaiser_beta=1.55f;
    p.advanced.range_sidelobe_level=.06f;
    p.advanced.phase_aberration_rad=.16f;
    p.acquisition.delay_step_s=1.f/18.5e6f;
    p.delay_ns=7.f;
    p.delay_corr=.0024f;
    ArrayResponse rx;
    double ripple=0.,bias=0.;
    for (int beam : {56,128,224}) {
        const float az=(128.f-beam-.5f)*p.azimuth_fov_rad/nb;
        double lo=1.e10,hi=0.;
        for (int j=0;j<=8;++j) {
            const double gate=206.+j/8.;
            const double r=(gate+.5)*p.range_max_m/nr;
            *hit={float(r),float(r),sinf(az),cosf(az),0,0,0,5};
            for (int k=0;k<5;++k) {
                const double f=p.center_freq_hz*(1.+surface::offset(k,5)*p.advanced.fractional_bandwidth);
                const double phi=4.*surface::pi*f*r/1500.;
                hit->band[k]={float(cos(phi)),float(sin(phi))};
            }
            CHECK(cudaMemset(buf,0,28*n*sizeof(float)));
            auto z=a(18);
            CHECK(launch_element_beamformer_hq(p,rx,ne,1500.f,
                z,z,z,z,z,z,a(27),a(27),a(0),a(1),a(2),a(3),a(4),a(5),a(6),a(7),a(8),a(9),
                a(10),a(11),a(12),a(13),a(14),a(15),a(16),a(17),nullptr));
            CHECK(cudaDeviceSynchronize());
            double energy=0.,moment=0.;
            for (unsigned y=0;y<nr;++y) {
                unsigned i=y*nb+beam;
                double power=double(a(10)[i])*a(10)[i]+double(a(11)[i])*a(11)[i];
                energy+=power;
                moment+=power*(y-gate);
            }
            assert(energy>0. && isfinite(energy));
            lo=fmin(lo,energy); hi=fmax(hi,energy);
            bias=fmax(bias,fabs(moment/energy));
        }
        ripple=fmax(ripple,10.*log10(hi/lo));
    }
    printf("physical pulse: %.6f dB sub-gate ripple, %.6f gate centroid error\n",ripple,bias);
    assert(ripple<2. && bias<.2);
    CHECK(cudaFree(count)); CHECK(cudaFree(hit)); CHECK(cudaFree(buf));
}

// A single subband state is in a rotating fast-time frame. Check all
// paths, both phase directions, passivity, causality and no channel leak.
void resonant_mode() {
    constexpr unsigned ne=2,nr=64,n=ne*nr;
    float* data;
    CHECK(cudaMallocManaged(&data,6*n*sizeof(float)));
    for(float f : {-1.f,0.f,1.f}) {
        CHECK(cudaMemset(data,0,6*n*sizeof(float)));
        CHECK(cudaDeviceSynchronize());
        for(unsigned k=0;k<3;++k) data[2*k*n+4]=float(k+1);
        resonance<<<dim3(1,3),32>>>(ne,nr,.5f,f,.25f,
            data,data+n,data+2*n,data+3*n,data+4*n,data+5*n);
        CHECK(cudaDeviceSynchronize());
        for(unsigned k=0;k<3;++k) {
            double power=0.;
            for(unsigned i=0;i<n;++i) {
                double x=data[2*k*n+i]/(k+1),y=data[(2*k+1)*n+i]/(k+1);
                int d=int(i)-4;
                double amp=d==0 ? .875 : (d>0 && i<nr ? .125*exp2(-d) : 0.);
                assert(hypot(x-amp*cos(f*d),y-amp*sin(f*d))<2.e-7);
                power+=x*x+y*y;
            }
            assert(power<=1);
        }
    }
    CHECK(cudaFree(data));
}

void nonlinear() {
    // Drive a channel hard, then cancel equal returns *before* limiting.
    float* a;
    CHECK(cudaMallocManaged(&a,20*sizeof(float)));
    CHECK(cudaMemset(a,0,20*sizeof(float)));
    a[0]=a[1]=a[4]=1.f;
    a[5]=-1.f;
    a[8]=.1f; a[12]=-.1f;
    front_end<<<1,2>>>({},0.f,.1f,2,2,a,a+2,a+4,a+6,a+8,a+10,a+12,a+14,a+16,a+18);
    CHECK(cudaDeviceSynchronize());
    assert(fabsf(a[16]-.1f)<1.e-5f && a[0]==a[4]);
    assert(a[1]==1.f && a[5]==-1.f && a[17]==0.f);
    CHECK(cudaFree(a));
    int occupied=0;
    Vec3 n{0,0,1};
    for (int i=0;i<100000;i++) {
        Vec3 p{(i%500)*.001f,(i/500)*.001f,0};
        auto z=v14::bottom({},p,n,n,n,8800,1,42);
        float gain=hypotf(z.re,z.im)/sqrtf(v14::lobe(1,32));
        assert(gain<=1.f && v14::mark(gain)<=1.f);
        occupied+=int(gain>0);
    }
    assert(occupied>100 && occupied<10000);
}

int main(int argc, char** argv) {
    float pitch=.5f;
    if (argc==8 && !strcmp(argv[7],"profile")) {
        for (int row : {120,206,300})
            point_levels(atof(argv[1]),atof(argv[2]),atof(argv[3]),atof(argv[4]),
                         atof(argv[5]),atof(argv[6]),false,row,true,pitch);
        return 0;
    }
    if (argc==7) {
        point_levels(atof(argv[1]),atof(argv[2]),atof(argv[3]),atof(argv[4]),atof(argv[5]),atof(argv[6]),false,206,false,pitch);
        return 0;
    }
    assert(argc==1);
    nonlinear();
    sampled_pulse();
    resonant_mode();
    point_levels(32.f,.007f,.05f,55.f,.08f,.2f);
    point_levels(0.f,.006f,.08f,0.f,.08f,.6f,true);
    point_levels(4.f,.002f,.08f,0.f,.08f,.92f,true,300,true,.58f);
    topology(); stationarity(); spreading(); materials(); energy(); point(); wideband();
    for (float taper : {.1f,.2f,.35f,.5533156f}) aperture(taper); }

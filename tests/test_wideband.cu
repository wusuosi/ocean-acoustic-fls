// Check the production fractional-delay DAS on arbitrary *complex* element
// inputs. Compare four simultaneous outputs with each source in the direct
// slot, then with all four summed before DAS. No nonlinear front end here.
#include "element_beamformer_kernel.cu"
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    constexpr unsigned nr=47, nb=33, ne=160, n=nr*nb, m=nr*ne;
    float* buf;
    assert(cudaMallocManaged(&buf,(8*m+16*n)*sizeof(float))==cudaSuccess);
    auto ch=[&](int c){return buf+c*m;};
    auto beam=[&](int c){return buf+8*m+c*n;};
    auto sum=[&](int c){return beam(8+c);};
    for (unsigned bands : {3u,5u,7u}) {
        std::vector<float> together;
        float norm=0;
        for (unsigned j=0;j<bands;++j) {
            float u=surface::offset(j,bands);
            norm+=expf(-8.f*u*u);
        }
        for (int test=-1;test<=4;++test) {
            assert(cudaMemset(sum(0),0,8*n*sizeof(float))==cudaSuccess);
            for (unsigned j=0;j<bands;++j) {
                float u=surface::offset(j,bands);
                for (unsigned i=0;i<m;++i) {
                    float x=0,y=0;
                    for (int c=0;c<4;++c) {
                        float f=(i+1)*(.0013f+.0009f*c)+u*(c+2);
                        ch(2*c)[i]=sinf(f);
                        ch(2*c+1)[i]=cosf(1.3f*f);
                        if (test==4 || test==c) {
                            x+=ch(2*c)[i];
                            y+=ch(2*c+1)[i];
                        }
                    }
                    if (test>=0) {
                        ch(0)[i]=x;
                        ch(1)[i]=y;
                        for (int k=2;k<8;++k) ch(k)[i]=0;
                    }
                }
                float k=2.f*kPi*2100000/1500;
                auto win=receive_window(ne,2.1f);
                element_das_beamform_kernel<<<dim3(1,nr),64>>>(
                    true,1,win,{},nb,nr,ne,.125f,1.125f,1.14f,k*(1+.3f*u),.000357f,-30,
                    ch(0),ch(1),ch(2),ch(3),ch(4),ch(5),ch(6),ch(7),
                    beam(0),beam(1),beam(2),beam(3),beam(4),beam(5),beam(6),beam(7));
                for (unsigned c=0;c<4;++c)
                    v14::focus_band<<<(n+255)/256,256>>>(beam(2*c),beam(2*c+1),sum(2*c),
                        n,nb,1.f/nr,k*.3*u,expf(-8.f*u*u)/norm,.125f);
                assert(cudaDeviceSynchronize()==cudaSuccess);
            }
            if (test<0) {
                together.assign(sum(0),sum(8));
                continue;
            }
            double e=0, ref=0;
            for (unsigned i=0;i<2*n;++i) {
                float target=0;
                for (int c=0;c<4;++c)
                    if (test==4 || c==test) target+=together[2*c*n+i];
                double delta=sum(0)[i]-target;
                e+=delta*delta;
                ref+=double(target)*target;
            }
            printf("%u bands, source %d (4=sum), relative L2 %.9g\n",bands,test,sqrt(e/ref));
            assert(ref>0 && (test==4 ? sqrt(e/ref)<2.e-6 : e==0));
        }
    }
    assert(cudaFree(buf)==cudaSuccess);
}

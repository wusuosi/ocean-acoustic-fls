#include "spectrum.h"
#include <cassert>
#include <cstdio>

using namespace medium;

// A discrete position must not represent all sizes at once. Verify the
// number CDF and the full inter-band covariance, not just total power.
void discrete_sizes() {
    Packet p{};
    p.radius=1.f; p.temperature=15; p.salinity=35; p.pressure=101325;
    p.bins={{72.e-6,2.,false},{163.e-6,3.,false},{321.e-6,5.,false}};
    constexpr double frequencies[]={1.98e6,2.1e6,2.22e6};
    std::vector<Cell> cells;
    std::vector<Mark> marks;
    append(p,1500.,frequencies,3,cells,marks);
    assert(cells.size()==1 && marks.size()==3);
    assert(marks[0].cdf==.2 && marks[1].cdf==.5 && marks[2].cdf==1.);
    assert(draw_bin(marks.data(),3,.2)==1 && draw_bin(marks.data(),3,.5)==2);
    for (int j=0;j<3;++j) for (int k=0;k<3;++k) {
        Z expected{},observed{};
        auto cross=[&](unsigned i) {
            auto a=marks[i].amplitude[j], b=marks[i].amplitude[k];
            return Z(a.re,a.im)*conj(Z(b.re,b.im));
        };
        for (int i=0;i<3;++i) expected+=cross(i);
        for (int n=0;n<100;++n) {
            unsigned i=draw_bin(marks.data(),3,(n+.5)/100);
            observed+=cross(i)*(marks[i].weight*marks[i].weight/100.);
        }
        assert(abs(observed-expected)<1.e-13*abs(expected));
    }
}

int main() {
    discrete_sizes();
    for (double hz:{1.2e6,2.1e6}) {
        const double omega=2*pi*hz, k=omega/1500;
        double lo=1.e-6,hi=5.e-6;
        for (int i=0;i<50;++i) {
            double a=.5*(lo+hi);
            if (resonance(a,101325,1000)>hz) lo=a;
            else hi=a;
        }
        printf("%.1f MHz corrected adiabatic radius %.6f um\n",hz/1.e6,lo*1e6);
        assert(fabs(lo*1.e6-(hz==1.2e6 ? 3.17 : 1.95))<.015);
        assert(is_micro(lo,k));
        auto water=Liquid::at(15,35);
        auto f=micro(lo,omega,k,101325,water);
        assert(f.forward.imag()>k*norm(f.back));
        auto fine=sediment(1.e-5,omega,k,water);
        auto coarse=sediment(.0001,omega,k,water);
        assert(fine.viscous>0 && coarse.viscous==0 && fine.scattering>0 && coarse.back>fine.back);
        for (double a:{.0007,.0117}) {
            assert(!is_micro(a,k));
            auto r=soft_sphere(a,k);
            // Independent real Bessel sums and optical theorem for a lossless sphere.
            double integrated=0;
            Z b=0;
            for (unsigned l=0;l<160;++l) {
                double j=std::sph_bessel(l,k*a), y=std::sph_neumann(l,k*a);
                integrated+=(2*l+1)*j*j/(j*j+y*y);
                b+=Z(0,(l%2?-1.:1.)*(2*l+1)/k)*j/Z(j,y);
            }
            assert(abs(b-r.back)<1.e-10*a);
            assert(fabs(integrated-k*r.forward.imag())<1.e-9*integrated);
        }
        Independent one,twice;
        for (auto bin:{Bin{lo,1.e6,true},Bin{.0007,3,true},Bin{1.e-5,1.e7,false}}) {
            one.integrate(bin,omega,k,101325,water);
            twice.integrate({bin.a,2*bin.number,bin.gas},omega,k,101325,water);
        }
        assert(one.sv>0 && twice.sv==2*one.sv);
        auto c=one.close(k),d=twice.close(k);
        assert(c.alpha>0 && fabs(d.alpha/c.alpha-2)<1.e-5 && fabs(d.dk/c.dk-2)<1.e-5);
        printf("mixed transport alpha %.8g Np/m, dk %.8g rad/m, sv %.8g m^-1 sr^-1\n",
               c.alpha,c.dk,one.sv);
    }

    Cell ball{{1,0,0},.25f,0,0,1,{{.3,2}}};
    Field field{&ball,nullptr,1,1};
    Path path{};
    path.add(field,{0,0,0},{1,0,0});
    path.add(field,{1,0,0},{1,.125f,0});
    auto v=path.transmission(0);
    assert(fabs(log(surface::power(v))+.6*.375)<1.e-12);
    assert(fabs(atan2(v.im,v.re)-.75)<1.e-12);
    assert(overlap({0,.25f,0},{2,.25f,0},ball)==0);
    assert(overlap({0,0,0},{2,0,0},ball)==.5);
}

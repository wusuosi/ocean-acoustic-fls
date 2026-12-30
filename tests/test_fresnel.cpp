#include "fresnel.h"
#include <cassert>
#include <complex>
#include <cstdio>
#include <algorithm>

using namespace surface;
using Z=std::complex<double>;
constexpr double cw=1500, zw=1.5e6;

// Independent 6-wave boundary problem. Normalize incident pressure to
// one, solve for reflected and transmitted pressures and four potential
// amplitudes. No parity modes or input impedance recursion here.
static Z direct(const Interface& m, double c, double f) {
    const auto& s=m.structure;
    double k=2*pi*f/cw, h=sqrt(1-c*c), rho=m.impedance/zw*cw/m.cp;
    Z p(cw/m.cp,s.longitudinal_loss_np_m/k), t(cw/s.shear_speed_mps,s.shear_loss_np_m/k);
    Z g=1./(t*t), d=1.-2.*g*h*h;
    Z a[6][7]{};
    a[0][0]=-1; a[0][6]=1;
    a[1][0]=c; a[1][6]=c;
    a[3][1]=-1;
    a[4][1]=s.backing==ACOUSTIC_BACKING_AIR ? -zw/400*sqrt(1-pow(h*343/cw,2)) : -c;
    for (int j=2;j<6;++j) {
        bool shear=j>=4;
        Z u=shear?t:p, q=sqrt(u*u-h*h);
        for (int face=0;face<2;++face) {
            Z wave=face==(j%2) ? 1. : exp(Z(0,k*s.thickness_m)*q);
            Z v=j%2 ? -q : q;
            a[3*face  ][j]=wave*rho*(shear ? 2.*g*h*v : d);
            a[3*face+1][j]=wave*(shear ? h : v);
            a[3*face+2][j]=wave*(shear ? -d : 2.*g*h*v);
        }
    }
    for (int j=0;j<6;++j) {
        int b=j;
        for (int l=j+1;l<6;++l) if (abs(a[l][j])>abs(a[b][j])) b=l;
        std::swap(a[b],a[j]);
        Z pivot=a[j][j];
        for (auto& v:a[j]) v/=pivot;
        for (int i=0;i<6;++i) if (i!=j) {
            Z scale=a[i][j];
            for (int l=j;l<=6;++l) a[i][l]-=a[j][l]*scale;
        }
    }
    return a[0][6];
}

int main() {
    Interface air{400,343,{}}, sand{3.6e6,1750,{}};
    Interface steel{45e6,5900,{ACOUSTIC_ELASTIC_HALFSPACE,3200}};
    auto at=[](Interface m,double degrees){
        return reflection(m,cos(degrees*pi/180),1.2e6,cw,zw);
    };
    assert(at(air,0).re<-.999 && !at(air,0).im);
    assert(fabs(at(steel,0).re-43.5/46.5)<1e-14);
    double ca=asin(cw/sand.cp)*180/pi;
    auto left=at(sand,ca-1e-8), right=at(sand,ca+1e-8);
    assert(power(left-right)<1e-7 && right.im<0.);
    for (double a=ca+.1;a<89.;a+=.1) {
        auto z=at(sand,a);
        assert(fabs(power(z)-1)<1e-13 && atan2(z.im,z.re)<atan2(right.im,right.re));
        right=z;
    }
    double p=asin(cw/steel.cp)*180/pi, s=asin(cw/steel.structure.shear_speed_mps)*180/pi;
    double mid=power(at(steel,20)), above=power(at(steel,35));
    assert(p<20 && s>20 && s<35 && mid<.99 && fabs(above-1)<1e-13);
    for (double a:{p,s}) assert(power(at(steel,a-1e-9)-at(steel,a+1e-9))<1e-5);
    printf("steel P/S %.6f %.6f deg, eta(20,35) %.9f %.9f, air R %.9f\n",p,s,mid,above,at(air,0).re);
    double worst=0;
    int cases=0;
    for (bool solid:{false,true}) for (auto backing:{ACOUSTIC_BACKING_AIR,ACOUSTIC_BACKING_WATER})
    for (float loss:{0.f,7.f}) for (double center:{1.2e6,2.1e6}) for (int j=-2;j<=2;++j) {
        Interface layer=solid ? steel : Interface{2.5e6,2300,{ACOUSTIC_ELASTIC_HALFSPACE,1100}};
        auto& desc=layer.structure;
        desc.model=ACOUSTIC_ELASTIC_LAYER;
        desc.thickness_m=solid?.002f:.001f;
        desc.backing=backing;
        desc.longitudinal_loss_np_m=desc.shear_loss_np_m=loss;
        double hz=center*(1.+.075*j);
        for (int i=0;i<180;++i) {
            double ci=cos(i*pi/360);
            auto z=reflection(layer,ci,hz,cw,zw);
            double err=abs(Z(z.re,z.im)-direct(layer,ci,hz));
            assert(err<1e-8 && power(z)<=1.+1e-12);
            worst=std::max(worst,err);
            ++cases;
        }
        if (loss) {
            desc.thickness_m=10;
            auto z=at(layer,43);
            desc.model=ACOUSTIC_ELASTIC_HALFSPACE;
            assert(power(z-at(layer,43))<1e-20);
        }
    }
    printf("P-SV vs 6 boundary equations: %d samples, max complex error %.3g\n",cases,worst);
}

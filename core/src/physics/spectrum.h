#pragma once
#include "medium.h"
#include <cmath>
#include <complex>
#include <set>
#include <string>
#include <vector>

namespace medium {
using surface::pi;
using Z=std::complex<double>;
constexpr double quartz=2650., gamma_air=1.4, tension=.072;
inline double volume(double a) { return 4*pi*a*a*a/3; }
struct Bin { double a, number; bool gas; };
struct Packet {
    Vec3 center, velocity;
    float radius, temperature, salinity, pressure;
    unsigned key;
    std::vector<Bin> bins;
    double legacy_sv=0, legacy_alpha=0;
    bool parabolic=false;
    float surface=INFINITY;
};
struct Snapshot {
    double time=0;
    std::vector<Packet> packets;
};

inline bool spectrum(AcousticRadiusSpectrum s, double amount, bool gas, Packet& packet) {
    if (!(amount>=0 && amount<=(gas ? 1.e-3f : 2650.)) || s.count>256 ||
        (s.count && (!s.radius_m || !s.density_m4 || !s.width_m))) return false;
    double fraction=0;
    for (unsigned i=0;i<s.count;++i) {
        double a=s.radius_m[i], da=s.width_m[i], n=s.density_m4[i];
        if (!(a>=1.e-8f && a<=.1f && da>0 && da<=2*a && n>=0 && std::isfinite(n)) ||
            (i && a<=s.radius_m[i-1])) return false;
        if (!n) continue;
        packet.bins.push_back({a,n*da,gas});
        fraction+=volume(a)*n*da;
    }
    // 1 mg/L = 1e-3 kg/m^3. Allow float32 quadrature roundoff only.
    double expected=gas ? amount : amount*.001/quartz;
    return std::abs(fraction-expected)<=2.e-5*expected;
}

inline bool read(const AcousticMediumSnapshot& src, Snapshot& dst) {
    if (!std::isfinite(src.timestamp_sec) || src.count>4096 || (src.count && !src.cells)) return false;
    Snapshot next{src.timestamp_sec,{}};
    std::set<unsigned> keys;
    for (unsigned i=0;i<src.count;++i) {
        const auto& c=src.cells[i];
        for (float x:c.xyz_m) if (!std::isfinite(x)) return false;
        for (float x:c.velocity_mps) if (!std::isfinite(x)) return false;
        if (!(c.temperature_c>=-3 && c.temperature_c<=50 && c.salinity_psu>=0 && c.salinity_psu<=50 &&
              c.pressure_pa>=1000 && c.pressure_pa<=1.e8 && c.radius_m>0 && c.radius_m<=1.e4)) return false;
        Packet p{{c.xyz_m[0],c.xyz_m[1],c.xyz_m[2]},
                 {c.velocity_mps[0],c.velocity_mps[1],c.velocity_mps[2]},
                 c.radius_m,c.temperature_c,c.salinity_psu,c.pressure_pa,c.packet_key ? c.packet_key : i+1,{}};
        if (c.parabolic>1 || c.clip_surface>1 || (c.clip_surface && !std::isfinite(c.surface_z_m))) return false;
        p.parabolic=c.parabolic!=0;
        if (c.clip_surface) p.surface=c.surface_z_m;
        if (!keys.insert(p.key).second || !spectrum(c.sediment,c.sediment_mg_l,false,p) ||
            !spectrum(c.bubbles,c.gas_fraction,true,p)) return false;
        if (!p.bins.empty()) next.packets.push_back(std::move(p));
    }
    dst=std::move(next);
    return true;
}

struct Liquid {
    double rho, mu; // kg/m^3, Pa s
    // UNESCO atmospheric density and Sharqawy seawater viscosity (shallow water).
    static Liquid at(double t, double psu) {
        double s=psu*.001;
        double rho=999.842594+t*(.06793952+t*(-.00909529+t*(.0001001685+t*(-1.120083e-6+t*6.536332e-9))))
            +psu*(.824493+t*(-.0040899+t*(7.6438e-5+t*(-8.2467e-7+t*5.3875e-9)))
            +sqrt(psu)*(-.00572466+t*(.00010227-t*1.6546e-6))+psu*.00048314);
        double pure=4.2844e-5+1./(.157*pow(t+64.993,2)-91.296);
        return {rho,pure*(1+s*(1.541+t*(.01998-.0000952*t)+s*(7.974+t*(-.07561+.0004724*t))))};
    }
};
struct Sand { double viscous, scattering, back; };
inline Sand sediment(double a, double omega, double k, Liquid water) {
    double x=k*a, x2=x*x, x4=x2*x2;
    // Thorne & Meral (2008), irregular quartz sand. chi is normalized
    // by 2*pi*a^2, not pi*a^2. Pressure loss is half the extinction area.
    double chi=.29*x4/(.95+1.28*x2+.25*x4);
    double form=x2*(1-.35*exp(-pow((x-1.5)/.7,2)))*(1+.5*exp(-pow((x-1.8)/2.2,2)))/(1+.9*x2);
    // Urick (1948) viscous slip only, dilute independent spheres, ka << 1.
    // No Rayleigh scattering term here. Omit slip beyond ka=0.3.
    double viscous=0;
    if (x<=.3) {
        double d=quartz/water.rho, y=1./(a*sqrt(omega*water.rho/(2*water.mu)));
        double s=2.25*y*(1+y), tau=.5+2.25*y;
        viscous=.5*k*volume(a)*(d-1)*(d-1)*s/((d+tau)*(d+tau)+s*s);
    }
    return {viscous,pi*a*a*chi,.5*a*form};
}

inline double resonance(double a, double p, double rho) {
    return sqrt((3*gamma_air*p+(3*gamma_air-1)*2*tension/a)/rho)/(2*pi*a);
}
struct Bubble { Z forward, back; };
inline Bubble micro(double a,double omega,double k,double p,Liquid water) {
    // Commander & Prosperetti (1989), linear free air bubble, conjugated
    // for exp(-iwt). The adiabatic limit is the corrected Minnaert pole.
    double pg=p+2*tension/a;
    double chi=2.2e-5*(101325./pg)/(omega*a*a); // air thermal diffusivity prior
    Z u=sqrt(Z(0,-1/chi));
    Z phi=3*gamma_air/(1.+Z(0,3*(gamma_air-1)*chi)*(u/tanh(u)-1.));
    Z stiffness=(pg*phi-2*tension/a)/(water.rho*a*a*omega*omega);
    Z amp=a/(stiffness-1.-Z(0,k*a+4*water.mu/(water.rho*a*a*omega)));
    return {amp,amp};
}
inline Bubble soft_sphere(double a,double k) {
    // Exact pressure-release sphere partial waves. h_n^(1) is stable
    // upwards. j_n = Re(h_n) and the optical theorem includes diffraction.
    double x=k*a;
    Z h0=Z(0,-1.)*exp(Z(0,x))/x, h1=h0*Z(1/x,-1.);
    Z f{},b{};
    int end=int(ceil(x+4*cbrt(x)+8));
    for (int l=0;l<=end;++l) {
        Z term=Z(0,(2*l+1)/k)*h0.real()/h0;
        f+=term;
        b+=(l%2 ? -term : term);
        Z next=(2*l+3)/x*h1-h0;
        h0=h1;
        h1=next;
    }
    return {f,b};
}
inline bool is_micro(double a,double k) { return a<5.e-5 && k*a<.3; }

// Foldy-Lax extension point: replace the independent forward-field closure
// and independent backscatter marks together, never add a second loss term.
// First order in number density for dilute, weakly interacting packets.
// Use the passive CP root within a packet. Spatially overlapping packets
// contribute additive excess wavenumbers to this order.
struct Independent {
    Z forward{};
    double alpha_s=0, sv=0;
    Z integrate(Bin bin,double omega,double k,double p,Liquid water) {
        Z back;
        if (bin.gas) {
            Bubble r=is_micro(bin.a,k) ? micro(bin.a,omega,k,p,water) : soft_sphere(bin.a,k);
            forward+=bin.number*r.forward;
            back=r.back;
        } else {
            Sand r=sediment(bin.a,omega,k,water);
            alpha_s+=bin.number*(r.viscous+r.scattering);
            back=r.back;
        }
        sv+=bin.number*norm(back);
        return sqrt(bin.number)*back;
    }
    Coefficient close(double k) const {
        Z q=4*pi*forward;
        Z delta=q/(sqrt(k*k+q)+k);
        return {alpha_s+delta.imag(),delta.real()};
    }
};
template<class Closure=Independent>
inline void append(const Packet& p, double speed, const double* frequencies, unsigned bands,
                   std::vector<Cell>& cells,std::vector<Mark>& marks) {
    Cell cell{p.center,p.radius,unsigned(marks.size()),unsigned(p.bins.size())+(p.legacy_sv>0),p.key,{}};
    cell.parabolic=p.parabolic;
    cell.surface=p.surface;
    marks.resize(marks.size()+cell.bins);
    if (!p.legacy_sv && p.bins.size()>1) {
        // Selection by number, not by volume or scattering power. The
        // weight preserves the full spectrum's second moment at every band.
        double total=0., cumulative=0.;
        for (const auto& bin:p.bins) total+=bin.number;
        unsigned i=cell.first;
        for (const auto& bin:p.bins) {
            cumulative+=bin.number;
            marks[i].cdf=cumulative/total;
            marks[i++].weight=sqrt(total/bin.number);
        }
    }
    auto liquid=Liquid::at(p.temperature,p.salinity);
    for (unsigned j=0;j<bands;++j) {
        double omega=2*pi*frequencies[j], k=omega/speed;
        Closure model;
        unsigned i=cell.first;
        for (auto bin:p.bins) {
            Z z=model.integrate(bin,omega,k,p.pressure,liquid);
            marks[i++].amplitude[j]={z.real(),z.imag()};
        }
        if (p.legacy_sv>0) marks[i].amplitude[j]=sqrt(p.legacy_sv);
        cell.band[j]=model.close(k);
        cell.band[j].alpha+=p.legacy_alpha;
    }
    cells.push_back(cell);
}
}

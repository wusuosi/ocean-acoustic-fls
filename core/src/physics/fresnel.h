#pragma once
#include "acoustic_c_api.h"
#include "acoustics_math.h"

namespace surface {
constexpr double pi = 3.14159265358979323846;

// exp(+ikL-iwt). All vertical slownesses are scaled by c_water, all
// impedances by Z_water. Use double through mode conversion and plate poles.
struct Complex {
    double re, im;
    AC_HD Complex(double x=0, double y=0) : re(x), im(y) {}
};
AC_HD double power(Complex a) { return a.re*a.re+a.im*a.im; }
AC_HD Complex operator+(Complex a, Complex b) { return {a.re+b.re,a.im+b.im}; }
AC_HD Complex operator-(Complex a, Complex b) { return {a.re-b.re,a.im-b.im}; }
AC_HD Complex operator*(Complex a, Complex b) {
    return {a.re*b.re-a.im*b.im,a.im*b.re+a.re*b.im};
}
AC_HD Complex operator/(Complex a, Complex b) {
    return (a*Complex{b.re,-b.im})*(1./power(b));
}
AC_HD Complex cis(double x) { return {cos(x),sin(x)}; }
AC_HD Complex outgoing(Complex a) {
    double t=sqrt(.5*(hypot(a.re,a.im)+fabs(a.re)));
    if (!t) return {};
    return a.re>=0 ? Complex{t,a.im/(2*t)} : Complex{a.im/(2*t),t};
}

struct Interface {
    double impedance, cp;
    AcousticStructure structure;
};

// With shear-free faces the P and SV parts of the normal impedance
// multiply i*cot(q*k*d/2) and -i*tan(q*k*d/2) in the two parity modes.
// Use exp(i*q*k*d) throughout, so evanescent waves never grow.
AC_HD void plate_mode(Complex q, Complex z, double kd, Complex& even, Complex& odd) {
    if (!power(z)) return;
    Complex e=cis(q.re*kd)*exp(-q.im*kd);
    Complex a=1.+e, b=1.-e;
    even=even+z*(a/b);
    odd=odd+z*(b/a);
}

AC_HD Complex reflection(const Interface& m, double ci, double hz, double cw, double zw) {
    const auto& p=m.structure;
    ci=fmax(0.,fmin(1.,ci));
    double x=(1.-ci)*(1.+ci);
    double k=2*pi*hz/cw;
    double density=m.impedance/zw*(cw/m.cp);
    Complex sp{cw/m.cp,p.longitudinal_loss_np_m/k};
    Complex qp=outgoing(sp*sp-x);
    if (p.model==ACOUSTIC_FLUID) {
        if (!ci && !power(qp)) return {(density-1.)/(density+1.)};
        return (density*ci-qp)/(density*ci+qp);
    }
    if (!ci) return {-1};
    Complex ss{cw/p.shear_speed_mps,p.shear_loss_np_m/k};
    Complex qs=outgoing(ss*ss-x);
    Complex gamma=1./(ss*ss), d=1.-2.*x*gamma;
    // Zero tangential traction fixes Vp = d*Vnormal and
    // Vs = (1-d)*Vnormal. The pressure contains both P and SV.
    if (!power(qp)) qp={1e-14};
    if (!power(qs)) qs={1e-14};
    Complex zp=density*d*d/qp, zs=4.*density*x*gamma*gamma*qs;
    if (p.model==ACOUSTIC_ELASTIC_HALFSPACE) {
        Complex z=(zp+zs)*ci;
        return (z-1.)/(z+1.);
    }
    double yb=p.backing==ACOUSTIC_BACKING_AIR ?
        zw/400.*sqrt(1.-x*(343./cw)*(343./cw)) : ci;
    if (p.thickness_m==0) return {(ci-yb)/(ci+yb)};
    Complex a,b;
    plate_mode(qp,zp,k*p.thickness_m,a,b);
    plate_mode(qs,zs,k*p.thickness_m,a,b);
    // Eliminate the outgoing wave in the backing fluid. Avoid subtracting
    // two squared impedances near a Lamb resonance.
    Complex mean=.5*(a+b), num=ci*(mean+yb*a*b), den=1.+yb*mean;
    return (num-den)/(num+den);
}
} // namespace surface

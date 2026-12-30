// g++ -std=c++17 -Icore/src/physics tests/test_fluid_shell.cpp -o build/test_shell
#include "fluid_shell.h"
#include <complex>
#include <cstdio>
#include <algorithm>

using Complex = std::complex<double>;

// Independent sum of coherent slab reflections, with positive imaginary
// normal wavenumber above the critical angle (decay into the layer).
static Complex reference(double ci, double hz, double thickness, bool air) {
    const double s2 = 1.0-ci*ci;
    const Complex ct = std::sqrt(Complex(1.0-s2*std::pow(2300./1500.,2)));
    const Complex y = ct*1.5/2.5;
    const double b = air ? 3750.*std::sqrt(1.-s2*std::pow(343./1500.,2)) : ci;
    const Complex u = (ci-y)/(ci+y), v = (y-b)/(y+b);
    const Complex round_trip = std::exp(Complex(0,4.*std::acos(-1.)*hz*thickness/2300.)*ct);
    return (u+v*round_trip)/(1.+u*v*round_trip);
}

int main() {
    int count = 0;
    double worst = 0;
    for (bool air : {false,true}) {
        for (float d : {0.f,.0005f,.001f,.002f}) {
            for (float hz : {1911000.f,2100000.f,2289000.f}) {
                for (int i=0;i<900;++i) {
                    const float ci = std::cos(i*.1*std::acos(-1.)/180.);
                    const auto r = acoustic_math::fluid_shell(ci,hz,d,1.5e6f,1500,2.5e6f,2300,air);
                    const Complex z(r.re,r.im);
                    const double err = std::abs(z-reference(ci,hz,d,air));
                    if (!(err<1.e-4 && std::abs(z)<1.000001)) {
                        std::printf("failed air=%d d=%g hz=%g angle=%g err=%g\n",air,d,hz,i*.1,err);
                        return 1;
                    }
                    worst = std::max(worst,err);
                    ++count;
                }
            }
        }
    }
    std::printf("%d complex coefficients, max absolute error %.9g\n",count,worst);
}

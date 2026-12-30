#include <vector>
#include <initializer_list>
#include "surface.h"
#include <cstdio>
#include <cassert>
using namespace surface;

// Independent Dirichlet SSA-1. Thorsos & Broschat (1995), JASA 97,
// 2082-2093, Eqs. 31 and 45. Integrate the connected characteristic
// function over a 2-D isotropic Gaussian surface via a Hankel transform.
// T0 carries 2*ci/(ci+co), outgoing normal flux contributes co/ci.
// Compare normalized shapes per projected solid angle, not absolute
// intensity or a ground truth for elastic interfaces.
static double ssa(double co,double kl,double kh) {
    double g=pow(kh*(1.+co),2), q=kl*sqrt(1.-co*co), integral=0;
    for (int j=0;j<4096;++j) {
        double r=7.*(j+.5)/4096;
        integral+=r*std::cyl_bessel_j(0,q*r)*expm1(g*exp(-r*r));
    }
    return 4.*co/pow(1.+co,2)*exp(-g)*integral*7./4096;
}
int main() {
    for (double lag:{0.,.5,1.,2.}) {
        double estimate=0;
        for (unsigned j=0;j<30000;++j)
            estimate+=height({},1.,1.,j)*height({float(lag),0,0},1.,1.,j)/30000.;
        printf("height ACF r/l_c %.2f sampled %.6f theory %.6f\n",lag,estimate,covariance(1,1,lag));
        assert(fabs(estimate-covariance(1,1,lag))<.025);
    }
    double previous=2.;
    for (double kl:{1.,2.,4.}) {
        // Sub-wavelength correlations, RMS slope sqrt(2)*kh/kl < 0.05.
        double kh=.03, k=2*pi*1.2e6/1500;
        std::vector<Node> table;
        Band band{{{400,343,{}},kh/k,kl/k,0,-1,2,0},1.2e6,1500,1.5e6,{}};
        table.clear(); band.build(table);
        auto i=band.at(1.);
        auto density=[&](double co) {
            return evaluate(band,i,band.at(co),band.total(),1,1,1).density.v[1];
        };
        for (double angle:{10.,20.,40.}) {
            double c=cos(angle*pi/180.);
            double ka=density(c)/density(1.), ref=ssa(c,kl,kh)/ssa(1.,kl,kh);
            double limit=c*exp(-kl*kl*(1.-c*c)/4);
            printf("kl %.1f angle %g deg K %.6f SSA1 %.6f delta %+.4f dB\n",
                kl,angle,ka,ref,10*log10(ka/ref));
            assert(fabs(ref-limit)<.002);
            assert(fabs(10*log10(ka/ref))<(angle<=20 ? 1. : 3.));
            if (angle==20.) {
                assert(ka<previous);
                previous=ka;
            }
        }
    }
}

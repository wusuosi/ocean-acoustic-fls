#include "surface.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace surface;

// Integrate analytically over the independent random signs. This checks
// mixed coherent/incoherent paths, not just two pure limiting cases.
static void moments() {
    const Response a{{.4,.3}, {{.16,.05,.04}}, {.4,0}};
    const Response b{{-.6,.8}, {{.64,.36,0}}, {0,.8}};
    constexpr double omega=.08, aperture=30., ci=.7, co=.6;
    for (unsigned n : {1u, 512u, 1024u, 2048u}) {
        for (double probability : {.02,.5,.86}) {
            // A unit-solid-angle domain, a constant kernel and a two-bin
            // proposal. Sum both pieces with their exact probabilities.
            Complex total;
            double diffuse=0.;
            for (double prob : {probability,1.-probability}) {
                double pdf=2.*prob;
                PathMoments path;
                path.append(a,ci/pdf);
                auto plus=path.connect(b,co,omega/n,aperture/sqrt(pdf),1.);
                auto minus=path.connect(b,co,omega/n,aperture/sqrt(pdf),-1.);
                total=total+(plus+minus)*(.5*n*prob);
                diffuse+=n*prob*power((plus-minus)*.5);
            }
            auto expected=a.mean*b.mean*(omega*aperture*sqrt(ci*co));
            double variance=omega*ci*co*(.25-.16*.64);
            assert(sqrt(power(total-expected))<1.e-12);
            assert(fabs(diffuse-variance)<1.e-12);
            printf("joint paths N=%u p=%.2f mean=(%.9g,%.9g) variance=%.9g\n",
                   n,probability,total.re,total.im,diffuse);
        }
    }
}

int main() {
    moments();
    for (unsigned n : {1u,31u,32u,73u,512u,1024u,2048u,65535u}) {
        for (unsigned beam=0;beam<9;++beam) {
            std::vector<bool> seen(n), az(n), el(n);
            for (unsigned i=0;i<n;++i) {
                auto id=Launch::logical(i,n,beam,79);
                assert(id<n && !seen[id]);
                seen[id]=true;
                Launch shot(id,beam,79);
                if (i/32<n/32)
                    assert(unsigned(shot.elevation*32)==unsigned(Launch(
                        Launch::logical(i,n,0,79),0,79).elevation*32));
                if ((n&(n-1))==0) {
                    unsigned a=unsigned(n*shot.azimuth), e=unsigned(n*shot.elevation);
                    assert(a<n && e<n && !az[a] && !el[e]);
                    az[a]=el[e]=true;
                }
            }
        }
    }
    // Integrate the centre-band pressure passed to a second reflector.
    // Its expectation cannot depend on which other bands propose paths.
    Material m{{3.5e6,1500,{}},.00015,.001,.68,-1,2,0};
    Band bands[3];
    std::vector<Node> tables[3];
    Budget mass[3];
    Node input[3];
    Frame frame({.8f,0,.6f},{0,0,1},.6f);
    for (int j=0;j<3;++j) {
        bands[j]={m,1.2e6*(1.+.4*(j-1)),1500,1.5e6,{},.33};
        bands[j].build(tables[j]);
        mass[j]=bands[j].total();
        input[j]=bands[j].at(.6);
    }
    auto kernel=[&](int j,double c,double az) {
        return evaluate(bands[j],input[j],bands[j].at(c),mass[j],az,1,-1);
    };
    auto second=[](double c) { return Complex{.6,-.4}*cis(2.*c); };
    Complex exact;
    for (int i=0;i<512;++i) for (int j=0;j<128;++j) {
        double c=(i+.5)/512;
        auto z=kernel(1,c,cos(j*2.*pi/128)).pressure;
        exact=exact+z*second(c)*(sqrt(c)*2.*pi/(512*128));
    }
    for (int count:{1,3}) {
        std::mt19937 rng(9876);
        std::uniform_real_distribution<> u;
        Complex estimate;
        constexpr int n=250000;
        for (int i=0;i<n;++i) {
            int j=count==1 ? 1 : int(u(rng)*count);
            double a=u(rng), b=u(rng), d=u(rng);
            Vec3 v=sample(bands[j],frame,input[j],mass[j],a,b,d);
            double c=v.z, az=frame.azimuth_cos(v);
            auto r=kernel(1,c,az);
            double pdf=r.pdf(c,sum(input[1].b));
            if (count==3) for (int l:{0,2}) pdf+=kernel(l,c,az).pdf(c,sum(input[l].b));
            estimate=estimate+transport(1.,r.pressure,c,pdf/count)*second(c)/n;
        }
        double err=sqrt(power(estimate-exact));
        printf("%d band proposal, complex two-hit integral %.6f %+.6fi, error %.6g\n",
            count,estimate.re,estimate.im,err);
        assert(err<.005);
    }
}

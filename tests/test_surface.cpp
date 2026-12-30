#include <vector>
#include "surface.h"
#include <cassert>
#include <cstdio>
#include <random>
using namespace surface;

int main() {
    auto tiny=phase({3.e-159,4.e-159});
    assert(fabs(tiny.re-.6)<1.e-14 && fabs(tiny.im-.8)<1.e-14);
    Vec3 face{0,0,1}, mapped{.8f,0,.6f}, back{-.8f,0,.6f};
    auto valid=[&](Vec3 a, Vec3 b) {
        Facet f(face,mapped,a);
        return f.sees(a) && f.sees(b);
    };
    assert(!valid(face,back) && !valid(back,face));
    assert(valid(face,mapped) && valid(mapped,face));
    assert(!valid(face,{.8f,0,-.6f}));
    Material layer{{2.5e6,2300,{ACOUSTIC_ELASTIC_LAYER,1100,0,0,.001f,ACOUSTIC_BACKING_AIR}},
                   .000335,.012,.03,-1.,2.,0.};
    // Object-space statistics. Check three axes over realizations, not
    // equality of a single random surface after rotating the coordinates.
    const double median=elastic_micro(layer,{},0,0.,0.).length;
    assert(median>0. && median<.001);
    auto site=[&](Vec3 p, unsigned seed) {
        return elastic_micro(layer,p,seed,height(p,layer.rms,layer.length,seed),
                           height(p,1.,envelope_length(layer),seed^0x86fc7123u));
    };
    constexpr unsigned draws=20000;
    double corr[3]{}, short_corr[3]{}, variance=0;
    Complex mean;
    for (unsigned j=0;j<draws;++j) {
        auto u=site({},j);
        assert(u.length>0. && fabs(power(u.phasor)-1.)<1.e-14);
        const double x=log(u.length/median);
        variance+=x*x;
        mean=mean+u.phasor/draws;
        for (int axis=0;axis<3;++axis) {
            Vec3 e{float(axis==0),float(axis==1),float(axis==2)};
            auto v=site(e*float(envelope_length(layer)),j);
            corr[axis]+=x*log(v.length/median);
            auto p=site(e*float(median),j);
            short_corr[axis]+=(u.phasor.re*p.phasor.re+u.phasor.im*p.phasor.im)/draws;
        }
    }
    assert(power(mean)<.001 && variance>0.);
    for (int axis=0;axis<3;++axis) {
        const double acf=corr[axis]/variance;
        printf("axis %d log-length ACF at envelope length %.5f, phasor ACF at median %.5f\n",
               axis,acf,short_corr[axis]);
        assert(fabs(acf-exp(-1.))<.03 && fabs(short_corr[axis]-short_corr[0])<.035);
        assert(short_corr[axis]>.2 && short_corr[axis]<.4);
    }
    // Uniform-circle quadrature of the coherent mean, including a
    // nearly specular mixture and a nonzero path displacement.
    for (double a:{0.,.1,.5,.9,.999,1.}) {
        Budget d{{a,.3*(1.-a),.7*(1.-a)}};
        Complex avg;
        constexpr int n=65536;
        for (int j=0;j<n;++j) {
            auto z=layer_pressure(d,cis(2.*pi*j/n-.67));
            assert(fabs(power(z)-1.)<2.e-14);
            avg=avg+z/n;
        }
        printf("coherent fraction %.4f mean amplitude error %.3g\n",a,sqrt(power(avg-sqrt(a))));
        assert(power(avg-sqrt(a))<1.e-22);
    }
    assert(power(layer_pressure({},1))==0.);
    // Independently recover the angular curvature from the spatial
    // covariance, including the projected-coordinate change at the pole.
    double curvature_error=0.;
    for (double f:{1.2e6,2.1e6}) for (double rms:{1.e-9,.00007,.00033})
    for (double ell:{median/2.,median,median*2.}) {
        layer.rms=rms;
        Band b{layer,f,1500,1.5e6,{},.01,{ell}};
        const double g=pow(2*b.k()*rms,2);
        const double d=ell*.0001;
        const double corr=exp(-pow(d/ell,2)-g*(1.-covariance(1.,layer.length,d)));
        const double curvature=-log(corr)/(d*d);
        double inv=0.;
        constexpr int n=20000;
        for (int j=0;j<n;++j)
            inv+=expm1(-g*(j+.5)/n)/(n*expm1(-g));
        const double ref=b.k()*b.k()*inv/(4.*curvature);
        curvature_error=fmax(curvature_error,fabs(b.concentration(2)/ref-1.));
    }
    printf("short-band covariance to angular width relative error %.3g\n",curvature_error);
    assert(curvature_error<1.e-6);
    // Two projected populations: normal-incidence beta, a continuous
    // oblique fraction, a finite grazing limit and no added power.
    for (double b:{0.,.05,1.}) for (double c:{0.,.2,.6,1.}) {
        auto skin=layer;
        skin.beta=b;
        auto q=budget(skin,c,9000.,.7);
        assert(fabs(sum(q)-.7)<1e-14);
        if (c>0.) assert(fabs(q.v[2]*(b+(1.-b)*c)-b*(.7-q.v[0]))<1e-14);
    }
    // Compact envelopes have unit variance even on grid boundaries. Use
    // disjoint marks for the two spectra and check the 1/e length on
    // negative coordinates, axis-aligned and diagonal directions.
    AcousticLayerSpectrum spectrum{13.f,.3f,.4f,1.5f,.8f,.9f};
    layer.rms=.00033;
    assert(grain_length(layer,spectrum)==layer.length/13.);
    auto p0=Vec3{-.227f,.423f,-.14f};
    for (Vec3 direction : {Vec3{1,0,0},Vec3{0,1,0},Vec3{0,0,1},normalize3({1,1,1})}) {
        double ex=0.,ex2=0.,el=0.,el2=0.,joint=0.,ac=0.,far=0.;
        const float ell=float(envelope_length(layer,spectrum));
        for (unsigned j=0;j<draws;++j) {
            double e=envelope_mark(layer,p0,j,spectrum);
            double l=log2(local_length(layer,p0,j,spectrum)/layer.length)/spectrum.long_log2_sd;
            auto m=elastic_micro(layer,p0,j,.0001,e,spectrum);
            assert(fabs(log2(m.length/grain_length(layer,spectrum))-spectrum.short_log2_sd*e)<1.e-12);
            assert(m.unresolved_log2_sd==spectrum.unresolved_log2_sd);
            ex+=e; ex2+=e*e; el+=l; el2+=l*l; joint+=l*e;
            ac+=e*envelope_mark(layer,p0+direction*ell,j,spectrum);
            far+=e*envelope_mark(layer,p0+direction*(4*ell),j,spectrum);
        }
        printf("local log-length E² %.5f L² %.5f ACF(L) %.5f ACF(4L) %.5f\n",
               ex2/draws,el2/draws,ac/ex2,far/ex2);
        assert(fabs(ex/draws)<.03 && fabs(el/draws)<.03 && fabs(joint/draws)<.03);
        assert(fabs(ex2/draws-1)<.04 && fabs(el2/draws-1)<.04);
        assert(fabs(ac/ex2-exp(-1.))<.035 && fabs(far/ex2)<.035);
    }
    auto a=local_length(layer,{},42);
    assert(a>0. && a==local_length(layer,{},42) && a!=local_length(layer,{.01f,0,0},42));
    layer.medium.structure.model=ACOUSTIC_ELASTIC_HALFSPACE;
    assert(site({},1).length>0. && local_length(layer,{},42)==layer.length);
    assert(local_length(layer,p0,42,spectrum)==layer.length);
    assert(envelope_mark(layer,p0,42,spectrum)==envelope_mark(layer,p0,42));
    layer.rms=0.;
    assert(site({},1).length==0. && envelope_length(layer)>0.);
    layer.rms=.00033;
    layer.medium.structure.model=ACOUSTIC_FLUID;
    assert(site({},1).length==0.);
    layer.medium.structure.model=ACOUSTIC_ELASTIC_LAYER;
    layer.rms=0.;
    assert(site({},1).length==0.);

    std::vector<Node> table;
    double peak=0,worst=0,cross=0,reciprocity=0;
    unsigned count=0;
    // Integrate actual complex pressure in projected solid angle.
    // Gaussian quadrature in each physical x interval, periodic in azimuth.
    constexpr double q[]={.06943184420297371,.33000947820757187,.6699905217924281,.9305681557970262};
    constexpr double w[]={.17392742256872693,.32607257743127307,.32607257743127307,.17392742256872693};
    for (auto m:{Interface{1.9e6,1520,{}},Interface{45e6,5900,{ACOUSTIC_ELASTIC_HALFSPACE,3200}},
                 Interface{2.5e6,2300,{ACOUSTIC_ELASTIC_LAYER,1100,0,0,.001f,ACOUSTIC_BACKING_AIR}}})
    for (double f:{1.2e6,2.1e6}) for (double rms:{0.,.00007,.0004})
    for (double beta:{0.,.4,1.})
    for (double length:{0.,.00025,.00050}) {
        Band band{{m,rms,.0008,beta,-1,2,0},f,1500,1.5e6,{},.33,{length,cis(.4),.00024}};
        table.clear(); band.build(table);
        auto mass=band.total();
        for (double ci:{.05,.6,.92,1.}) {
            auto i=band.at(ci);
            double eta=sum(i.b);
            assert(eta<=1.+2e-15);
            double integral=0,pdf=0;
            double sk=count&1 ? 1. : -1., sl=count&2 ? 1. : -1.;
            for (int j=0;j<band.table.intervals;++j) for (int a=0;a<4;++a) {
                double dx=table[j+1].x-table[j].x;
                double co=sqrt(table[j].x+q[a]*dx);
                auto o=band.at(co);
                for (int v=0;v<64;v++) {
                    double c=cos((v+.5)*2.*pi/64);
                    auto z=evaluate(band,i,o,mass,c,sk,sl);
                    double weight=pi*dx*w[a]/64;
                    double total=power(z.pressure);
                    assert(isfinite(total));
                    integral+=weight*total;
                    pdf+=weight*z.pdf(co,eta)/co;
                    cross=fmax(cross,fabs(total-sum(z.density)));
                    if (v==9) {
                        auto rev=evaluate(band,o,i,mass,c,sk,sl);
                        reciprocity=fmax(reciprocity,sqrt(power(z.pressure-rev.pressure)));
                    }
                }
            }
            worst=fmax(worst,fabs(integral-eta));
            // Roundoff at unit reflectivity is bounded independently by
            // the analytic normalized marginal and the pointwise cross term.
            if (!(fabs(pdf-1)<2e-8 && integral<=1.+1e-11)) {
                printf("bad: cp %g f %g rms %g beta %g ci %g integral %.15g eta %.15g pdf %.12g\n",
                    m.cp,f,rms,beta,ci,integral,eta,pdf);
                return 1;
            }
            peak=fmax(peak,integral);
            count++;
        }
    }
    assert(cross<1e-11 && reciprocity<1e-11);
    printf("%u complex hemispheres peak %.12f, max budget error %.3g, cross %.3g, reciprocal %.3g\n",
        count,peak,worst,cross,reciprocity);

    // Test the log-length rule independently of the scattering PDF.
    // Verify even standard-normal moments through the degree of exactness.
    double moment=1.;
    for (int n=0;n<=32;n+=2) {
        if (n>0) moment*=n-1;
        double measured=n==0 ? octave_node(0).w : 0.;
        for (int j=1;j<=8;++j) {
            auto q=octave_node(j);
            assert(q.x>octave_node(j-1).x && q.w>0.);
            measured+=2.*q.w*pow(q.x,n);
        }
        assert(fabs(measured/moment-1.)<5.e-13);
    }
    double cumulative=0.;
    for (int j=-8;j<=8;++j) {
        const auto q=octave_node(j<0 ? -j : j);
        for (double fraction : {.001,.5,.999})
            assert(octave_draw(cumulative+fraction*q.w)==(j<0 ? -q.x : q.x));
        cumulative+=q.w;
    }
    assert(fabs(cumulative-1.)<1.e-14);

    // Check both the full mixture and the short-band conditional.
    auto check_moments=[&](Band band, bool plate) {
        table.clear(); band.build(table);
        Vec3 wi{.8f,0,.6f},n{0,0,1};
        Frame frame(wi,n,.6f);
        auto i=band.at(.6);
        auto mass=band.total();
        auto front=evaluate(band,i,i,mass,1.,1.,-1.);
        auto mirror=evaluate(band,i,i,mass,-1.,1.,-1.);
        assert(front.density.v[2]<=mirror.density.v[2]);
        double expected[2]{},measured[2]{},norm=0;
        // Compare moments of the actual sampler with direct integration of
        // the pressure PDF. Include projected-area and azimuth Jacobians.
        for (int j=0;j<band.table.intervals;++j) for (int a=0;a<4;++a) {
            double dx=table[j+1].x-table[j].x;
            double co=sqrt(table[j].x+q[a]*dx);
            auto o=band.at(co);
            for (int v=0;v<128;++v) {
                double x=cos(2*pi*v/128);
                auto r=evaluate(band,i,o,mass,x,1,1);
                double density=plate ? r.density.v[2]/i.b.v[2] : r.pdf(co,sum(i.b))/co;
                double weight=density*pi*dx*w[a]/128;
                auto rev=evaluate(band,o,i,mass,x,1,1);
                assert(power(r.pressure-rev.pressure)<1e-22);
                norm+=weight;
                expected[0]+=weight*co;
                expected[1]+=weight*x*sqrt(1-co*co);
            }
        }
        assert(fabs(norm-1.)<2.e-8);
        std::mt19937 engine(214);
        std::uniform_real_distribution<> u;
        for (int j=0;j<200000;++j) {
            // Uniform over the entire diffuse interval, including both
            // tails of the local conditional mixture.
            double selector=plate ? 1.-u(engine)*i.b.v[2]/sum(i.b) : u(engine);
            auto v=sample(band,frame,i,mass,selector,u(engine),u(engine));
            assert(v.z>=0);
            measured[0]+=v.z/200000.;
            measured[1]+=v.x/200000.;
        }
        for (int j=0;j<2;++j) assert(fabs(measured[j]-expected[j])<.004);
        printf("%.1f MHz length %.2f mm sample vs PDF moments (z,x) (%.6f,%.6f) (%.6f,%.6f)\n",
            band.hz/1.e6,1.e3*band.micro.length,
            measured[0],measured[1],expected[0],expected[1]);
    };
    for (double length:{0.,.00025,.00050,.00085}) {
        Microstructure micro{length,cis(1.1),.0002};
        Band band{{{3.6e6,1750,{}},.00012,.001,.6,.01,3,0},1.2e6,1500,1.5e6,{},.33,micro};
        auto b=budget(band.m,.5,band.k(),.8);
        assert(fabs(b.v[2]-.00125)<1e-14 && fabs(sum(b)-.8)<1e-14);
        assert(fabs(b.v[0]-.8*exp(-pow(.00012*band.k(),2)))<1e-14);
        band.m.mu=-1.;
        check_moments(band,false);
        layer.rms=.00033;
        layer.beta=.05;
        layer.mu=1.;
        check_moments({layer,2.1e6,1500,1.5e6,{},.4*pi/180,micro},true);
        if (length==.00025) {
            micro.unresolved_log2_sd=.85;
            check_moments({layer,2.1e6,1500,1.5e6,{},.4*pi/180,micro},true);
        }
    }
}

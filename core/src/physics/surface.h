#pragma once
#include "fresnel.h"

namespace surface {
using namespace acoustic_math;
struct Material {
    Interface medium;
    double rms, length, beta, mu, exponent, loss;
};

AC_HD unsigned bands(float width, unsigned count) {
    return width>0 && count>1 ? count : 1;
}
AC_HD double offset(unsigned j, unsigned count) {
    return count>1 ? double(j)/double(count-1)-.5 : 0.;
}

struct Budget { double v[3]; };
AC_HD double lambert(const Material& m, double c) {
    return m.mu*pow(c,m.exponent);
}
AC_HD Budget budget(const Material& m, double c, double k, double eta) {
    double h=2.*k*m.rms*c, g=h*h;
    double incoherent=eta*(-expm1(-g));
    // mu is an upper bound on the allocated fraction of incident power,
    // never a second gain on the return. Negative mu disables the bound.
    // On a skin the two populations are planar patches (projected area
    // proportional to c) and unresolved, approximately equiaxed relief
    // (orientation-independent cross section). Normalize their projected
    // areas BEFORE applying the power cap. beta is the fraction at normal
    // incidence. Use the same marginal at both ends and in the CDF sampler.
    const double area=m.medium.structure.model==ACOUSTIC_ELASTIC_LAYER ?
        m.beta+(1.-m.beta)*c : 1.;
    double diffuse=area>0. ? (m.beta/area)*incoherent : 0.;
    if (m.mu>=0.) diffuse=fmin(diffuse,lambert(m,c));
    return {{eta*exp(-g),incoherent-diffuse,diffuse}};
}

// x=cos^2(theta), projected solid angle = dx dphi/2. Tabulate the three
// radial power budgets, not phase. Their piecewise linear interpolant is
// passive between knots and has an exact quadratic integral and inverse.
// Split at both critical angles, clustering knots on either side.
struct Node { double x; Budget b, integral; };
struct Table { const Node* node; int intervals; };
// Conditional short-scale spectrum and its phase at one physical hit.
// Zero length gives the point-scatterer limit. Keep the same realization
// at all frequencies, for both receiver connections and path continuations.
struct Microstructure {
    double length=0.;
    Complex phasor{1.};
    double relief=0.;
    Complex long_phasor{1.};
    double unresolved_log2_sd=0.;
};
struct Band {
    Material m;
    double hz,cw,zw;
    Table table;
    double beam_width=0.;
    Microstructure micro{};
    AC_HD double k() const { return 2*pi*hz/cw; }
    AC_HD Complex fresnel(double c) const {
        return reflection(m.medium,c,hz,cw,zw);
    }
    AC_HD Node knot(double x) const {
        double eta=fmin(1.,power(fresnel(sqrt(x))))*(1.-m.loss);
        return {x,budget(m,sqrt(x),k(),eta),{}};
    }

    // Refine on each power separately. A uniform angular grid misses
    // narrow plate resonances and exp(-g) at grazing, even for unit eta.
    AC_HD Node advance(const Node& l, double& step) const {
        double cp=m.medium.cp, cs=m.medium.structure.shear_speed_mps;
        double p=cp>cw ? 1.-(cw/cp)*(cw/cp) : 0.;
        double s=cs>cw ? 1.-(cw/cs)*(cw/cs) : 0.;
        double end=l.x<s ? s : l.x<p ? p : 1.;
        double dx=fmin(step,1./512);
        Node r=knot(fmin(l.x+dx,end));
        while (r.x-l.x>2.e-16) {
            Node mid=knot(.5*(l.x+r.x));
            double err=0;
            for (int t=0;t<3;++t)
                err=fmax(err,fabs(mid.b.v[t]-.5*(l.b.v[t]+r.b.v[t])));
            if (err<=1.e-6) break;
            r=mid;
            dx*=.5;
        }
        for (int t=0;t<3;++t)
            r.integral.v[t]=l.integral.v[t]+.5*(r.x-l.x)*(l.b.v[t]+r.b.v[t]);
        step=dx*2.;
        return r;
    }
    template<class Storage> void build(Storage& nodes) {
        auto first=nodes.size();
        nodes.push_back(knot(0));
        double step=1.;
        while (nodes.back().x<1.) nodes.push_back(advance(nodes.back(),step));
        table={nodes.data()+first,int(nodes.size()-first-1)};
    }

    // Material maps and stratified water can change the local table. In
    // that case stream the same knots without allocating per-ray tables.
    AC_HD Budget total() const {
        if (table.node) return table.node[table.intervals].integral;
        Node q=knot(0);
        double step=1.;
        while (q.x<1.) q=advance(q,step);
        return q.integral;
    }
    AC_HD void bracket(double value, int component, Node& l, Node& r) const {
        if (table.node) {
            int a=0,b=table.intervals;
            while (b-a>1) {
                int j=(a+b)/2;
                const Node& q=table.node[j];
                if ((component<0 ? q.x : q.integral.v[component])<value) a=j;
                else b=j;
            }
            l=table.node[a]; r=table.node[b];
        } else {
            l=knot(0);
            double step=1.;
            for (;;) {
                r=advance(l,step);
                if ((component<0 ? r.x : r.integral.v[component])>=value || r.x>=1.) break;
                l=r;
            }
        }
    }
    AC_HD Node at(double c) const {
        double x=c*c;
        Node l,r,q{x,{},{}};
        bracket(x,-1,l,r);
        for (int t=0;t<3;++t) {
            double u=(x-l.x)/(r.x-l.x);
            q.b.v[t]=(1.-u)*l.b.v[t]+u*r.b.v[t];
            q.integral.v[t]=l.integral.v[t]+.5*(x-l.x)*(l.b.v[t]+q.b.v[t]);
        }
        return q;
    }
    AC_HD double inverse(double mass, int t) const {
        Node l,r;
        bracket(mass,t,l,r);
        double a=l.b.v[t], slope=(r.b.v[t]-a)/(r.x-l.x);
        double y=mass-l.integral.v[t];
        double denom=a+sqrt(fmax(0.,a*a+2.*slope*y));
        return sqrt(denom>0 ? fmin(r.x,l.x+2.*y/denom) : l.x);
    }
    AC_HD double concentration(int t) const {
        // Resolve the coherent delta at the instrument's angular resolution.
        // A fixed angular cell avoids imposing a spurious spectral taper.
        if (t==0 && beam_width>0) return 4.*log(2.)/(beam_width*beam_width);
        double kl=k()*m.length, h=2.*k()*m.rms;
        // Fourier width of a Gaussian patch. For the Kirchhoff lobe
        // match the second moment of its incoherent Gaussian spectrum
        // (Poisson orders conditioned on order >= 1, at normal incidence).
        // At the pole the projected radial CDF stretches sin^2(theta)
        // by (1-exp(-g))/integral_0^1(1-exp(-g*x))dx. Remove that stretch.
        double g=h*h;
        if (t==2) {
            // A short Gaussian correlation times the characteristic
            // function of the long phase increments. Match curvature
            // at zero lag, then undo the pole stretch for constant eta.
            const double r=micro.length/m.length;
            const double stretch_inv=g<1.e-5 ? .5+g/12. : 1./(-expm1(-g))-1./g;
            return .25*kl*kl*r*r*stretch_inv/(1.+g*r*r);
        }
        double width=g<1.e-5 ? .5-g/6.+g*g/24. : (1.+expm1(-g)/g)/g;
        return .25*kl*kl*(t==0 ? 1. : width);
    }
};

AC_HD double covariance(double rms, double length, double r) {
    return rms*rms*exp(-r*r/(length*length));
}

// Random Fourier synthesis in object metres. Each wave vector is
// N(0, 2/l_c^2 I), giving E[h(p)h(p+r)] = C_h(r) over realizations.
AC_HD Complex waves(Vec3 p, double length, unsigned seed) {
    constexpr unsigned modes=16;
    Complex sum;
    for (unsigned j=0;j<modes;++j) {
        unsigned u[4];
        philox4x32_10(j,0,0,seed,0x517cc1b7u,0x27220a95u,u);
        double r=2.*sqrt(-log(u32_to_unit_float(u[0])));
        double a=2.*pi*u32_to_unit_float(u[1]);
        double b=2.*pi*u32_to_unit_float(u[2]);
        double z=2.*sqrt(-log(u32_to_unit_float(u[3])))*cos(b);
        double phase=2.*pi*u32_to_unit_float(hash3_u32(j,1,2,seed));
        sum=sum+cis((r*(p.x*cos(a)+p.y*sin(a))+z*p.z)/length+phase);
    }
    return sum*sqrt(2./modes);
}

// Stationary log-spectrum variation. Independent Gaussian knots, a
// random lattice origin and an L2-normalized radial biweight kernel.
// Its shifted autocorrelation crosses 1/e at 1.1022 lattice intervals.
AC_HD double texture_field(Vec3 p, double length, unsigned seed) {
    if (!(length>0.)) return 0.;
    unsigned q[4];
    philox4x32_10(0,0,0,seed,0x8a443b27u,0x165667b1u,q);
    double u[]={p.x,p.y,p.z};
    unsigned centre[3];
    for (int j=0;j<3;++j) {
        double f=u[j]*(1.10220206258/length)+u32_to_unit_float(q[j]);
        double anchor=floor(f+.5);
        // Only the low 32 bits key the lattice. Avoid out-of-range
        // conversion for extreme coordinates or sub-micron wavelengths.
        const double index=fabs(anchor)<0x1p62 ? anchor : fmod(anchor,0x1p32);
        centre[j]=static_cast<unsigned>(static_cast<long long>(index));
        u[j]=f-anchor;
    }
    double weight2=0.,sum=0.;
    for (int id=0;id<27;++id) {
        int i=id%3-1,j=(id/3)%3-1,k=id/9-1;
        double x=u[0]-i,y=u[1]-j,z=u[2]-k;
        double b=1.-(x*x+y*y+z*z)/2.25;
        if (b<=0) continue;
        philox4x32_10(centre[0]+i,centre[1]+j,centre[2]+k,seed,0x47e46f1bu,0x1b29d27du,q);
        double mark=sqrt(-2.*log(u32_to_unit_float(q[0])))*cos(2.*pi*u32_to_unit_float(q[1]));
        double weight=b*b;
        sum+=weight*mark;
        weight2+=weight*weight;
    }
    return sum/sqrt(weight2);
}

AC_HD double height(Vec3 p, double rms, double length, unsigned seed) {
    return rms*waves(p,length,seed).re;
}

// Map each marginal b(x)dx to uniform hemisphere height F(x). A mirror-
// centred von Mises-Fisher density folded across the horizon is symmetric
// and integrates to one there. Pullback gives a reciprocal power kernel
// 2*b_i*b_o*P(F_i,F_o)/integral(b) per projected steradian.
AC_HD double folded(double a, double b, double cos_phi, double kappa) {
    if (kappa==0.) return 1./(2.*pi);
    double u=sqrt(fmax(0.,1.-a*a)),v=sqrt(fmax(0.,1.-b*b));
    double d=.5*((a-b)*(a-b)+(u-v)*(u-v))+u*v*(1.+cos_phi);
    return kappa/(2.*pi*(-expm1(-2.*kappa)))*exp(-kappa*d)*(1.+exp(-2.*kappa*a*b));
}

// The conditional distribution covers the unresolved log-length only.
// Positive half of a 17-node probabilists' Gauss-Hermite rule for N(0,1).
// A three-node moment match is inaccurate in the tail of the folded
// angular density. Pair symmetric nodes and sample these same weights.
struct NormalNode { double x,w; };
AC_HD NormalNode octave_node(int i) {
    switch (i) {
    case 0: return {0., .2995383701266055};
    case 1: return {.75184260070389619, .22670630846897694};
    case 2: return {1.5098833077967408, .09740637116272112};
    case 3: return {2.2810194402529889, .023086657025710972};
    case 4: return {3.0737971753281936, .0028589460622846195};
    case 5: return {3.90006571719801, .00016849143155133842};
    case 6: return {4.778531589629984, 4.0126794479798446e-6};
    case 7: return {5.7444600786594062, 2.8080161179305661e-8};
    default: return {6.889122439895333, 2.5843149193748915e-11};
    }
}
AC_HD double octave_draw(double u) {
    double d=fabs(u-.5)-.5*octave_node(0).w;
    if (d<=0.) return 0.;
    for (int i=1;i<8;++i) {
        NormalNode n=octave_node(i);
        if (d<=n.w) return u<.5 ? -n.x : n.x;
        d-=n.w;
    }
    return u<.5 ? -octave_node(8).x : octave_node(8).x;
}
AC_HD bool mixture(const Band& b, int j) {
    return j==2 && b.micro.unresolved_log2_sd>0. && b.micro.length>0.;
}
AC_HD double scale_kappa(Band b, double octave) {
    b.micro.length*=exp2(octave*b.micro.unresolved_log2_sd);
    return b.concentration(2);
}
AC_HD double conditional(const Band& band, int j, double a, double b, double cp) {
    double centre=folded(a,b,cp,band.concentration(j));
    if (!mixture(band,j)) return centre;
    double sum=octave_node(0).w*centre;
    for (int i=1;i<=8;++i) {
        NormalNode n=octave_node(i);
        sum+=n.w*(folded(a,b,cp,scale_kappa(band,-n.x))+
                  folded(a,b,cp,scale_kappa(band,n.x)));
    }
    return sum;
}

struct Response {
    Complex pressure; // per sqrt(projected steradian)
    Budget density;
    Complex mean; // coherent reflection with the same endpoint phase
    AC_HD double pdf(double co, double incident) const {
        return incident>0 ? co*power(pressure)/incident : 0.;
    }
};
// The receiver accumulates pressure linearly. The proposal density
// divides the integrand after converting from projected solid angle.
AC_HD Complex transport(Complex incoming, Complex response, double co, double pdf) {
    return incoming*response*(sqrt(co)/pdf);
}
AC_HD double sum(Budget b) { return b.v[0]+b.v[1]+b.v[2]; }
AC_HD Complex phase(Complex z) {
    // A narrow lobe can have subnormal power. Complex division by its
    // magnitude would invert the squared magnitude and overflow, poisoning
    // a finite diffuse return and every downstream fractional delay tap.
    double norm=hypot(z.re,z.im);
    return norm>0 ? Complex{z.re/norm,z.im/norm} : Complex{1};
}

// Effective locally stationary spectra, in object metres. The lengths
// modulate angular densities, never the incident reflected power. Both
// marks use fixed coordinates, including when neighboring spectra differ.
// Fit-only scale priors. For a solid half-space, assume equiaxed
// asperities with lateral scale of order sigma, limited by the size
// of a patch. Fluid interfaces retain the point-scatterer limit.
AC_HD bool resolved_layer(const Material& m, const AcousticLayerSpectrum& s) {
    return s.grain_ratio>0.f && m.rms>0. && m.medium.structure.model==ACOUSTIC_ELASTIC_LAYER;
}
AC_HD double grain_length(const Material& m, const AcousticLayerSpectrum& s={}) {
    if (resolved_layer(m,s)) return m.length/s.grain_ratio;
    return m.medium.structure.model==ACOUSTIC_ELASTIC_LAYER ?
        m.length/13. : fmin(m.rms,m.length/20.);
}
AC_HD double envelope_length(const Material& m, const AcousticLayerSpectrum& s={}) {
    if (resolved_layer(m,s)) return s.short_correlation_ratio*m.length;
    if (m.medium.structure.model==ACOUSTIC_ELASTIC_LAYER) return .6*m.length;
    if (m.medium.structure.model==ACOUSTIC_ELASTIC_HALFSPACE && m.rms>0.)
        return 20.*grain_length(m);
    return m.length;
}
AC_HD double envelope_mark(const Material& m, Vec3 p, unsigned seed,
                           const AcousticLayerSpectrum& s={}) {
    double length=envelope_length(m,s);
    seed^=0x86fc7123u;
    return resolved_layer(m,s) ? texture_field(p,length,seed) : height(p,1.,length,seed);
}
AC_HD Microstructure elastic_micro(const Material& m, Vec3 p, unsigned seed,
                                   double relief, double envelope, const AcousticLayerSpectrum& s={}) {
    if (m.medium.structure.model==ACOUSTIC_FLUID || !(m.rms>0.)) return {};
    const double ell=grain_length(m,s);
    const bool local=resolved_layer(m,s);
    const double octaves=local ? s.short_log2_sd :
        (m.medium.structure.model==ACOUSTIC_ELASTIC_LAYER ? 1.75 : 1.);
    return {ell*exp2(octaves*envelope),phase(waves(p,ell,seed^0xc7b12f15u)),relief,
            phase(waves(p,m.length,seed^0xf327d213u)),local ? s.unresolved_log2_sd : 0.};
}

// Vary the local slope spectrum independently of the short correlation
// length. This is a conditional width, not a second height displacement.
// Length occurs only in concentration(), so table knots and total power
// are unchanged. Apply once per hit, before both evaluate() and sample().
AC_HD double local_length(const Material& m, Vec3 p, unsigned seed,
                          const AcousticLayerSpectrum& s={}) {
    if (m.medium.structure.model!=ACOUSTIC_ELASTIC_LAYER || !(m.rms>0.)) return m.length;
    seed^=0x523ad34du;
    if (resolved_layer(m,s))
        return m.length*exp2(s.long_log2_sd*texture_field(p,s.long_correlation_ratio*m.length,seed));
    return m.length*exp2(.85*height(p,1.,.5*m.length,seed));
}

// Unit-circle Poisson kernel. For circular u the mean of (a+u)/(1+a*u)
// is a. This realizes the coherent mean and total power simultaneously,
// even in cells where the coherent and random lobes overlap. The height
// delay belongs to u only: rotating the mean again would damp it twice.
AC_HD Complex layer_pressure(Budget density, Complex u) {
    const double total=sum(density);
    if (total<=density.v[0]) return {sqrt(density.v[0])};
    const double a=sqrt(density.v[0]/total);
    if (a>=1.) return {sqrt(total)};
    return phase((a+u)/(1.+u*a))*sqrt(total);
}

AC_HD Response evaluate(const Band& band, const Node& i, const Node& o, Budget mass,
                        double cos_phi, double sign_k, double sign_l) {
    Response r{};
    if (i.x<=0 || o.x<=0) return r;
    for (int j=0;j<3;++j) {
        double w=mass.v[j];
        if (!(w>0)) continue;
        double a=fmin(1.,i.integral.v[j]/w), b=fmin(1.,o.integral.v[j]/w);
        r.density.v[j]=2.*i.b.v[j]*o.b.v[j]/w*
            conditional(band,j,a,b,fmin(1.,fmax(-1.,cos_phi)));
    }
    Complex z;
    if (band.micro.length>0.) {
        const double q=band.k()*(sqrt(i.x)+sqrt(o.x));
        // Independent circular marks keep the mixture circular even
        // conditional on local width. Use only their phase, never add
        // their squared amplitudes to the angular power a second time.
        const Complex mark=band.micro.long_phasor*sqrt(r.density.v[1])+
                           band.micro.phasor*sqrt(r.density.v[2]);
        z=layer_pressure(r.density,phase(mark)*cis(-q*band.micro.relief));
    } else {
        // Point-scatterer limit for fluid interfaces and zero roughness.
        z={sqrt(r.density.v[0]),sign_k*sqrt(r.density.v[1])};
        z=z+Complex{0,sign_l*sqrt(r.density.v[2])}*phase(z);
    }
    Complex fi=phase(band.fresnel(sqrt(i.x))), fo=phase(band.fresnel(sqrt(o.x)));
    // Symmetric circular mean of the endpoint phases. At exactly
    // antipodal real coefficients choose the positive quadrature branch.
    Complex reflection_phase=power(fi+fo)>0 ? phase(fi+fo) : Complex{0,1};
    r.pressure=reflection_phase*z;
    r.mean=reflection_phase*sqrt(r.density.v[0]);
    return r;
}

// Shifted base-2 digital net. A doubled launch appends strata without
// moving earlier shots. The second Sobol dimension uses x+1.
struct Launch {
    double azimuth, elevation;
    // Invert the top five elevation bits of the shift, permuting each
    // complete 32-shot tile. Adjacent beams then trace similar elevations
    // in one warp. Keep the logical ID for Philox, GT and both dimensions.
    AC_HD static unsigned logical(unsigned slot, unsigned count, unsigned beam, unsigned seed) {
        if ((slot|31u)>=count) return slot;
        unsigned y=hash3_u32(beam,1,0,seed), mask=0;
        for (int i=4;i>=0;--i) {
            unsigned v=0x80000000u;
            for (int j=0;j<i;++j) v^=v>>1;
            if ((y>>(31-i))&1) { y^=v; mask|=1u<<i; }
        }
        return slot^mask;
    }
    AC_HD Launch(unsigned index, unsigned beam, unsigned seed) {
        unsigned x=hash3_u32(beam,0,0,seed), y=hash3_u32(beam,1,0,seed);
        unsigned u=0x80000000u, v=u;
        while (index) {
            if (index&1) { x^=u; y^=v; }
            index>>=1; u>>=1; v^=v>>1;
        }
        azimuth=(x+.5)/4294967296.;
        elevation=(y+.5)/4294967296.;
    }
};

// Joint-path moments under independent unresolved roughness at distinct
// interactions. Keep the coherent mean separate from the random pressure.
// Both carry sqrt(c/pdf) on a sampled continuation. Only the coherent
// integral needs the remaining 1/sqrt(pdf) (see connect).
struct PathMoments {
    Complex mean{1.}, mark{1.};
    double variance=0.;

    AC_HD void append(const Response& r, double measure) {
        variance=measure*(variance*sum(r.density)+power(mean)*(r.density.v[1]+r.density.v[2]));
        mean=mean*r.mean*sqrt(measure);
        mark=mark*r.pressure*sqrt(measure);
    }

    // The random integral has independent unit-variance increments with
    // respect to solid angle. The centred mark supplies their spectral
    // phase. Share one independent sign across all bands of this path.
    AC_HD Complex connect(const Response& r, double co, double solid_angle,
                          double area_factor, double sign) const {
        PathMoments q=*this;
        q.append(r,co);
        return q.mean*(solid_angle*area_factor)+
               phase(q.mark-q.mean)*(sign*sqrt(solid_angle*q.variance));
    }
};

// A mapped surface may see less than a full hemisphere. Orient both
// normals by the geometric side and test both endpoints symmetrically.
struct Facet {
    Vec3 geometric, shading;
    AC_HD Facet(Vec3 face, Vec3 normal, Vec3 wi) {
        float side=dot3(face,wi)<0 ? -1.f : 1.f;
        geometric=face*side;
        shading=normal*side;
    }
    AC_HD bool sees(Vec3 w) const {
        return dot3(geometric,w)>0 && dot3(shading,w)>0;
    }
};

struct Frame {
    Vec3 n,t,b;
    AC_HD Frame(Vec3 wi, Vec3 normal, float ci) : n(normal) {
        Vec3 tangent=wi-ci*n;
        if (len3(tangent)<1.e-6f)
            tangent=cross3(fabsf(n.z)<.9f ? Vec3{0,0,1} : Vec3{1,0,0},n);
        b=normalize3(cross3(n,tangent));
        t=cross3(b,n);
    }
    AC_HD double azimuth_cos(Vec3 wo) const {
        double x=dot3(t,wo), y=dot3(b,wo);
        return x || y ? x/hypot(x,y) : 0.;
    }
};

AC_HD Vec3 sample(const Band& band, const Frame& frame, const Node& i, Budget mass,
                  double selector, double u, double v) {
    double x=selector*sum(i.b);
    int j=x<i.b.v[0] ? 0 : x<i.b.v[0]+i.b.v[1] ? 1 : 2;
    double w=mass.v[j], kappa=band.concentration(j);
    if (mixture(band,j)) {
        // The residual selector is uniform conditional on the short
        // component. Draw from the same normalized law as evaluate().
        const double r=(x-i.b.v[0]-i.b.v[1])/i.b.v[2];
        kappa=scale_kappa(band,octave_draw(r));
    }
    double a=fmin(1.,i.integral.v[j]/w), s=sqrt(fmax(0.,1.-a*a));
    double z=kappa>0 ? 1.+log1p(u*expm1(-2.*kappa))/kappa : 1.-2.*u;
    double r=sqrt(fmax(0.,1.-z*z)), p=r*cos(2.*pi*v), q=r*sin(2.*pi*v);
    double f=fabs(z*a+p*s), tangent=p*a-z*s;
    double c=band.inverse(w*f,j);
    double scale=sqrt(fmax(0.,1.-c*c))/fmax(1.e-30,hypot(tangent,q));
    return normalize3(frame.n*float(c)+frame.t*float(scale*tangent)+frame.b*float(scale*q));
}
} // namespace surface

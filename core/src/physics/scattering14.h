#pragma once
#include "acoustics_math.h"

// Internal only. Neither the C API nor scene materials acquire experiment fields.
namespace v14 {
using namespace acoustic_math;
struct Options {
    unsigned mirror, rough, edges;
    float edge_width, edge_share, edge_sigma, edge_mix, edge_length;
    float macro_scale, slope, coverage;
};
struct Pressure { float re, im; };
constexpr unsigned volume_channel=2;
struct Return {
    float range, distance, uy, ux, re, im;
    unsigned indirect;
    // Zero count is a monochromatic fixture. Production events carry
    // independent complex pressures, including the propagation phase.
    unsigned count;
    Pressure band[7];
};
struct Events {
    Return* data;
    unsigned* count;
    unsigned capacity;
    unsigned compressed;
};
AC_HD float unit(float x) { return fminf(1.f, fmaxf(0.f, x)); }

// Capped Pareto pressure marks (shape 1.5) keep the second moment finite.
AC_HD float mark(float u) {
    return fminf(1.f, .125f*powf(fmaxf(1.e-6f,1.f-u),-2.f/3.f));
}

// Normalized over the entire positive lobe with measure dOmega. Clipping
// to the water hemisphere and multiplying by mu_o can only reduce its mass.
AC_HD float lobe(float cosine, float exponent) {
    return (exponent+1.f)/kTwoPi * powf(unit(cosine), exponent);
}

// A sparse population of unresolved retroreflecting inclusions on
// horizontal bottom patches. Compact supports never overlap across cells.
// Redirect a fraction of the local reflection, retaining the passive
// amplitude bound by convexity. Transport each phase to its site.
AC_HD Pressure bottom(Pressure base, Vec3 p, Vec3 wi, Vec3 wo, Vec3 normal,
                      float k, float share, unsigned seed) {
    constexpr float cell=.04f, radius=.008f;
    int x=int(floorf(p.x/cell)), y=int(floorf(p.y/cell));
    unsigned h[4];
    philox4x32_10(x,y,seed,166u,0x21099u,0x5312u,h);
    if (u32_to_unit_float(h[0])>=.32f || dot3(normal,wi)<=0 || dot3(normal,wo)<=0) return base;
    Vec3 d{cell*(x+.25f+.5f*u32_to_unit_float(h[1]))-p.x,
           cell*(y+.25f+.5f*u32_to_unit_float(h[2]))-p.y,0.f};
    float w=unit(1.f-dot3(d,d)/(radius*radius));
    float a=share*w*w*mark(u32_to_unit_float(h[3]));
    float phase=-k*dot3(wi+wo,d);
    float amp=a*sqrtf(unit(dot3(normal,wo))*lobe(dot3(wi,wo),32.f));
    return {(1.f-a)*base.re+amp*cosf(phase),(1.f-a)*base.im+amp*sinf(phase)};
}

// Partition of unity over eight object-space centres. Each centre has a
// fixed height (uniform, unit RMS). Transport its phase to the hit using
// the local path gradient on the facet, instead of interpolating heights
// and creating arbitrarily rapid phase ramps between distant samples.
// Each phasor has modulus one, their weighted sum has modulus <= one.
AC_HD Pressure centres(Vec3 point, Vec3 tangent, float cell, float rms,
                       float k, float normal_cosine, unsigned seed) {
    Vec3 p = point * (1.f / cell);
    int x = int(floorf(p.x)), y = int(floorf(p.y)), z = int(floorf(p.z));
    float a = p.x-x, b = p.y-y, c = p.z-z;
    Pressure field{};
    for (int i=0; i<8; ++i) {
        int u=i&1, v=(i>>1)&1, w=i>>2;
        float weight = (u ? a : 1-a)*(v ? b : 1-b)*(w ? c : 1-c);
        unsigned h = hash3_u32(x+u,y+v,z+w,seed);
        float height = 1.73205081f*rms*(2.f*u32_to_unit_float(h)-1.f);
        float shift = cell*dot3(tangent,Vec3{u-a,v-b,w-c});
        float phase = 2.f*k*(shift + normal_cosine*height);
        field.re += weight*cosf(phase);
        field.im += weight*sinf(phase);
    }
    return field;
}

// Orthogonal change of basis shared by the phase and slope fields.
AC_HD Vec3 frame(Vec3 p) {
    const Vec3 axis = normalize3({1.f, 1.41421356f, 1.73205081f});
    return p - axis*(2.f*dot3(axis,p));
}

// A body-centred cubic lattice avoids the eight-way tie at a cube centre.
// Use all sites inside a unit ball (two offset cubes). Interpolate between
// two nonnegative partitions of unity to keep sum(w^2) = 1/5, i.e. five
// effective independent phasors. Normalizing the old tensor product by L1
// alone would modulate the incoherent power by 9 dB across each cell.
AC_HD float radial_mix(float l1, float l2, float l3, float l4, float l6) {
    // ||a + t (b-a)||^2 = 1/5, a = w/sum(w), b = w^3/sum(w^3).
    float aa=l2/(l1*l1), ab=l4/(l1*l3), bb=l6/(l3*l3);
    float gap=.2f-aa, cross=ab-aa;
    return unit(gap/fmaxf(1.e-12f,cross+sqrtf(fmaxf(0.f,cross*cross+gap*(bb-2*ab+aa)))));
}

AC_HD Pressure stationary(Vec3 point, Vec3 tangent, float cell, float rms,
                          float k, float mu, unsigned seed) {
    // Match the half-cell correlation of the old sine/cosine basis.
    float spacing=cell*1.17f;
    Vec3 p=frame(point)*(1.f/spacing), t=frame(tangent);
    float l1=0, l2=0, l3=0, l4=0, l6=0;
    Pressure linear{}, cubic{};
    for (int grid=0; grid<2; ++grid) {
        float shift=grid*.5f;
        int x=int(floorf(p.x-shift)), y=int(floorf(p.y-shift)), z=int(floorf(p.z-shift));
        for (int i=0; i<8; ++i) {
            int u=x+(i&1), v=y+((i>>1)&1), w=z+(i>>2);
            Vec3 d{u+shift-p.x,v+shift-p.y,w+shift-p.z};
            float a=1.f-dot3(d,d);
            if (a<=0.f) continue;
            float a2=a*a, b=a*a2;
            l1+=a; l2+=a2; l3+=b; l4+=a*b; l6+=b*b;
            unsigned key=seed^(grid ? 0x9e3779b9u : 0u);
            unsigned h=hash3_u32(u,v,w,key);
            float height=1.73205081f*rms*(2.f*u32_to_unit_float(h)-1.f);
            unsigned j=hash3_u32(u,v,w,key^0x37a159bdu);
            Vec3 offset{float(j&1023),float((j>>10)&1023),float((j>>20)&1023)};
            Vec3 delta=d+(offset-Vec3{511.5f,511.5f,511.5f})*(.7f/1024.f);
            float phase=2.f*k*(spacing*dot3(t,delta)+mu*height);
            float re=cosf(phase), im=sinf(phase);
            linear.re+=a*re; linear.im+=a*im;
            cubic.re+=b*re; cubic.im+=b*im;
        }
    }
    float mix=radial_mix(l1,l2,l3,l4,l6);
    float a=(1.f-mix)/l1, b=mix/l3;
    Pressure f{linear.re*a+cubic.re*b,linear.im*a+cubic.im*b};
    // The triangle inequality bounds the exact convex sum. Round inward
    // for near-perfect alignment under device fast math.
    float power=f.re*f.re+f.im*f.im;
    if (power>=.999999f) {
        float scale=.999999f/sqrtf(power);
        f.re*=scale; f.im*=scale;
    }
    return f;
}

// Sparse, smooth slope field. The eight compact supports span a separate
// correlation length from the unresolved scatterers. A normal perturbation
// rotates the normalized mirror lobe, never multiplies its integral.
AC_HD Vec3 slope_field(Vec3 point, const Options& o, unsigned seed) {
    Vec3 p=frame(point)*(1.f/o.macro_scale);
    int x=int(floorf(p.x)), y=int(floorf(p.y)), z=int(floorf(p.z));
    Vec3 slope{};
    for (int i=0; i<8; ++i) {
        int a=x+(i&1), b=y+((i>>1)&1), c=z+(i>>2);
        Vec3 d=p-Vec3{float(a),float(b),float(c)};
        float r2=dot3(d,d);
        if (r2>=1.f || u32_to_unit_float(hash3_u32(a,b,c,seed^0x754937u))>=o.coverage) continue;
        unsigned h=hash3_u32(a,b,c,seed^0x9eac7u);
        float az=kTwoPi*(float(h&65535)/65536.f), mu=float(h>>16)/32768.f-1.f;
        float t=sqrtf(fmaxf(0.f,1.f-mu*mu));
        slope=slope+Vec3{t*cosf(az),t*sinf(az),mu}*((1.f-r2)*(1.f-r2));
    }
    return slope*o.slope;
}

// Adjacent triangles share the same signed arclength, including at UV
// splits. Interpolate intermittent phase centres *along* the physical
// crease. A random phase is constant per site, independent of the view.
AC_HD Pressure crease(Vec3 point, Vec3 edge, Vec3 ray, float length, float k, unsigned seed) {
    Vec3 axis=normalize3(edge);
    if (axis.x<0.f || (axis.x==0.f && (axis.y<0.f || (axis.y==0.f && axis.z<0.f))))
        axis=axis*(-1.f);
    float s=dot3(point,axis)/length;
    int base=int(floorf(s));
    Vec3 foot=point-axis*(s*length);
    Pressure z{};
    for (int i=0; i<2; ++i) {
        float ds=float(base+i)-s;
        Vec3 q=foot+axis*(float(base+i)*length);
        unsigned h=hash3_u32(int(roundf(q.x/length)),int(roundf(q.y/length)),
                              int(roundf(q.z/length)),seed^0x5a37u);
        // Raised cosine partition of unity. Weak sites return their unused
        // pressure as loss. The phase shift transports the path to the site.
        float a=.5f*(1.f+cosf(kPi*ds))*(float(h>>16)/65536.f);
        float phase=kTwoPi*float(h&65535)/65536.f + 2.f*k*dot3(ray,axis)*length*ds;
        z.re+=a*cosf(phase);
        z.im+=a*sinf(phase);
    }
    return z;
}

// Gaussian coherence along an unresolved crease. Its Fourier response
// at the monostatic tangential spatial frequency 2*k*ray.tangent is
// bounded by one. Reduce diversion, leaving the remainder in the mirror.
AC_HD float edge_response(Vec3 edge, Vec3 ray, float k_sigma) {
    float u = dot3(edge,ray)/fmaxf(len3(edge),1.e-9f);
    float x = k_sigma*u;
    return expf(-2.f*x*x);
}

// Gaussian height variance reduces coherent reflection at a rough
// interface. Redistribute, without increasing the pressure budget.
AC_HD void redistribute(float& ws, float& wd, float mix, float k_rms, float mi) {
    float x = k_rms*mi;
    float loss = ws*mix*(1.f-expf(-2.f*x*x));
    ws -= loss;
    wd += loss;
}

// Convex combination in complex pressure. For normalized component fields F,
// |sum w F|^2 <= (sum w) sum w |F|^2, hence integral <= (sum w)^2 <= 1
// even with fully constructive interference. An edge redirects mirror budget.
// The lobe around wi models a finite retroreflecting crease, not a mask gain.
AC_HD Pressure scatter(const Options& o, Vec3 wi, Vec3 wo, Vec3 n, float feature,
                       float spec, float diffuse, float alpha, Pressure field, float grazing = 0.f, Pressure edge = {}) {
    float mo = unit(dot3(n, wo));
    if (mo == 0.f || dot3(n, wi) <= 0.f) return {};
    float ws = unit(spec), wd = fminf(unit(diffuse), 1.f-ws);
    float we = o.edges ? ws * unit(feature) * unit(o.edge_share) : 0.f;
    float mi = unit(dot3(n,wi));
    float s = 0.f, d = 0.f, e = 0.f;
    if (o.mirror) {
        Vec3 axis = reflect3(wi * -1.f, n);
        s = (ws-we)*sqrtf(mo*lobe(dot3(axis, wo), 1.f/(alpha*alpha)));
    }
    if (o.rough) {
        // Blend Lambert and reciprocal single-scattering power. The second
        // projected density mo/(2*pi*(mi+mo)) is bounded by 1/(2*pi).
        // The two terms share a stationary phase, so mix before sqrt.
        float projected = (1.f-grazing)*mo + .5f*grazing*mo/(mi+mo);
        d = wd*sqrtf(projected/kPi);
    }
    if (we > 0.f) {
        // Each projected factor lies in [0,1], so the normalized
        // retro lobe still bounds the entire outgoing power.
        float projected = (1.f-o.edge_mix)*mo + o.edge_mix*mo/(mi+mo);
        e = we*sqrtf(projected*lobe(dot3(wi, wo), 32.f));
    }
    // Quadrature edge phase, rough component carries the local path perturbation.
    if (o.edge_length<=0.f) edge=field;
    return {s+d*field.re-e*edge.im, d*field.im+e*edge.re};
}

// Surface integral in projected area. dA_perp=R^2 dOmega; incident pressure
// falls as 1/R. Lambda sets the reference linear scattering aperture.
// Coherent component only. Unresolved scattering uses a solid-angle variance.
AC_HD float weight(float az_step, float el_span, float elevation, unsigned rays,
                   float range, float wavelength, float tx_length = 0.f) {
    // Effective finite-source spreading: replace 1/R by 1/hypot(R,z).
    // Apply once on the transmit leg. No gain above the far-field law.
    float tx = tx_length > 0.f ? range/sqrtf(range*range+tx_length*tx_length) : 1.f;
    return az_step*el_span*cosf(elevation)*range/(rays*wavelength)*tx;
}
} // namespace v14

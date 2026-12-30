#pragma once
#include "acoustics_math.h"

// Stratified, isotropic and stationary medium. z is world height, d is depth.
// Outside the supplied profile continue the endpoint speed, not its slope.
namespace propagation {
using namespace acoustic_math;
// Clip the intersection interval only. Chords, t_hit, SSP time and phase
// all share the true unshifted path vertex, including on a short first step.
AC_HD float query_min(bool first, float segment) {
    return first ? fminf(.0001f,.1f*segment) : 0.f;
}
struct Profile {
    const float *depth, *speed;
    unsigned count; // zero for a homogeneous water column
    double surface, reference;

    AC_HD double sample(double z, double& gradient) const {
        gradient = 0;
        if (!count) return reference;
        double d = surface-z;
        if (d < depth[0]) return speed[0];
        for (unsigned i=1; i<count; ++i) {
            if (d <= depth[i]) {
                gradient = (double(speed[i-1])-speed[i])/(double(depth[i])-depth[i-1]);
                return speed[i-1] - gradient*(d-depth[i-1]);
            }
        }
        return speed[count-1];
    }

    // Integrate each intersected linear piece separately, including partial
    // segments ending at a hit. Use FP64 for the 2.1 MHz carrier.
    AC_HD double time(double z0, double z1, double length) const {
        if (!count) return length/reference;
        double g, a = fmin(z0,z1), b = fmax(z0,z1);
        if (a==b) return length/sample(a,g);
        double start=a, integral=0;
        for (unsigned i=count; i; --i) {
            double knot = surface-depth[i-1];
            if (knot<=start) continue;
            if (knot>=b) break;
            integral += (knot-start)/sample(.5*(start+knot),g);
            start = knot;
        }
        return length*(integral+(b-start)/sample(.5*(start+b),g))/(b-a);
    }
};

struct Leg {
    double length, time;
    Vec3 launch, arrival; // oriented from scattering point to receiver
};
struct NoVisibility {
    AC_HD bool operator()(Vec3,Vec3) const { return true; }
};

// Tangent components in the vertical plane (horizontal, world up).
// Each constant-gradient layer is a circular arc: horizontal slowness
// h/c is invariant, so signed curvature is -h * dc/dz / c. March small
// chords, ending exactly at an intervening SSP knot or turning point.
struct Direction { double h, v; };
struct Step { double ds, z; Direction chord, next; };

AC_HD Step advance(const Profile& p, double z, Direction dir, double limit) {
    double g;
    // At a knot select the side we are entering.
    const double probe=z+copysign(1e-9,dir.v);
    const double at_probe=p.sample(probe,g);
    const double c=at_probe-g*(probe-z);
    const double k=-dir.h*g/c;
    double ds=fmin(1.,limit);
    if (g!=0) ds=fmin(ds,.001*c/fabs(g));
    const double turn=dir.v*k*dir.h<0 ? -2*dir.v/k : -1;
    // The tangent at the apex is horizontal. Its chord length follows
    // from the half-angle sine, including the near-horizontal limit.
    if (turn>0) ds=fmin(ds,turn/sqrt(2*(1+fabs(dir.h))));
    const double s=.5*k*ds, co=sqrt(1-s*s);
    Direction chord{dir.h*co-dir.v*s,dir.v*co+dir.h*s};
    Direction next{chord.h*co-chord.v*s,chord.v*co+chord.h*s};
    double end=z+ds*chord.v;
    for (unsigned i=0;i<p.count;++i) {
        const double knot=p.surface-p.depth[i];
        if ((knot-probe)*(knot-end)>=0 || (knot-z)*(end-z)<=0) continue;
        end=knot;
        const double h=dir.h-k*(end-z);
        next={h,copysign(sqrt(fmax(0.,1-h*h)),chord.v)};
        const double norm=hypot(dir.h+next.h,dir.v+next.v);
        chord={(dir.h+next.h)/norm,(dir.v+next.v)/norm};
        ds=(end-z)/chord.v;
    }
    if (fabs(next.v)<1.e-13) next.v=0;
    return {ds,end,chord,next};
}

// Shoot in the vertical plane of the chord. Intersect the plane through
// the receiver perpendicular to the chord, and return signed miss distance.
// Replay only the converged branch, on the exact same chords, for visibility.
struct Chart {
    Vec3 a, b, axis;
    Direction target;
    double span;
    AC_HD Vec3 vector(Direction d) const {
        return {float(axis.x*d.h),float(axis.y*d.h),float(d.v)};
    }

    template<bool replay, class Visible>
    AC_HD double shoot(const Profile& p, double angle, Leg& result, Visible visible) const {
        double co=cos(angle), si=sin(angle);
        Direction dir{target.h*co-target.v*si,target.v*co+target.h*si};
        double x=0,z=a.z;
        Vec3 prev=a;
        if (replay) result.launch=vector(dir);
        for (unsigned i=0;i<4096;++i) {
            Step step=advance(p,z,dir,span/64);
            const double projection=step.chord.h*target.h+step.chord.v*target.v;
            if (!(projection>.05 && step.ds>1e-12)) return NAN;
            const double remain=(span-x*target.h-(z-a.z)*target.v)/projection;
            const bool last=remain<=step.ds+1e-12;
            const double ds=last ? remain : step.ds;
            x+=ds*step.chord.h;
            const double end=last ? z+ds*step.chord.v : step.z;
            if (replay) {
                Vec3 next=last ? b : Vec3{float(a.x+axis.x*x),float(a.y+axis.y*x),float(end)};
                if (!visible(prev,next)) return NAN;
                result.length+=ds;
                result.time+=p.time(z,end,ds);
                prev=next;
            }
            if (last) {
                if (replay) result.arrival=normalize3(vector(dir)+
                    (vector(step.next)-vector(dir))*float(ds/step.ds));
                return (end-a.z)*target.h-x*target.v;
            }
            dir=step.next;
            z=end;
        }
        return NAN;
    }
};

// Find one near-chord eigenray. Reject discontinuous/unconverged branches
// and occlusions. Never substitute the endpoint chord on solver failure.
template<class Visible>
AC_HD bool eigenray(const Profile& p, Vec3 a, Vec3 b, Leg& result, Visible visible) {
    result={};
    Vec3 d=b-a;
    double horizontal=hypot(double(d.x),double(d.y));
    double span=hypot(horizontal,double(d.z));
    if (!(span>1e-6)) return false;
    Vec3 t=d*float(1./span);
    if (!p.count || horizontal==0) {
        result={span,p.time(a.z,b.z,span),t,t};
        return visible(a,b);
    }
    Vec3 axis={float(d.x/horizontal),float(d.y/horizontal),0};
    Chart chart{a,b,axis,{horizontal/span,d.z/span},span};
    double angle=0, derivative=span;
    double miss=chart.shoot<false>(p,angle,result,NoVisibility{});
    for (int i=0; i<12 && fabs(miss)>1e-8; ++i) {
        if (fabs(derivative)<1e-12) return false;
        const double delta=-miss/derivative;
        angle+=delta;
        double next=chart.shoot<false>(p,angle,result,NoVisibility{});
        derivative=(next-miss)/delta;
        miss=next;
    }
    if (!(fabs(miss)<=1e-8)) return false;
    return isfinite(chart.shoot<true>(p,angle,result,visible));
}

template<class Visible>
AC_HD bool receive(const Profile& p, Vec3 hit, Vec3 tx, Vec3 velocity, double outbound,
                   Leg& leg, Visible visible) {
    if (dot3(velocity,velocity)==0) return eigenray(p,hit,tx,leg,visible);
    double t=outbound+len3(hit-tx)/p.reference;
    for (int i=0;i<16;++i) {
        Vec3 rx=tx+velocity*float(t);
        if (!eigenray(p,hit,rx,leg,NoVisibility{})) return false;
        double updated=outbound+leg.time;
        if (fabs(updated-t)<1e-11) return eigenray(p,hit,rx,leg,visible);
        t=updated;
    }
    return false;
}
} // namespace propagation

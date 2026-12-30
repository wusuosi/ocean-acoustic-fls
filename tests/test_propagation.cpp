#include "propagation.h"
#include <cassert>
#include <cstdio>

using namespace propagation;
int main() {
    float depth[]={0,3}, speed[]={1499,1502};
    Profile p{depth,speed,2,0,1500.5};
    double exact=2*log1p(1./1500);
    double tau=2*p.time(-1,-2,1);
    double phase=(tau-exact)*2.1e6*360;
    printf("SSP round trip %.9f us, analytic %.9f us, error %.8f deg\n",
           tau*1e6,exact*1e6,phase);
    assert(fabs(phase)<.1);
    // Crossing two knots, in either direction, with endpoint extension.
    float d[]={1,1.25f,2}, c[]={1490,1510,1512};
    Profile split{d,c,3,0,1500};
    double expected=1./1490+.25/1500+.75/1511+1./1512;
    assert(fabs(split.time(-3,0,3)-expected)<1e-15);
    assert(split.time(-3,0,3)==split.time(0,-3,3));

    // Circular arc in a constant sound-speed gradient. A small blocker
    // intercepts the arc at midspan but misses the straight segment.
    Vec3 a{0,0,-1}, b{10,0,-1};
    double sag=25./(hypot(1500.,5.)+1500.);
    Leg leg;
    int segments=0;
    double peak=0;
    assert(eigenray(p,a,b,leg,[&](Vec3, Vec3 end){
        ++segments;
        peak=fmax(peak,-end.z-1.);
        return true;
    }));
    printf("eigenray segments %d, sag %.9f m (analytic %.9f m)\n",segments,peak,sag);
    assert(fabs(peak-sag)<1.e-6 && leg.length>10);
    assert(leg.launch.z<0 && leg.arrival.z>0);
    assert(fabs(leg.time-2*asinh(5./1500.))<1.e-10);
    auto visible=[](Vec3 start,Vec3 end){
        return !(start.x<5 && end.x>=5 && end.z<-1.005f);
    };
    assert(!eigenray(p,a,b,leg,visible));
    Profile pool{nullptr,nullptr,0,0,1500};
    assert(eigenray(pool,a,b,leg,visible) && leg.length==10);
    // Thin thermocline entirely before the midpoint of the original step.
    float knots[]={0,1.1f,1.2f,3}, speeds[]={1500,1500,1490,1490};
    Profile thin{knots,speeds,4,0,1495};
    Direction ray{sqrt(.75),-.5};
    double x=0,z=-1;
    for (int i=0; i<64 && z>-1.5; ++i) {
        Step step=advance(thin,z,ray,1);
        x+=step.chord.h*fmin(step.ds,(-1.5-z)/step.chord.v);
        ray=step.next;
        z=step.z;
    }
    double angle=acos(ray.h)*180/acos(-1.);
    printf("thin layer exit %.7f deg, x %.8f m\n",angle,x);
    assert(fabs(angle-30.65512)<.00001 && fabs(x-.85031)<.00001);
    assert(eigenray(thin,{0,0,-1},{float(x),0,-1.5f},leg,NoVisibility{}));
    assert(fabs(leg.launch.z+.5)<1e-5 && fabs(leg.arrival.x-ray.h)<1e-5);

    // Moving monostatic receiver approaching a target along +x.
    assert(receive(pool,b,a,{30,0,0},10./1500,leg,NoVisibility{}));
    double residual=fabs(10./1500+leg.time-20./1530);
    printf("moving receiver absolute time error %.3g s\n",residual);
    assert(residual<5e-10);
    assert(receive(p,b,a,{0,0,5},.006,leg,NoVisibility{}));
    Vec3 rx=a+Vec3{0,0,5}*float(.006+leg.time);
    Leg check;
    assert(eigenray(p,b,rx,check,NoVisibility{}));
    assert(fabs(leg.time-check.time)<1.e-11);
}

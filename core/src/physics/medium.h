#pragma once
#include "fresnel.h"

namespace medium {
using acoustic_math::Vec3;
using surface::Complex;

// Pressure, with exp(+ikr-iwt). Only excess propagation is stored here.
// The carrier and pure-water absorption are accounted for by the tracer.
struct Coefficient {
    double alpha, dk;  // pressure Np/m, rad/m
};
struct Cell {
    Vec3 center;
    float radius;
    unsigned first, bins, key;
    Coefficient band[7];
    bool parabolic=false;
    float surface=INFINITY;
};
struct Mark {
    Complex amplitude[7]; // sqrt(n da) * far-field amplitude at pi
    double cdf=0., weight=1.; // cumulative number fraction, 1/sqrt(probability)
};

// Input u is uniform on [0,1). Bins of zero number are skipped on upload.
AC_HD unsigned draw_bin(const Mark* marks, unsigned bins, double u) {
    unsigned lo=0,hi=bins-1;
    while (lo<hi) {
        unsigned m=(lo+hi)/2;
        if (u<marks[m].cdf) hi=m;
        else lo=m+1;
    }
    return lo;
}
struct Field {
    const Cell* cells;
    const Mark* marks;
    unsigned count, bands;
};

AC_HD double overlap(Vec3 a, Vec3 b, const Cell& cell) {
    Vec3 d=b-a, p=cell.center-a;
    double length=acoustic_math::len3(d);
    if (!(length>0)) return 0;
    double t=acoustic_math::dot3(p,d)/length;
    Vec3 normal=p-d*float(t/length);
    double h2=double(cell.radius)*cell.radius-acoustic_math::dot3(normal,normal);
    if (h2<=0) return 0;
    double h=sqrt(h2);
    double left=fmax(-t,-h), right=fmin(length-t,h);
    if (a.z>cell.surface || b.z>cell.surface) {
        if (a.z>cell.surface && b.z>cell.surface) return 0;
        double cross=length*(cell.surface-a.z)/d.z-t;
        if (d.z>0) right=fmin(right,cross);
        else left=fmax(left,cross);
    }
    if (right<=left) return 0;
    if (!cell.parabolic) return right-left;
    // Same exact chord primitive as MarisWater's optical packet.
    return (right-left)*(h2-(left*left+left*right+right*right)/3)/(double(cell.radius)*cell.radius);
}
struct Path {
    Coefficient depth[7];
    AC_HD void add(Field field, Vec3 a, Vec3 b) {
        for (unsigned i=0;i<field.count;++i) {
            const auto& cell=field.cells[i];
            double ds=overlap(a,b,cell);
            if (!ds) continue;
            for (unsigned j=0;j<field.bands;++j) {
                depth[j].alpha+=ds*cell.band[j].alpha;
                depth[j].dk+=ds*cell.band[j].dk;
            }
        }
    }
    AC_HD Complex transmission(unsigned j) const {
        return exp(-depth[j].alpha)*surface::cis(depth[j].dk);
    }
};
}

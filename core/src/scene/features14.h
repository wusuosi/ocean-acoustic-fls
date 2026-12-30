#pragma once
#include <array>
#include <algorithm>
#include <map>
#include <vector>
#include "acoustics_math.h"

namespace v14 {
// Each component corresponds to the edge opposite that vertex. Join split
// vertices by position to suppress false creases at UV and shading splits.
inline std::vector<float3> features(const std::vector<float3>& v,
        const std::vector<uint3>& triangles, const std::vector<unsigned>& material) {
    using namespace acoustic_math;
    std::map<std::array<long long,3>, unsigned> weld;
    std::vector<unsigned> id;
    for (auto p : v) {
        std::array<long long,3> k{llround(p.x*1e6),llround(p.y*1e6),llround(p.z*1e6)};
        id.push_back(weld.emplace(k, weld.size()).first->second);
    }
    struct Side { Vec3 n; unsigned mat; float* weight; unsigned count; };
    std::map<std::pair<unsigned,unsigned>,Side> sides;
    std::vector<float3> result(triangles.size(), make_float3(1,1,1));
    for (unsigned i=0; i<triangles.size(); ++i) {
        auto t = triangles[i];
        auto pos = [&](unsigned j) { auto p=v[j]; return Vec3{p.x,p.y,p.z}; };
        Vec3 normal = normalize3(cross3(pos(t.y)-pos(t.x),pos(t.z)-pos(t.x)));
        unsigned ids[] = {id[t.x],id[t.y],id[t.z]};
        float* weights[] = {&result[i].x,&result[i].y,&result[i].z};
        for (unsigned j=0; j<3; ++j) {
            auto key = std::minmax(ids[(j+1)%3], ids[(j+2)%3]);
            auto& side = sides[key];
            if (!side.count) side = {normal, material[i], weights[j], 1};
            else {
                // Boundary, non-manifold and material seams are strong.
                // Smooth the dihedral transition between ~12 and ~50 degrees.
                float angle = std::clamp((.98f-dot3(side.n,normal))*3.f,0.f,1.f);
                *side.weight = *weights[j] = (++side.count>2 || side.mat!=material[i]) ? 1.f : angle;
            }
        }
    }
    return result;
}
}

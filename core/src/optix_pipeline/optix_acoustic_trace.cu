#include <optix.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "optix_params.h"
#include "acoustics_math.h"
#include "surface.h"
#include "propagation.h"

extern "C" {
__constant__ AcousticLaunchParams params;
}

using namespace acoustic_math;

// -----------------------------------------------------------------------------
// Payload layout packed into 32-bit registers for radiometric/acoustic trace
// p0, p1, p2: hit world pos (float3)
// p3, p4, p5: hit world normal (float3)
// p6, p7, p8: hit local pos (float3)
// p9:  t_hit (float, < 0 on miss)
// p10: mat_id (uint32)
// p11: semantic_id (uint32)
// p12: instance_id (uint32)
// p15..p17: geometric face normal independent of shading and incidence
// p13/p14: local roughness RMS / acoustic impedance (float bits)
// -----------------------------------------------------------------------------
static __forceinline__ __device__ uint32_t float_as_u32(float x) {
    return __float_as_uint(x);
}
static __forceinline__ __device__ float u32_as_float(uint32_t u) {
    return __uint_as_float(u);
}

static __forceinline__ __device__ Vec3 transform_dir_rowmajor(const float m[16], Vec3 d) {
    return make_v3(
        m[0] * d.x + m[1] * d.y + m[2] * d.z,
        m[4] * d.x + m[5] * d.y + m[6] * d.z,
        m[8] * d.x + m[9] * d.y + m[10] * d.z
    );
}

static __forceinline__ __device__ propagation::Profile profile() {
    return {params.ssp_depths_m,params.ssp_speeds_mps,params.ssp_num_samples,
            params.water_surface_z_m,params.sound_speed_mps};
}

struct Visible {
    medium::Path* path;
    bool first = true;
    __device__ bool operator()(Vec3 a, Vec3 b) {
        path->add(params.field,a,b);
        if (!params.traversable) return true;
        Vec3 delta=b-a;
        float length=len3(delta);
        float tmin=propagation::query_min(first,length);
        first=false;
        if (length<=0.f) return true;
        Vec3 dir=delta*(1.f/length);
        unsigned occ=1;
        optixTrace(params.traversable,make_float3(a.x,a.y,a.z),
            make_float3(dir.x,dir.y,dir.z),tmin,nextafterf(length,INFINITY),0.f,OptixVisibilityMask(255),
            OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
            0,1,1,occ);
        return !occ;
    }
};

static __forceinline__ __device__ Vec3 world_to_sensor_at_rx(Vec3 dir_world, double tau_sec) {
    float t = static_cast<float>(tau_sec);
    // Transpose of upper 3x3 of tx_to_world brings world dir into sensor frame at t0
    const float* m = params.tx_to_world;
    Vec3 dir_s0 = make_v3(
        m[0] * dir_world.x + m[4] * dir_world.y + m[8]  * dir_world.z,
        m[1] * dir_world.x + m[5] * dir_world.y + m[9]  * dir_world.z,
        m[2] * dir_world.x + m[6] * dir_world.y + m[10] * dir_world.z
    );

    // Exact finite-angle Rodrigues rotation R(-omega * t) for angular motion distortion
    Vec3 w = make_v3(params.angular_vel_radps.x, params.angular_vel_radps.y, params.angular_vel_radps.z);
    Vec3 dtheta = w * (-t);
    float theta = len3(dtheta);
    Vec3 rotated = dir_s0;
    if (theta > 1e-6f) {
        Vec3 k = dtheta * (1.0f / theta);
        float c = cosf(theta);
        float s = sinf(theta);
        rotated = dir_s0 * c + cross3(k, dir_s0) * s + k * (dot3(k, dir_s0) * (1.0f - c));
    }
    return normalize3(rotated);
}

struct TraceHitResult {
    bool     hit;
    double   seg_len_m;
    double   seg_tau_s;
    Vec3     final_dir;
    Vec3     hit_w;
    Vec3 face, normal;
    float roughness, impedance;
    Vec3     hit_l;
    uint32_t mat_id;
    uint32_t semantic_id;
    uint32_t instance_id;
};

static __forceinline__ __device__ TraceHitResult trace_ray_with_ssp(Vec3 origin, Vec3 dir, float tmax, medium::Path& path) {
    TraceHitResult res{};
    res.hit = false;
    res.seg_len_m = 0.0f;
    res.seg_tau_s = 0.0;
    res.final_dir = dir;

    const auto p=profile();
    double traveled=0., z=origin.z;
    const double h=hypot(double(dir.x),double(dir.y));
    const double norm=hypot(h,double(dir.z));
    propagation::Direction tangent{h/norm,dir.z/norm};
    Vec3 axis=h>0 ? Vec3{float(dir.x/h),float(dir.y/h),0} : Vec3{1,0,0};
    // Homogeneous columns use exactly one trace. In stratified water trace
    // and advance on the same midpoint chord, limiting angular increments.
    for (unsigned i=0; i<4096 && traveled<tmax; ++i) {
        double ds=tmax-traveled;
        Vec3 chord=dir, next=dir;
        double end=z+ds*dir.z;
        if (p.count) {
            auto step=propagation::advance(p,z,tangent,ds);
            ds=step.ds;
            end=step.z;
            tangent=step.next;
            chord={float(axis.x*step.chord.h),float(axis.y*step.chord.h),float(step.chord.v)};
            next={float(axis.x*tangent.h),float(axis.y*tangent.h),float(tangent.v)};
        }
        if (!(ds>1e-12)) break;
        uint32_t p0=0, p1=0, p2=0, p3=0, p4=0, p5=0, p6=0, p7=0, p8=0;
        uint32_t p9 = float_as_u32(-1.0f);
        uint32_t p10 = 0, p11 = 0, p12 = 0, p13 = 0, p14 = 0, p15=0, p16=0, p17=0;
        // Include shared endpoints. OptiX excludes tmax and a hit at t=0
        // in the following chord would otherwise lose a whole surface.
        optixTrace(
            params.traversable,
            make_float3(origin.x, origin.y, origin.z),
            make_float3(chord.x, chord.y, chord.z),
            propagation::query_min(traveled==0,float(ds)), nextafterf(float(ds),INFINITY), 0.0f,
            OptixVisibilityMask(255),
            OPTIX_RAY_FLAG_NONE,
            0, 1, 0,
            p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16, p17
        );
        float t_hit = u32_as_float(p9);
        path.add(params.field,origin,origin+chord*(t_hit>0 ? t_hit : float(ds)));
        if (t_hit > 0.0f) {
            res.hit = true;
            res.seg_len_m = traveled+t_hit;
            res.seg_tau_s += p.time(z,z+double(chord.z)*t_hit,t_hit);
            res.final_dir = normalize3(dir+(next-dir)*float(t_hit/ds));
            res.hit_w = make_v3(u32_as_float(p0), u32_as_float(p1), u32_as_float(p2));
            res.normal   = normalize3(make_v3(u32_as_float(p3), u32_as_float(p4), u32_as_float(p5)));
            res.face = make_v3(u32_as_float(p15), u32_as_float(p16), u32_as_float(p17));
            res.hit_l = make_v3(u32_as_float(p6), u32_as_float(p7), u32_as_float(p8));
            res.mat_id = p10;
            res.semantic_id = p11;
            res.instance_id = p12;
            res.roughness = u32_as_float(p13);
            res.impedance = u32_as_float(p14);
            return res;
        }
        if (!p.count) break;
        res.seg_tau_s += p.time(z,end,ds);
        z=end;
        origin=origin+chord*float(ds);
        origin.z=float(z);
        dir=next;
        traveled+=ds;
    }
    return res;
}

static __forceinline__ __device__ void atomic_min_float(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i;
    int assumed;
    while (__int_as_float(old) > val) {
        assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

static __forceinline__ __device__ float vertical_wavelengths() {
    return params.acquisition.elevation_height_m*params.center_freq_hz/params.sound_speed_mps;
}

// Source pressure per nominal beam. The existing surface convention
// has a 0.25 m reference; the normalized aperture uses the same reference
// on discrete volume scatterers. Keep legacy volume units when disabled.
static __forceinline__ __device__ double source_pressure(float half) {
    double vertical=params.acquisition.elevation_height_m>0.f ? 1./vertical_wavelengths() :
        (params.advanced.elevation_sidelobe_strength>0.f ? sin(half)/1.12 : 2.*sin(half));
    return params.source_pressure_scale/sqrt(params.beam_width_rad*vertical);
}

static __forceinline__ __device__ float directivity(float el, float half, double ratio) {
    // A physical height uses the signed pressure pattern, including
    // its phase reversals. Same law on Tx, Rx, surface and volume paths.
    float height=params.acquisition.elevation_height_m;
    if (height>0.f) {
        float lam=vertical_wavelengths();
        // Linear delay gradient across the vertical strip. Translate the
        // pattern in direction cosine, keeping the same equivalent width.
        float u=lam*fabsf(sinf(el)-sinf(params.acquisition.elevation_steering_rad))*float(ratio);
        return u<1.e-4f ? 1.f : sinf(kPi*u)/(kPi*u);
    }
    float sl=params.advanced.elevation_sidelobe_strength;
    if (sl<=0)
        return fmaxf(.15f,cosf(.5f*kPi*.85f*fminf(1.f,fabsf(el)/fmaxf(half,1.e-4f))));
    // Effective vertical aperture in wavelengths = 1.12/sin(half)
    // at centre frequency. Use the same aperture on Tx, Rx and volume paths.
    float u=1.12f*fabsf(sinf(el))*float(ratio)/fmaxf(1.e-4f,sinf(half));
    float a=u<1.e-4f ? 1.f : fabsf(sinf(kPi*u)/(kPi*u));
    return fmaxf(.005f,u>1.f ? sl*a : a);
}

// Monte Carlo quadrature over a uniform packet, independent of beam count.
// One random spatial realization per stable packet key. A shared random
// phase per radius across bands preserves its complex frequency response.
// E|sum_b sqrt(n_b da_b V/N) f_b exp(i phi_b)|^2 = s_v V/N.
static __forceinline__ __device__ void volume_return(unsigned sample,unsigned index) {
    const auto& cell=params.field.cells[index];
    if (!cell.bins) return;
    unsigned rng[4];
    philox4x32_10(cell.key,sample,0,params.random_seed,0xb0872241u,0x12aae179u,rng);
    float z=2.f*u32_to_unit_float(rng[0])-1.f;
    float phi=kTwoPi*u32_to_unit_float(rng[1]);
    float h=sqrtf(fmaxf(0.f,1.f-z*z));
    float radius=cell.radius*cbrtf(u32_to_unit_float(rng[2]));
    Vec3 point=cell.center+Vec3{h*cosf(phi),h*sinf(phi),z}*radius;
    if (point.z>cell.surface) return;
    Vec3 tx{params.tx_pos.x,params.tx_pos.y,params.tx_pos.z};
    Vec3 velocity{params.linear_vel_mps.x,params.linear_vel_mps.y,params.linear_vel_mps.z};
    propagation::Leg out{},back{};
    medium::Path path{};
    // Trace both the geometric support and the partial optical depth right
    // up to this particle. Only replayed eigenrays accumulate extinction.
    if (!propagation::eigenray(profile(),tx,point,out,Visible{&path,false})) return;
    if (dot3(velocity,velocity)==0) {
        back={out.length,out.time,out.arrival*(-1.f),out.launch*(-1.f)};
        for (unsigned j=0;j<params.field.bands;++j) {
            path.depth[j].alpha*=2;
            path.depth[j].dk*=2;
        }
    } else if (!propagation::receive(profile(),point,tx,velocity,out.time,back,Visible{&path,false})) return;
    double tau=out.time+back.time;
    float range=float(.5*params.sound_speed_mps*tau);
    if (range<params.range_min_m || range>=params.range_max_m) return;
    Vec3 source=world_to_sensor_at_rx(out.launch,0.);
    Vec3 receive=world_to_sensor_at_rx(back.arrival*(-1.f),tau);
    float half=.5f*params.elevation_fov_rad;
    float span=params.advanced.elevation_sidelobe_strength>0.f ? fminf(.42f*kPi,half*2.6f) : half;
    float tx_el=asinf(fminf(1.f,fmaxf(-1.f,source.z)));
    float rx_el=asinf(fminf(1.f,fmaxf(-1.f,receive.z)));
    if (fabsf(atan2f(source.y,source.x))>.5f*params.azimuth_fov_rad ||
        fabsf(atan2f(receive.y,receive.x))>.5f*params.azimuth_fov_rad ||
        fabsf(tx_el)>span || fabsf(rx_el)>span) return;
    double dv=(4.*surface::pi/3.)*cell.radius*cell.radius*cell.radius/params.samples_per_packet;
    if (cell.parabolic) dv*=fmax(0.,1.-double(radius)*radius/(double(cell.radius)*cell.radius));
    double pressure=params.acquisition.elevation_height_m>0.f ?
        .25*source_pressure(half) : params.source_pressure_scale;
    double scale=pressure*sqrt(dv)*
        pow(10.,-.05*params.absorption_db_per_m*(out.length+back.length))/
        (fmax(.15,out.length)*fmax(.15,back.length));
    v14::Return event{};
    event.range=range;
    event.distance=float(back.length);
    event.uy=receive.y;
    event.ux=receive.x;
    event.indirect=v14::volume_channel;
    event.count=params.field.bands;
    surface::Complex amplitude[7];
    unsigned first=0,end=cell.bins;
    const auto* bin=params.field.marks+cell.first;
    if (params.acquisition.volume_samples_per_packet && cell.bins>1 && bin->cdf>0.) {
        // Stratify by number. A discrete particle has a single size and
        // one phase shared by every band. Extinction is not
        // sampled: the complete concentration still acts along the path.
        double u=(sample+(double(rng[3])+.5)*0x1p-32)/params.samples_per_packet;
        first=medium::draw_bin(bin,cell.bins,u);
        end=first+1;
        scale*=bin[first].weight;
    }
    for (unsigned b=first;b<end;++b) {
        philox4x32_10(cell.key,sample,b,params.random_seed,0x53e1b24fu,0x8c6ea705u,rng);
        auto phase=surface::cis(kTwoPi*u32_to_unit_float(rng[0]));
        const auto& mark=bin[b];
        for (unsigned j=0;j<event.count;++j)
            amplitude[j]=amplitude[j]+mark.amplitude[j]*phase;
    }
    for (unsigned j=0;j<event.count;++j) {
        double ratio=1.+double(params.advanced.fractional_bandwidth)*surface::offset(j,event.count);
        auto p=amplitude[j]*scale*directivity(tx_el,half,ratio)*directivity(rx_el,half,ratio)*
            path.transmission(j)*surface::cis(compute_wrapped_carrier_phase(params.center_freq_hz*ratio,tau));
        event.band[j]={float(p.re),float(p.im)};
    }
    params.events.data[atomicAdd(params.events.count,1u)]=event;
}

extern "C" __global__ void __raygen__acoustic_fls() {
    const uint3 idx = optixGetLaunchIndex();
    if (optixGetLaunchDimensions().z==2) {
        if (idx.z==0) volume_return(idx.x,idx.y);
        return;
    }
    const uint32_t beam_idx = idx.x;
    const uint32_t ray_sub_idx = surface::Launch::logical(idx.y,params.rays_per_beam,beam_idx,params.random_seed);
    if (beam_idx >= params.num_beams || ray_sub_idx >= params.rays_per_beam) return;

    // Use standard sonar image convention: beam 0 = left (+HFOV/2), beam N-1 = right (-HFOV/2).
    float half_hfov = 0.5f * params.azimuth_fov_rad;
    float half_vfov = 0.5f * params.elevation_fov_rad;
    float d_az_bin = params.azimuth_fov_rad / static_cast<float>(params.num_beams);

    float az_center = half_hfov - (static_cast<float>(beam_idx) + 0.5f) * d_az_bin;

    const surface::Launch shot(ray_sub_idx,beam_idx,params.random_seed);
    float az=az_center+float(shot.azimuth-.5)*d_az_bin;
    float el_half_span=params.advanced.elevation_sidelobe_strength>0.f ?
        fminf(.42f*kPi,half_vfov*2.6f) : half_vfov;
    // One elevation sample denotes the central plane. With a sidelobe
    // domain concentrate shots near broadside, retaining the Jacobian.
    float z=params.rays_per_beam==1 ? 0.f : float(2.*shot.elevation-1.);
    float slope=params.advanced.elevation_sidelobe_strength>0.f ? .25f : .6f;
    float el=el_half_span*z*(slope+(1.f-slope)*z*z);
    float elevation_jacobian=slope+3.f*(1.f-slope)*z*z;
    float cos_el = cosf(el);
    Vec3 dir_local = normalize3(make_v3(cos_el * cosf(az), cos_el * sinf(az), sinf(el)));
    Vec3 ray_origin = make_v3(params.tx_pos.x, params.tx_pos.y, params.tx_pos.z);
    Vec3 ray_dir = normalize3(transform_dir_rowmajor(params.tx_to_world, dir_local));

    const Vec3 tx=ray_origin, launch=ray_dir;
    const Vec3 velocity{params.linear_vel_mps.x,params.linear_vel_mps.y,params.linear_vel_mps.z};
    const unsigned count=surface::bands(params.advanced.fractional_bandwidth,params.advanced.num_subbands);
    // Integrate the true solid angle, including the entire Jacobian.
    // Source convention: unit power per nominal horizontal beam and
    // equivalent vertical beamwidth (integral of sinc squared in sin el).
    const double domega=double(d_az_bin)*2.*el_half_span*cos_el*elevation_jacobian/params.rays_per_beam;
    const double source=source_pressure(half_vfov);
    surface::PathMoments moments[7];
    double area_factor=1.;
    surface::Complex path[7];
    double hz[7];
    for (unsigned j=0;j<count;++j) {
        double ratio=1.+double(params.advanced.fractional_bandwidth)*surface::offset(j,count);
        hz[j]=params.center_freq_hz*ratio;
        path[j]=source*directivity(el,half_vfov,ratio);
    }
    double accum_len_m    = 0.0;
    double accum_tau_s    = 0.0;

    uint32_t max_b = (params.max_bounces < 1u) ? 1u : (params.max_bounces > 4u ? 4u : params.max_bounces);

    for (uint32_t bounce = 1u; bounce <= max_b; ++bounce) {
        float tmax = params.range_max_m * 1.35f;
        medium::Path segment{};
        TraceHitResult tr = trace_ray_with_ssp(ray_origin, ray_dir, tmax,segment);
        if (!tr.hit) {
            break;
        }

        Vec3 hit_w = tr.hit_w;
        Vec3 final_ray_dir = tr.final_dir;
        Vec3 wi_to_src=final_ray_dir*(-1.f);
        surface::Facet facet(tr.face,tr.normal,wi_to_src);
        Vec3 n_w=facet.shading;
        uint32_t mat_id      = tr.mat_id;

        if (mat_id >= params.num_materials) mat_id = 0u;
        DeviceAcousticMaterial mat = params.materials[mat_id];
        bool mapped=mat.roughness_rms_m!=tr.roughness || mat.acoustic_impedance!=tr.impedance;
        mat.roughness_rms_m=tr.roughness;
        mat.acoustic_impedance=tr.impedance;
        if (bounce==1u)
            area_factor=tr.seg_len_m*params.center_freq_hz/params.sound_speed_mps;
        // Only outbound depth survives a continuation. The receiver
        // connection is local to this bounce, even when it is occluded.
        if (params.field.count)
            for (unsigned j=0;j<count;++j) path[j]=path[j]*segment.transmission(j);
        accum_len_m += static_cast<double>(tr.seg_len_m);
        accum_tau_s += tr.seg_tau_s;

        if (bounce == 1u && (mat.flags & 1u) == 0u && fabsf(el) <= half_vfov) {
            float el_norm = (el + half_vfov) / fmaxf(1e-5f, params.elevation_fov_rad);
            uint32_t el_bin = min(
                ACOUSTIC_OCC_ELEV_BINS - 1u,
                static_cast<uint32_t>(fmaxf(0.0f, floorf(el_norm * static_cast<float>(ACOUSTIC_OCC_ELEV_BINS)))));
            atomic_min_float(&params.beam_min_range[beam_idx * ACOUSTIC_OCC_ELEV_BINS + el_bin], tr.seg_len_m);
        }

        // ---------------------------------------------------------------------
        // Acoustic NEE: trace visibility ray to Rx position at (t0 + tau)
        // ---------------------------------------------------------------------
        const bool reciprocal=bounce==1u && dot3(velocity,velocity)==0.f;
        propagation::Leg leg{};
        if (reciprocal) {
            // Same unobstructed ray in reverse, including its terminal angles.
            leg={accum_len_m,accum_tau_s,final_ray_dir*(-1.f),launch*(-1.f)};
        }
        medium::Path rx=reciprocal ? segment : medium::Path{};
        const bool connected=reciprocal || propagation::receive(
            profile(),hit_w,tx,velocity,accum_tau_s,leg,Visible{&rx});
        double total_tau_s=reciprocal ? 2.*accum_tau_s : accum_tau_s+leg.time;
        double total_len_m=accum_len_m+leg.length;
        float dist_to_rx=float(leg.length);
        float apparent_range_m=float(.5*params.sound_speed_mps*total_tau_s);
        Vec3 rx_dir_local=world_to_sensor_at_rx(leg.arrival*(-1.f),total_tau_s);
        float rx_az=atan2f(rx_dir_local.y,rx_dir_local.x);
        float rx_el=asinf(fminf(1.f,fmaxf(-1.f,rx_dir_local.z)));
        float ci=v14::unit(dot3(n_w,wi_to_src));
        if (!facet.sees(wi_to_src)) break;
        surface::Frame frame(wi_to_src,n_w,ci);
        double grad;
        const double cw=profile().sample(hit_w.z,grad);
        double zw=params.water_impedance*(cw/params.sound_speed_mps);
        auto material=mat.material();
        const double h=surface::height(tr.hit_l,material.rms,material.length,params.random_seed);
        const double sk=h<0 ? -1. : 1.;
        const auto& spectrum=params.acquisition.layer;
        const double envelope=surface::envelope_mark(material,tr.hit_l,params.random_seed,spectrum);
        const double sl=envelope<0 ? -1. : 1.;
        const auto micro=surface::elastic_micro(material,tr.hit_l,params.random_seed,h,envelope,spectrum);
        material.length=surface::local_length(material,tr.hit_l,params.random_seed,spectrum);
        double co=v14::unit(dot3(n_w,leg.launch));
        const bool visible=connected && facet.sees(leg.launch) && apparent_range_m>=params.range_min_m &&
            apparent_range_m<params.range_max_m && fabsf(rx_az)<=half_hfov &&
            fabsf(rx_el)<=el_half_span*1.05f && dist_to_rx>.02f;
        bool more=bounce<max_b;
        if (!visible && !more) break;
        unsigned rng[4];
        philox4x32_10(beam_idx,ray_sub_idx,bounce,params.random_seed,0x517CC1B7u,0x27220A95u,rng);
        unsigned proposal=unsigned((uint64_t(rng[3])*count)>>32);
        double pdf=0., peak=0., outgoing_cos=0.;
        // Counter independent of launch, continuation and material fields.
        // No ping counter: a repeated pose has the same speckle realization.
        unsigned marks[4];
        philox4x32_10(beam_idx,ray_sub_idx,bounce,params.random_seed,0xce75a231u,0x67582f1du,marks);
        const double sign=marks[0]>>31 ? -1. : 1.;
        surface::Response outgoing[7];
        v14::Return event{};
        event.range=apparent_range_m;
        event.distance=dist_to_rx;
        event.uy=rx_dir_local.y;
        event.ux=rx_dir_local.x;
        event.indirect=bounce>1;
        event.count=count;
        // One common direction, sampled from the uniform mixture of band
        // PDFs. Use the full solid-angle mixture for both moments.
        // Visit its generating band first.
        for (unsigned pass=0;pass<count;++pass) {
            unsigned j=(proposal+pass)%count;
            auto table=mapped || cw!=params.sound_speed_mps ? surface::Table{} :
                params.tables[mat.table_index*count+j];
            surface::Band band{material,hz[j],cw,zw,table,params.beam_width_rad,micro};
            auto i=band.at(ci);
            auto mass=band.total();
            if (visible) {
                auto response=surface::evaluate(band,i,band.at(co),mass,frame.azimuth_cos(leg.launch),sk,sl);
                double gain=.25/fmax(.15,dist_to_rx)*
                    pow(10.,-.05*params.absorption_db_per_m*total_len_m)*
                    directivity(rx_el,half_vfov,hz[j]/params.center_freq_hz);
                auto z=path[j]*moments[j].connect(response,co,domega,area_factor,sign)*gain*
                    surface::cis(compute_wrapped_carrier_phase(hz[j],total_tau_s));
                if (params.field.count) z=z*rx.transmission(j);
                event.band[j]={float(z.re),float(z.im)};
                peak=fmax(peak,surface::power(z));
            }
            if (more) {
                if (pass==0) {
                    if (!(surface::sum(i.b)>0)) { more=false; continue; }
                    ray_dir=surface::sample(band,frame,i,mass,(rng[0]+.5)/4294967296.,
                        (rng[1]+.5)/4294967296.,(rng[2]+.5)/4294967296.);
                }
                // A blocked sample is a null event. Resampling it would
                // renormalize the clipped lobe and bias transport.
                if (!facet.sees(ray_dir)) { more=false; continue; }
                outgoing_cos=v14::unit(dot3(n_w,ray_dir));
                auto next=surface::evaluate(band,i,band.at(outgoing_cos),mass,frame.azimuth_cos(ray_dir),sk,sl);
                pdf+=next.pdf(outgoing_cos,surface::sum(i.b))/count;
                outgoing[j]=next;
            }
        }
        if (visible && peak>0 && isfinite(peak)) {
            int row=int(floorf((apparent_range_m-params.range_min_m)*params.num_range_bins/
                               (params.range_max_m-params.range_min_m)));
            int beam=int(floorf((half_hfov-rx_az)*params.num_beams/params.azimuth_fov_rad));
            if (unsigned(row)<params.num_range_bins && unsigned(beam)<params.num_beams) {
                params.events.data[atomicAdd(params.events.count,1u)]=event;
                if (bounce==1u && params.gt_best_energy_key)
                    truth::offer(params.candidates,params.gt_best_energy_key,
                        row*params.num_beams+beam,ray_sub_idx*params.num_beams+beam_idx,sqrt(peak),
                        {apparent_range_m,n_w.x,n_w.y,n_w.z,tr.semantic_id,tr.instance_id,
                         float(mat_id),tr.roughness,tr.impedance,float(sqrt(peak))});
            }
        }
        if (!more || !(pdf>0)) break;
        for (unsigned j=0;j<count;++j)
            moments[j].append(outgoing[j],outgoing_cos/pdf);
        area_factor/=sqrt(pdf);
        ray_origin = hit_w; // tmin excludes self-hits without adding fictitious path length
    }
}

extern "C" __global__ void __miss__acoustic_radiance() {
    optixSetPayload_9(float_as_u32(-1.0f));
}

extern "C" __global__ void __miss__acoustic_occlusion() {
    // Visibility ray missed all geometry -> unoccluded (0)
    optixSetPayload_0(0u);
}

extern "C" __global__ void __closesthit__acoustic() {
    const HitGroupData* hg = reinterpret_cast<const HitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim_idx = optixGetPrimitiveIndex();
    const uint3 tri = hg->indices[prim_idx];

    float3 v0 = hg->vertices[tri.x];
    float3 v1 = hg->vertices[tri.y];
    float3 v2 = hg->vertices[tri.z];

    float2 bary = optixGetTriangleBarycentrics();
    float w0 = 1.0f - bary.x - bary.y;
    float3 p_obj = make_float3(
        w0 * v0.x + bary.x * v1.x + bary.y * v2.x,
        w0 * v0.y + bary.x * v1.y + bary.y * v2.y,
        w0 * v0.z + bary.x * v1.z + bary.y * v2.z
    );

    float3 e1 = make_float3(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
    float3 e2 = make_float3(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z);
    float3 n_obj = make_float3(
        e1.y * e2.z - e1.z * e2.y,
        e1.z * e2.x - e1.x * e2.z,
        e1.x * e2.y - e1.y * e2.x
    );

    const float3 face=optixTransformNormalFromObjectToWorldSpace(n_obj);
    optixSetPayload_15(float_as_u32(face.x));
    optixSetPayload_16(float_as_u32(face.y));
    optixSetPayload_17(float_as_u32(face.z));
    Vec3 scale{1,1,1};
    {
        float3 x = optixTransformVectorFromObjectToWorldSpace(make_float3(1,0,0));
        float3 y = optixTransformVectorFromObjectToWorldSpace(make_float3(0,1,0));
        float3 z = optixTransformVectorFromObjectToWorldSpace(make_float3(0,0,1));
        scale = {len3({x.x,x.y,x.z}),len3({y.x,y.y,y.z}),len3({z.x,z.y,z.z})};
    }
    Vec3 point{p_obj.x*scale.x,p_obj.y*scale.y,p_obj.z*scale.z};
    if (hg->vertex_normals != nullptr) {
        float3 a=hg->vertex_normals[tri.x], b=hg->vertex_normals[tri.y], c=hg->vertex_normals[tri.z];
        float3 n=make_float3(w0*a.x+bary.x*b.x+bary.y*c.x,w0*a.y+bary.x*b.y+bary.y*c.y,w0*a.z+bary.x*b.z+bary.y*c.z);
        float sl=sqrtf(n.x*n.x+n.y*n.y+n.z*n.z);
        float fl=sqrtf(n_obj.x*n_obj.x+n_obj.y*n_obj.y+n_obj.z*n_obj.z);
        if(sl>1e-12f && fl>1e-12f && (n.x*n_obj.x+n.y*n_obj.y+n.z*n_obj.z)/(sl*fl)>0.35f)
            n_obj=make_float3(n.x/sl,n.y/sl,n.z/sl);
    }

    float3 p_world = optixTransformPointFromObjectToWorldSpace(p_obj);
    float3 n_world_raw = optixTransformNormalFromObjectToWorldSpace(n_obj);
    float n_len = sqrtf(n_world_raw.x * n_world_raw.x + n_world_raw.y * n_world_raw.y + n_world_raw.z * n_world_raw.z);
    float3 n_world = (n_len > 1e-12f)
        ? make_float3(n_world_raw.x / n_len, n_world_raw.y / n_len, n_world_raw.z / n_len)
        : make_float3(0.0f, 0.0f, 1.0f);

    uint32_t mat_id = (hg->tri_material_ids != nullptr) ? hg->tri_material_ids[prim_idx] : 0u;

    const uint32_t orig_mat_id = mat_id;
    if (mat_id >= params.num_materials) mat_id = 0u;
    const DeviceAcousticMaterial& mat = params.materials[mat_id];
    float roughness = mat.roughness_rms_m;
    float impedance = mat.acoustic_impedance;
    if (
        (mat.normal_tex_id | mat.roughness_tex_id | mat.impedance_tex_id) != 0u &&
        hg->d_uv0 != nullptr) {
        const float2 a = hg->d_uv0[tri.x], b = hg->d_uv0[tri.y], c = hg->d_uv0[tri.z];
        const float u = w0*a.x + bary.x*b.x + bary.y*c.x;
        const float v = w0*a.y + bary.x*b.y + bary.y*c.y;
        if (isfinite(u) && isfinite(v)) {
            if (params.d_textures != nullptr && mat.normal_tex_id > 0u &&
                mat.normal_tex_id < params.num_textures && params.d_textures[mat.normal_tex_id] != 0 &&
                hg->d_tangents != nullptr) {
                const float4 ta = hg->d_tangents[tri.x], tb = hg->d_tangents[tri.y],
                             tc = hg->d_tangents[tri.z];
                float3 t = optixTransformVectorFromObjectToWorldSpace(make_float3(
                    w0*ta.x+bary.x*tb.x+bary.y*tc.x,
                    w0*ta.y+bary.x*tb.y+bary.y*tc.y,
                    w0*ta.z+bary.x*tb.z+bary.y*tc.z));
                const Vec3 N = make_v3(n_world.x, n_world.y, n_world.z);
                Vec3 T = make_v3(t.x, t.y, t.z);
                T = T - N * dot3(T, N);
                const float tl = len3(T);
                const float hand = w0*ta.w+bary.x*tb.w+bary.y*tc.w;
                const float4 sample = tex2D<float4>(
                    params.d_textures[mat.normal_tex_id], u, v);
                if (isfinite(tl) && tl > 1e-12f && isfinite(hand)) {
                    T = T * (1.0f/tl);
                    const Vec3 B = cross3(N, T) * (hand < 0.0f ? -1.0f : 1.0f);
                    Vec3 perturbed = T*(2.0f*sample.x-1.0f) +
                        B*(2.0f*sample.y-1.0f) + N*(2.0f*sample.z-1.0f);
                    const float nl = len3(perturbed);
                    if (isfinite(nl) && nl > 1e-12f && dot3(perturbed, N) > 1e-6f &&
                        dot3(perturbed, {face.x,face.y,face.z})>0.f) {
                        perturbed = perturbed * (1.0f/nl);
                        n_world = make_float3(perturbed.x, perturbed.y, perturbed.z);
                    }
                }
            }
            if (params.d_textures != nullptr && mat.roughness_tex_id > 0u &&
                mat.roughness_tex_id < params.num_textures && params.d_textures[mat.roughness_tex_id] != 0) {
                const float x = tex2D<float4>(
                    params.d_textures[mat.roughness_tex_id], u, v).x;
                if (isfinite(x))
                    roughness = fmaxf(0.f, roughness *
                        (0.25f + 2.25f*fminf(1.0f, fmaxf(0.0f, x))));
            }
            if (params.d_textures != nullptr && mat.impedance_tex_id > 0u &&
                mat.impedance_tex_id < params.num_textures && params.d_textures[mat.impedance_tex_id] != 0) {
                const float x = tex2D<float4>(
                    params.d_textures[mat.impedance_tex_id], u, v).x;
                if (isfinite(x))
                    impedance *= 0.5f + fminf(1.0f, fmaxf(0.0f, x));
            }
        }
    }
    optixSetPayload_13(float_as_u32(roughness));
    optixSetPayload_14(float_as_u32(impedance));

    float t_hit = optixGetRayTmax();

    optixSetPayload_0(float_as_u32(p_world.x));
    optixSetPayload_1(float_as_u32(p_world.y));
    optixSetPayload_2(float_as_u32(p_world.z));
    optixSetPayload_3(float_as_u32(n_world.x));
    optixSetPayload_4(float_as_u32(n_world.y));
    optixSetPayload_5(float_as_u32(n_world.z));
    optixSetPayload_6(float_as_u32(point.x));
    optixSetPayload_7(float_as_u32(point.y));
    optixSetPayload_8(float_as_u32(point.z));
    optixSetPayload_9(float_as_u32(t_hit));
    // Preserve the triangle ID until raygen performs the guarded lookup.
    optixSetPayload_10(orig_mat_id);
    optixSetPayload_11(hg->semantic_id);
    optixSetPayload_12(hg->instance_id);
}

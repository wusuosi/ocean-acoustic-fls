#include "optix_scene.h"
#include "acoustics_math.h"

#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <map>
#include <array>
#include <cmath>

namespace {

template <typename T>
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T    data;
};

// Weld positions in metres, searching neighbouring spatial cells as well.
std::vector<float3> smooth_normals(const float* v, uint32_t nv, const uint32_t* tri, uint32_t nt) {
    constexpr double eps = 1e-5;
    using Key = std::array<long long, 3>;
    std::map<Key, std::vector<uint32_t>> cells;
    std::vector<uint32_t> group(nv);
    std::vector<float3> sums(nv, make_float3(0,0,0));
    for (uint32_t i=0;i<nv;++i) {
        Key k{{(long long)std::floor(v[3*i]/eps),(long long)std::floor(v[3*i+1]/eps),(long long)std::floor(v[3*i+2]/eps)}};
        uint32_t g=i;
        for(int x=-1;x<=1;++x) for(int y=-1;y<=1;++y) for(int z=-1;z<=1;++z) {
            auto it=cells.find(Key{{k[0]+x,k[1]+y,k[2]+z}});
            if(it==cells.end()) continue;
            for(auto j:it->second) {
                double d2=0; for(int a=0;a<3;++a) { double d=v[3*i+a]-v[3*j+a]; d2+=d*d; }
                if(d2<=eps*eps) g=std::min(g,group[j]);
            }
        }
        group[i]=g; cells[k].push_back(i);
    }
    for(uint32_t t=0;t<nt;++t) {
        auto a=tri[3*t], b=tri[3*t+1], c=tri[3*t+2];
        float e[3],f[3]; for(int j=0;j<3;++j) {e[j]=v[3*b+j]-v[3*a+j];f[j]=v[3*c+j]-v[3*a+j];}
        float3 n=make_float3(e[1]*f[2]-e[2]*f[1],e[2]*f[0]-e[0]*f[2],e[0]*f[1]-e[1]*f[0]);
        for(auto i:{a,b,c}) {auto& q=sums[group[i]];q.x+=n.x;q.y+=n.y;q.z+=n.z;}
    }
    std::vector<float3> normals(nv);
    for(uint32_t i=0;i<nv;++i) {auto n=sums[group[i]];float l=std::sqrt(n.x*n.x+n.y*n.y+n.z*n.z);normals[i]=l>1e-20f?make_float3(n.x/l,n.y/l,n.z/l):make_float3(0,0,0);}
    return normals;
}

struct EmptyData {};
using RayGenSbtRecord   = SbtRecord<EmptyData>;
using MissSbtRecord     = SbtRecord<EmptyData>;
using HitGroupSbtRecord = SbtRecord<HitGroupData>;

void optix_log_callback(unsigned int level, const char* tag, const char* message, void*) {
    if (level <= 2) {
        fprintf(stderr, "[OptiX][%u][%s]: %s\n", level, tag ? tag : "", message ? message : "");
    }
}

bool check_cuda(cudaError_t err, const char* what, std::string& out_err) {
    if (err != cudaSuccess) {
        out_err = std::string(what) + ": " + cudaGetErrorString(err);
        return false;
    }
    return true;
}

bool check_optix(OptixResult res, const char* what, std::string& out_err) {
    if (res != OPTIX_SUCCESS) {
        out_err = std::string(what) + ": " + optixGetErrorName(res) + " (" + optixGetErrorString(res) + ")";
        return false;
    }
    return true;
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void set_identity_4x4(float m[16]) {
    std::memset(m, 0, sizeof(float) * 16);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

} // namespace

OptiXScene::~OptiXScene() {
    destroy();
}

// Piecewise interpolation of the default material acoustic reference data.
// Impedance alone cannot uniquely determine speed; explicit values take precedence.
static float infer_longitudinal_speed(float impedance, uint32_t flags) {
    if (flags & ACOUSTIC_MAT_FLAG_WATER_AIR_INTERFACE) return 343.0f;
    constexpr float z[] = {1.7e6f, 1.9e6f, 3.6e6f, 9.0e6f, 1.4e7f, 4.5e7f};
    constexpr float c[] = {1550.0f, 1520.0f, 1750.0f, 4000.0f, 5000.0f, 5900.0f};
    if (!std::isfinite(impedance) || impedance <= z[0]) return c[0];
    for (unsigned i = 1; i < sizeof(z) / sizeof(z[0]); ++i) {
        if (impedance <= z[i])
            return c[i-1] + (c[i]-c[i-1]) * (impedance-z[i-1]) / (z[i]-z[i-1]);
    }
    return c[sizeof(c) / sizeof(c[0]) - 1];
}

void OptiXScene::upload_default_materials() {
    // 0: Concrete (pool wall/floor), 1: Stainless Steel, 2: Water-Air surface (pi flip),
    // 3: Rock/Cave, 4: Sand, 5: Mud, 6: Rubber absorber
    materials_.clear();
    materials_.push_back({9.0e6f,  0.40f, 0.60f, 0.015f, 0.05f, 0.0f, ACOUSTIC_MAT_FLAG_NONE, 4000.0f});
    materials_.push_back({4.5e7f,  0.85f, 0.15f, 0.002f, 0.02f, 0.0f, ACOUSTIC_MAT_FLAG_NONE, 5900.0f});
    materials_.push_back({400.0f,  0.95f, 0.05f, 0.004f, 0.08f, 0.0f, ACOUSTIC_MAT_FLAG_WATER_AIR_INTERFACE, 343.0f});
    materials_.push_back({1.4e7f,  0.20f, 0.80f, 0.045f, 0.12f, 0.0f, ACOUSTIC_MAT_FLAG_NONE, 5000.0f});
    materials_.push_back({3.6e6f,  0.10f, 0.90f, 0.025f, 0.06f, 0.0f, ACOUSTIC_MAT_FLAG_NONE, 1750.0f});
    materials_.push_back({1.9e6f,  0.05f, 0.95f, 0.008f, 0.05f, 0.0f, ACOUSTIC_MAT_FLAG_NONE, 1520.0f});
    materials_.push_back({1.7e6f,  0.05f, 0.15f, 0.005f, 0.05f, 0.80f, ACOUSTIC_MAT_FLAG_NONE, 1550.0f});

    const float shear[]={2300.f,3200.f,0.f,2800.f,0.f,0.f,100.f};
    for (unsigned i=0;i<materials_.size();++i) {
        auto& m=materials_[i];
        m.table_index=i;
        if (shear[i]) {
            m.structure.model=ACOUSTIC_ELASTIC_HALFSPACE;
            m.structure.shear_speed_mps=shear[i];
        }
        if (i==6) m.diffuse_weight=.75f;
    }
    if (d_materials_) cudaFree(d_materials_);
    materials_cap_ = materials_.size();
    cudaMalloc(reinterpret_cast<void**>(&d_materials_), materials_cap_ * sizeof(DeviceAcousticMaterial));
    cudaMemcpy(d_materials_, materials_.data(), materials_cap_ * sizeof(DeviceAcousticMaterial), cudaMemcpyHostToDevice);
}

bool OptiXScene::initialize(int cuda_device_id, const std::string& ptx_path, std::string& err_msg) {
    destroy();
    cuda_device_id_ = cuda_device_id;

    if (!check_cuda(cudaSetDevice(cuda_device_id_), "cudaSetDevice", err_msg)) return false;
    if (!check_cuda(cudaFree(nullptr), "cudaFree(0) context init", err_msg)) return false;
    if (!check_optix(optixInit(), "optixInit", err_msg)) return false;

    CUcontext cu_ctx = nullptr; // Current context
    OptixDeviceContextOptions ctx_opts{};
    ctx_opts.logCallbackFunction = &optix_log_callback;
    ctx_opts.logCallbackLevel = 3;
    if (!check_optix(optixDeviceContextCreate(cu_ctx, &ctx_opts, &optix_ctx_),
                     "optixDeviceContextCreate", err_msg)) {
        return false;
    }

    std::string ptx_code = read_text_file(ptx_path);
    if (ptx_code.empty()) {
        err_msg = "Failed to load OptiX PTX file: " + ptx_path;
        return false;
    }
    const std::string layout = ".b8 params[" + std::to_string(sizeof(AcousticLaunchParams)) + "]";
    if (ptx_code.find(layout) == std::string::npos) {
        err_msg = "OptiX PTX incompatible with acoustic_core launch parameters: expected " + layout;
        return false;
    }
    if (!create_optix_pipeline(ptx_code, err_msg)) return false;

    upload_default_materials();
    tlas_dirty_ = true;
    tlas_needs_full_rebuild_ = true;
    return true;
}

bool OptiXScene::create_optix_pipeline(const std::string& ptx_code, std::string& err_msg) {
    OptixModuleCompileOptions mod_opts{};
    mod_opts.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mod_opts.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mod_opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pipe_opts{};
    pipe_opts.usesMotionBlur = 0;
    pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pipe_opts.numPayloadValues = 18;
    pipe_opts.numAttributeValues = 2;
    pipe_opts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipe_opts.pipelineLaunchParamsVariableName = "params";

    char log[4096];
    size_t log_size = sizeof(log);
    OptixResult res = optixModuleCreate(
        optix_ctx_, &mod_opts, &pipe_opts,
        ptx_code.c_str(), ptx_code.size(),
        log, &log_size, &module_
    );
    if (res != OPTIX_SUCCESS) {
        err_msg = std::string("optixModuleCreate failed: ") + optixGetErrorString(res) + "\n" + log;
        return false;
    }

    OptixProgramGroupOptions pg_opts{};

    // Raygen
    OptixProgramGroupDesc rg_desc{};
    rg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_desc.raygen.module = module_;
    rg_desc.raygen.entryFunctionName = "__raygen__acoustic_fls";
    log_size = sizeof(log);
    if (!check_optix(optixProgramGroupCreate(optix_ctx_, &rg_desc, 1, &pg_opts, log, &log_size, &raygen_pg_),
                     "optixProgramGroupCreate(raygen)", err_msg)) return false;

    // Miss radiance (SBT miss 0)
    OptixProgramGroupDesc ms0_desc{};
    ms0_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms0_desc.miss.module = module_;
    ms0_desc.miss.entryFunctionName = "__miss__acoustic_radiance";
    log_size = sizeof(log);
    if (!check_optix(optixProgramGroupCreate(optix_ctx_, &ms0_desc, 1, &pg_opts, log, &log_size, &miss_radiance_pg_),
                     "optixProgramGroupCreate(miss0)", err_msg)) return false;

    // Miss occlusion (SBT miss 1)
    OptixProgramGroupDesc ms1_desc{};
    ms1_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms1_desc.miss.module = module_;
    ms1_desc.miss.entryFunctionName = "__miss__acoustic_occlusion";
    log_size = sizeof(log);
    if (!check_optix(optixProgramGroupCreate(optix_ctx_, &ms1_desc, 1, &pg_opts, log, &log_size, &miss_occlusion_pg_),
                     "optixProgramGroupCreate(miss1)", err_msg)) return false;

    // Hitgroup
    OptixProgramGroupDesc hg_desc{};
    hg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_desc.hitgroup.moduleCH = module_;
    hg_desc.hitgroup.entryFunctionNameCH = "__closesthit__acoustic";
    log_size = sizeof(log);
    if (!check_optix(optixProgramGroupCreate(optix_ctx_, &hg_desc, 1, &pg_opts, log, &log_size, &hitgroup_pg_),
                     "optixProgramGroupCreate(hitgroup)", err_msg)) return false;

    OptixProgramGroup pgs[] = {raygen_pg_, miss_radiance_pg_, miss_occlusion_pg_, hitgroup_pg_};
    OptixPipelineLinkOptions link_opts{};
    link_opts.maxTraceDepth = 2;
    log_size = sizeof(log);
    if (!check_optix(optixPipelineCreate(optix_ctx_, &pipe_opts, &link_opts, pgs, 4, log, &log_size, &pipeline_),
                     "optixPipelineCreate", err_msg)) return false;

    // Static raygen & miss SBT records
    RayGenSbtRecord rg_rec{};
    if (!check_optix(optixSbtRecordPackHeader(raygen_pg_, &rg_rec), "pack raygen sbt", err_msg)) return false;
    if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_raygen_rec_), sizeof(RayGenSbtRecord)), "malloc rg sbt", err_msg)) return false;
    cudaMemcpy(reinterpret_cast<void*>(d_raygen_rec_), &rg_rec, sizeof(RayGenSbtRecord), cudaMemcpyHostToDevice);

    MissSbtRecord miss_recs[2]{};
    optixSbtRecordPackHeader(miss_radiance_pg_, &miss_recs[0]);
    optixSbtRecordPackHeader(miss_occlusion_pg_, &miss_recs[1]);
    if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_miss_rec_), sizeof(miss_recs)), "malloc miss sbt", err_msg)) return false;
    cudaMemcpy(reinterpret_cast<void*>(d_miss_rec_), miss_recs, sizeof(miss_recs), cudaMemcpyHostToDevice);

    sbt_.raygenRecord = d_raygen_rec_;
    sbt_.missRecordBase = d_miss_rec_;
    sbt_.missRecordStrideInBytes = sizeof(MissSbtRecord);
    sbt_.missRecordCount = 2;

    return true;
}

bool OptiXScene::register_materials(const AcousticMaterialDesc* mats, uint32_t count, std::string& err_msg) {
    if (!mats || count == 0) return true;
    uint32_t max_id = static_cast<uint32_t>(materials_.size());
    for (uint32_t i = 0; i < count; ++i) {
        const auto& m = mats[i];
        const auto& p = m.structure;
        auto positive = [](float x){ return std::isfinite(x) && x > 0; };
        auto fraction=[](float x){return x>=0 && x<=1;};
        bool valid=(m.flags & ACOUSTIC_MAT_FLAG_LAMBERT) ?
            fraction(m.beta) && m.lambert_power>=0 && m.lambert_power<=64 &&
            m.lambert_mu_db>=-300 && m.lambert_mu_db<=0 :
            fraction(m.specular_weight) && fraction(m.diffuse_weight) && fraction(m.transmission_loss);
        if (!valid || !std::isfinite(m.longitudinal_speed_mps) ||
            (p.model==ACOUSTIC_FLUID && (p.shear_speed_mps!=0 || p.shear_loss_np_m!=0)) ||
            m.material_id > 65535u || !positive(m.acoustic_impedance) ||
            !positive(m.corr_length_m) || !std::isfinite(m.roughness_rms_m) || m.roughness_rms_m < 0 ||
            unsigned(p.model) > ACOUSTIC_ELASTIC_LAYER ||
            !(std::isfinite(p.longitudinal_loss_np_m) && p.longitudinal_loss_np_m >= 0 &&
              std::isfinite(p.shear_loss_np_m) && p.shear_loss_np_m >= 0) ||
            (p.model != ACOUSTIC_FLUID && (!positive(p.shear_speed_mps) ||
                !positive(m.longitudinal_speed_mps) || p.shear_speed_mps >= m.longitudinal_speed_mps)) ||
            (p.model == ACOUSTIC_ELASTIC_LAYER &&
                (!positive(p.thickness_m) || unsigned(p.backing) > ACOUSTIC_BACKING_AIR))) {
            err_msg = "Invalid material or structure";
            return false;
        }
        if (mats[i].material_id + 1 > max_id) max_id = mats[i].material_id + 1;
    }
    ++material_revision;
    if (max_id > materials_.size()) {
        DeviceAcousticMaterial def=materials_.front();
        materials_.resize(max_id, def);
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto& m = mats[i];
        const bool tagged=m.flags & ACOUSTIC_MAT_FLAG_LAMBERT;
        float beta=tagged ? m.beta : m.diffuse_weight/std::max(1.e-30f,m.specular_weight+m.diffuse_weight);
        materials_[m.material_id] = DeviceAcousticMaterial{
            m.acoustic_impedance,
            1-beta, beta,
            m.roughness_rms_m,
            m.corr_length_m,
            tagged ? 0.f : m.transmission_loss,
            m.flags,
            m.longitudinal_speed_mps > 0.0f && std::isfinite(m.longitudinal_speed_mps)
                ? m.longitudinal_speed_mps : infer_longitudinal_speed(m.acoustic_impedance, m.flags),
            m.normal_tex_id, m.roughness_tex_id, m.impedance_tex_id, m.structure,
            tagged ? powf(10.f,.1f*m.lambert_mu_db) : -1.f,
            tagged && m.lambert_power>0 ? m.lambert_power : 2.f, m.material_id
        };
    }

    // Sparse unregistered slots share the current material-0 table.
    for (unsigned i=1;i<materials_.size();++i)
        if (!materials_[i].table_index) materials_[i]=materials_.front();
    if (materials_.size() > materials_cap_) {
        if (d_materials_) cudaFree(d_materials_);
        materials_cap_ = materials_.size();
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_materials_), materials_cap_ * sizeof(DeviceAcousticMaterial)),
                        "malloc materials", err_msg)) return false;
    }
    return check_cuda(cudaMemcpy(d_materials_, materials_.data(),
                                 materials_.size() * sizeof(DeviceAcousticMaterial), cudaMemcpyHostToDevice),
                      "upload materials", err_msg);
}

bool OptiXScene::build_mesh_blas(GpuMeshResource& res, bool is_update, std::string& err_msg) {
    OptixBuildInput build_input{};
    build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;

    CUdeviceptr vertex_ptr = res.d_vertices;
    uint32_t tri_flags[1] = {OPTIX_GEOMETRY_FLAG_NONE};

    build_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    build_input.triangleArray.vertexStrideInBytes = sizeof(float3);
    build_input.triangleArray.numVertices = res.num_vertices;
    build_input.triangleArray.vertexBuffers = &vertex_ptr;

    build_input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    build_input.triangleArray.indexStrideInBytes = sizeof(uint3);
    build_input.triangleArray.numIndexTriplets = res.num_triangles;
    build_input.triangleArray.indexBuffer = res.d_indices;

    build_input.triangleArray.flags = tri_flags;
    build_input.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions accel_opts{};
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE |
                            (res.is_deformable ? static_cast<unsigned int>(OPTIX_BUILD_FLAG_ALLOW_UPDATE) : 0u);
    accel_opts.operation = is_update ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    if (!check_optix(optixAccelComputeMemoryUsage(optix_ctx_, &accel_opts, &build_input, 1, &sizes),
                     "optixAccelComputeMemoryUsage(BLAS)", err_msg)) return false;

    size_t temp_need = is_update ? sizes.tempUpdateSizeInBytes : sizes.tempSizeInBytes;
    if (temp_need > temp_scratch_cap_) {
        if (d_temp_scratch_) cudaFree(reinterpret_cast<void*>(d_temp_scratch_));
        temp_scratch_cap_ = temp_need + 1024;
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_temp_scratch_), temp_scratch_cap_),
                        "malloc blas temp", err_msg)) return false;
    }

    if (!is_update && sizes.outputSizeInBytes > res.blas_buffer_size) {
        if (res.d_blas_output) cudaFree(reinterpret_cast<void*>(res.d_blas_output));
        res.blas_buffer_size = sizes.outputSizeInBytes;
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&res.d_blas_output), res.blas_buffer_size),
                        "malloc blas output", err_msg)) return false;
    }

    if (!check_optix(optixAccelBuild(
        optix_ctx_, 0, &accel_opts, &build_input, 1,
        d_temp_scratch_, temp_need,
        res.d_blas_output, res.blas_buffer_size,
        &res.blas_handle, nullptr, 0),
        "optixAccelBuild(BLAS)", err_msg)) return false;
    return check_cuda(cudaStreamSynchronize(0), "sync BLAS stream", err_msg);
}

bool OptiXScene::upsert_mesh(const AcousticMeshDesc* mesh, std::string& err_msg) {
    if (!mesh || !mesh->vertices_xyz || !mesh->indices_tri || mesh->num_vertices == 0 || mesh->num_triangles == 0) {
        err_msg = "Invalid AcousticMeshDesc";
        return false;
    }
    cudaSetDevice(cuda_device_id_);

    auto it = meshes_.find(mesh->mesh_id);
    if (it != meshes_.end()) {
        if (it->second.d_vertices) cudaFree(reinterpret_cast<void*>(it->second.d_vertices));
        if (it->second.d_vertex_normals) cudaFree(reinterpret_cast<void*>(it->second.d_vertex_normals));
        if (it->second.d_uv0) cudaFree(reinterpret_cast<void*>(it->second.d_uv0));
        if (it->second.d_tangents) cudaFree(reinterpret_cast<void*>(it->second.d_tangents));
        if (it->second.d_indices) cudaFree(reinterpret_cast<void*>(it->second.d_indices));
        if (it->second.d_tri_mat_ids) cudaFree(reinterpret_cast<void*>(it->second.d_tri_mat_ids));
        if (it->second.d_blas_output) cudaFree(reinterpret_cast<void*>(it->second.d_blas_output));
        meshes_.erase(it);
    }

    GpuMeshResource res{};
    res.mesh_id = mesh->mesh_id;
    res.num_vertices = mesh->num_vertices;
    res.num_triangles = mesh->num_triangles;
    res.is_deformable = (mesh->is_deformable != 0);

    if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&res.d_vertices), res.num_vertices * sizeof(float3)),
                    "malloc vertices", err_msg)) return false;
    if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&res.d_indices), res.num_triangles * sizeof(uint3)),
                    "malloc indices", err_msg)) return false;
    cudaMemcpy(reinterpret_cast<void*>(res.d_vertices), mesh->vertices_xyz,
               res.num_vertices * sizeof(float3), cudaMemcpyHostToDevice);
    cudaMemcpy(reinterpret_cast<void*>(res.d_indices), mesh->indices_tri,
               res.num_triangles * sizeof(uint3), cudaMemcpyHostToDevice);

    if (mesh->tri_material_ids) {
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&res.d_tri_mat_ids), res.num_triangles * sizeof(uint32_t)),
                        "malloc tri_mat_ids", err_msg)) return false;
        cudaMemcpy(reinterpret_cast<void*>(res.d_tri_mat_ids), mesh->tri_material_ids,
                   res.num_triangles * sizeof(uint32_t), cudaMemcpyHostToDevice);
    }

    if (!build_mesh_blas(res, false, err_msg)) return false;

    // Deformable meshes retain geometric normals, avoiding stale shading after refit.
    if (mesh->normals_xyz || !res.is_deformable) {
        auto normals = mesh->normals_xyz ? std::vector<float3>() : smooth_normals(mesh->vertices_xyz, res.num_vertices, mesh->indices_tri, res.num_triangles);
        const void* normal_data = mesh->normals_xyz ? static_cast<const void*>(mesh->normals_xyz) : normals.data();
        auto status = cudaMalloc(reinterpret_cast<void**>(&res.d_vertex_normals), size_t(res.num_vertices)*sizeof(float3));
        if (status == cudaSuccess) status = cudaMemcpy(reinterpret_cast<void*>(res.d_vertex_normals), normal_data, size_t(res.num_vertices)*sizeof(float3), cudaMemcpyHostToDevice);
        if (!check_cuda(status, "upload smooth normals", err_msg)) {
            if(res.d_vertex_normals) cudaFree(reinterpret_cast<void*>(res.d_vertex_normals));
            cudaFree(reinterpret_cast<void*>(res.d_vertices)); cudaFree(reinterpret_cast<void*>(res.d_indices));
            if(res.d_tri_mat_ids) cudaFree(reinterpret_cast<void*>(res.d_tri_mat_ids));
            if(res.d_blas_output) cudaFree(reinterpret_cast<void*>(res.d_blas_output));
            return false;
        }
    }
    auto upload_optional = [&](CUdeviceptr& dst, const float* src, size_t bytes) {
        if (!src) return true;
        return check_cuda(cudaMalloc(reinterpret_cast<void**>(&dst), bytes), "allocate mesh attribute", err_msg) &&
            check_cuda(cudaMemcpy(reinterpret_cast<void*>(dst), src, bytes, cudaMemcpyHostToDevice), "upload mesh attribute", err_msg);
    };
    if (!upload_optional(res.d_uv0, mesh->uv0_xy, size_t(res.num_vertices) * sizeof(float2)) ||
        !upload_optional(res.d_tangents, mesh->tangents_xyzw, size_t(res.num_vertices) * sizeof(float4))) {
        for (auto ptr : {res.d_vertices, res.d_indices, res.d_vertex_normals, res.d_uv0,
                         res.d_tangents, res.d_tri_mat_ids, res.d_blas_output})
            if (ptr) cudaFree(reinterpret_cast<void*>(ptr));
        return false;
    }
    meshes_[mesh->mesh_id] = res;
    const uint32_t instance_id = mesh->instance_id != 0 ? mesh->instance_id : mesh->mesh_id;
    if (!upsert_instance(instance_id, mesh->mesh_id, mesh->semantic_id, nullptr, err_msg)) return false;
    tlas_dirty_ = true;
    tlas_needs_full_rebuild_ = true;
    return true;
}

bool OptiXScene::upsert_instance(uint32_t instance_id, uint32_t mesh_id, uint32_t semantic_id,
                                 const float* transform_4x4, std::string& err_msg) {
    if (meshes_.find(mesh_id) == meshes_.end()) {
        err_msg = "Unknown mesh_id in upsert_instance: " + std::to_string(mesh_id);
        return false;
    }
    auto it = instances_.find(instance_id);
    if (it == instances_.end() || it->second.mesh_id != mesh_id || it->second.semantic_id != semantic_id)
        tlas_needs_full_rebuild_ = true;
    auto& instance = instances_[instance_id];
    instance.mesh_id = mesh_id;
    instance.semantic_id = semantic_id;
    if (transform_4x4) std::memcpy(instance.transform_4x4, transform_4x4, sizeof(instance.transform_4x4));
    else set_identity_4x4(instance.transform_4x4);
    tlas_dirty_ = true;
    return true;
}

bool OptiXScene::update_instance_transforms(const uint32_t* instance_ids, const float* transforms_4x4, uint32_t count, std::string& err_msg) {
    if (!instance_ids || !transforms_4x4 || count == 0) return true;
    for (uint32_t i = 0; i < count; ++i) {
        auto mit = instances_.find(instance_ids[i]);
        if (mit == instances_.end()) {
            err_msg = "Unknown instance_id in update_instance_transforms";
            return false;
        }
        auto& res = mit->second;
        std::memcpy(res.transform_4x4, transforms_4x4 + i * 16, sizeof(float) * 16);
        tlas_dirty_ = true;
    }
    tlas_dirty_ = true;
    return true;
}

bool OptiXScene::update_deformable_vertices(uint32_t mesh_id, const float* vertices_xyz, uint32_t num_vertices, std::string& err_msg) {
    auto it = meshes_.find(mesh_id);
    if (it == meshes_.end()) {
        err_msg = "Unknown mesh_id in update_deformable_vertices";
        return false;
    }
    auto& res = it->second;
    if (!res.is_deformable || num_vertices != res.num_vertices) {
        err_msg = "Mesh is not deformable or vertex count changed";
        return false;
    }
    cudaSetDevice(cuda_device_id_);
    cudaMemcpy(reinterpret_cast<void*>(res.d_vertices), vertices_xyz,
               num_vertices * sizeof(float3), cudaMemcpyHostToDevice);
    if (!build_mesh_blas(res, true, err_msg)) return false;
    tlas_dirty_ = true;
    return true;
}

bool OptiXScene::update_volume_clouds(const AcousticVolumeCloudDesc* clouds, uint32_t count, std::string& err_msg) {
    // Compatibility coefficients enter the same path and IQ integrator.
    // An explicit S5 snapshot, including an empty one, supersedes them.
    err_msg="Invalid compatibility cloud";
    if (count && !clouds) return false;
    auto next=clouds_map_;
    for (unsigned i=0;i<count;++i) {
        const auto& c=clouds[i];
        if (!c.num_spheres) { next.erase(c.cloud_id); continue; }
        if (!c.centers_xyz_radius || c.num_spheres>4096) return false;
        auto& list=next[c.cloud_id];
        list.clear();
        for (unsigned j=0;j<c.num_spheres;++j) {
            const float* a=c.centers_xyz_radius+j*4;
            for (int k=0;k<4;++k) if (!std::isfinite(a[k])) return false;
            double sv=c.backscatter_density ? c.backscatter_density[j] : .05;
            double alpha=c.attenuation_coeff ? c.attenuation_coeff[j] : .5;
            if (!(a[3]>0 && sv>=0 && alpha>=0 && std::isfinite(sv+alpha))) return false;
            list.push_back({{a[0],a[1],a[2]},{},a[3],0,0,0,
                acoustic_math::hash3_u32(c.cloud_id,j,0,0),{},sv,alpha});
        }
    }
    size_t total=0;
    for (auto& entry:next) total+=entry.second.size();
    if (total>4096) return false;
    clouds_map_.swap(next);
    err_msg.clear();
    return true;
}

bool OptiXScene::set_environment(const AcousticSSPProfile* ssp, const AcousticWaterSurfaceDesc* water, std::string& err_msg) {
    if (ssp) {
        if (ssp->num_samples > MAX_SSP_SAMPLES ||
            (ssp->num_samples && !ssp->sound_speeds_mps) ||
            (ssp->num_samples > 1 && !ssp->depths_m)) {
            err_msg = "Invalid SSP";
            return false;
        }
        for (unsigned i=0; i<ssp->num_samples; ++i) {
            const float c = ssp->sound_speeds_mps[i];
            if (!std::isfinite(c) || c <= 0 || (ssp->num_samples > 1 &&
                (!std::isfinite(ssp->depths_m[i]) ||
                 (i && ssp->depths_m[i] <= ssp->depths_m[i-1])))) {
                err_msg = "Expected positive speeds and strictly increasing SSP depths";
                return false;
            }
        }
        medium::Snapshot next;
        if (ssp->medium && !medium::read(*ssp->medium,next)) {
            err_msg = "Invalid medium geometry, units, packet key, dilute limits or spectral third moment";
            return false;
        }
        snapshot_=std::move(next);
        explicit_medium_=ssp->medium!=nullptr;
        temperature_c_ = ssp->temperature_c;
        salinity_psu_ = ssp->salinity_psu;
        turbidity_backscatter_ = ssp->turbidity_backscatter;
        sea_state_ = ssp->sea_state;
        ssp_depths_m_.clear();
        ssp_speeds_mps_.clear();
        if (ssp->depths_m && ssp->sound_speeds_mps && ssp->num_samples >= 2u) {
            uint32_t n = std::min<uint32_t>(ssp->num_samples, MAX_SSP_SAMPLES);
            ssp_depths_m_.assign(ssp->depths_m, ssp->depths_m + n);
            ssp_speeds_mps_.assign(ssp->sound_speeds_mps, ssp->sound_speeds_mps + n);
            double sum_c = 0.0;
            for (float c : ssp_speeds_mps_) sum_c += static_cast<double>(c);
            sound_speed_mps_ = static_cast<float>(sum_c / static_cast<double>(n));
            if (std::all_of(ssp_speeds_mps_.begin(), ssp_speeds_mps_.end(),
                            [&](float c){ return c == ssp_speeds_mps_.front(); })) {
                ssp_depths_m_.clear();
                ssp_speeds_mps_.clear();
            }
        } else if (ssp->sound_speeds_mps && ssp->num_samples >= 1u) {
            sound_speed_mps_ = ssp->sound_speeds_mps[0];
        } else {
            sound_speed_mps_ = acoustic_math::mackenzie_sound_speed(temperature_c_, salinity_psu_, 5.0f);
        }
        water_impedance_ = water_density_ * sound_speed_mps_;
    }

    if (water) {
        if (!water->enabled) {
            if (water_mesh_created_) {
                auto it = meshes_.find(kWaterSurfaceMeshId);
                if (it != meshes_.end()) {
                    cudaSetDevice(cuda_device_id_);
                    if (it->second.d_vertices) cudaFree(reinterpret_cast<void*>(it->second.d_vertices));
                    if (it->second.d_vertex_normals) cudaFree(reinterpret_cast<void*>(it->second.d_vertex_normals));
                    if (it->second.d_uv0) cudaFree(reinterpret_cast<void*>(it->second.d_uv0));
                    if (it->second.d_tangents) cudaFree(reinterpret_cast<void*>(it->second.d_tangents));
                    if (it->second.d_indices) cudaFree(reinterpret_cast<void*>(it->second.d_indices));
                    if (it->second.d_tri_mat_ids) cudaFree(reinterpret_cast<void*>(it->second.d_tri_mat_ids));
                    if (it->second.d_blas_output) cudaFree(reinterpret_cast<void*>(it->second.d_blas_output));
                    meshes_.erase(it);
                }
                for (auto inst = instances_.begin(); inst != instances_.end();) {
                    if (inst->second.mesh_id == kWaterSurfaceMeshId) inst = instances_.erase(inst);
                    else ++inst;
                }
                water_mesh_created_ = false;
                water_hf_w_ = 0;
                water_hf_h_ = 0;
                tlas_dirty_ = true;
                tlas_needs_full_rebuild_ = true;
            }
            return true;
        }

        water_surface_z_m_ = water->mean_z_m;
        const bool use_ext = (water->heightfield_data != nullptr && water->hf_width >= 2u && water->hf_height >= 2u);
        const uint32_t W = use_ext ? water->hf_width : 64u;
        const uint32_t H = use_ext ? water->hf_height : 64u;

        const float ox = (water->hf_world_extent_xy[0] > 0.0f) ? water->hf_world_origin_xy[0] : -40.0f;
        const float oy = (water->hf_world_extent_xy[1] > 0.0f) ? water->hf_world_origin_xy[1] : -40.0f;
        const float ex = (water->hf_world_extent_xy[0] > 0.0f) ? water->hf_world_extent_xy[0] : 80.0f;
        const float ey = (water->hf_world_extent_xy[1] > 0.0f) ? water->hf_world_extent_xy[1] : 80.0f;

        std::vector<float> verts(static_cast<size_t>(W) * H * 3u);
        if (use_ext) {
            for (uint32_t j = 0; j < H; ++j) {
                float y = oy + ey * (static_cast<float>(j) / static_cast<float>(H - 1u));
                for (uint32_t i = 0; i < W; ++i) {
                    float x = ox + ex * (static_cast<float>(i) / static_cast<float>(W - 1u));
                    float z = water->mean_z_m + water->heightfield_data[static_cast<size_t>(j) * W + i];
                    size_t base = (static_cast<size_t>(j) * W + i) * 3u;
                    verts[base + 0u] = x;
                    verts[base + 1u] = y;
                    verts[base + 2u] = z;
                }
            }
        } else {
            // 5-component directional Gerstner/swell ocean wave synthesis
            struct WaveComp { float kx, ky, amp_scale, steep; };
            static constexpr WaveComp kWaves[5] = {
                {0.28f, 0.12f, 0.45f, 0.35f},
                {0.46f,-0.25f, 0.25f, 0.30f},
                {0.85f, 0.52f, 0.14f, 0.25f},
                {-0.60f,0.95f, 0.10f, 0.20f},
                {1.65f,-1.10f, 0.06f, 0.15f},
            };
            const float amp0 = std::max(0.0f, water->wave_amplitude_m);
            const float wind_boost = 0.6f + 0.18f * std::max(0.0f, water->wave_wind_speed_mps);
            const float t = static_cast<float>(water->sim_time_sec);

            for (uint32_t j = 0; j < H; ++j) {
                float y0 = oy + ey * (static_cast<float>(j) / static_cast<float>(H - 1u));
                for (uint32_t i = 0; i < W; ++i) {
                    float x0 = ox + ex * (static_cast<float>(i) / static_cast<float>(W - 1u));
                    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
                    for (const auto& w : kWaves) {
                        float k = std::sqrt(w.kx * w.kx + w.ky * w.ky);
                        float omega = std::sqrt(9.81f * k) * wind_boost;
                        float a = amp0 * w.amp_scale;
                        float phase = w.kx * x0 + w.ky * y0 - omega * t;
                        float c = std::cos(phase);
                        float s = std::sin(phase);
                        float q = w.steep * a;
                        dx -= (w.kx / k) * q * c;
                        dy -= (w.ky / k) * q * c;
                        dz += a * s;
                    }
                    size_t base = (static_cast<size_t>(j) * W + i) * 3u;
                    verts[base + 0u] = x0 + dx;
                    verts[base + 1u] = y0 + dy;
                    verts[base + 2u] = water->mean_z_m + dz;
                }
            }
        }

        if (water_mesh_created_ && water_hf_w_ == W && water_hf_h_ == H &&
            meshes_.find(kWaterSurfaceMeshId) != meshes_.end()) {
            return update_deformable_vertices(kWaterSurfaceMeshId, verts.data(), W * H, err_msg);
        }

        std::vector<uint32_t> indices;
        indices.reserve(static_cast<size_t>(W - 1u) * (H - 1u) * 6u);
        for (uint32_t j = 0; j + 1u < H; ++j) {
            for (uint32_t i = 0; i + 1u < W; ++i) {
                uint32_t i0 = j * W + i;
                uint32_t i1 = i0 + 1u;
                uint32_t i2 = i0 + W;
                uint32_t i3 = i2 + 1u;
                // Downward-facing normal into underwater domain
                indices.push_back(i0); indices.push_back(i2); indices.push_back(i1);
                indices.push_back(i1); indices.push_back(i2); indices.push_back(i3);
            }
        }
        uint32_t water_mat_id = 2u;
        for (uint32_t m = 0; m < static_cast<uint32_t>(materials_.size()); ++m) {
            if (materials_[m].flags & ACOUSTIC_MAT_FLAG_WATER_AIR_INTERFACE) {
                water_mat_id = m;
                break;
            }
        }
        uint32_t num_tris = static_cast<uint32_t>(indices.size() / 3u);
        std::vector<uint32_t> tri_mats(num_tris, water_mat_id);

        AcousticMeshDesc md{};
        md.mesh_id = kWaterSurfaceMeshId;
        md.vertices_xyz = verts.data();
        md.num_vertices = W * H;
        md.indices_tri = indices.data();
        md.num_triangles = num_tris;
        md.tri_material_ids = tri_mats.data();
        md.semantic_id = 200u;
        md.instance_id = kWaterSurfaceMeshId;
        md.is_deformable = 1;

        if (!upsert_mesh(&md, err_msg)) {
            return false;
        }
        water_mesh_created_ = true;
        water_hf_w_ = W;
        water_hf_h_ = H;
    }
    return true;
}

bool OptiXScene::ensure_tlas_and_sbt(std::string& err_msg) {
    if (!tlas_dirty_) return true;
    cudaSetDevice(cuda_device_id_);

    if (instances_.empty()) {
        tlas_handle_ = 0;
        tlas_dirty_ = false;
        return true;
    }

    std::vector<uint32_t> sorted_ids;
    sorted_ids.reserve(instances_.size());
    for (const auto& kv : instances_) sorted_ids.push_back(kv.first);
    std::sort(sorted_ids.begin(), sorted_ids.end());

    std::vector<OptixInstance> instances;
    std::vector<HitGroupSbtRecord> hg_recs;
    instances.reserve(sorted_ids.size());
    hg_recs.reserve(sorted_ids.size());

    for (uint32_t i = 0; i < sorted_ids.size(); ++i) {
        auto& instance = instances_.at(sorted_ids[i]);
        const auto& res = meshes_.at(instance.mesh_id);
        instance.sbt_index = i;

        HitGroupSbtRecord rec{};
        if (!check_optix(optixSbtRecordPackHeader(hitgroup_pg_, &rec), "pack hitgroup sbt", err_msg)) return false;
        rec.data.d_uv0 = reinterpret_cast<const float2*>(res.d_uv0);
        rec.data.d_tangents = reinterpret_cast<const float4*>(res.d_tangents);
        rec.data.vertex_normals = reinterpret_cast<const float3*>(res.d_vertex_normals);
        rec.data.vertices = reinterpret_cast<const float3*>(res.d_vertices);
        rec.data.indices = reinterpret_cast<const uint3*>(res.d_indices);
        rec.data.tri_material_ids = reinterpret_cast<const uint32_t*>(res.d_tri_mat_ids);
        rec.data.semantic_id = instance.semantic_id;
        rec.data.instance_id = sorted_ids[i];
        hg_recs.push_back(rec);

        OptixInstance inst{};
        std::memcpy(inst.transform, instance.transform_4x4, sizeof(float) * 12);
        inst.instanceId = sorted_ids[i];
        inst.sbtOffset = i;
        inst.visibilityMask = 255;
        inst.flags = OPTIX_INSTANCE_FLAG_NONE;
        inst.traversableHandle = res.blas_handle;
        instances.push_back(inst);
    }

    if (hg_recs.size() > hitgroup_rec_capacity_) {
        if (d_hitgroup_rec_) cudaFree(reinterpret_cast<void*>(d_hitgroup_rec_));
        hitgroup_rec_capacity_ = hg_recs.size();
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_hitgroup_rec_), hitgroup_rec_capacity_ * sizeof(HitGroupSbtRecord)),
                        "malloc hg sbt", err_msg)) return false;
    }
    cudaMemcpy(reinterpret_cast<void*>(d_hitgroup_rec_), hg_recs.data(),
               hg_recs.size() * sizeof(HitGroupSbtRecord), cudaMemcpyHostToDevice);
    sbt_.hitgroupRecordBase = d_hitgroup_rec_;
    sbt_.hitgroupRecordStrideInBytes = sizeof(HitGroupSbtRecord);
    sbt_.hitgroupRecordCount = static_cast<uint32_t>(hg_recs.size());

    if (instances.size() > tlas_instances_cap_) {
        if (d_tlas_instances_) cudaFree(reinterpret_cast<void*>(d_tlas_instances_));
        tlas_instances_cap_ = instances.size();
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_tlas_instances_), tlas_instances_cap_ * sizeof(OptixInstance)),
                        "malloc tlas instances", err_msg)) return false;
    }
    cudaMemcpy(reinterpret_cast<void*>(d_tlas_instances_), instances.data(),
               instances.size() * sizeof(OptixInstance), cudaMemcpyHostToDevice);

    OptixBuildInput tlas_input{};
    tlas_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    tlas_input.instanceArray.instances = d_tlas_instances_;
    tlas_input.instanceArray.numInstances = static_cast<uint32_t>(instances.size());

    OptixAccelBuildOptions accel_opts{};
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    accel_opts.operation = tlas_needs_full_rebuild_ ? OPTIX_BUILD_OPERATION_BUILD : OPTIX_BUILD_OPERATION_UPDATE;

    OptixAccelBufferSizes sizes{};
    if (!check_optix(optixAccelComputeMemoryUsage(optix_ctx_, &accel_opts, &tlas_input, 1, &sizes),
                     "optixAccelComputeMemoryUsage(TLAS)", err_msg)) return false;

    size_t temp_need = tlas_needs_full_rebuild_ ? sizes.tempSizeInBytes : sizes.tempUpdateSizeInBytes;
    if (temp_need > temp_scratch_cap_) {
        if (d_temp_scratch_) cudaFree(reinterpret_cast<void*>(d_temp_scratch_));
        temp_scratch_cap_ = temp_need + 1024;
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_temp_scratch_), temp_scratch_cap_),
                        "malloc tlas temp", err_msg)) return false;
    }
    if (tlas_needs_full_rebuild_ && sizes.outputSizeInBytes > tlas_output_cap_) {
        if (d_tlas_output_) cudaFree(reinterpret_cast<void*>(d_tlas_output_));
        tlas_output_cap_ = sizes.outputSizeInBytes;
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_tlas_output_), tlas_output_cap_),
                        "malloc tlas output", err_msg)) return false;
    }

    if (!check_optix(optixAccelBuild(
        optix_ctx_, 0, &accel_opts, &tlas_input, 1,
        d_temp_scratch_, temp_need,
        d_tlas_output_, tlas_output_cap_,
        &tlas_handle_, nullptr, 0),
        "optixAccelBuild(TLAS)", err_msg)) return false;

    if (!check_cuda(cudaStreamSynchronize(0), "sync TLAS stream", err_msg)) return false;

    tlas_dirty_ = false;
    tlas_needs_full_rebuild_ = false;
    return true;
}

void OptiXScene::destroy() {
    cudaSetDevice(cuda_device_id_);
    cudaDeviceSynchronize();
    for (auto t : textures_) if (t) cudaDestroyTextureObject(t);
    for (auto a : texture_arrays_) if (a) cudaFreeArray(a);
    textures_.clear(); texture_arrays_.clear();
    if (d_textures_) { cudaFree(d_textures_); d_textures_ = nullptr; }
    for (auto& kv : meshes_) {
        if (kv.second.d_vertices) cudaFree(reinterpret_cast<void*>(kv.second.d_vertices));
        if (kv.second.d_vertex_normals) cudaFree(reinterpret_cast<void*>(kv.second.d_vertex_normals));
        if (kv.second.d_uv0) cudaFree(reinterpret_cast<void*>(kv.second.d_uv0));
        if (kv.second.d_tangents) cudaFree(reinterpret_cast<void*>(kv.second.d_tangents));
        if (kv.second.d_indices) cudaFree(reinterpret_cast<void*>(kv.second.d_indices));
        if (kv.second.d_tri_mat_ids) cudaFree(reinterpret_cast<void*>(kv.second.d_tri_mat_ids));
        if (kv.second.d_blas_output) cudaFree(reinterpret_cast<void*>(kv.second.d_blas_output));
    }
    meshes_.clear();
    instances_.clear();

    if (d_tlas_instances_) { cudaFree(reinterpret_cast<void*>(d_tlas_instances_)); d_tlas_instances_ = 0; }
    if (d_tlas_output_) { cudaFree(reinterpret_cast<void*>(d_tlas_output_)); d_tlas_output_ = 0; }
    if (d_temp_scratch_) { cudaFree(reinterpret_cast<void*>(d_temp_scratch_)); d_temp_scratch_ = 0; }
    if (d_raygen_rec_) { cudaFree(reinterpret_cast<void*>(d_raygen_rec_)); d_raygen_rec_ = 0; }
    if (d_miss_rec_) { cudaFree(reinterpret_cast<void*>(d_miss_rec_)); d_miss_rec_ = 0; }
    if (d_hitgroup_rec_) { cudaFree(reinterpret_cast<void*>(d_hitgroup_rec_)); d_hitgroup_rec_ = 0; }
    if (d_materials_) { cudaFree(d_materials_); d_materials_ = nullptr; }

    if (pipeline_) { optixPipelineDestroy(pipeline_); pipeline_ = nullptr; }
    if (hitgroup_pg_) { optixProgramGroupDestroy(hitgroup_pg_); hitgroup_pg_ = nullptr; }
    if (miss_radiance_pg_) { optixProgramGroupDestroy(miss_radiance_pg_); miss_radiance_pg_ = nullptr; }
    if (miss_occlusion_pg_) { optixProgramGroupDestroy(miss_occlusion_pg_); miss_occlusion_pg_ = nullptr; }
    if (raygen_pg_) { optixProgramGroupDestroy(raygen_pg_); raygen_pg_ = nullptr; }
    if (module_) { optixModuleDestroy(module_); module_ = nullptr; }
    if (optix_ctx_) { optixDeviceContextDestroy(optix_ctx_); optix_ctx_ = nullptr; }
}

// Mutation is synchronous so no in-flight launch retains replaced handles.
bool OptiXScene::upsert_texture(uint32_t id, uint32_t width, uint32_t height,
                               uint32_t format, const uint8_t* data, std::string& err_msg) {
    if (!id || id > 65536u || !width || !height || format != 0 || !data) {
        err_msg = "invalid RGBA8 texture descriptor"; return false;
    }
    if (!check_cuda(cudaSetDevice(cuda_device_id_), "select texture device", err_msg) ||
        !check_cuda(cudaDeviceSynchronize(), "synchronize texture mutation", err_msg)) return false;
    cudaArray_t array = nullptr;
    cudaTextureObject_t texture = 0;
    cudaTextureObject_t* table = nullptr;
    auto cleanup = [&]() { if (table) cudaFree(table); if (texture) cudaDestroyTextureObject(texture); if (array) cudaFreeArray(array); };
    auto channel = cudaCreateChannelDesc<uchar4>();
    if (!check_cuda(cudaMallocArray(&array, &channel, width, height), "allocate texture array", err_msg)) return false;
    const size_t pitch = static_cast<size_t>(width) * sizeof(uchar4);
    if (!check_cuda(cudaMemcpy2DToArray(array, 0, 0, data, pitch, pitch, height, cudaMemcpyHostToDevice), "upload texture pixels", err_msg)) { cleanup(); return false; }
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray; resource.res.array.array = array;
    cudaTextureDesc desc{};
    desc.addressMode[0] = desc.addressMode[1] = cudaAddressModeWrap;
    desc.filterMode = cudaFilterModeLinear; desc.readMode = cudaReadModeNormalizedFloat; desc.normalizedCoords = 1;
    if (!check_cuda(cudaCreateTextureObject(&texture, &resource, &desc, nullptr), "create texture object", err_msg)) { cleanup(); return false; }
    try {
        auto handles = textures_;
        auto arrays = texture_arrays_;
        if (id >= handles.size()) { handles.resize(static_cast<size_t>(id) + 1, 0); arrays.resize(handles.size(), nullptr); }
        handles[id] = texture; arrays[id] = array;
        const size_t bytes = handles.size() * sizeof(cudaTextureObject_t);
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&table), bytes), "allocate texture table", err_msg) ||
            !check_cuda(cudaMemcpy(table, handles.data(), bytes, cudaMemcpyHostToDevice), "upload texture table", err_msg)) { cleanup(); return false; }
        if (id < textures_.size()) { if (textures_[id]) cudaDestroyTextureObject(textures_[id]); if (texture_arrays_[id]) cudaFreeArray(texture_arrays_[id]); }
        if (d_textures_) cudaFree(d_textures_);
        d_textures_ = table; textures_.swap(handles); texture_arrays_.swap(arrays);
        return true;
    } catch (const std::exception& e) { err_msg = e.what(); cleanup(); return false; }
}

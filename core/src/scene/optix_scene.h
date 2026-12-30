#pragma once

#include "acoustic_c_api.h"
#include "optix_params.h"
#include "spectrum.h"
#include <map>
#include "acoustic_kernels.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>

#include <string>
#include <unordered_map>
#include <vector>

struct GpuMeshResource {
    uint32_t               mesh_id = 0;
    uint32_t               num_vertices = 0;
    uint32_t               num_triangles = 0;
    bool                   is_deformable = false;

    CUdeviceptr            d_vertices = 0;
    CUdeviceptr            d_vertex_normals = 0;
    CUdeviceptr            d_uv0 = 0;
    CUdeviceptr            d_tangents = 0;
    CUdeviceptr            d_indices = 0;
    CUdeviceptr            d_tri_mat_ids = 0;
    CUdeviceptr            d_blas_output = 0;
    size_t                 blas_buffer_size = 0;
    OptixTraversableHandle blas_handle = 0;
};

struct SceneInstance {
    uint32_t mesh_id = 0, semantic_id = 0, sbt_index = 0;
    float transform_4x4[16]{};
};

class OptiXScene {
public:
    OptiXScene() = default;
    ~OptiXScene();

    bool initialize(int cuda_device_id, const std::string& ptx_path, std::string& err_msg);
    void destroy();

    bool register_materials(const AcousticMaterialDesc* mats, uint32_t count, std::string& err_msg);
    bool upsert_texture(uint32_t id, uint32_t width, uint32_t height, uint32_t format, const uint8_t* data, std::string& err_msg);
    const cudaTextureObject_t* device_textures() const { return d_textures_; }
    uint32_t num_textures() const { return static_cast<uint32_t>(textures_.size()); }
    bool upsert_mesh(const AcousticMeshDesc* mesh, std::string& err_msg);
    bool upsert_instance(uint32_t instance_id, uint32_t mesh_id, uint32_t semantic_id, const float* transform_4x4, std::string& err_msg);
    bool update_instance_transforms(const uint32_t* instance_ids, const float* transforms_4x4, uint32_t count, std::string& err_msg);
    bool update_deformable_vertices(uint32_t mesh_id, const float* vertices_xyz, uint32_t num_vertices, std::string& err_msg);
    bool update_volume_clouds(const AcousticVolumeCloudDesc* clouds, uint32_t count, std::string& err_msg);
    bool set_environment(const AcousticSSPProfile* ssp, const AcousticWaterSurfaceDesc* water, std::string& err_msg);

    bool ensure_tlas_and_sbt(std::string& err_msg);

    OptixDeviceContext optix_context() const { return optix_ctx_; }
    OptixPipeline      pipeline() const { return pipeline_; }
    const OptixShaderBindingTable& sbt() const { return sbt_; }
    OptixTraversableHandle tlas_handle() const { return tlas_handle_; }

    unsigned material_revision=0;
    const auto& materials() const { return materials_; }
    const DeviceAcousticMaterial* device_materials() const { return d_materials_; }
    uint32_t num_materials() const { return static_cast<uint32_t>(materials_.size()); }

    const auto& legacy_clouds() const { return clouds_map_; }
    const auto& snapshot() const { return snapshot_; }
    bool explicit_medium() const { return explicit_medium_; }

    float temperature_c() const { return temperature_c_; }
    float salinity_psu() const { return salinity_psu_; }
    float sound_speed_mps() const { return sound_speed_mps_; }
    float water_impedance() const { return water_impedance_; }
    float turbidity_backscatter() const { return turbidity_backscatter_; }
    float sea_state() const { return sea_state_; }
    float water_surface_z_m() const { return water_surface_z_m_; }
    const std::vector<float>& ssp_depths() const { return ssp_depths_m_; }
    const std::vector<float>& ssp_speeds() const { return ssp_speeds_mps_; }

    int cuda_device_id() const { return cuda_device_id_; }

private:
    bool create_optix_pipeline(const std::string& ptx_code, std::string& err_msg);
    bool build_mesh_blas(GpuMeshResource& res, bool is_update, std::string& err_msg);
    void upload_default_materials();

    int                    cuda_device_id_ = 0;
    OptixDeviceContext     optix_ctx_ = nullptr;
    OptixModule            module_ = nullptr;
    OptixPipeline          pipeline_ = nullptr;
    OptixProgramGroup      raygen_pg_ = nullptr;
    OptixProgramGroup      miss_radiance_pg_ = nullptr;
    OptixProgramGroup      miss_occlusion_pg_ = nullptr;
    OptixProgramGroup      hitgroup_pg_ = nullptr;

    OptixShaderBindingTable sbt_{};
    CUdeviceptr             d_raygen_rec_ = 0;
    CUdeviceptr             d_miss_rec_ = 0;
    CUdeviceptr             d_hitgroup_rec_ = 0;
    size_t                  hitgroup_rec_capacity_ = 0;

    std::unordered_map<uint32_t, GpuMeshResource> meshes_;
    std::unordered_map<uint32_t, SceneInstance> instances_;

    CUdeviceptr            d_tlas_instances_ = 0;
    size_t                 tlas_instances_cap_ = 0;
    CUdeviceptr            d_tlas_output_ = 0;
    size_t                 tlas_output_cap_ = 0;
    CUdeviceptr            d_temp_scratch_ = 0;
    size_t                 temp_scratch_cap_ = 0;
    OptixTraversableHandle tlas_handle_ = 0;
    bool                   tlas_dirty_ = true;
    bool                   tlas_needs_full_rebuild_ = true;

    std::vector<cudaTextureObject_t> textures_;
    std::vector<cudaArray_t> texture_arrays_;
    cudaTextureObject_t* d_textures_ = nullptr;
    std::vector<DeviceAcousticMaterial> materials_;
    DeviceAcousticMaterial*             d_materials_ = nullptr;
    size_t                              materials_cap_ = 0;

    std::map<unsigned,std::vector<medium::Packet>> clouds_map_;
    medium::Snapshot snapshot_;
    bool explicit_medium_=false;


    // Environment state
    float temperature_c_ = 15.0f;
    float salinity_psu_ = 35.0f;
    float sound_speed_mps_ = 1500.0f;
    float water_density_ = 1025.0f;
    float water_impedance_ = 1025.0f * 1500.0f;
    float turbidity_backscatter_ = 2.0e-3f;
    float sea_state_ = 2.0f;
    float water_surface_z_m_ = 0.0f;
    std::vector<float> ssp_depths_m_;
    std::vector<float> ssp_speeds_mps_;

    static constexpr uint32_t kWaterSurfaceMeshId = 900000u;
    uint32_t water_hf_w_ = 0;
    uint32_t water_hf_h_ = 0;
    bool water_mesh_created_ = false;
};

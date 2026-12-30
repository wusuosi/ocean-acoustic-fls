cmake_minimum_required(VERSION 3.22)
project(acoustic_core LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED OPTIX_ROOT)
    if(DEFINED ENV{OPTIX_ROOT})
        set(OPTIX_ROOT "$ENV{OPTIX_ROOT}")
    else()
        set(OPTIX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/optix")
    endif()
endif()

if(NOT EXISTS "${OPTIX_ROOT}/include/optix.h")
    message(FATAL_ERROR "OptiX headers not found at ${OPTIX_ROOT}/include/optix.h")
endif()

find_package(CUDAToolkit REQUIRED)

set(ACOUSTIC_CUDA_ARCH "86" CACHE STRING "Target SM architecture (86 for RTX 3090, 89 for RTX 4090)")

# Compile OptiX device code to PTX
set(OPTIX_CU "${CMAKE_CURRENT_SOURCE_DIR}/src/optix_pipeline/optix_acoustic_trace.cu")
set(OPTIX_PTX "${CMAKE_BINARY_DIR}/optix_acoustic_trace.ptx")

add_custom_command(
    OUTPUT "${OPTIX_PTX}"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
        -ptx
        -arch=sm_${ACOUSTIC_CUDA_ARCH}
        -std=c++17
        -use_fast_math
        --expt-relaxed-constexpr
        -I "${OPTIX_ROOT}/include"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/src/physics"
        -I "${CMAKE_CURRENT_SOURCE_DIR}/src/optix_pipeline"
        -I "${CUDAToolkit_INCLUDE_DIRS}"
        "${OPTIX_CU}"
        -o "${OPTIX_PTX}"
    DEPENDS
        "${OPTIX_CU}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/truth.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/propagation.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/optix_pipeline/optix_params.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/scattering14.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/acoustics_math.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/medium.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/fresnel.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/surface.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physics/fractional_delay.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/acoustic_c_api.h"
    COMMENT "Compiling OptiX acoustic ray tracing PTX (${OPTIX_PTX})"
)

add_custom_target(optix_ptx ALL DEPENDS "${OPTIX_PTX}")

add_library(acoustic_core SHARED
    src/acoustic_c_api.cpp
    src/scene/optix_scene.cpp
    src/cuda_kernels/acoustic_kernels.cu
    src/cuda_kernels/element_beamformer_kernel.cu
    src/cuda_kernels/receiver.cu
)

add_dependencies(acoustic_core optix_ptx)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(api_exports "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
    target_link_options(acoustic_core PRIVATE "LINKER:--version-script=${api_exports}")
    set_property(TARGET acoustic_core APPEND PROPERTY LINK_DEPENDS "${api_exports}")
endif()
set_target_properties(acoustic_core PROPERTIES
    CUDA_ARCHITECTURES "${ACOUSTIC_CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION OFF
    BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}"
    INSTALL_RPATH "$ORIGIN:${CUDAToolkit_LIBRARY_DIR}"
)

target_include_directories(acoustic_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${OPTIX_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physics"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/scene"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/optix_pipeline"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_kernels"
        "${CUDAToolkit_INCLUDE_DIRS}"
)

target_compile_options(acoustic_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -use_fast_math --expt-relaxed-constexpr>
)

target_link_libraries(acoustic_core PRIVATE
    CUDA::cuda_driver
    CUDA::cudart
    dl
)

# Recompute on PTX-only rebuilds too. A relink is not required in that case.
add_custom_target(acoustic_pair ALL
    COMMAND "${CMAKE_COMMAND}" -DLIB=$<TARGET_FILE:acoustic_core> -DPTX=${OPTIX_PTX}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/pair.cmake"
    DEPENDS acoustic_core optix_ptx VERBATIM)

include(CTest)
if(BUILD_TESTING)
    foreach(test IN ITEMS fluid_shell fractional_delay propagation fresnel surface ssa sampling medium)
        add_executable(test_${test} ../tests/test_${test}.cpp)
        target_include_directories(test_${test} PRIVATE include src src/physics)
        target_compile_options(test_${test} PRIVATE -UNDEBUG)
        add_test(NAME ${test} COMMAND test_${test})
    endforeach()
    add_executable(test_gpu_scattering ../tests/test_gpu_scattering.cu)
    target_include_directories(test_gpu_scattering PRIVATE include src/physics src/scene src/cuda_kernels)
    target_compile_options(test_gpu_scattering PRIVATE -UNDEBUG -use_fast_math)
    set_target_properties(test_gpu_scattering PROPERTIES CUDA_ARCHITECTURES "${ACOUSTIC_CUDA_ARCH}")
    add_test(NAME gpu_scattering COMMAND test_gpu_scattering)
    add_executable(test_wideband ../tests/test_wideband.cu)
    target_include_directories(test_wideband PRIVATE include src/physics src/cuda_kernels)
    target_compile_options(test_wideband PRIVATE -UNDEBUG -use_fast_math)
    set_target_properties(test_wideband PROPERTIES CUDA_ARCHITECTURES "${ACOUSTIC_CUDA_ARCH}")
    add_test(NAME four_channel_das COMMAND test_wideband)
    add_executable(test_truth ../tests/test_truth.cu src/cuda_kernels/acoustic_kernels.cu)
    target_include_directories(test_truth PRIVATE include src/physics src/cuda_kernels)
    target_compile_options(test_truth PRIVATE -UNDEBUG)
    set_target_properties(test_truth PROPERTIES CUDA_ARCHITECTURES "${ACOUSTIC_CUDA_ARCH}")
    add_test(NAME f08_truth COMMAND test_truth)

    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    foreach(case IN ITEMS weak stats switch)
        add_test(NAME verify_modes_${case} COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/verify_modes.py" ${case})
        set_tests_properties(verify_modes_${case} PROPERTIES ENVIRONMENT
            "ACOUSTIC_CORE_LIB=$<TARGET_FILE:acoustic_core>;PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../bindings/python")
    endforeach()
    foreach(script IN ITEMS verify_acoustic_model verify_custom_grid verify_surface verify_medium verify_receiver)
        add_test(NAME ${script} COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/${script}.py")
        set_tests_properties(${script} PROPERTIES ENVIRONMENT
            "ACOUSTIC_CORE_LIB=$<TARGET_FILE:acoustic_core>;PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../bindings/python")
    endforeach()
endif()

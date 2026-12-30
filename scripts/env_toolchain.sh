#!/usr/bin/env bash
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ACOUSTIC_ENGINE_ROOT="$(cd "${_SCRIPT_DIR}/.." && pwd)"
export CUDA_HOME="${ACOUSTIC_ENGINE_ROOT}/.toolchain/cuda"
export CUDAToolkit_ROOT="${CUDA_HOME}"
export OPTIX_ROOT="${ACOUSTIC_ENGINE_ROOT}/third_party/optix"
export PATH="${CUDA_HOME}/bin:${ACOUSTIC_ENGINE_ROOT}/.venv/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${ACOUSTIC_ENGINE_ROOT}/build:${LD_LIBRARY_PATH:-}"

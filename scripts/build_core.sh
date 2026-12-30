#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
CUDA_ARCH="${ACOUSTIC_CUDA_ARCH:-86}"

if [ -z "${OPTIX_ROOT:-}" ] && [ ! -f "${REPO_ROOT}/third_party/optix/include/optix.h" ]; then
  echo "[build_core] OptiX headers not found at ${REPO_ROOT}/third_party/optix/include/optix.h"
  echo "[build_core] Attempting git submodule update --init --recursive ..."
  git -C "${REPO_ROOT}" submodule update --init --recursive
fi

if [ ! -f "${REPO_ROOT}/third_party/optix/include/optix.h" ] && [ -z "${OPTIX_ROOT:-}" ]; then
  echo "[build_core] ERROR: OptiX headers still missing. Set OPTIX_ROOT or initialize third_party/optix." >&2
  exit 1
fi

CUDA_ARGS=()
if ! command -v nvcc >/dev/null 2>&1; then
  for cuda_dir in "${CUDA_HOME:-}" "${CUDAToolkit_ROOT:-}" "$HOME/cuda-12.4" "/usr/local/cuda"; do
    if [ -n "${cuda_dir}" ] && [ -x "${cuda_dir}/bin/nvcc" ]; then
      CUDA_ARGS+=(-DCMAKE_CUDA_COMPILER="${cuda_dir}/bin/nvcc" -DCUDAToolkit_ROOT="${cuda_dir}")
      break
    fi
  done
fi

cmake -S "${REPO_ROOT}/core" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DACOUSTIC_CUDA_ARCH="${CUDA_ARCH}" \
  "${CUDA_ARGS[@]}" \
  ${OPTIX_ROOT:+-DOPTIX_ROOT="${OPTIX_ROOT}"}

cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo "[build_core] Built artifacts:"
ls -lh "${BUILD_DIR}/libacoustic_core.so" "${BUILD_DIR}/optix_acoustic_trace.ptx"

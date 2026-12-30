#!/usr/bin/env python3
"""Create a unified CUDA 12.x toolchain tree inside acoustic_fls_engine/.toolchain/cuda."""

from pathlib import Path
import os
import re
import shutil

BASE = Path(__file__).resolve().parent.parent
VENV_NVIDIA = BASE / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia"
NVCC_DIST = BASE / ".toolchain" / "cuda_nvcc_dist"
TOOLCHAIN_CUDA = BASE / ".toolchain" / "cuda"


def reset_dir(path: Path) -> None:
    if path.exists() or path.is_symlink():
        if path.is_symlink() or path.is_file():
            path.unlink()
        else:
            shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def symlink_tree(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.is_dir():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src_dir):
        rel = Path(root).relative_to(src_dir)
        target_root = dst_dir / rel
        target_root.mkdir(parents=True, exist_ok=True)
        for d in dirs:
            (target_root / d).mkdir(parents=True, exist_ok=True)
        for f in files:
            src_file = Path(root) / f
            dst_file = target_root / f
            if dst_file.exists() or dst_file.is_symlink():
                dst_file.unlink()
            os.symlink(src_file, dst_file)


def main() -> None:
    if not VENV_NVIDIA.is_dir():
        raise RuntimeError(f"Missing nvidia wheel packages at {VENV_NVIDIA}")
    if not (NVCC_DIST / "bin" / "nvcc").is_file():
        raise RuntimeError(f"Missing nvcc redist at {NVCC_DIST}")

    reset_dir(TOOLCHAIN_CUDA)
    for sub in ("bin", "include", "lib64", "nvvm"):
        (TOOLCHAIN_CUDA / sub).mkdir(parents=True, exist_ok=True)

    # First link python wheel runtime/math libs (cudart, cufft, curand, cccl, nvrtc)
    for pkg in sorted(VENV_NVIDIA.iterdir()):
        if not pkg.is_dir():
            continue
        symlink_tree(pkg / "bin", TOOLCHAIN_CUDA / "bin")
        symlink_tree(pkg / "include", TOOLCHAIN_CUDA / "include")
        symlink_tree(pkg / "lib", TOOLCHAIN_CUDA / "lib64")
        if (pkg / "nvvm").is_dir():
            symlink_tree(pkg / "nvvm", TOOLCHAIN_CUDA / "nvvm")

    # Overlay official cuda_nvcc redist (nvcc, cicc, cudafe++, fatbinary, crt, nvvm)
    symlink_tree(NVCC_DIST / "bin", TOOLCHAIN_CUDA / "bin")
    symlink_tree(NVCC_DIST / "include", TOOLCHAIN_CUDA / "include")
    symlink_tree(NVCC_DIST / "lib64", TOOLCHAIN_CUDA / "lib64")
    symlink_tree(NVCC_DIST / "nvvm", TOOLCHAIN_CUDA / "nvvm")

    # Ensure unversioned .so symlinks exist in lib64
    lib64 = TOOLCHAIN_CUDA / "lib64"
    so_pattern = re.compile(r"^(lib[A-Za-z0-9_+-]+\.so)\.(\d+)(?:\..+)?$")
    candidates: dict[str, Path] = {}
    for entry in sorted(lib64.iterdir()):
        m = so_pattern.match(entry.name)
        if not m:
            continue
        base_so = m.group(1)
        if base_so not in candidates:
            candidates[base_so] = entry

    for base_so, target in candidates.items():
        link = lib64 / base_so
        if not link.exists() and not link.is_symlink():
            os.symlink(target.name, link)

    lib_alias = TOOLCHAIN_CUDA / "lib"
    if not lib_alias.exists() and not lib_alias.is_symlink():
        os.symlink("lib64", lib_alias)

    print(f"Configured unified CUDA toolchain at: {TOOLCHAIN_CUDA}")
    print("Libraries linked:", ", ".join(sorted(candidates.keys())))


if __name__ == "__main__":
    main()

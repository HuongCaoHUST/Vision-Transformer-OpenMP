#!/usr/bin/env bash

set -Eeuo pipefail

log() {
    printf '[install] %s\n' "$*"
}

fail() {
    printf '[install] Error: %s\n' "$*" >&2
    exit 1
}

WITH_CUDA=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            cat <<'USAGE'
Usage: ./install_dependencies.sh [--with-cuda]

Installs the compiler, Make, pkg-config, OpenCV and OpenCL development
packages required to build this project on Linux.

Options:
  --with-cuda   Also try to install the CUDA Toolkit (nvcc) for the optional
                CUDA trainer. On Debian/Ubuntu this installs nvidia-cuda-toolkit.
USAGE
            exit 0
            ;;
        --with-cuda)
            WITH_CUDA=1
            ;;
        *)
            fail "Unknown option: $1 (try --help)"
            ;;
    esac
    shift
done

if [[ "$(uname -s)" != "Linux" ]]; then
    fail "This script currently supports Linux only."
fi

if [[ "${EUID}" -eq 0 ]]; then
    SUDO=()
elif command -v sudo >/dev/null 2>&1; then
    SUDO=(sudo)
else
    fail "Please install sudo or run this script as root."
fi

if command -v apt-get >/dev/null 2>&1; then
    log "Detected Debian/Ubuntu package manager."
    PACKAGES=(
        build-essential
        gcc
        g++
        make
        pkg-config
        libopencv-dev
        ocl-icd-opencl-dev
    )
    if [[ "${WITH_CUDA}" -eq 1 ]]; then
        PACKAGES+=(nvidia-cuda-toolkit)
    fi
    "${SUDO[@]}" apt-get update
    "${SUDO[@]}" apt-get install -y "${PACKAGES[@]}"
elif command -v dnf >/dev/null 2>&1; then
    log "Detected Fedora/RHEL package manager."
    "${SUDO[@]}" dnf install -y \
        gcc \
        gcc-c++ \
        make \
        pkgconf-pkg-config \
        opencv-devel \
        ocl-icd-devel \
        opencl-headers
    if [[ "${WITH_CUDA}" -eq 1 ]]; then
        "${SUDO[@]}" dnf install -y cuda-toolkit \
            || fail "Could not install cuda-toolkit from configured repositories. Install the NVIDIA CUDA Toolkit manually."
    fi
elif command -v pacman >/dev/null 2>&1; then
    log "Detected Arch Linux package manager."
    PACKAGES=(
        base-devel
        pkgconf
        opencv
        ocl-icd
        opencl-headers
    )
    if [[ "${WITH_CUDA}" -eq 1 ]]; then
        PACKAGES+=(cuda)
    fi
    "${SUDO[@]}" pacman -Sy --needed --noconfirm "${PACKAGES[@]}"
else
    fail "Unsupported distribution: apt-get, dnf, or pacman was not found."
fi

command -v gcc >/dev/null 2>&1 || fail "gcc was not installed."
command -v g++ >/dev/null 2>&1 || fail "g++ was not installed."
command -v make >/dev/null 2>&1 || fail "make was not installed."
command -v pkg-config >/dev/null 2>&1 || fail "pkg-config was not installed."

if ! pkg-config --exists opencv4; then
    fail "OpenCV 4 development files were not found by pkg-config."
fi

if ! printf '#include <CL/cl.h>\nint main(void) { return 0; }\n' \
        | gcc -x c - -lOpenCL -o /dev/null >/dev/null 2>&1; then
    fail "OpenCL development files (CL/cl.h and libOpenCL) were not found."
fi

log "gcc: $(gcc --version | head -n 1)"
log "g++: $(g++ --version | head -n 1)"
log "OpenCV: $(pkg-config --modversion opencv4)"
log "OpenCL: headers + libOpenCL available"

if command -v nvcc >/dev/null 2>&1; then
    log "CUDA: $(nvcc --version | tail -n 1)"
elif [[ "${WITH_CUDA}" -eq 1 ]]; then
    fail "CUDA toolkit was requested but nvcc was not found after installation."
else
    log "CUDA: nvcc not found (optional; required only for 'make train-cifar10-cuda'; rerun with --with-cuda to install)"
fi

log "Dependencies are ready. You can now run: make"
log "CPU + OpenMP: make train-cifar10 | OpenCL: make train-cifar10-gpu | CUDA: make train-cifar10-cuda"

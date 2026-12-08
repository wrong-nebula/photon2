#!/usr/bin/env bash
# Copyright 2026 photon2 Contributors
# Licensed under the Apache License, Version 2.0 (Apache-2.0)
#
# Apply the IPC-PHOTON v1 (`libphoton2_ggml`) integration patch to a local
# upstream `ggml-org/llama.cpp` checkout.
#
# Usage:
#   ./cpp/scripts/apply_to_llama_cpp.sh [--check] [--copy] [--reverse] <path-to-llama.cpp>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHOTON2_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PATCH_FILE="${PHOTON2_ROOT}/cpp/patches/llama_cpp_photon2.patch"

CHECK_ONLY=0
COPY_MODE=0
REVERSE_MODE=0
LLAMA_DIR=""

usage() {
    cat <<EOF
Usage: $(basename "$0") [options] <path-to-llama.cpp>

Options:
  --check     Verify patch applicability (dry-run via git apply --check) without modifying files.
  --copy      Copy photon2 into <llama.cpp>/third_party/photon2 instead of creating a symlink.
  --reverse   Revert the IPC-PHOTON v1 patch and remove third_party/photon2.
  -h, --help  Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)
            CHECK_ONLY=1
            shift
            ;;
        --copy)
            COPY_MODE=1
            shift
            ;;
        --reverse)
            REVERSE_MODE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [[ -n "${LLAMA_DIR}" ]]; then
                echo "error: unexpected extra argument: $1" >&2
                usage >&2
                exit 2
            fi
            LLAMA_DIR="$1"
            shift
            ;;
    esac
done

if [[ -z "${LLAMA_DIR}" ]]; then
    echo "error: missing <path-to-llama.cpp> argument" >&2
    usage >&2
    exit 2
fi

if [[ ! -d "${LLAMA_DIR}" ]]; then
    echo "error: directory does not exist: ${LLAMA_DIR}" >&2
    exit 1
fi

LLAMA_DIR="$(cd "${LLAMA_DIR}" && pwd)"

if [[ ! -f "${LLAMA_DIR}/CMakeLists.txt" || ! -f "${LLAMA_DIR}/src/llama-kv-cache.h" ]]; then
    echo "error: ${LLAMA_DIR} does not look like an upstream ggml-org/llama.cpp checkout" >&2
    echo "       (expected CMakeLists.txt and src/llama-kv-cache.h)." >&2
    exit 1
fi

if [[ ! -f "${PATCH_FILE}" ]]; then
    echo "error: patch file not found: ${PATCH_FILE}" >&2
    exit 1
fi

TARGET_THIRD_PARTY="${LLAMA_DIR}/third_party/photon2"

if [[ "${REVERSE_MODE}" -eq 1 ]]; then
    echo "[photon2] Reverting patch in ${LLAMA_DIR}..."
    if [[ "${CHECK_ONLY}" -eq 1 ]]; then
        git -C "${LLAMA_DIR}" apply --reverse --check "${PATCH_FILE}"
        echo "[photon2] Dry-run reverse check succeeded."
        exit 0
    fi
    git -C "${LLAMA_DIR}" apply --reverse "${PATCH_FILE}"
    if [[ -L "${TARGET_THIRD_PARTY}" || -d "${TARGET_THIRD_PARTY}" ]]; then
        rm -rf "${TARGET_THIRD_PARTY}"
    fi
    echo "[photon2] Reverted cleanly."
    exit 0
fi

echo "[photon2] Checking patch applicability against ${LLAMA_DIR}..."
if ! git -C "${LLAMA_DIR}" apply --check --3way "${PATCH_FILE}" 2>/dev/null; then
    if ! git -C "${LLAMA_DIR}" apply --check "${PATCH_FILE}"; then
        echo "" >&2
        echo "[photon2] Note: upstream llama.cpp context lines shifted slightly relative to this patch." >&2
        echo "          Run: git -C \"${LLAMA_DIR}\" apply --reject --whitespace=fix \"${PATCH_FILE}\"" >&2
        echo "          and consult ${PHOTON2_ROOT}/cpp/LLAMA_CPP_INTEGRATION.md for the hook sites." >&2
        exit 1
    fi
fi

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    echo "[photon2] Dry-run check passed! No files were modified."
    exit 0
fi

mkdir -p "${LLAMA_DIR}/third_party"
if [[ -e "${TARGET_THIRD_PARTY}" || -L "${TARGET_THIRD_PARTY}" ]]; then
    rm -rf "${TARGET_THIRD_PARTY}"
fi

if [[ "${COPY_MODE}" -eq 1 ]]; then
    echo "[photon2] Copying photon2 C/C++ sources into ${TARGET_THIRD_PARTY}..."
    mkdir -p "${TARGET_THIRD_PARTY}"
    cp -R "${PHOTON2_ROOT}/include" "${PHOTON2_ROOT}/csrc" "${PHOTON2_ROOT}/cpp" "${TARGET_THIRD_PARTY}/"
else
    echo "[photon2] Symlinking ${PHOTON2_ROOT} -> ${TARGET_THIRD_PARTY}..."
    ln -s "${PHOTON2_ROOT}" "${TARGET_THIRD_PARTY}"
fi

echo "[photon2] Applying ${PATCH_FILE}..."
git -C "${LLAMA_DIR}" apply "${PATCH_FILE}"

cat <<EOF

[photon2] Successfully wired IPC-PHOTON v1 into ${LLAMA_DIR}!

Next steps to build llama.cpp with IPC-PHOTON v1 enabled:
  cd "${LLAMA_DIR}"
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_PHOTON2=ON
  cmake --build build --parallel 4
  ctest --test-dir build/photon2_build --output-on-failure  # if PHOTON2_BUILD_TESTS=ON

To revert:
  "${PHOTON2_ROOT}/cpp/scripts/apply_to_llama_cpp.sh" --reverse "${LLAMA_DIR}"
EOF

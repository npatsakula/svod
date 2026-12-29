#!/usr/bin/env bash
# Auto-detecting workspace hardware test runner for Svod.
#
# Always runs CPU unit + conformance suites (`svod-cpu`), then detects and runs
# hardware-gated (`--features hw-tests`) backend suites available on this host:
#   - macOS:        svod-metal (when a Metal-capable GPU is present)
#                   svod-ane   (on arm64 when IOKit exposes an ANE service)
#   - Linux + CUDA: svod-cuda  (when `nvidia-smi -L` succeeds)
#   - Linux + ROCm: svod-amd   (when `/dev/kfd` is accessible with KFD GPU nodes)
#
# Usage:
#   scripts/test-hw.sh [--list] [--onnx] [--require <metal|ane|cuda|amd>]... [-- <extra cargo args>]
#
# Options:
#   --list                      Print detected backends and exit without running tests.
#   --onnx                      Also run ONNX light/ vision model conformance on detected backends.
#   --require <backend>         Fail loudly if <backend> (metal, ane, cuda, amd) is not
#                               detected on this host. May be specified multiple times.
#   -h, --help                  Show this help message.

set -euo pipefail

usage() {
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
}

LIST_ONLY=0
RUN_ONNX=0
REQUIRED=()
EXTRA_CARGO_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --list)
            LIST_ONLY=1
            shift
            ;;
        --onnx)
            RUN_ONNX=1
            shift
            ;;
        --require)
            if [ $# -lt 2 ]; then
                echo "error: --require expects a backend name (metal|ane|cuda|amd)" >&2
                exit 2
            fi
            case "$2" in
                metal|ane|cuda|amd)
                    REQUIRED+=("$2")
                    ;;
                *)
                    echo "error: unknown backend '$2' for --require (expected: metal, ane, cuda, amd)" >&2
                    exit 2
                    ;;
            esac
            shift 2
            ;;
        --require=*)
            val="${1#--require=}"
            case "$val" in
                metal|ane|cuda|amd)
                    REQUIRED+=("$val")
                    ;;
                *)
                    echo "error: unknown backend '$val' for --require (expected: metal, ane, cuda, amd)" >&2
                    exit 2
                    ;;
            esac
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            EXTRA_CARGO_ARGS=("$@")
            break
            ;;
        *)
            echo "error: unknown argument '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"

DETECTED=("cpu")
HAS_METAL=0
HAS_ANE=0
HAS_CUDA=0
HAS_AMD=0

if [ "$OS" = "Darwin" ]; then
    if command -v ioreg >/dev/null 2>&1 && (
        ioreg -rc AGXAccelerator -d 1 2>/dev/null | grep -q AGXAccelerator ||
        ioreg -rc IOAccelerator -d 1 2>/dev/null | grep -q IOAccelerator
    ); then
        HAS_METAL=1
        DETECTED+=("metal")
    fi
    if [ "$ARCH" = "arm64" ] && command -v ioreg >/dev/null 2>&1 && (
        ioreg -rc H1xANELoadBalancer -d 1 2>/dev/null | grep -q H1xANELoadBalancer ||
        ioreg -rc H11ANEIn -d 1 2>/dev/null | grep -q H11ANEIn ||
        ioreg -rc AppleH11ANEInterface -d 1 2>/dev/null | grep -q AppleH11ANEInterface
    ); then
        HAS_ANE=1
        DETECTED+=("ane")
    fi
elif [ "$OS" = "Linux" ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        HAS_CUDA=1
        DETECTED+=("cuda")
    fi
    if [ -r /dev/kfd ] && [ -d /sys/class/kfd/kfd/topology/nodes ] && \
       grep -qE '^[1-9][0-9]*$' /sys/class/kfd/kfd/topology/nodes/*/gpu_id 2>/dev/null; then
        HAS_AMD=1
        DETECTED+=("amd")
    fi
fi

# Verify all --require assertions before running anything.
if [ "${#REQUIRED[@]}" -gt 0 ]; then
    for req in "${REQUIRED[@]}"; do
        case "$req" in
            metal)
                if [ "$HAS_METAL" -ne 1 ]; then
                    echo "error: required backend 'metal' was not detected on $OS/$ARCH" >&2
                    exit 1
                fi
                ;;
            ane)
                if [ "$HAS_ANE" -ne 1 ]; then
                    echo "error: required backend 'ane' was not detected on $OS/$ARCH" >&2
                    exit 1
                fi
                ;;
            cuda)
                if [ "$HAS_CUDA" -ne 1 ]; then
                    echo "error: required backend 'cuda' was not detected on $OS/$ARCH (nvidia-smi -L failed)" >&2
                    exit 1
                fi
                ;;
            amd)
                if [ "$HAS_AMD" -ne 1 ]; then
                    echo "error: required backend 'amd' was not detected on $OS/$ARCH (/dev/kfd missing or no KFD GPU)" >&2
                    exit 1
                fi
                ;;
        esac
    done
fi

if [ "$LIST_ONLY" -eq 1 ]; then
    echo "Host: $OS/$ARCH"
    echo "Detected backends: ${DETECTED[*]}"
    exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

run_step() {
    local label="$1"
    shift
    echo ""
    echo "==> [$label] $*"
    "$@"
}

echo "Host: $OS/$ARCH | Running backends: ${DETECTED[*]}"

if [ "${#EXTRA_CARGO_ARGS[@]}" -gt 0 ]; then
    run_step "cpu" cargo test -p svod-cpu --lib --test conformance "${EXTRA_CARGO_ARGS[@]}"
    if [ "$HAS_METAL" -eq 1 ]; then
        run_step "metal" cargo test -p svod-metal --features hw-tests --lib --test conformance --test metal_hardware "${EXTRA_CARGO_ARGS[@]}"
    fi
    if [ "$HAS_ANE" -eq 1 ]; then
        run_step "ane" cargo test -p svod-ane --features hw-tests --lib --test conformance --test ane_hardware --test ane_env_lifecycle "${EXTRA_CARGO_ARGS[@]}"
    fi
    if [ "$HAS_CUDA" -eq 1 ]; then
        run_step "cuda" cargo test -p svod-cuda --features hw-tests --lib --test conformance --test cuda_hardware --test cuda_arch_hardware "${EXTRA_CARGO_ARGS[@]}"
    fi
    if [ "$HAS_AMD" -eq 1 ]; then
        run_step "amd" cargo test -p svod-amd --features hw-tests --lib --test conformance --test amd_hardware --test amd_arch_hardware "${EXTRA_CARGO_ARGS[@]}"
    fi
else
    run_step "cpu" cargo test -p svod-cpu --lib --test conformance
    if [ "$HAS_METAL" -eq 1 ]; then
        run_step "metal" cargo test -p svod-metal --features hw-tests --lib --test conformance --test metal_hardware
    fi
    if [ "$HAS_ANE" -eq 1 ]; then
        run_step "ane" cargo test -p svod-ane --features hw-tests --lib --test conformance --test ane_hardware --test ane_env_lifecycle
    fi
    if [ "$HAS_CUDA" -eq 1 ]; then
        run_step "cuda" cargo test -p svod-cuda --features hw-tests --lib --test conformance --test cuda_hardware --test cuda_arch_hardware
    fi
    if [ "$HAS_AMD" -eq 1 ]; then
        run_step "amd" cargo test -p svod-amd --features hw-tests --lib --test conformance --test amd_hardware --test amd_arch_hardware
    fi
fi

if [ "$RUN_ONNX" -eq 1 ]; then
    run_step "cpu-onnx" cargo test -p svod-cpu --features onnx-conformance --test onnx_conformance -- onnx::light::
    if [ "$HAS_METAL" -eq 1 ]; then
        run_step "metal-onnx" cargo test -p svod-metal --features onnx-conformance --test onnx_conformance -- onnx::light::
    fi
    if [ "$HAS_ANE" -eq 1 ]; then
        run_step "ane-onnx" cargo test -p svod-ane --features onnx-conformance --test onnx_conformance -- onnx::light::
    fi
    if [ "$HAS_CUDA" -eq 1 ]; then
        run_step "cuda-onnx" cargo test -p svod-cuda --features onnx-conformance --test onnx_conformance -- onnx::light::
    fi
    if [ "$HAS_AMD" -eq 1 ]; then
        run_step "amd-onnx" cargo test -p svod-amd --features onnx-conformance --test onnx_conformance -- onnx::light::
    fi
fi

echo ""
echo "All detected hardware suites passed (${DETECTED[*]})."

#!/usr/bin/env bash
# Build the native Ascend C Cube reference: the standalone fatbin and the ACL
# host runner. Run on the CANN machine (CANNLab 910B3, CANN 9.1).
#
#   ./build.sh
#
# Environment:
#   ASCEND_TOOLKIT_HOME (or ASCEND_HOME_PATH)  CANN root; default below
#   SOC_VERSION                              default Ascend910B3
#   CUBE_TILE_M, CUBE_TILE_N, CUBE_TILE_K    physical tile sizes (M/N 16-aligned)
#   CUBE_INPUT_KIND                         0=f32, 1=f16, 2=bf16 (f32 accumulation)
#   CUBE_MMAD_K_DIV, CUBE_B_BLOCKS_PER_REPEAT, CUBE_LD_STRIDE_UNIT_BLOCKS
#                                            Cube knobs to verify on hardware
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cann="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-/home/developer/Ascend/cann-9.1.0}}"
soc="${SOC_VERSION:-Ascend910B3}"

helper=""
for candidate in compiler/tikcpp/ascendc_kernel_cmake tools/tikcpp/ascendc_kernel_cmake aarch64-linux/tikcpp/ascendc_kernel_cmake; do
    if [ -f "${cann}/${candidate}/ascendc.cmake" ]; then
        helper="${cann}/${candidate}"
        break
    fi
done
if [ -z "${helper}" ]; then
    echo "build.sh: no ascendc_kernel_cmake/ascendc.cmake under ${cann};" \
        "set ASCEND_TOOLKIT_HOME to the CANN root" >&2
    exit 1
fi

build="${here}/build"
cmake -S "${here}" -B "${build}" \
    -DASCEND_CANN_PACKAGE_PATH="${cann}" \
    -DSOC_VERSION="${soc}" \
    -DCMAKE_INSTALL_PREFIX="${build}/out" \
    -DCUBE_TILE_M="${CUBE_TILE_M:-16}" \
    -DCUBE_TILE_N="${CUBE_TILE_N:-16}" \
    -DCUBE_TILE_K="${CUBE_TILE_K:-8}" \
    -DCUBE_MMAD_K_DIV="${CUBE_MMAD_K_DIV:-1}" \
    -DCUBE_B_BLOCKS_PER_REPEAT="${CUBE_B_BLOCKS_PER_REPEAT:-1}" \
    -DCUBE_LD_STRIDE_UNIT_BLOCKS="${CUBE_LD_STRIDE_UNIT_BLOCKS:-0}" \
    -DCUBE_INPUT_KIND="${CUBE_INPUT_KIND:-0}"
cmake --build "${build}" -j"$(nproc)"
cmake --install "${build}"

echo "fatbin: ${build}/out/fatbin/cube_matmul/cube_matmul.o"
echo "runner: ${build}/out/bin/svod_cube_native"
echo "inspect: $(command -v msobjdump || echo msobjdump) --list-elf ${build}/out/fatbin/cube_matmul/cube_matmul.o"

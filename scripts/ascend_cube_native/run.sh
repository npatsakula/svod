#!/usr/bin/env bash
# Run the native Ascend C Cube reference after ./build.sh. Arguments go to the
# runner; see ./run.sh -h.
#
#   ./run.sh                                  default suite
#   ./run.sh 256x512x64 256x256x1              explicit shapes
#   CUBE_TILE_K=16 ./build.sh && ./run.sh     rebuilt with another K step
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cann="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-/home/developer/Ascend/cann-9.1.0}}"
runner="${here}/build/out/bin/svod_cube_native"

if [ ! -x "${runner}" ]; then
    echo "run.sh: ${runner} is missing; run ./build.sh first" >&2
    exit 1
fi

export LD_LIBRARY_PATH="${cann}/lib64:${cann}/aarch64-linux/lib64:${LD_LIBRARY_PATH:-}"
mkdir -p "${here}/out"
cd "${here}"
exec "${runner}" -o out "$@"

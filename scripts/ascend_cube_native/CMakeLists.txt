# Native Ascend C Cube reference: one fatbin library built the way Svod builds
# its kernels (runtime/src/ascend/compile.rs), plus a host runner linked
# directly against ACL. No CANN operator library is used.
#
# Configure and build through build.sh, which sets the cache variables below.

cmake_minimum_required(VERSION 3.16.0)

set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_TOOLKIT_HOME}" CACHE PATH "CANN installation path")
set(SOC_VERSION "Ascend910B3" CACHE STRING "Ascend SoC version")
set(RUN_MODE "npu")
set(CMAKE_ASC_ARCHITECTURES "dav-2201")
set(CMAKE_BUILD_TYPE "Release")

set(CUBE_TILE_M 16 CACHE STRING "Output-tile rows per Mmad (multiple of 16)")
set(CUBE_TILE_N 16 CACHE STRING "Output-tile columns per output tile (multiple of 16)")
set(CUBE_TILE_K 8 CACHE STRING "K step per Mmad; local zero padding handles logical tails")
set(CUBE_MMAD_K_DIV 1 CACHE STRING "MmadParams.k = CUBE_TILE_K / this (f32 K unit)")
set(CUBE_B_BLOCKS_PER_REPEAT 1 CACHE STRING "16x8 B blocks per transposing LoadData repeat")
set(CUBE_LD_STRIDE_UNIT_BLOCKS 0 CACHE STRING "LoadData srcStride unit: 0 = 512 B fractals, 1 = 1024 B blocks")
set(CUBE_INPUT_KIND 0 CACHE STRING "Input/output dtype: 0 = f32, 1 = f16, 2 = bf16; accumulation is f32")

if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake")
else()
    message(FATAL_ERROR "CANN ascendc_kernel_cmake is missing under ${ASCEND_CANN_PACKAGE_PATH}")
endif()
list(APPEND CMAKE_MODULE_PATH "${ASCENDC_CMAKE_DIR}/asc_modules")
find_package(ASC REQUIRED)
project(svod_cube_native LANGUAGES ASC CXX)
include(GNUInstallDirs)

# The kernel and the runner must agree on tile sizes, dtype, and Cube knobs.
function(cube_definitions target)
    target_compile_definitions(${target} PRIVATE
        CUBE_TILE_M=${CUBE_TILE_M}
        CUBE_TILE_N=${CUBE_TILE_N}
        CUBE_TILE_K=${CUBE_TILE_K}
        CUBE_MMAD_K_DIV=${CUBE_MMAD_K_DIV}
        CUBE_B_BLOCKS_PER_REPEAT=${CUBE_B_BLOCKS_PER_REPEAT}
        CUBE_LD_STRIDE_UNIT_BLOCKS=${CUBE_LD_STRIDE_UNIT_BLOCKS}
        CUBE_INPUT_KIND=${CUBE_INPUT_KIND}
    )
endfunction()

ascendc_fatbin_library(cube_matmul "${CMAKE_CURRENT_SOURCE_DIR}/cube_matmul.cpp")
target_compile_options(cube_matmul PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CMAKE_ASC_ARCHITECTURES}>
)
cube_definitions(cube_matmul)
install(TARGETS cube_matmul LIBRARY DESTINATION "fatbin/cube_matmul")

# Public ACL headers and libacl_rt.so; CANN exposes them at the package root or
# under its aarch64-linux prefix.
if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/include/acl/acl.h")
    set(ASCEND_INCLUDE_DIR "${ASCEND_CANN_PACKAGE_PATH}/include")
else()
    set(ASCEND_INCLUDE_DIR "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include")
endif()
if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/lib64/libacl_rt.so")
    set(ASCEND_LIB_DIR "${ASCEND_CANN_PACKAGE_PATH}/lib64")
else()
    set(ASCEND_LIB_DIR "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64")
endif()

add_executable(svod_cube_native main.cpp)
target_compile_options(svod_cube_native PRIVATE -O2 -std=c++17 -Wall)
cube_definitions(svod_cube_native)
target_include_directories(svod_cube_native PRIVATE "${ASCEND_INCLUDE_DIR}")
target_link_libraries(svod_cube_native PRIVATE "${ASCEND_LIB_DIR}/libacl_rt.so")
set_target_properties(svod_cube_native PROPERTIES INSTALL_RPATH "${ASCEND_LIB_DIR}")
install(TARGETS svod_cube_native RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

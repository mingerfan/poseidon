cmake_minimum_required(VERSION 3.26)
project(poseidon_s2c_plan_runner LANGUAGES CXX)

set(POSEIDON_BUILD_ROOT "" CACHE PATH "Isolated gpu-api build and source root")
set(poseidon_source "${POSEIDON_BUILD_ROOT}/poseidon")
set(poseidon_build "${POSEIDON_BUILD_ROOT}/build")
set(runtime_source "${POSEIDON_BUILD_ROOT}/ckks-runtime")
find_package(CUDAToolkit REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_library(cuda_device_runtime cudadevrt HINTS "${CUDAToolkit_LIBRARY_DIR}" REQUIRED)
find_library(gmp_library gmp REQUIRED)
find_library(gmpxx_library gmpxx REQUIRED)

function(import_archive target filename)
    add_library(${target} STATIC IMPORTED)
    set_target_properties(${target} PROPERTIES IMPORTED_LOCATION "${poseidon_build}/${filename}")
endfunction()

import_archive(poseidon_runtime_gpu_api libposeidon_runtime_gpu_api.a)
import_archive(ckks_runtime::core libruntime_core.a)
import_archive(ckks_runtime::plan_json libruntime_plan_json.a)
import_archive(poseidon_s2c_boot libposeidon_s2c_boot.a)
import_archive(poseidon_gpu libposeidon_gpu.a)
add_library(poseidon_shared SHARED IMPORTED)
set_target_properties(poseidon_shared PROPERTIES
    IMPORTED_LOCATION "${poseidon_build}/libposeidon_shared.so")

add_executable(poseidon_s2c_plan_runner poseidon_s2c_plan_runner.cpp)
target_compile_features(poseidon_s2c_plan_runner PRIVATE cxx_std_20)
target_include_directories(poseidon_s2c_plan_runner PRIVATE
    "${poseidon_build}"
    "${poseidon_source}/src"
    "${poseidon_source}/third_party/rmm/include"
    "${poseidon_source}/third_party/cccl/thrust"
    "${poseidon_source}/third_party/cccl/libcudacxx/include"
    "${poseidon_source}/third_party/cccl/cub"
    "${poseidon_source}/third_party/nvtx/c/include"
    "${runtime_source}"
    "${runtime_source}/third_party")
target_compile_definitions(poseidon_s2c_plan_runner PRIVATE
    LIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE
    THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA
    THRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP
    THRUST_DISABLE_ABI_NAMESPACE
    THRUST_IGNORE_ABI_NAMESPACE_ERROR)
target_link_libraries(poseidon_s2c_plan_runner PRIVATE
    poseidon_runtime_gpu_api ckks_runtime::plan_json ckks_runtime::core
    poseidon_s2c_boot poseidon_gpu poseidon_shared
    CUDA::cufft CUDA::cudart "${cuda_device_runtime}"
    fmt::fmt-header-only spdlog::spdlog OpenMP::OpenMP_CXX Threads::Threads
    "${gmpxx_library}" "${gmp_library}" "${CMAKE_DL_LIBS}")

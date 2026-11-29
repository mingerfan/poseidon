cmake_minimum_required(VERSION 3.26.4)
if(NOT TARGET poseidon::gpu)
    message(FATAL_ERROR "Add bench/dsl/llama from root CMakeLists.txt after poseidon::gpu")
endif()
if(NOT TARGET ckks_runtime_core)
    message(FATAL_ERROR "bench/dsl/llama requires POSEIDON_BUILD_CKKS_RUNTIME_API=ON")
endif()
find_package(OpenMP REQUIRED)

set(LLAMA_MANUAL_DIR "${CMAKE_SOURCE_DIR}/bench/manual/llama")

add_executable(llama31_dsl_runner
    llama_dsl_runner.cpp
    ${LLAMA_MANUAL_DIR}/support/checkpoint.cpp
    ${LLAMA_MANUAL_DIR}/fast_linear_gpu.cu
)
target_compile_features(llama31_dsl_runner PRIVATE cxx_std_20)
target_include_directories(llama31_dsl_runner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LLAMA_MANUAL_DIR}
    ${LLAMA_MANUAL_DIR}/support/include
    ${POSEIDON_CKKS_RUNTIME_SOURCE_DIR}
    ${POSEIDON_CKKS_RUNTIME_SOURCE_DIR}/third_party
)
target_link_libraries(llama31_dsl_runner PRIVATE
    poseidon::gpu
    ckks_runtime_plan_json
    OpenMP::OpenMP_CXX
    ${CMAKE_DL_LIBS}
)

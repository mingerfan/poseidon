find_package(CUDAToolkit REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
find_path(RESNET20_MANUAL_JSON_INCLUDE_DIR nlohmann/json.hpp
    HINTS "${POSEIDON_CKKS_RUNTIME_SOURCE_DIR}/third_party" REQUIRED)

set(vendor "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
set(backend_include "${CMAKE_CURRENT_BINARY_DIR}/include")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${vendor}/upstream-be4bc9f5.tar.gz" "${vendor}/local.patch" "${vendor}/native.patch"
    "${CMAKE_CURRENT_SOURCE_DIR}/prepare_backend.py")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/prepare_backend.py"
    "${vendor}" "${backend_include}" RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Could not prepare the manual ResNet-20 native GPU backend")
endif()
set(gpu "${backend_include}/poseidon/gpu")
file(GLOB backend_sources "${gpu}/*.cpp" "${gpu}/*.cu" "${gpu}/kernels/*.cu")
add_library(poseidon_resnet20_manual_gpu STATIC ${backend_sources})
target_include_directories(poseidon_resnet20_manual_gpu BEFORE PUBLIC "${backend_include}")
target_include_directories(poseidon_resnet20_manual_gpu PRIVATE "${vendor}")
target_link_libraries(poseidon_resnet20_manual_gpu PUBLIC poseidon_shared CUDA::cudart rmm::rmm)
target_compile_features(poseidon_resnet20_manual_gpu PUBLIC cxx_std_17)
target_compile_options(poseidon_resnet20_manual_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

set(shared_app "${POSEIDON_INCLUDES_DIR}/bench/resnet20_s2c_first")
add_executable(poseidon_resnet20_manual main.cpp src/gpu_activity_timing.cpp
    "${shared_app}/plain_resnet20_reference.cpp" "${shared_app}/support/resnet20_weights.cpp")
target_include_directories(poseidon_resnet20_manual BEFORE PRIVATE "${backend_include}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${vendor}" "${shared_app}/support"
    "${RESNET20_MANUAL_JSON_INCLUDE_DIR}")
target_compile_definitions(poseidon_resnet20_manual PRIVATE
    POSEIDON_GPU_RESNET20_SOURCE_DIR="${shared_app}/support"
    RESNET20_MANUAL_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/relu_precision_fixture_q43.txt")
target_link_libraries(poseidon_resnet20_manual PRIVATE poseidon_resnet20_manual_gpu
    CUDA::cupti Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(poseidon_resnet20_manual PRIVATE -O1 -ffunction-sections -fdata-sections)
target_link_options(poseidon_resnet20_manual PRIVATE -Wl,--gc-sections)
set_target_properties(poseidon_resnet20_manual PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

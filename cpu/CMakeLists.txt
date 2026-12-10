# CPU homomorphic-encryption library (poseidon_shared).
# Sources are collected by src/poseidon/CMakeLists.txt and its subdirectories.
add_subdirectory(src/poseidon)

add_library(poseidon_shared SHARED ${POSEIDON_SOURCE_FILES})
# The module's own src/ directory is the include root for the poseidon/ headers.
target_include_directories(poseidon_shared PUBLIC ${POSEIDON_INCLUDES_DIR}/cpu/src)
target_link_libraries(poseidon_shared PUBLIC GMP::gmpxx)
if(POSEIDON_USE_HARDWARE)
    target_link_libraries(poseidon_shared PUBLIC poseidon_hardware)
endif()

if(POSEIDON_USE_MSGSL)
    if(POSEIDON_BUILD_DEPS)
        target_include_directories(poseidon_shared PUBLIC $<BUILD_INTERFACE:${msgsl_SOURCE_DIR}/include>)
    else()
        target_link_libraries(poseidon_shared PUBLIC Microsoft.GSL::GSL)
    endif()
endif()

if(POSEIDON_USE_ZLIB)
    target_link_libraries(poseidon_shared PRIVATE ${zlib})
    target_include_directories(poseidon_shared PRIVATE $<BUILD_INTERFACE:${zlib_SOURCE_DIR}>)
    target_include_directories(poseidon_shared PRIVATE $<BUILD_INTERFACE:$<TARGET_PROPERTY:${zlib},BINARY_DIR>>)
endif()

if(POSEIDON_USE_ZSTD)
    target_include_directories(poseidon_shared PRIVATE $<BUILD_INTERFACE:${zstd_SOURCE_DIR}/lib>)
    target_include_directories(poseidon_shared PRIVATE $<BUILD_INTERFACE:${zstd_SOURCE_DIR}/lib/common>)
    target_link_libraries(poseidon_shared PRIVATE ${zstd_static})
endif()

if(POSEIDON_BUILD_DEPS)
    # MSGSL
    if(POSEIDON_USE_MSGSL)
        install(
            DIRECTORY ${msgsl_SOURCE_DIR}/include/gsl
            DESTINATION ${POSEIDON_INCLUDES_INSTALL_DIR})
    endif()
endif()

if(POSEIDON_USE_INTEL_HEXL)
    target_link_libraries(poseidon_shared PRIVATE HEXL::hexl)
    target_compile_options(poseidon_shared PRIVATE $<TARGET_PROPERTY:HEXL::hexl,INTERFACE_COMPILE_OPTIONS>)
    get_target_property(HEXL_INTERFACE_LINK_OPTIONS HEXL::hexl INTERFACE_LINK_OPTIONS)
    if (NOT "${HEXL_INTERFACE_LINK_OPTIONS}" STREQUAL "HEXL_INTERFACE_LINK_OPTIONS-NOTFOUND")
        target_link_libraries(poseidon_shared INTERFACE ${HEXL_INTERFACE_LINK_OPTIONS})
    endif()

    # Install shared HEXL library to installation directory
    install(DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}
            DESTINATION ${CMAKE_INSTALL_PREFIX}/${CMAKE_LIBRARY_PREFIX}
            FILES_MATCHING PATTERN "*hexl*"
    )
endif()

if(POSEIDON_USE_OPENMP)
    target_link_libraries(poseidon_shared PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(poseidon_shared PRIVATE POSEIDON_USE_OPENMP)
endif()

if(POSEIDON_USE_SPDLOG)
    if(POSEIDON_BUILD_DEPS)
        target_include_directories(poseidon_shared PUBLIC $<BUILD_INTERFACE:${spdlog_SOURCE_DIR}/include>)
    else()
        target_link_libraries(poseidon_shared PUBLIC spdlog::spdlog)
    endif()
endif()

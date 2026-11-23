cmake_minimum_required(VERSION 3.21)
project(ModernSearchEngine LANGUAGES CXX)

# A plain single-configuration CMake build must not silently benchmark an
# unoptimized binary. Respect any build type the caller explicitly supplied.
# Multi-configuration generators (Visual Studio, Xcode, Ninja Multi-Config)
# choose their configuration with `cmake --build ... --config Release`.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Debug, Release, RelWithDebInfo, MinSizeRel)" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
    message(STATUS "CMAKE_BUILD_TYPE was not specified; defaulting to Release")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ENABLE_CUDA "Build CUDA backend when nvcc is available" ON)
option(ENABLE_NATIVE_SIMD "Enable architecture-native CPU SIMD instructions" ON)
option(ENABLE_GPU_PQ_WORKSPACE "Pack residual cosine scratch buffers in one request allocation" ON)
option(ENABLE_GPU_FLAT_RESIDENCY "Keep validated Flat FP16 rows on the active CUDA context" ON)
option(MSE_ENABLE_CUDA_FAULT_TESTS "Build CUDA failure injection and safety tests" OFF)
include(CTest)

# Make build settings available to the benchmark output so measurements can be
# tied to a concrete compiler/build configuration. This does not affect CUDA
# source files or remove/disable the CUDA implementation.
if(ENABLE_NATIVE_SIMD)
    set(MSE_ENABLE_NATIVE_SIMD_INT 1)
else()
    set(MSE_ENABLE_NATIVE_SIMD_INT 0)
endif()
if(ENABLE_CUDA)
    set(MSE_ENABLE_CUDA_INT 1)
else()
    set(MSE_ENABLE_CUDA_INT 0)
endif()
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_info.hpp.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/mse_build_info.hpp"
    @ONLY
)


find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(CURLPC IMPORTED_TARGET libcurl)
endif()
if(NOT TARGET PkgConfig::CURLPC)
    find_package(CURL REQUIRED)
endif()

set(CORE_SOURCES
    src/text/text_processor.cpp
    src/lexical/bm25.cpp
    src/ranking/page_rank.cpp
    src/ranking/dynamic_fusion.cpp
    src/vector/vector_repository.cpp
    src/vector/kmeans.cpp
    src/vector/product_quantizer.cpp
    src/vector/flat_index.cpp
    src/vector/hnsw_index.cpp
    src/vector/ivf_index.cpp
    src/vector/flat_pq_index.cpp
    src/vector/ivf_pq_index.cpp
    src/vector/scalar_quantizer.cpp
    src/vector/ann_manager.cpp
    src/embedding/embedding_client.cpp
    src/embedding/embedding_pipeline.cpp
    src/crawler/http_client.cpp
    src/crawler/html_parser.cpp
    src/crawler/robots.cpp
    src/crawler/crawler.cpp
    src/search_engine.cpp
)

add_library(mse_core STATIC ${CORE_SOURCES})
target_include_directories(mse_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(TARGET PkgConfig::CURLPC)
    target_link_libraries(mse_core PUBLIC Threads::Threads PkgConfig::CURLPC)
else()
    target_link_libraries(mse_core PUBLIC Threads::Threads CURL::libcurl)
endif()
if(NOT MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    target_compile_options(mse_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(ENABLE_NATIVE_SIMD)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set(MSE_NATIVE_SIMD_OPTION -march=native)
    elseif(MSVC)
        set(MSE_NATIVE_SIMD_OPTION /arch:AVX2)
    endif()
endif()

target_compile_options(mse_core PRIVATE ${MSE_NATIVE_SIMD_OPTION})

include(CheckLanguage)
if(ENABLE_CUDA)
    check_language(CUDA)
endif()

if(ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(mse_cuda STATIC src/gpu/cuda_backend.cu)
    set_target_properties(mse_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_include_directories(mse_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(mse_cuda PUBLIC CUDA::cudart)
    target_compile_definitions(mse_cuda PUBLIC MSE_HAS_CUDA=1)

    if(ENABLE_GPU_PQ_WORKSPACE)
        target_compile_definitions(mse_cuda PRIVATE MSE_GPU_PQ_WORKSPACE)
    endif()

    if(ENABLE_GPU_FLAT_RESIDENCY AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.0)
        target_compile_definitions(mse_cuda PUBLIC MSE_GPU_FLAT_RESIDENCY)
        target_link_libraries(mse_cuda PUBLIC CUDA::cuda_driver)
    endif()
    if(MSE_ENABLE_CUDA_FAULT_TESTS)
        target_sources(mse_cuda PRIVATE tests/gpu/fault_hooks.cpp)
        target_include_directories(mse_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu)
        target_compile_definitions(mse_cuda PRIVATE MSE_CUDA_FAULT_TESTS)
        target_compile_options(mse_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>")
    endif()
else()
    if(ENABLE_CUDA)
        message(STATUS "CUDA compiler unavailable; building the CPU fallback backend")
    endif()
    add_library(mse_cuda STATIC src/gpu/cuda_stub.cpp)
    target_include_directories(mse_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()

if(MSE_ENABLE_CUDA_FAULT_TESTS AND (NOT BUILD_TESTING OR NOT ENABLE_CUDA OR NOT CMAKE_CUDA_COMPILER))
    message(FATAL_ERROR "MSE_ENABLE_CUDA_FAULT_TESTS requires BUILD_TESTING and the native CUDA backend")
endif()

target_link_libraries(mse_core PUBLIC mse_cuda OpenSSL::Crypto)
if(WIN32)
    target_link_libraries(mse_core PUBLIC ws2_32)
endif()

add_executable(search_engine main.cpp)
target_link_libraries(search_engine PRIVATE mse_core)

add_executable(ann_benchmark benchmarks/ann_benchmark.cpp)
add_executable(cpu_tune benchmarks/cpu_tune.cpp)
target_link_libraries(cpu_tune PRIVATE mse_core)
target_link_libraries(ann_benchmark PRIVATE mse_core)
target_include_directories(ann_benchmark PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
# $<CONFIG> reports the configuration actually compiled, including for
# multi-configuration generators where CMAKE_BUILD_TYPE is intentionally empty.
target_compile_definitions(ann_benchmark PRIVATE MSE_CMAKE_BUILD_CONFIG=\"$<CONFIG>\")

# Integration adapter only; core and benchmark compilation remain unchanged.
add_executable(search_worker backend/search_worker.cpp)
target_link_libraries(search_worker PRIVATE mse_core)

if(BUILD_TESTING)
    foreach(test IN ITEMS smoke_test atomic_insert cpu_regression reload_readers
                          security_regression embedding_pipeline_lifecycle)
        add_executable(${test} tests/${test}.cpp)
        target_link_libraries(${test} PRIVATE mse_core)
        add_test(NAME ${test} COMMAND ${test})
    endforeach()

    # Run the numeric references using the same ISA selection as the library.
    target_compile_options(cpu_regression PRIVATE ${MSE_NATIVE_SIMD_OPTION})
    set_tests_properties(atomic_insert PROPERTIES TIMEOUT 120)
    set_tests_properties(reload_readers embedding_pipeline_lifecycle PROPERTIES TIMEOUT 60)

    add_executable(storage_probe tests/storage_probe.cpp)
    target_link_libraries(storage_probe PRIVATE mse_core)
    add_test(NAME storage_regression COMMAND storage_probe regression)

    if(ENABLE_CUDA AND CMAKE_CUDA_COMPILER AND ENABLE_GPU_FLAT_RESIDENCY AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.0)
        add_executable(cuda_lifetime tests/gpu/cuda_lifetime.cpp)
        target_link_libraries(cuda_lifetime PRIVATE mse_core)
        add_test(NAME cuda_lifetime COMMAND cuda_lifetime "${CMAKE_CURRENT_BINARY_DIR}/cuda-lifetime.fp16")
        add_test(NAME cuda_reset COMMAND cuda_lifetime "${CMAKE_CURRENT_BINARY_DIR}/cuda-reset.fp16" --reset)
        set_tests_properties(cuda_lifetime cuda_reset PROPERTIES RESOURCE_LOCK cuda_device SKIP_RETURN_CODE 77 TIMEOUT 120)
    endif()

    if(MSE_ENABLE_CUDA_FAULT_TESTS)
        add_executable(cuda_safety tests/gpu/cuda_safety.cpp)
        target_link_libraries(cuda_safety PRIVATE mse_core)
        add_test(NAME cuda_input_validation COMMAND cuda_safety --validation)
        add_test(NAME cuda_fault_recovery COMMAND cuda_safety --gpu)
        add_test(NAME cuda_hidden_device COMMAND cuda_safety --no-device)
        set_tests_properties(cuda_hidden_device PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")
        set_tests_properties(cuda_input_validation cuda_fault_recovery cuda_hidden_device PROPERTIES
                             RESOURCE_LOCK cuda_device SKIP_RETURN_CODE 77 TIMEOUT 120)
    endif()
endif()

cmake_minimum_required(VERSION 3.20)
project(pllm_openfhe_refresh LANGUAGES CXX)

find_package(OpenFHE 1.6.1 EXACT CONFIG REQUIRED)
if(NOT OpenFHE_STATIC OR NOT OpenFHE_NATIVE_SIZE EQUAL 64)
    message(FATAL_ERROR "Use a static, 64-bit OpenFHE profile")
endif()

option(PLLM_OPENFHE_Q54_DELAYED_ATTENTION "Enable the private generated Q54 Mode 8 probe" OFF)
option(PLLM_OPENFHE_Q54_K4_PRE64 "Enable the private generated Q54 K4 PRE64 probe" OFF)
option(PLLM_OPENFHE_Q54_K4_OPENMP "Compare K4 PRE64 evaluator thread counts" OFF)

add_library(pllm_openfhe_profile INTERFACE)
target_compile_features(pllm_openfhe_profile INTERFACE cxx_std_17)
target_include_directories(pllm_openfhe_profile SYSTEM INTERFACE
    "${OpenFHE_INCLUDE}"
    "${OpenFHE_INCLUDE}/core"
    "${OpenFHE_INCLUDE}/pke"
    "${OpenFHE_INCLUDE}/binfhe")
target_link_libraries(pllm_openfhe_profile INTERFACE OPENFHEpke_static OPENFHEbinfhe_static OPENFHEcore_static)

add_library(pllm_openfhe_probe STATIC eval_key_ingress.cpp provider_probe.cpp)
target_link_libraries(pllm_openfhe_probe PRIVATE pllm_openfhe_profile)
if(PLLM_OPENFHE_Q54_K4_OPENMP)
    if(NOT PLLM_OPENFHE_Q54_K4_PRE64 OR PLLM_OPENFHE_Q54_DELAYED_ATTENTION OR
       NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR NOT OpenFHE_OPENMP OR OpenFHE_REDUCEDNOISE)
        message(FATAL_ERROR "K4 OpenMP requires K4 PRE64 alone with macOS, OpenMP and unreduced noise")
    endif()
    target_compile_definitions(pllm_openfhe_probe PRIVATE PLLM_OPENFHE_Q54_K4_OPENMP)
elseif(PLLM_OPENFHE_Q54_DELAYED_ATTENTION OR PLLM_OPENFHE_Q54_K4_PRE64)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR OpenFHE_OPENMP OR OpenFHE_REDUCEDNOISE)
        message(FATAL_ERROR "Private generated Q54 delayed roles require macOS and serial, unreduced-noise OpenFHE")
    endif()
endif()
if(PLLM_OPENFHE_Q54_DELAYED_ATTENTION)
    target_compile_definitions(pllm_openfhe_probe PRIVATE PLLM_OPENFHE_Q54_DELAYED_ATTENTION)
endif()
if(PLLM_OPENFHE_Q54_K4_PRE64)
    target_compile_definitions(pllm_openfhe_probe PRIVATE PLLM_OPENFHE_Q54_K4_PRE64)
endif()
add_executable(pllm_openfhe_pipe_admission_test EXCLUDE_FROM_ALL pipe_admission_test.cpp)
target_compile_features(pllm_openfhe_pipe_admission_test PRIVATE cxx_std_17)
if(OpenFHE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_compile_definitions(pllm_openfhe_probe PRIVATE PARALLEL)
    target_link_libraries(pllm_openfhe_probe PRIVATE OpenMP::OpenMP_CXX)
endif()

option(PLLM_OPENFHE_Q54_CHECKS "Build standalone generated benchmark fixtures" OFF)
if(PLLM_OPENFHE_Q54_CHECKS)
    include(q54_checks.cmake)
endif()

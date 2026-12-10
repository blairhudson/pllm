cmake_minimum_required(VERSION 3.20)
project(pllm_openfhe_rosetta LANGUAGES CXX)

find_package(OpenFHE 1.6.1 EXACT CONFIG REQUIRED)
if(NOT OpenFHE_STATIC OR NOT OpenFHE_NATIVE_SIZE EQUAL 64 OR OpenFHE_OPENMP)
    message(FATAL_ERROR "Use the static, serial, 64-bit OpenFHE profile")
endif()

add_executable(pllm_openfhe_rosetta denominator_probe.cpp)
add_executable(pllm_openfhe_row_parity lwe_row_parity.cpp)
add_executable(pllm_openfhe_sampler_table EXCLUDE_FROM_ALL sampler_table.cpp)
add_executable(pllm_openfhe_encoder EXCLUDE_FROM_ALL ckks_public_encoder.cpp)
add_executable(pllm_openfhe_intermediate EXCLUDE_FROM_ALL ckks_intermediate.cpp)
add_executable(pllm_openfhe_explicit_stc EXCLUDE_FROM_ALL ckks_explicit_stc.cpp)
foreach(probe IN ITEMS pllm_openfhe_rosetta pllm_openfhe_row_parity pllm_openfhe_sampler_table
                       pllm_openfhe_encoder pllm_openfhe_intermediate pllm_openfhe_explicit_stc)
    target_compile_features(${probe} PRIVATE cxx_std_17)
    target_include_directories(${probe} SYSTEM PRIVATE
        "${OpenFHE_INCLUDE}"
        "${OpenFHE_INCLUDE}/core"
        "${OpenFHE_INCLUDE}/pke"
        "${OpenFHE_INCLUDE}/binfhe")
    target_link_libraries(${probe} PRIVATE OPENFHEpke_static OPENFHEbinfhe_static OPENFHEcore_static)
endforeach()

cmake_minimum_required(VERSION 3.20)
project(pllm_openfhe_rosetta LANGUAGES CXX)

find_package(OpenFHE 1.6.1 EXACT CONFIG REQUIRED)
if(NOT OpenFHE_STATIC OR NOT OpenFHE_NATIVE_SIZE EQUAL 64 OR OpenFHE_OPENMP)
    message(FATAL_ERROR "Use the static, serial, 64-bit OpenFHE profile")
endif()

add_executable(pllm_openfhe_rosetta denominator_probe.cpp)
target_compile_features(pllm_openfhe_rosetta PRIVATE cxx_std_17)
target_include_directories(pllm_openfhe_rosetta SYSTEM PRIVATE
    "${OpenFHE_INCLUDE}"
    "${OpenFHE_INCLUDE}/core"
    "${OpenFHE_INCLUDE}/pke"
    "${OpenFHE_INCLUDE}/binfhe")
target_link_libraries(pllm_openfhe_rosetta PRIVATE OPENFHEpke_static OPENFHEbinfhe_static OPENFHEcore_static)

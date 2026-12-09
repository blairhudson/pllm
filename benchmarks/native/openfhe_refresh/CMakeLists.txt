cmake_minimum_required(VERSION 3.20)
project(pllm_openfhe_refresh LANGUAGES CXX)

find_package(OpenFHE 1.6.1 EXACT CONFIG REQUIRED)
if(NOT OpenFHE_STATIC OR OpenFHE_OPENMP OR NOT OpenFHE_NATIVE_SIZE EQUAL 64)
    message(FATAL_ERROR "Use the static, single-threaded, 64-bit OpenFHE profile")
endif()

add_library(pllm_openfhe_probe STATIC eval_key_ingress.cpp provider_probe.cpp)
target_compile_features(pllm_openfhe_probe PRIVATE cxx_std_17)
target_include_directories(pllm_openfhe_probe SYSTEM PRIVATE
    "${OpenFHE_INCLUDE}"
    "${OpenFHE_INCLUDE}/core"
    "${OpenFHE_INCLUDE}/pke"
    "${OpenFHE_INCLUDE}/binfhe")
target_link_libraries(pllm_openfhe_probe PRIVATE ${OpenFHE_STATIC_LIBRARIES})

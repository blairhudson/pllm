if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR OpenFHE_OPENMP OR OpenFHE_REDUCEDNOISE)
    message(FATAL_ERROR "Q54 checks require macOS and serial, unreduced-noise OpenFHE")
endif()

# Each tool compiles its own ingress with the same private test definitions.
function(q54_check name source)
    add_executable(${name} EXCLUDE_FROM_ALL ${source} eval_key_ingress.cpp)
    target_link_libraries(${name} PRIVATE pllm_openfhe_profile)
    target_compile_definitions(${name} PRIVATE ${ARGN})
    set_target_properties(${name} PROPERTIES CXX_STANDARD 17 CXX_EXTENSIONS OFF)
endfunction()

q54_check(q54-parser q54_parser_test.cpp PLLM_OPENFHE_Q54_REPLY_TEST)
q54_check(q54-parser-allocations q54_parser_test.cpp PLLM_OPENFHE_Q54_REPLY_TEST PLLM_OPENFHE_Q54_ALLOCATIONS)
target_sources(q54-parser-allocations PRIVATE q54_parser_allocations.cpp)
q54_check(q54-custody q54_custody_test.cpp PLLM_OPENFHE_Q54_CUSTODY_TEST)
# Separate opt-in local experiment: unlike the parser fixtures this generates keys.
q54_check(q54-precision q54_precision.cpp)
add_custom_target(q54-checks DEPENDS q54-parser q54-parser-allocations q54-custody)

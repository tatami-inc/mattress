cmake_minimum_required(VERSION 3.24)

project(
    mattress
    VERSION 1.0.0
    DESCRIPTION "Building the mattress shared library"
    LANGUAGES CXX
)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_lib_mattress
    lib/tatami_utils.cpp
    lib/tatami_multiply.cpp
    lib/tatami_stats.cpp
    lib/tatami_extract.cpp
    lib/dense_matrix.cpp
    lib/compressed_sparse_matrix.cpp
    lib/fragmented_sparse_matrix.cpp
    lib/delayed_binary_isometric_operation.cpp
    lib/delayed_bind.cpp
    lib/delayed_subset.cpp
    lib/delayed_transpose.cpp
    lib/delayed_unary_isometric_operation_simple.cpp
    lib/delayed_unary_isometric_operation_with_args.cpp
    lib/unknown_matrix.cpp
    lib/init.cpp
)

target_include_directories(_lib_mattress PRIVATE "src/mattress/include")

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import assorthead; print(assorthead.includes())"
    OUTPUT_VARIABLE ASSORTHEAD_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
target_include_directories(_lib_mattress PRIVATE ${ASSORTHEAD_INCLUDE_DIR})

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(_lib_mattress PRIVATE -Wall -Wpedantic -Wextra)
endif()

option(FORCE_COPY "Force copy in tatami::fetch" OFF)
if(FORCE_COPY)
    target_compile_definitions(_lib_mattress PRIVATE TATAMI_DEBUG_FORCE_COPY=1)
endif()

set_property(TARGET _lib_mattress PROPERTY CXX_STANDARD 17)
install(TARGETS _lib_mattress LIBRARY DESTINATION ${SKBUILD_PROJECT_NAME})

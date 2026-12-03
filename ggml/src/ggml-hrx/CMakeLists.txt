find_package(hrx CONFIG REQUIRED)
find_package(loomc CONFIG REQUIRED)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(GGML_HRX_KERNELS_CPP "${CMAKE_CURRENT_BINARY_DIR}/ggml-hrx-kernels.cpp")

file(GLOB_RECURSE GGML_HRX_KERNEL_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.loom")

add_custom_command(
    OUTPUT "${GGML_HRX_KERNELS_CPP}" "${CMAKE_CURRENT_BINARY_DIR}/ggml-hrx-ops.h" "${CMAKE_CURRENT_BINARY_DIR}/hrx-kernels.md"
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/generate-kernels.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels.json" "${CMAKE_CURRENT_BINARY_DIR}"
    DEPENDS ${GGML_HRX_KERNEL_FILES} generate-kernels.py kernels.json
    COMMENT "Generating HRX kernel registry and inventory"
    VERBATIM
)

file(GLOB GGML_HRX_SOURCES CONFIGURE_DEPENDS "*.cpp" "ops/*.cpp")
file(GLOB GGML_HRX_HEADERS CONFIGURE_DEPENDS "*.h")

ggml_add_backend_library(ggml-hrx
    ${GGML_HRX_HEADERS}
    ${GGML_HRX_SOURCES}
    "${GGML_HRX_KERNELS_CPP}"
    ../../include/ggml-hrx.h
)

target_link_libraries(ggml-hrx PRIVATE hrx::hrx loomc::loomc)
target_include_directories(ggml-hrx PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx PRIVATE cxx_std_17)

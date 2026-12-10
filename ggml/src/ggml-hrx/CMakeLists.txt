include(hrx.cmake)

include(loomb.cmake)

file(GLOB GGML_HRX_SOURCES CONFIGURE_DEPENDS "*.cpp" "ops/*.cpp")
file(GLOB GGML_HRX_HEADERS CONFIGURE_DEPENDS "*.h")

ggml_add_backend_library(ggml-hrx
    ${GGML_HRX_HEADERS}
    ${GGML_HRX_SOURCES}
    "${GGML_HRX_KERNELS_H}"
    ../../include/ggml-hrx.h
)

target_link_libraries(ggml-hrx PRIVATE libhrx_src_libhrx_hrx_static loom::binding::c::loomc loom::binding::c::target::amdgpu)
target_include_directories(ggml-hrx PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx PRIVATE cxx_std_17)

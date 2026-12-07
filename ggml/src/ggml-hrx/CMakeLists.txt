find_package(hrx CONFIG REQUIRED)
find_package(loomc CONFIG REQUIRED)

find_program(GGML_HRX_LOOM_LINK loom-link HINTS "${loomc_DIR}/../../../bin"
    DOC "Loom linker from the HRX SDK")
if(NOT GGML_HRX_LOOM_LINK)
    message(FATAL_ERROR "ggml-hrx: loom-link was not found. Install it with the HRX SDK or set GGML_HRX_LOOM_LINK.")
endif()

file(GLOB_RECURSE GGML_HRX_KERNEL_FILES CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "kernels/*.loom")
# Preserve the entry-before-library order used to compile the kernels.
set(GGML_HRX_KERNEL_LIBS ${GGML_HRX_KERNEL_FILES})
list(FILTER GGML_HRX_KERNEL_LIBS INCLUDE REGEX "/(lib|motifs)/")
list(REMOVE_ITEM GGML_HRX_KERNEL_FILES ${GGML_HRX_KERNEL_LIBS})
list(APPEND GGML_HRX_KERNEL_FILES ${GGML_HRX_KERNEL_LIBS})

set(GGML_HRX_KERNELS_BC "${CMAKE_CURRENT_BINARY_DIR}/kernels.loomb")
set(GGML_HRX_KERNELS_H  "${CMAKE_CURRENT_BINARY_DIR}/kernels.generated.h")
add_custom_command(
    OUTPUT "${GGML_HRX_KERNELS_H}"
    BYPRODUCTS "${GGML_HRX_KERNELS_BC}"
    COMMAND "${GGML_HRX_LOOM_LINK}" --mode=merge --strip-check --to=bc "--output=${GGML_HRX_KERNELS_BC}" ${GGML_HRX_KERNEL_FILES}
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${GGML_HRX_KERNELS_BC}" "-DOUTPUT=${GGML_HRX_KERNELS_H}" -P "${CMAKE_CURRENT_SOURCE_DIR}/embed-kernels.cmake"
    DEPENDS ${GGML_HRX_KERNEL_FILES} "${GGML_HRX_LOOM_LINK}" "${CMAKE_CURRENT_SOURCE_DIR}/embed-kernels.cmake"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Merging and embedding HRX Loom kernels"
    VERBATIM
)

file(GLOB GGML_HRX_SOURCES CONFIGURE_DEPENDS "*.cpp" "ops/*.cpp")
file(GLOB GGML_HRX_HEADERS CONFIGURE_DEPENDS "*.h")

ggml_add_backend_library(ggml-hrx
    ${GGML_HRX_HEADERS}
    ${GGML_HRX_SOURCES}
    "${GGML_HRX_KERNELS_H}"
    ../../include/ggml-hrx.h
)

target_link_libraries(ggml-hrx PRIVATE hrx::hrx loomc::loomc)
target_include_directories(ggml-hrx PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx PRIVATE cxx_std_17)

#pragma once

#include "kernels.generated.h"

// The kernels of the backend. The ops pass them to ggml_hrx_get_kernel.
//
// The device JIT indexes the bytecode files and its device targets together.
// kernels.generated.h provides the file bytes and the name of each export.
// The kernel name is the file name and the function name, without the ggml_ prefix and without a repeated file name.
// Example: ggml_mul_mat_tiled in mul_mat.loom has the name mul_mat_tiled. ggml_cpy_f32_stream in cpy_f32.loom has the name cpy_f32_stream.
// The build fails if two kernels have the same name.

namespace ggml_hrx_kernels {

// copy/cpy_f32.loom
inline constexpr const char * cpy_f32 = ggml_hrx_symbol_cpy_f32;

// copy/cpy_f32.loom
inline constexpr const char * cpy_f32_stream = ggml_hrx_symbol_cpy_f32_stream;

// rows/set_rows_f32.loom
inline constexpr const char * set_rows_f32 = ggml_hrx_symbol_set_rows_f32;

// matmul/mul_mat.loom
inline constexpr const char * mul_mat_vec_xs = ggml_hrx_symbol_mul_mat_vec_xs;

// matmul/mul_mat.loom
inline constexpr const char * mul_mat_tiled = ggml_hrx_symbol_mul_mat_tiled;

// matmul/mul_mat_wmma.loom
inline constexpr const char * mul_mat_wmma = ggml_hrx_symbol_mul_mat_wmma;

} // namespace ggml_hrx_kernels

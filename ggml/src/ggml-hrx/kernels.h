#pragma once

// Export names in the embedded Loom module.
inline constexpr char ggml_hrx_kernel_cpy_f32[]        = "ggml_cpy_f32";
inline constexpr char ggml_hrx_kernel_cpy_f32_stream[] = "ggml_cpy_f32_stream";
inline constexpr char ggml_hrx_kernel_set_rows_f32[]   = "ggml_set_rows_f32";
inline constexpr char ggml_hrx_kernel_mul_mat_vec_xs[] = "ggml_mul_mat_vec_xs";
inline constexpr char ggml_hrx_kernel_mul_mat_tiled[]  = "ggml_mul_mat_tiled";
inline constexpr char ggml_hrx_kernel_mul_mat_wmma[]   = "ggml_mul_mat_wmma";

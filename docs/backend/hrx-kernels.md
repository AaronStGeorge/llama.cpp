<!-- Generated from kernels.json by generate-kernels.py. -->

# HRX Loom kernels

| GGML op | Kernels per op | Loom entry points |
| --- | ---: | --- |
| `GGML_OP_CPY` | 2 | [`ggml_cpy_f32`](<../../ggml/src/ggml-hrx/kernels/copy/cpy_f32.loom>), [`ggml_cpy_f32_stream`](<../../ggml/src/ggml-hrx/kernels/copy/cpy_f32.loom>) |
| `GGML_OP_DUP` | 2 | [`ggml_cpy_f32`](<../../ggml/src/ggml-hrx/kernels/copy/cpy_f32.loom>), [`ggml_cpy_f32_stream`](<../../ggml/src/ggml-hrx/kernels/copy/cpy_f32.loom>) |
| `GGML_OP_CONT` | 2 | [`ggml_cpy_f32`](<../../ggml/src/ggml-hrx/kernels/copy/cpy_f32.loom>), [`ggml_cpy_f32_stream`](<../../ggml/src/ggml-hrx/kernels/copy/cpy_f32.loom>) |
| `GGML_OP_SET_ROWS` | 1 | [`ggml_set_rows_f32`](<../../ggml/src/ggml-hrx/kernels/rows/set_rows_f32.loom>) |
| `GGML_OP_MUL_MAT` | 3 | [`ggml_mul_mat_vec_xs`](<../../ggml/src/ggml-hrx/kernels/matmul/mul_mat.loom>) (`Q4_0`), [`ggml_mul_mat_tiled`](<../../ggml/src/ggml-hrx/kernels/matmul/mul_mat.loom>) (`Q4_0`), [`ggml_mul_mat_wmma`](<../../ggml/src/ggml-hrx/kernels/matmul/mul_mat_wmma.loom>) (`Q4_0`) |

#pragma once

#include "kernels.generated.h"
#include "hrx_runtime.h"
#include "loomc/link_index.h"

#include <memory>
#include <string>

struct ggml_hrx_loom_jit;

// Each entry borrows its name from the device JIT's frozen index.
struct ggml_hrx_kernel_registry {
    loomc_link_index_symbol_t cpy_f32        = {};
    loomc_link_index_symbol_t cpy_f32_stream = {};
    loomc_link_index_symbol_t set_rows_f32   = {};
    loomc_link_index_symbol_t mul_mat_vec_xs = {};
    loomc_link_index_symbol_t mul_mat_tiled  = {};
    loomc_link_index_symbol_t mul_mat_wmma   = {};

    std::unique_ptr<loomc_link_index_t, decltype(&loomc_link_index_release)> index{ nullptr, loomc_link_index_release };

    hrx_status_t build(loomc_context_t * context, const std::string & targets);
};

const ggml_hrx_kernel_registry & ggml_hrx_loom_registry(const ggml_hrx_loom_jit & jit);

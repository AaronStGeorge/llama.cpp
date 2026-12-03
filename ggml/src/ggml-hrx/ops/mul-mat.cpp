#include "ggml-hrx-ops.h"

#include <climits>
#include <string>

// The matrix-op kernel (kernels/matmul/mul_mat_wmma.loom) gets wave32 providers for gfx11 and gfx12 from motifs/wmma.loom.
// Other archs use the tiled kernel without matrix ops until their layout is validated.
static bool ggml_hrx_mul_mat_wmma_arch(const ggml_hrx_device_context * dev) {
    const ggml_hrx_matrix_op op = dev->arch->matrix_op;
    return (op == GGML_HRX_MATRIX_OP_WMMA_GFX11 || op == GGML_HRX_MATRIX_OP_WMMA_GFX12) && dev->arch->wave32;
}

// Config codes used by the Loom weight providers in kernels/matmul/lib/mm_core.loom.
static constexpr int ggml_hrx_mul_mat_loom_weight_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0: return 2;
        default:             return -1;
    }
}

static_assert([] {
    for (ggml_type type : ggml_hrx_mul_mat_weight_types) {
        if (ggml_hrx_mul_mat_loom_weight_type(type) < 0) {
            return false;
        }
    }
    return true;
}(), "Missing Loom config code for a registered MUL_MAT weight type");

static const ggml_hrx_loom_compile_options * ggml_hrx_mul_mat_select(const ggml_hrx_device_context * dev, const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    const ggml_hrx_mul_mat_vec_tune & mv = dev->tune->mul_mat_vec[w->type];
    const bool contiguous_k = x->nb[0] == sizeof(float);
    if (ggml_mul_mat_vec_xs_supports_weight_type(w->type) && x->ne[1] <= mv.max_cols && w->ne[0] <= mv.xs_max_k && contiguous_k) {
        return &ggml_mul_mat_vec_xs;
    }
    // WMMA converts src1 to F16, so its precision request must allow this.
    const ggml_prec prec = ggml_prec_get_src(node, 1);
    if (ggml_mul_mat_wmma_supports_weight_type(w->type) && x->ne[1] > mv.max_cols && contiguous_k &&
        ggml_hrx_mul_mat_wmma_arch(dev) && (prec == GGML_PREC_UNDEFINED || prec >= GGML_PREC_F16)) {
        return &ggml_mul_mat_wmma;
    }
    return ggml_mul_mat_tiled_supports_weight_type(w->type) ? &ggml_mul_mat_tiled : nullptr;
}

// Weight strides and spans are in halves. Q4_0 blocks have only 2-byte alignment.
static bool ggml_hrx_mul_mat_weight_strides(const ggml_tensor * w, int64_t s[GGML_MAX_DIMS]) {
    if (w->view_offs % 2 != 0) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (w->nb[i] % 2 != 0) {
            return false;
        }
        s[i] = (int64_t) (w->nb[i] / 2);
    }
    return true;
}

bool ggml_hrx_supports_mul_mat(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_hrx_mul_mat_select(dev, op)) {
        return false;
    }
    // graph_compute skips an empty dst (for example no output rows).
    if (ggml_is_empty(op)) {
        return true;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_mul_mat_weight_strides(w, s) || !ggml_hrx_elem_strides(x, s) || !ggml_hrx_elem_strides(op, s)) {
        return false;
    }
    if (x->view_offs % sizeof(float) != 0 || op->nb[0] != sizeof(float)) {
        return false;
    }
    // An empty tensor cannot be a buffer binding.
    if (ggml_is_empty(w) || ggml_is_empty(x)) {
        return false;
    }
    // The tiled kernels use one workgroup in y for each 32 rows or columns.
    const int64_t max_yz = dev->arch->max_workgroups_yz;
    if ((w->ne[1] + 31) / 32 > max_yz || (x->ne[1] + 31) / 32 > max_yz || x->ne[2] * x->ne[3] > max_yz) {
        return false;
    }
    // Indices, strides and spans are 32-bit launch scalars.
    return ggml_nbytes(w) <= INT_MAX && ggml_nbytes(x) <= INT_MAX && ggml_nbytes(op) <= INT_MAX;
}

bool ggml_hrx_op_mul_mat(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    const auto * variant = ggml_hrx_mul_mat_select(ctx->device, node);
    if (!variant) {
        return false;
    }

    int64_t ws[GGML_MAX_DIMS];
    int64_t xs[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_mul_mat_weight_strides(w, ws);
    ggml_hrx_elem_strides(x, xs);
    ggml_hrx_elem_strides(node, ds);

    const int64_t n_batch = x->ne[2] * x->ne[3];
    const bool vec = variant == &ggml_mul_mat_vec_xs;
    ggml_hrx_config config = { { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_loom_weight_type(w->type)) } };
    if (vec) {
        const ggml_hrx_mul_mat_vec_tune & mv = ctx->device->tune->mul_mat_vec[w->type];
        // The vector kernel reads K in 256-value superblocks with 4-wide activation loads.
        const bool k_tail = w->ne[0] % 256 != 0;
        config.push_back({ "ggml.mul_mat.vec_cols", std::to_string(x->ne[1]) });
        config.push_back({ "ggml.mul_mat.vec_xs_workgroups", std::to_string(mv.xs_wg_per_cu * ctx->device->n_cu) });
        config.push_back({ "ggml.mul_mat.vec_xs_depth", std::to_string(mv.xs_depth) });
        config.push_back({ "ggml.mul_mat.vec_k_tail", k_tail ? "1" : "0" });
    }
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, *variant, config);

    std::vector<int64_t> workload;
    if (vec) {
        workload = { w->ne[1], w->ne[0], n_batch };
    } else {
        workload = { w->ne[1], x->ne[1], n_batch };
    }

    return ggml_hrx_dispatch(ctx, kernel, workload,
        {
            w->ne[0], w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
            ws[1], ws[2], ws[3], (int64_t) (ggml_nbytes(w) / 2),
            xs[0], xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)),
            ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
        },
        { w, x, node });
}

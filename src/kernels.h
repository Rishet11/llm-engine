// Compute kernels: dot products, quantised/float matrix multiplication tiles and the small
// element-wise ops of a transformer layer.
//
// Numerics follow llama.cpp's CPU backend (same quantisation of activations, same lane
// structure for the single-row dot products), so that results agree with it to float rounding.
// Every SIMD kernel has a scalar counterpart in namespace llm::ref used by the unit tests and as
// the portable fallback (build with -DLLM_FORCE_SCALAR=ON to use only the scalar versions).
#pragma once

#include <cstddef>
#include <cstdint>

#include "llm/gguf.h"
#include "quant.h"

#if !defined(LLM_FORCE_SCALAR) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#define LLM_AVX2 1
#endif

namespace llm {

// ---------------------------------------------------------------------------------------------
// Single-row dot products (decode path numerics)
// ---------------------------------------------------------------------------------------------

float vec_dot_f32(const float* x, const float* y, int n);
float vec_dot_f16_f32(const uint16_t* x, const float* y, int n);                // x: fp16, y: f32
float vec_dot_q8_0_q8_0(const block_q8_0* x, const block_q8_0* y, int nblocks);
float vec_dot_q4_0_q8_0(const block_q4_0* x, const block_q8_0* y, int nblocks);

namespace ref {
// Scalar reference implementations. They compute the same mathematical quantity (double-
// precision accumulation of exact products) and are used to validate the SIMD kernels.
float vec_dot_f32(const float* x, const float* y, int n);
float vec_dot_f16_f32(const uint16_t* x, const float* y, int n);
float vec_dot_q8_0_q8_0(const block_q8_0* x, const block_q8_0* y, int nblocks);
float vec_dot_q4_0_q8_0(const block_q4_0* x, const block_q8_0* y, int nblocks);
}  // namespace ref

// ---------------------------------------------------------------------------------------------
// Matrix multiplication
// ---------------------------------------------------------------------------------------------

// A weight matrix stored row-major as `n` rows of `k` elements (ggml: ne[0]=k, ne[1]=n).
struct MatView {
    DType type = DType::F32;
    int64_t k = 0;          // input features (row length)
    int64_t n = 0;          // output features (number of rows)
    const uint8_t* data = nullptr;
    size_t row_bytes = 0;
    // Q4_0 only: when set, the weights are read from this block_q4_0x8 array (rows interleaved by
    // 8, see quant.h) instead of `data`, and row ranges passed to matmul_range must be multiples
    // of 8. Mirrors llama.cpp's repacked Q4_0 matmuls, whose per-output accumulation (one float
    // fma per block) the x8 kernels reproduce bit for bit.
    const uint8_t* x8 = nullptr;
};

// Activations for a batch of `n_tok` tokens, already converted for the weight type:
//   F32 / F16 weights -> float rows (stride k floats)
//   Q8_0 / Q4_0 weights -> block_q8_0 rows (stride k/32 blocks)
struct ActView {
    const void* data = nullptr;
    int n_tok = 0;
    int64_t k = 0;
    size_t stride_bytes = 0;  // bytes between consecutive tokens
    // Optional, Q8_0 activations only: per token a row of k/32 int16 block sums (see q8_block_sums),
    // `sums_stride` elements apart. Used by the Q4_0 x8 kernels; computed on the fly when null.
    const int16_t* sums = nullptr;
    size_t sums_stride = 0;
};

// True when weights of type `t` consume Q8_0-quantised activations.
inline bool uses_q8_acts(DType t) { return t == DType::Q4_0 || t == DType::Q8_0; }
inline size_t act_row_bytes(DType weight_type, int64_t k) {
    return uses_q8_acts(weight_type) ? static_cast<size_t>(k / kQK) * sizeof(block_q8_0)
                                     : static_cast<size_t>(k) * sizeof(float);
}
// Whether the engine has kernels for this weight type.
bool matmul_supported(DType t);

// out[t * ldo + r] = dot(W[r, :], act[t, :]) for r in [r0, r1), t in [0, act.n_tok).
// With a single token the decode path (row-wise dots, bit-compatible with ggml's vec_dot) is
// used; with several tokens a register-tiled kernel that reuses every loaded weight block across
// tokens is used (the per-output accumulation order is the same for the quantised types).
void matmul_range(const MatView& w, const ActView& a, float* out, int64_t ldo, int64_t r0, int64_t r1);

// Scalar reference: same contract, double accumulation, no tiling. For a view with `x8` set it
// emulates the x8 kernels' float arithmetic exactly (one std::fma per block and output).
namespace ref {
void matmul_range(const MatView& w, const ActView& a, float* out, int64_t ldo, int64_t r0, int64_t r1);
}

// ---------------------------------------------------------------------------------------------
// Element-wise ops
// ---------------------------------------------------------------------------------------------

// ggml's expf approximation (<= ~1.5 ulp); identical scalar and AVX2 implementations.
float fast_expf(float x);
// y = silu(gate) * up over n elements (silu(x) = x / (1 + exp(-x))).
void silu_mul(const float* gate, const float* up, float* out, int n);
// y = x * rsqrt(mean(x^2) + eps) * w  (sum of squares in double, like ggml).
void rmsnorm(const float* x, const float* w, float* y, int n, float eps);
// y[i] += x[i]
void vec_add(float* y, const float* x, int n);

// Softmax over s[0..n): scores are multiplied by `scale` first. Mirrors ggml: vectorised exp over
// groups of 8 (elements past n inside the last group count as exp(-inf) = 0), sum in double,
// weights multiplied by (float)(1/sum). `p` receives the weights, and p[n..n_padded) is zeroed.
void softmax_scaled(const float* s, float* p, int n, int n_padded, float scale);

// RoPE tables for one position: cos_sin[2*i] = cos(theta_i)*mscale, cos_sin[2*i+1] = sin(theta_i)*mscale
// for i in [0, n_dims/2); theta_i = pos * freq_base^(-2i/n_dims) / freq_factor[i] (ggml's iterative form).
void rope_table(int pos, int n_dims, float freq_base, const float* freq_factors, float* cos_sin);
// Rotate one head vector of length n_dims in place. neox=false: adjacent pairs (2i, 2i+1);
// neox=true: pairs (i, i + n_dims/2).
void rope_apply(float* head, int n_dims, const float* cos_sin, bool neox);

}  // namespace llm

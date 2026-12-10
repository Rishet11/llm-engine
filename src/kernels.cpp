#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "fp16.h"

#ifdef LLM_AVX2
#include <immintrin.h>
#endif

namespace llm {

// =============================================================================================
// Scalar reference kernels (namespace ref)
// =============================================================================================

namespace ref {

float vec_dot_f32(const float* x, const float* y, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(x[i]) * static_cast<double>(y[i]);
    return static_cast<float>(s);
}

float vec_dot_f16_f32(const uint16_t* x, const float* y, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(fp16_to_fp32(x[i])) * static_cast<double>(y[i]);
    return static_cast<float>(s);
}

float vec_dot_q8_0_q8_0(const block_q8_0* x, const block_q8_0* y, int nb) {
    double s = 0.0;
    for (int b = 0; b < nb; ++b) {
        int isum = 0;
        for (int j = 0; j < kQK; ++j) isum += static_cast<int>(x[b].qs[j]) * static_cast<int>(y[b].qs[j]);
        s += static_cast<double>(fp16_to_fp32(x[b].d)) * static_cast<double>(fp16_to_fp32(y[b].d)) * isum;
    }
    return static_cast<float>(s);
}

float vec_dot_q4_0_q8_0(const block_q4_0* x, const block_q8_0* y, int nb) {
    double s = 0.0;
    for (int b = 0; b < nb; ++b) {
        int isum = 0;
        for (int j = 0; j < kQK / 2; ++j) {
            const int lo = (x[b].qs[j] & 0x0F) - 8;
            const int hi = (x[b].qs[j] >> 4) - 8;
            isum += lo * static_cast<int>(y[b].qs[j]) + hi * static_cast<int>(y[b].qs[j + kQK / 2]);
        }
        s += static_cast<double>(fp16_to_fp32(x[b].d)) * static_cast<double>(fp16_to_fp32(y[b].d)) * isum;
    }
    return static_cast<float>(s);
}

// Q4_0 x8 layout: acc = fma(float(isum), d_w * d_a, acc) once per block, isum an exact int32.
static void matmul_x8(const MatView& w, const ActView& a, float* out, int64_t ldo, int64_t r0, int64_t r1) {
    const int nb = static_cast<int>(w.k / kQK);
    const block_q4_0x8* wb = reinterpret_cast<const block_q4_0x8*>(w.x8);
    for (int t = 0; t < a.n_tok; ++t) {
        const block_q8_0* y = reinterpret_cast<const block_q8_0*>(static_cast<const uint8_t*>(a.data) + static_cast<size_t>(t) * a.stride_bytes);
        for (int64_t r = r0; r < r1; ++r) {
            const block_q4_0x8* g = wb + (r / 8) * nb;
            const int lane = static_cast<int>(r % 8);
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                int isum = 0;
                for (int e = 0; e < kQK; ++e) isum += (q4_0_x8_get(g[b], lane, e) - 8) * static_cast<int>(y[b].qs[e]);
                const float scale = fp16_to_fp32(g[b].d[lane]) * fp16_to_fp32(y[b].d);
                acc = std::fma(static_cast<float>(isum), scale, acc);
            }
            out[static_cast<size_t>(t) * ldo + r] = acc;
        }
    }
}

void matmul_range(const MatView& w, const ActView& a, float* out, int64_t ldo, int64_t r0, int64_t r1) {
    if (w.type == DType::Q4_0 && w.x8) {
        matmul_x8(w, a, out, ldo, r0, r1);
        return;
    }
    const int nb = static_cast<int>(w.k / kQK);
    for (int t = 0; t < a.n_tok; ++t) {
        const uint8_t* act = static_cast<const uint8_t*>(a.data) + static_cast<size_t>(t) * a.stride_bytes;
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* wr = w.data + static_cast<size_t>(r) * w.row_bytes;
            float v = 0.f;
            switch (w.type) {
                case DType::F32: v = ref::vec_dot_f32(reinterpret_cast<const float*>(wr), reinterpret_cast<const float*>(act), static_cast<int>(w.k)); break;
                case DType::F16: v = ref::vec_dot_f16_f32(reinterpret_cast<const uint16_t*>(wr), reinterpret_cast<const float*>(act), static_cast<int>(w.k)); break;
                case DType::Q8_0: v = ref::vec_dot_q8_0_q8_0(reinterpret_cast<const block_q8_0*>(wr), reinterpret_cast<const block_q8_0*>(act), nb); break;
                case DType::Q4_0: v = ref::vec_dot_q4_0_q8_0(reinterpret_cast<const block_q4_0*>(wr), reinterpret_cast<const block_q8_0*>(act), nb); break;
                default: throw GGUFError("matmul: unsupported weight type");
            }
            out[static_cast<size_t>(t) * ldo + r] = v;
        }
    }
}

}  // namespace ref

bool matmul_supported(DType t) {
    return t == DType::F32 || t == DType::F16 || t == DType::Q8_0 || t == DType::Q4_0;
}

// =============================================================================================
// exp approximation (ggml's ggml_v_expf, adapted from ARM's optimized routines)
// =============================================================================================

float fast_expf(float x) {
    // scalar mirror of the AVX2 routine below (same operations, same fused multiply-adds)
    const float r = 0x1.8p23f;
    const float z = std::fmaf(x, 0x1.715476p+0f, r);
    const float n = z - r;
    const float b = std::fmaf(-n, 0x1.7f7d1cp-20f, std::fmaf(-n, 0x1.62e4p-1f, x));
    uint32_t zb;
    std::memcpy(&zb, &z, 4);
    const uint32_t e = zb << 23;
    const uint32_t one = 0x3F800000u;
    uint32_t kb = e + one;
    float k;
    std::memcpy(&k, &kb, 4);
    const bool c = std::fabs(n) > 126.0f;
    const float u = b * b;
    const float j = std::fmaf(std::fmaf(std::fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u, std::fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u,
                              0x1.ffffecp-1f * b);
    if (!c) return std::fmaf(j, k, k);
    const uint32_t g = (n <= 0.0f) ? 0x82000000u : 0u;
    uint32_t s1b = g + 0x7f000000u, s2b = e - g;
    float s1, s2;
    std::memcpy(&s1, &s1b, 4);
    std::memcpy(&s2, &s2b, 4);
    if (std::fabs(n) > 192.0f) return s1 * s1;
    return std::fmaf(s2, j, s2) * s1;
}

#ifdef LLM_AVX2
namespace {

inline __m256 v_expf(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                        _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
        u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) return _mm256_fmadd_ps(j, k, k);
    const __m256i g = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
                                       _mm256_set1_epi32(0x82000000u));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000u)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(_mm256_castsi256_ps(d),
                         _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                                      _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}

// horizontal sum of 8 floats, same association order as ggml's hsum_float_8
inline float hsum_ps(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

}  // namespace
#endif  // LLM_AVX2

// =============================================================================================
// Single-row dot products
// =============================================================================================

#ifdef LLM_AVX2

float vec_dot_f32(const float* x, const float* y, int n) {
    // 4 independent 8-lane accumulators over 32-element steps, like ggml_vec_dot_f32
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    const int np = n & ~31;
    for (int i = 0; i < np; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24), s3);
    }
    s0 = _mm256_add_ps(s0, s2);
    s1 = _mm256_add_ps(s1, s3);
    s0 = _mm256_add_ps(s0, s1);
    const __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    const __m128 t1 = _mm_hadd_ps(t0, t0);
    float sum = _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
    for (int i = np; i < n; ++i) sum += x[i] * y[i];
    return sum;
}

float vec_dot_f16_f32(const uint16_t* x, const float* y, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i))), _mm256_loadu_ps(y + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 8))), _mm256_loadu_ps(y + i + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16))), _mm256_loadu_ps(y + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 24))), _mm256_loadu_ps(y + i + 24), a3);
    }
    for (; i + 8 <= n; i += 8) {
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i))), _mm256_loadu_ps(y + i), a0);
    }
    const __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    double sum = _mm_cvtss_f32(r);
    for (; i < n; ++i) sum += static_cast<double>(fp16_to_fp32(x[i]) * y[i]);
    return static_cast<float>(sum);
}

namespace {

inline __m256i nibbles_to_bytes(const uint8_t* qs) {  // 16 packed bytes -> 32 bytes in [0, 15]
    const __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
    return _mm256_and_si256(_mm256_set1_epi8(0x0F), bytes);
}

// 8 int32 lane sums (4 products each) of signed int8 x*y, converted to float.
// ax = |x| is passed in so that callers can hoist it out of token loops.
inline __m256 i8_dot_lanes(__m256i ax, __m256i qx, __m256i qy) {
    const __m256i sy = _mm256_sign_epi8(qy, qx);
    const __m256i dot = _mm256_maddubs_epi16(ax, sy);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_set1_epi16(1), dot));
}

}  // namespace

float vec_dot_q8_0_q8_0(const block_q8_0* x, const block_q8_0* y, int nb) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs));
        acc = _mm256_fmadd_ps(d, i8_dot_lanes(_mm256_sign_epi8(qx, qx), qx, qy), acc);
    }
    return hsum_ps(acc);
}

float vec_dot_q4_0_q8_0(const block_q4_0* x, const block_q8_0* y, int nb) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i off = _mm256_set1_epi8(8);
    for (int i = 0; i < nb; ++i) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d));
        const __m256i qx = _mm256_sub_epi8(nibbles_to_bytes(x[i].qs), off);
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs));
        acc = _mm256_fmadd_ps(d, i8_dot_lanes(_mm256_sign_epi8(qx, qx), qx, qy), acc);
    }
    return hsum_ps(acc);
}

#else  // scalar build

float vec_dot_f32(const float* x, const float* y, int n) { return ref::vec_dot_f32(x, y, n); }
float vec_dot_f16_f32(const uint16_t* x, const float* y, int n) { return ref::vec_dot_f16_f32(x, y, n); }
float vec_dot_q8_0_q8_0(const block_q8_0* x, const block_q8_0* y, int nb) { return ref::vec_dot_q8_0_q8_0(x, y, nb); }
float vec_dot_q4_0_q8_0(const block_q4_0* x, const block_q8_0* y, int nb) { return ref::vec_dot_q4_0_q8_0(x, y, nb); }

#endif

// =============================================================================================
// Matrix multiplication
// =============================================================================================

#ifdef LLM_AVX2

namespace {

// ---- quantised weights (Q8_0 / Q4_0) x Q8_0 activations ------------------------------------
//
// One 8-lane float accumulator per output, updated per block exactly like ggml's vec_dot
// (acc = fma(d_w * d_a, float(int32 lane sums), acc); final horizontal sum), so the batched and
// the single-token kernels return bit-identical values for the same (row, token) pair.

template <bool Q4, int R, int T>
inline void tile_q(const uint8_t* const* wr, const block_q8_0* const* ar, int nb, float* res) {
    __m256 acc[R][T];
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < T; ++t) acc[r][t] = _mm256_setzero_ps();
    const __m256i off = _mm256_set1_epi8(8);
    for (int ib = 0; ib < nb; ++ib) {
        __m256i qx[R], ax[R];
        float dw[R];
        for (int r = 0; r < R; ++r) {
            if (Q4) {
                const block_q4_0* b = reinterpret_cast<const block_q4_0*>(wr[r]) + ib;
                qx[r] = _mm256_sub_epi8(nibbles_to_bytes(b->qs), off);
                dw[r] = fp16_to_fp32(b->d);
            } else {
                const block_q8_0* b = reinterpret_cast<const block_q8_0*>(wr[r]) + ib;
                qx[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b->qs));
                dw[r] = fp16_to_fp32(b->d);
            }
            ax[r] = _mm256_sign_epi8(qx[r], qx[r]);
        }
        for (int t = 0; t < T; ++t) {
            const block_q8_0* ab = ar[t] + ib;
            const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ab->qs));
            const float dy = fp16_to_fp32(ab->d);
            for (int r = 0; r < R; ++r) {
                const __m256 q = i8_dot_lanes(ax[r], qx[r], qy);
                acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(dw[r] * dy), q, acc[r][t]);
            }
        }
    }
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < T; ++t) res[r * T + t] = hsum_ps(acc[r][t]);
}

template <bool Q4, int R, int T>
inline void run_tile_q(const MatView& w, const uint8_t* act, size_t astride, int t0, float* out, int64_t ldo, int64_t r, int nb) {
    const uint8_t* wr[R];
    const block_q8_0* ar[T];
    for (int i = 0; i < R; ++i) wr[i] = w.data + static_cast<size_t>(r + i) * w.row_bytes;
    for (int i = 0; i < T; ++i) ar[i] = reinterpret_cast<const block_q8_0*>(act + static_cast<size_t>(t0 + i) * astride);
    float res[R * T];
    tile_q<Q4, R, T>(wr, ar, nb, res);
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < T; ++j) out[static_cast<size_t>(t0 + j) * ldo + r + i] = res[i * T + j];
}

template <bool Q4, int T>
inline void rows_q(const MatView& w, const uint8_t* act, size_t astride, int t0, float* out, int64_t ldo, int64_t r0, int64_t r1, int nb) {
    // Decode (T == 1) walks the rows one at a time: it streams the weight matrix strictly
    // sequentially, which the hardware prefetchers handle far better than several interleaved
    // row streams (measured ~1.5x faster for Q8_0 on one core than a 4-row tile).
    constexpr int R = (T == 1) ? 1 : 2;
    int64_t r = r0;
    for (; r + R <= r1; r += R) run_tile_q<Q4, R, T>(w, act, astride, t0, out, ldo, r, nb);
    for (; r < r1; ++r) run_tile_q<Q4, 1, T>(w, act, astride, t0, out, ldo, r, nb);
}

template <bool Q4>
void matmul_q(const MatView& w, const ActView& a, float* out, int64_t ldo, int64_t r0, int64_t r1) {
    const int nb = static_cast<int>(w.k / kQK);
    const uint8_t* act = static_cast<const uint8_t*>(a.data);
    int t0 = 0;
    while (t0 < a.n_tok) {
        const int rem = a.n_tok - t0;
        if (rem >= 4) { rows_q<Q4, 4>(w, act, a.stride_bytes, t0, out, ldo, r0, r1, nb); t0 += 4; }
        else if (rem == 3) { rows_q<Q4, 3>(w, act, a.stride_bytes, t0, out, ldo, r0, r1, nb); t0 += 3; }
        else if (rem == 2) { rows_q<Q4, 2>(w, act, a.stride_bytes, t0, out, ldo, r0, r1, nb); t0 += 2; }
        else { rows_q<Q4, 1>(w, act, a.stride_bytes, t0, out, ldo, r0, r1, nb); t0 += 1; }
    }
}

// ---- Q4_0 weights in the 8-row interleaved layout x Q8_0 activations -----------------------
//
// One output per 32-bit lane: the 8 rows of a group are computed together. With w' = stored
// nibble (q + 8, 0..15) and y the int8 activations, sum((w' - 8) * y) = sum(w' * y) - 8 * sum(y),
// where the first term comes from maddubs/madd (exact) and sum(y) is precomputed per activation
// block. The block result is converted to float and accumulated with a single fma, as in
// llama.cpp's repacked gemv/gemm, so decode and batched results are identical to it.

inline __m256i bcast_i8x4(const int8_t* p) {
    int32_t v;
    std::memcpy(&v, p, sizeof v);
    return _mm256_set1_epi32(v);
}

template <int T>
inline void tile_x8(const block_q4_0x8* wb, const block_q8_0* const* ar, const int16_t* const* sr, int nb, __m256* acc) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const block_q4_0x8& b = wb[ib];
        __m256i s16[T];
        for (int t = 0; t < T; ++t) s16[t] = _mm256_setzero_si256();
        for (int g = 0; g < 4; ++g) {
            const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.qs) + g);
            const __m256i lo = _mm256_and_si256(w, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), m4);
            for (int t = 0; t < T; ++t) {
                const block_q8_0& y = ar[t][ib];
                const __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(lo, bcast_i8x4(y.qs + 4 * g)),
                                                   _mm256_maddubs_epi16(hi, bcast_i8x4(y.qs + 16 + 4 * g)));
                s16[t] = _mm256_add_epi16(s16[t], p);  // |each lane| <= 8 * 2 * 15 * 127 < 2^15
            }
        }
        const __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b.d)));
        for (int t = 0; t < T; ++t) {
            const __m256i isum = _mm256_sub_epi32(_mm256_madd_epi16(s16[t], ones), _mm256_set1_epi32(8 * static_cast<int>(sr[t][ib])));
            const __m256 scale = _mm256_mul_ps(dw, _mm256_set1_ps(fp16_to_fp32(ar[t][ib].d)));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), scale, acc[t]);
        }
    }
}

template <int T>
inline void rows_x8(const block_q4_0x8* wb, const uint8_t* act, size_t astride, const int16_t* sums, size_t sstride, int t0, float* out, int64_t ldo,
                    int64_t r0, int64_t r1, int nb) {
    const block_q8_0* ar[T];
    const int16_t* sr[T];
    for (int i = 0; i < T; ++i) {
        ar[i] = reinterpret_cast<const block_q8_0*>(act + static_cast<size_t>(t0 + i) * astride);
        sr[i] = sums + static_cast<size_t>(t0 + i) * sstride;
    }
    for (int64_t r = r0; r < r1; r += 8) {
        __m256 acc[T];
        tile_x8<T>(wb + (r / 8) * nb, ar, sr, nb, acc);
        for (int t = 0; t < T; ++t) _mm256_storeu_ps(out + static_cast<size_t>(t0 + t) * ldo + r, acc[t]);
    }
}

void matmul_x8(const MatView& w, const ActView& a, float* out, int64_t ldo, int64_t r0, int64_t r1) {
    if ((r0 | r1) & 7) throw GGUFError("matmul: x8 row range must be a multiple of 8");
    const int nb = static_cast<int>(w.k / kQK);
    const block_q4_0x8* wb = reinterpret_cast<const block_q4_0x8*>(w.x8);
    const uint8_t* act = static_cast<const uint8_t*>(a.data);
    const int16_t* sums = a.sums;
    size_t sstride = a.sums_stride;
    std::vector<int16_t> local;
    if (!sums) {  // callers that did not precompute the block sums
        sstride = static_cast<size_t>(nb);
        local.resize(static_cast<size_t>(a.n_tok) * sstride);
        for (int t = 0; t < a.n_tok; ++t) q8_block_sums(reinterpret_cast<const block_q8_0*>(act + static_cast<size_t>(t) * a.stride_bytes), nb, local.data() + t * sstride);
        sums = local.data();
    }
    int t0 = 0;
    while (t0 < a.n_tok) {
        const int rem = a.n_tok - t0;
        if (rem >= 4) { rows_x8<4>(wb, act, a.stride_bytes, sums, sstride, t0, out, ldo, r0, r1, nb); t0 += 4; }
        else if (rem == 3) { rows_x8<3>(wb, act, a.stride_bytes, sums, sstride, t0, out, ldo, r0, r1, nb); t0 += 3; }
        else if (rem == 2) { rows_x8<2>(wb, act, a.stride_bytes, sums, sstride, t0, out, ldo, r0, r1, nb); t0 += 2; }
        else { rows_x8<1>(wb, act, a.stride_bytes, sums, sstride, t0, out, ldo, r0, r1, nb); t0 += 1; }
    }
}

// ---- float weights (F32 / F16) x F32 activations ------------------------------------------

template <bool F16W, int R, int T>
inline void tile_f(const uint8_t* const* wr, const float* const* ar, int64_t k, float* res) {
    __m256 acc[R][T];
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < T; ++t) acc[r][t] = _mm256_setzero_ps();
    const int64_t k8 = k & ~int64_t(7);
    for (int64_t i = 0; i < k8; i += 8) {
        __m256 wv[R];
        for (int r = 0; r < R; ++r) {
            wv[r] = F16W ? _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr[r]) + i / 8))
                         : _mm256_loadu_ps(reinterpret_cast<const float*>(wr[r]) + i);
        }
        for (int t = 0; t < T; ++t) {
            const __m256 yv = _mm256_loadu_ps(ar[t] + i);
            for (int r = 0; r < R; ++r) acc[r][t] = _mm256_fmadd_ps(wv[r], yv, acc[r][t]);
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) {
            float s = hsum_ps(acc[r][t]);
            for (int64_t i = k8; i < k; ++i) {
                const float wv = F16W ? fp16_to_fp32(reinterpret_cast<const uint16_t*>(wr[r])[i]) : reinterpret_cast<const float*>(wr[r])[i];
                s += wv * ar[t][i];
            }
            res[r * T + t] = s;
        }
    }
}

template <bool F16W, int R, int T>
inline void run_tile_f(const MatView& w, const uint8_t* act, size_t astride, int t0, float* out, int64_t ldo, int64_t r) {
    const uint8_t* wr[R];
    const float* ar[T];
    for (int i = 0; i < R; ++i) wr[i] = w.data + static_cast<size_t>(r + i) * w.row_bytes;
    for (int i = 0; i < T; ++i) ar[i] = reinterpret_cast<const float*>(act + static_cast<size_t>(t0 + i) * astride);
    float res[R * T];
    tile_f<F16W, R, T>(wr, ar, w.k, res);
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < T; ++j) out[static_cast<size_t>(t0 + j) * ldo + r + i] = res[i * T + j];
}

template <bool F16W, int T>
inline void rows_f(const MatView& w, const uint8_t* act, size_t astride, int t0, float* out, int64_t ldo, int64_t r0, int64_t r1) {
    constexpr int R = (T >= 4) ? 3 : 4;
    int64_t r = r0;
    for (; r + R <= r1; r += R) run_tile_f<F16W, R, T>(w, act, astride, t0, out, ldo, r);
    for (; r < r1; ++r) run_tile_f<F16W, 1, T>(w, act, astride, t0, out, ldo, r);
}

template <bool F16W>
void matmul_f(const MatView& w, const ActView& a, float* out, int64_t ldo, int64_t r0, int64_t r1) {
    const uint8_t* act = static_cast<const uint8_t*>(a.data);
    if (a.n_tok == 1) {  // decode path: exact ggml dot-product structure
        const float* y = reinterpret_cast<const float*>(act);
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* wr = w.data + static_cast<size_t>(r) * w.row_bytes;
            out[r] = F16W ? vec_dot_f16_f32(reinterpret_cast<const uint16_t*>(wr), y, static_cast<int>(w.k))
                          : vec_dot_f32(reinterpret_cast<const float*>(wr), y, static_cast<int>(w.k));
        }
        return;
    }
    int t0 = 0;
    while (t0 < a.n_tok) {
        const int rem = a.n_tok - t0;
        if (rem >= 4) { rows_f<F16W, 4>(w, act, a.stride_bytes, t0, out, ldo, r0, r1); t0 += 4; }
        else if (rem == 3) { rows_f<F16W, 3>(w, act, a.stride_bytes, t0, out, ldo, r0, r1); t0 += 3; }
        else if (rem == 2) { rows_f<F16W, 2>(w, act, a.stride_bytes, t0, out, ldo, r0, r1); t0 += 2; }
        else { rows_f<F16W, 1>(w, act, a.stride_bytes, t0, out, ldo, r0, r1); t0 += 1; }
    }
}

}  // namespace

void matmul_range(const MatView& w, const ActView& a, float* out, int64_t ldo, int64_t r0, int64_t r1) {
    if (w.type == DType::Q4_0 && w.x8) {
        matmul_x8(w, a, out, ldo, r0, r1);
        return;
    }
    switch (w.type) {
        case DType::Q4_0: matmul_q<true>(w, a, out, ldo, r0, r1); return;
        case DType::Q8_0: matmul_q<false>(w, a, out, ldo, r0, r1); return;
        case DType::F16: matmul_f<true>(w, a, out, ldo, r0, r1); return;
        case DType::F32: matmul_f<false>(w, a, out, ldo, r0, r1); return;
        default: throw GGUFError(std::string("matmul: unsupported weight type ") + dtype_info(w.type).name);
    }
}

#else  // scalar build

void matmul_range(const MatView& w, const ActView& a, float* out, int64_t ldo, int64_t r0, int64_t r1) {
    ref::matmul_range(w, a, out, ldo, r0, r1);
}

#endif

// =============================================================================================
// Element-wise ops
// =============================================================================================

void silu_mul(const float* gate, const float* up, float* out, int n) {
    int i = 0;
#ifdef LLM_AVX2
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(gate + i);
        const __m256 e = v_expf(_mm256_sub_ps(_mm256_setzero_ps(), x));
        const __m256 s = _mm256_div_ps(x, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(s, _mm256_loadu_ps(up + i)));
    }
#endif
    for (; i < n; ++i) {
        const float x = gate[i];
        out[i] = (x / (1.0f + fast_expf(-x))) * up[i];
    }
}

void rmsnorm(const float* x, const float* w, float* y, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += static_cast<double>(x[i] * x[i]);
    const float mean = static_cast<float>(sum / n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
}

void vec_add(float* y, const float* x, int n) {
    int i = 0;
#ifdef LLM_AVX2
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_loadu_ps(x + i)));
#endif
    for (; i < n; ++i) y[i] += x[i];
}

void softmax_scaled(const float* s, float* p, int n, int n_padded, float scale) {
    const int n8 = (n + 7) & ~7;
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        p[i] = s[i] * scale;
        mx = p[i] > mx ? p[i] : mx;
    }
    for (int i = n; i < n8; ++i) p[i] = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
#ifdef LLM_AVX2
    const __m256 vmax = _mm256_set1_ps(mx);
    for (int i = 0; i < n8; i += 8) {
        const __m256 val = v_expf(_mm256_sub_ps(_mm256_loadu_ps(p + i), vmax));
        _mm256_storeu_ps(p + i, val);
        __m128 v2 = _mm_add_ps(_mm256_extractf128_ps(val, 1), _mm256_castps256_ps128(val));
        v2 = _mm_add_ps(v2, _mm_movehl_ps(v2, v2));
        v2 = _mm_add_ss(v2, _mm_movehdup_ps(v2));
        sum += static_cast<double>(_mm_cvtss_f32(v2));
    }
#else
    for (int i = 0; i < n8; i += 8) {
        float grp = 0.f;
        float e[8];
        for (int j = 0; j < 8; ++j) e[j] = (i + j < n) ? fast_expf(p[i + j] - mx) : 0.0f;
        for (int j = 0; j < 8; ++j) p[i + j] = e[j];
        grp = ((e[0] + e[4]) + (e[2] + e[6])) + ((e[1] + e[5]) + (e[3] + e[7]));
        sum += static_cast<double>(grp);
    }
#endif
    const float inv = static_cast<float>(1.0 / sum);
    for (int i = 0; i < n8; ++i) p[i] *= inv;
    for (int i = n8; i < n_padded; ++i) p[i] = 0.0f;
}

void rope_table(int pos, int n_dims, float freq_base, const float* freq_factors, float* cos_sin) {
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_dims));
    float theta = static_cast<float>(pos);
    for (int i = 0; i < n_dims / 2; ++i) {
        const float ff = freq_factors ? freq_factors[i] : 1.0f;
        const float th = theta / ff;
        cos_sin[2 * i] = std::cos(th);
        cos_sin[2 * i + 1] = std::sin(th);
        theta *= theta_scale;
    }
}

// The products are contracted exactly the way GCC contracts ggml's `x0*c - x1*s` / `x0*s + x1*c`
// (x0's product is fused in both lines); this keeps the rotated values bit-identical to llama.cpp.
void rope_apply(float* head, int n_dims, const float* cos_sin, bool neox) {
    const int half = n_dims / 2;
    if (neox) {
        for (int i = 0; i < half; ++i) {
            const float c = cos_sin[2 * i], s = cos_sin[2 * i + 1];
            const float x0 = head[i], x1 = head[i + half];
            head[i] = std::fma(x0, c, -(x1 * s));
            head[i + half] = std::fma(x0, s, x1 * c);
        }
    } else {
        for (int i = 0; i < half; ++i) {
            const float c = cos_sin[2 * i], s = cos_sin[2 * i + 1];
            const float x0 = head[2 * i], x1 = head[2 * i + 1];
            head[2 * i] = std::fma(x0, c, -(x1 * s));
            head[2 * i + 1] = std::fma(x0, s, x1 * c);
        }
    }
}

}  // namespace llm

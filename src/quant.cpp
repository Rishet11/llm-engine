#include "quant.h"

#include <cmath>
#include <cstring>

#include "fp16.h"

#if !defined(LLM_FORCE_SCALAR) && defined(__AVX2__)
#include <immintrin.h>
#define LLM_QUANT_AVX2 1
#endif

namespace llm {

void quantize_row_q8_0_ref(const float* x, block_q8_0* y, int64_t k) {
    const int64_t nb = k / kQK;
    for (int64_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < kQK; ++j) {
            const float a = std::fabs(x[i * kQK + j]);
            amax = a > amax ? a : amax;
        }
        const float d = amax / 127.0f;
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for (int j = 0; j < kQK; ++j) {
            const float v = x[i * kQK + j] * id;
            y[i].qs[j] = static_cast<int8_t>(std::nearbyintf(v));  // default rounding mode: nearest-even
        }
    }
}

void quantize_row_q8_0(const float* x, block_q8_0* y, int64_t k) {
#ifdef LLM_QUANT_AVX2
    const int64_t nb = k / kQK;
    for (int64_t i = 0; i < nb; ++i) {
        __m256 v0 = _mm256_loadu_ps(x);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += 32;

        const __m256 sign_bit = _mm256_set1_ps(-0.0f);
        __m256 max_abs = _mm256_andnot_ps(sign_bit, v0);
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v1));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v2));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v3));

        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(max_abs, 1), _mm256_castps256_ps128(max_abs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float amax = _mm_cvtss_f32(max4);

        const float d = amax / 127.0f;
        y[i].d = fp32_to_fp16(d);
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        const __m256 mul = _mm256_set1_ps(id);

        v0 = _mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v1 = _mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v2 = _mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v3 = _mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);

        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        // pack instructions work per 128-bit lane; restore element order
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        i0 = _mm256_permutevar8x32_epi32(i0, perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y[i].qs), i0);
    }
#else
    quantize_row_q8_0_ref(x, y, k);
#endif
}

void repack_q4_0_x8(const block_q4_0* src, int64_t n_rows, int64_t nb, block_q4_0x8* dst) {
    for (int64_t rg = 0; rg < n_rows / 8; ++rg) {
        for (int64_t b = 0; b < nb; ++b) {
            block_q4_0x8& o = dst[rg * nb + b];
            for (int r = 0; r < 8; ++r) {
                const block_q4_0& in = src[(rg * 8 + r) * nb + b];
                o.d[r] = in.d;
                for (int g = 0; g < 4; ++g) std::memcpy(o.qs + 32 * g + 4 * r, in.qs + 4 * g, 4);
            }
        }
    }
}

int q4_0_x8_get(const block_q4_0x8& b, int r, int e) {
    const int byte = e & 15;  // element e lives in byte e%16 (low nibble for e < 16, high nibble otherwise)
    const uint8_t v = b.qs[32 * (byte / 4) + 4 * r + (byte % 4)];
    return e < 16 ? (v & 0x0F) : (v >> 4);
}

void q8_block_sums(const block_q8_0* y, int64_t nb, int16_t* sums) {
    for (int64_t i = 0; i < nb; ++i) {
        int s = 0;
        for (int j = 0; j < kQK; ++j) s += y[i].qs[j];
        sums[i] = static_cast<int16_t>(s);
    }
}

void quantize_row_q4_0_ref(const float* x, block_q4_0* y, int64_t k) {
    const int64_t nb = k / kQK;
    for (int64_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int j = 0; j < kQK; ++j) {
            const float v = x[i * kQK + j];
            if (std::fabs(v) > amax) {
                amax = std::fabs(v);
                maxv = v;
            }
        }
        const float d = maxv / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for (int j = 0; j < kQK / 2; ++j) {
            const float x0 = x[i * kQK + j] * id;
            const float x1 = x[i * kQK + kQK / 2 + j] * id;
            int xi0 = static_cast<int>(x0 + 8.5f);
            int xi1 = static_cast<int>(x1 + 8.5f);
            xi0 = xi0 > 15 ? 15 : xi0;
            xi1 = xi1 > 15 ? 15 : xi1;
            y[i].qs[j] = static_cast<uint8_t>(xi0 | (xi1 << 4));
        }
    }
}

void dequantize_row(DType type, const void* src, float* dst, int64_t n) {
    switch (type) {
        case DType::F32:
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
            return;
        case DType::F16: {
            const uint16_t* s = static_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(s[i]);
            return;
        }
        case DType::Q8_0: {
            const block_q8_0* b = static_cast<const block_q8_0*>(src);
            for (int64_t i = 0; i < n / kQK; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < kQK; ++j) dst[i * kQK + j] = static_cast<float>(b[i].qs[j]) * d;
            }
            return;
        }
        case DType::Q4_0: {
            const block_q4_0* b = static_cast<const block_q4_0*>(src);
            for (int64_t i = 0; i < n / kQK; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < kQK / 2; ++j) {
                    dst[i * kQK + j] = static_cast<float>((b[i].qs[j] & 0x0F) - 8) * d;
                    dst[i * kQK + kQK / 2 + j] = static_cast<float>((b[i].qs[j] >> 4) - 8) * d;
                }
            }
            return;
        }
        default:
            throw GGUFError(std::string("dequantize_row: unsupported tensor type ") + dtype_info(type).name);
    }
}

}  // namespace llm

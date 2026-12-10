#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "fp16.h"
#include "kernels.h"
#include "quant.h"
#include "test_util.h"

using namespace llm;

namespace {

std::mt19937 rng(12345);

std::vector<float> rand_vec(size_t n, float scale = 1.0f) {
    std::normal_distribution<float> d(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

// A float vector with a deliberately nasty dynamic range (some blocks tiny, some huge, some zero).
std::vector<float> nasty_vec(size_t n) {
    auto v = rand_vec(n);
    std::uniform_int_distribution<int> pick(0, 9);
    for (size_t b = 0; b < n / 32; ++b) {
        const int kind = pick(rng);
        for (size_t j = 0; j < 32 && b * 32 + j < n; ++j) {
            float& x = v[b * 32 + j];
            if (kind == 0) x = 0.f;
            else if (kind == 1) x *= 1e-4f;
            else if (kind == 2) x *= 300.f;
        }
    }
    return v;
}

// random valid blocks (finite fp16 scale)
std::vector<block_q8_0> rand_q8_blocks(size_t nb, float scale_mag = 0.05f) {
    std::vector<block_q8_0> v(nb);
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> s(0.001f, scale_mag);
    for (auto& b : v) {
        b.d = fp32_to_fp16(s(rng));
        for (auto& x : b.qs) x = static_cast<int8_t>(q(rng));
    }
    return v;
}
std::vector<block_q4_0> rand_q4_blocks(size_t nb, float scale_mag = 0.05f) {
    std::vector<block_q4_0> v(nb);
    std::uniform_real_distribution<float> s(0.001f, scale_mag);
    for (auto& b : v) {
        b.d = fp32_to_fp16(s(rng));
        for (auto& x : b.qs) x = static_cast<uint8_t>(rng() & 0xFF);
    }
    return v;
}

}  // namespace

TEST(fp16_conversions_exhaustive) {
    int bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float a = fp16_to_fp32(static_cast<uint16_t>(h));
        const float b = fp16_to_fp32_soft(static_cast<uint16_t>(h));
        if (std::isnan(a)) {
            if (!std::isnan(b)) ++bad;
            continue;
        }
        if (std::memcmp(&a, &b, 4) != 0) ++bad;
        // round trip (non-NaN halves are exactly representable)
        if (fp32_to_fp16(a) != static_cast<uint16_t>(h) || fp32_to_fp16_soft(a) != static_cast<uint16_t>(h)) ++bad;
    }
    CHECK_EQ(bad, 0);
}

TEST(fp32_to_fp16_matches_hardware) {
    int bad = 0;
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (int i = 0; i < 400000; ++i) {
        // random magnitudes spanning subnormal halves .. overflow, plus exact ties
        const int e = static_cast<int>(rng() % 50) - 30;
        float f = std::ldexp(u(rng), e);
        if (i % 7 == 0) {  // construct a tie: a half value plus half an ulp
            const uint16_t h = static_cast<uint16_t>(rng() & 0x7BFF);
            const float lo = fp16_to_fp32(h), hi = fp16_to_fp32(static_cast<uint16_t>(h + 1));
            f = 0.5f * (lo + hi);
        }
        if (fp32_to_fp16(f) != fp32_to_fp16_soft(f)) ++bad;
    }
    CHECK_EQ(bad, 0);
    CHECK_EQ(fp32_to_fp16_soft(70000.f), 0x7C00);   // overflow -> inf
    CHECK_EQ(fp32_to_fp16_soft(65504.f), 0x7BFF);   // max half
    CHECK_EQ(fp32_to_fp16_soft(1e-9f), 0);          // underflow -> 0
    CHECK_EQ(fp32_to_fp16_soft(-0.0f), 0x8000);
}

TEST(quantize_q8_0_simd_equals_scalar) {
    for (size_t n : {32u, 64u, 96u, 128u, 896u, 4864u}) {
        for (int trial = 0; trial < 20; ++trial) {
            const auto x = nasty_vec(n);
            std::vector<block_q8_0> a(n / 32), b(n / 32);
            quantize_row_q8_0(x.data(), a.data(), static_cast<int64_t>(n));
            quantize_row_q8_0_ref(x.data(), b.data(), static_cast<int64_t>(n));
            CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(block_q8_0)) == 0);
        }
    }
}

TEST(quantize_q8_0_properties) {
    const auto x = rand_vec(32 * 50, 2.0f);
    std::vector<block_q8_0> q(50);
    quantize_row_q8_0(x.data(), q.data(), static_cast<int64_t>(x.size()));
    std::vector<float> back(x.size());
    dequantize_row(DType::Q8_0, q.data(), back.data(), static_cast<int64_t>(x.size()));
    for (size_t b = 0; b < 50; ++b) {
        const float d = fp16_to_fp32(q[b].d);
        int maxq = 0;
        for (int j = 0; j < 32; ++j) {
            maxq = std::max(maxq, std::abs(static_cast<int>(q[b].qs[j])));
            CHECK(std::fabs(back[b * 32 + j] - x[b * 32 + j]) <= d * 0.6f + 1e-6f);
        }
        CHECK_EQ(maxq, 127);  // the largest element always maps to +-127
    }
    // all-zero block
    std::vector<float> z(32, 0.f);
    block_q8_0 zb;
    quantize_row_q8_0(z.data(), &zb, 32);
    CHECK_EQ(zb.d, 0);
    for (int8_t v : zb.qs) CHECK_EQ(v, 0);
}

TEST(quantize_q4_0_roundtrip_and_layout) {
    const auto x = rand_vec(32 * 40, 1.5f);
    std::vector<block_q4_0> q(40);
    quantize_row_q4_0_ref(x.data(), q.data(), static_cast<int64_t>(x.size()));
    std::vector<float> back(x.size());
    dequantize_row(DType::Q4_0, q.data(), back.data(), static_cast<int64_t>(x.size()));
    for (size_t b = 0; b < 40; ++b) {
        const float d = std::fabs(fp16_to_fp32(q[b].d));
        for (int j = 0; j < 32; ++j) CHECK(std::fabs(back[b * 32 + j] - x[b * 32 + j]) <= d * 1.01f + 1e-6f);
    }
    // layout: low nibble = element j, high nibble = element j+16
    block_q4_0 blk;
    blk.d = fp32_to_fp16(2.0f);
    for (int j = 0; j < 16; ++j) blk.qs[j] = static_cast<uint8_t>((j & 0xF) | (((15 - j) & 0xF) << 4));
    float out[32];
    dequantize_row(DType::Q4_0, &blk, out, 32);
    for (int j = 0; j < 16; ++j) {
        CHECK_NEAR(out[j], (j - 8) * 2.0f, 0);
        CHECK_NEAR(out[j + 16], ((15 - j) - 8) * 2.0f, 0);
    }
}

namespace {
double abs_sum_f32(const float* x, const float* y, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += std::fabs(static_cast<double>(x[i]) * y[i]);
    return s;
}
}  // namespace

TEST(vec_dot_f32_f16_vs_reference) {
    for (int n : {1, 3, 7, 8, 9, 31, 32, 33, 63, 64, 100, 257, 896, 4864}) {
        for (int trial = 0; trial < 8; ++trial) {
            const auto x = rand_vec(n), y = rand_vec(n);
            const double tol = 1e-5 * abs_sum_f32(x.data(), y.data(), n) + 1e-6;
            CHECK_NEAR(vec_dot_f32(x.data(), y.data(), n), ref::vec_dot_f32(x.data(), y.data(), n), tol);
            std::vector<uint16_t> h(n);
            for (int i = 0; i < n; ++i) h[i] = fp32_to_fp16(x[i]);
            std::vector<float> xf(n);
            for (int i = 0; i < n; ++i) xf[i] = fp16_to_fp32(h[i]);
            const double tol2 = 1e-5 * abs_sum_f32(xf.data(), y.data(), n) + 1e-6;
            CHECK_NEAR(vec_dot_f16_f32(h.data(), y.data(), n), ref::vec_dot_f16_f32(h.data(), y.data(), n), tol2);
        }
    }
}

TEST(vec_dot_quantized_vs_reference) {
    for (int nb : {1, 2, 3, 5, 28, 56, 152}) {
        for (int trial = 0; trial < 10; ++trial) {
            const auto x8 = rand_q8_blocks(nb), y = rand_q8_blocks(nb);
            const auto x4 = rand_q4_blocks(nb);
            double mag8 = 0, mag4 = 0;
            for (int b = 0; b < nb; ++b) {
                const double dd8 = fp16_to_fp32(x8[b].d) * fp16_to_fp32(y[b].d) * 32 * 127 * 127;
                const double dd4 = fp16_to_fp32(x4[b].d) * fp16_to_fp32(y[b].d) * 32 * 8 * 127;
                mag8 += dd8;
                mag4 += dd4;
            }
            CHECK_NEAR(vec_dot_q8_0_q8_0(x8.data(), y.data(), nb), ref::vec_dot_q8_0_q8_0(x8.data(), y.data(), nb), 2e-6 * mag8 + 1e-6);
            CHECK_NEAR(vec_dot_q4_0_q8_0(x4.data(), y.data(), nb), ref::vec_dot_q4_0_q8_0(x4.data(), y.data(), nb), 2e-6 * mag4 + 1e-6);
        }
    }
}

namespace {

struct TestMat {
    DType type;
    int64_t k, n;
    std::vector<uint8_t> bytes;
    MatView view() const {
        MatView v;
        v.type = type;
        v.k = k;
        v.n = n;
        v.data = bytes.data();
        v.row_bytes = dtype_row_bytes(type, k);
        return v;
    }
};

TestMat make_mat(DType type, int64_t k, int64_t n) {
    TestMat m;
    m.type = type;
    m.k = k;
    m.n = n;
    const size_t rb = dtype_row_bytes(type, k);
    m.bytes.resize(rb * static_cast<size_t>(n));
    if (type == DType::F32) {
        const auto v = rand_vec(static_cast<size_t>(k * n), 0.3f);
        std::memcpy(m.bytes.data(), v.data(), m.bytes.size());
    } else if (type == DType::F16) {
        const auto v = rand_vec(static_cast<size_t>(k * n), 0.3f);
        auto* h = reinterpret_cast<uint16_t*>(m.bytes.data());
        for (size_t i = 0; i < v.size(); ++i) h[i] = fp32_to_fp16(v[i]);
    } else if (type == DType::Q8_0) {
        const auto b = rand_q8_blocks(static_cast<size_t>(n * k / 32));
        std::memcpy(m.bytes.data(), b.data(), m.bytes.size());
    } else {
        const auto b = rand_q4_blocks(static_cast<size_t>(n * k / 32));
        std::memcpy(m.bytes.data(), b.data(), m.bytes.size());
    }
    return m;
}

}  // namespace

TEST(matmul_matches_reference_all_types_and_shapes) {
    for (DType type : {DType::F32, DType::F16, DType::Q8_0, DType::Q4_0}) {
        const bool q = uses_q8_acts(type);
        for (int64_t k : {32, 96, 224, 896}) {
            for (int n_tok : {1, 2, 3, 4, 5, 7, 9}) {
                const int64_t rows = 13;  // odd on purpose
                const TestMat w = make_mat(type, k, rows);
                const auto xs = nasty_vec(static_cast<size_t>(n_tok * k));
                std::vector<uint8_t> act;
                ActView av;
                av.n_tok = n_tok;
                av.k = k;
                if (q) {
                    const size_t stride = act_row_bytes(type, k);
                    act.resize(stride * n_tok);
                    for (int t = 0; t < n_tok; ++t) quantize_row_q8_0(xs.data() + t * k, reinterpret_cast<block_q8_0*>(act.data() + t * stride), k);
                    av.data = act.data();
                    av.stride_bytes = stride;
                } else {
                    av.data = xs.data();
                    av.stride_bytes = static_cast<size_t>(k) * 4;
                }
                std::vector<float> got(static_cast<size_t>(n_tok) * rows, -777.f), want(got.size(), -777.f);
                const MatView mv = w.view();
                // sub-range [2, 11) exercises partial row ranges and tile tails
                matmul_range(mv, av, got.data(), rows, 2, 11);
                ref::matmul_range(mv, av, want.data(), rows, 2, 11);
                for (int t = 0; t < n_tok; ++t) {
                    for (int64_t r = 0; r < rows; ++r) {
                        const size_t i = static_cast<size_t>(t) * rows + r;
                        if (r < 2 || r >= 11) {
                            CHECK_EQ(got[i], -777.f);  // outside the requested range: untouched
                        } else {
                            // float accumulation error scales with the sum of absolute terms
                            std::vector<float> wrow(static_cast<size_t>(k)), arow(static_cast<size_t>(k));
                            dequantize_row(type, mv.data + static_cast<size_t>(r) * mv.row_bytes, wrow.data(), k);
                            if (q) dequantize_row(DType::Q8_0, act.data() + static_cast<size_t>(t) * av.stride_bytes, arow.data(), k);
                            else std::memcpy(arow.data(), xs.data() + t * k, static_cast<size_t>(k) * 4);
                            const double mag = abs_sum_f32(wrow.data(), arow.data(), static_cast<int>(k));
                            CHECK_NEAR(got[i], want[i], 1e-5 * mag + 1e-6);
                        }
                    }
                }
            }
        }
    }
}

TEST(matmul_batched_is_bit_identical_to_single_token_for_quantized) {
    // The batched tiles use the same per-output accumulation as the decode kernels.
    for (DType type : {DType::Q8_0, DType::Q4_0}) {
        const int64_t k = 224, rows = 21;
        const TestMat w = make_mat(type, k, rows);
        const int n_tok = 11;
        const auto xs = nasty_vec(static_cast<size_t>(n_tok * k));
        const size_t stride = act_row_bytes(type, k);
        std::vector<uint8_t> act(stride * n_tok);
        for (int t = 0; t < n_tok; ++t) quantize_row_q8_0(xs.data() + t * k, reinterpret_cast<block_q8_0*>(act.data() + t * stride), k);
        ActView all{act.data(), n_tok, k, stride};
        std::vector<float> batched(static_cast<size_t>(n_tok) * rows), single(batched.size());
        matmul_range(w.view(), all, batched.data(), rows, 0, rows);
        for (int t = 0; t < n_tok; ++t) {
            ActView one{act.data() + t * stride, 1, k, stride};
            matmul_range(w.view(), one, single.data() + t * rows, rows, 0, rows);
        }
        CHECK(std::memcmp(batched.data(), single.data(), batched.size() * 4) == 0);
    }
}

TEST(q4_0_x8_repack_layout) {
    const int64_t k = 96, rows = 16, nb = k / 32;
    const auto blocks = rand_q4_blocks(static_cast<size_t>(rows * nb));
    std::vector<block_q4_0x8> packed(static_cast<size_t>(rows / 8 * nb));
    repack_q4_0_x8(blocks.data(), rows, nb, packed.data());
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const block_q4_0& src = blocks[static_cast<size_t>(r * nb + b)];
            const block_q4_0x8& dst = packed[static_cast<size_t>(r / 8 * nb + b)];
            CHECK_EQ(dst.d[r % 8], src.d);
            for (int e = 0; e < 32; ++e) {
                const int want = e < 16 ? (src.qs[e] & 15) : (src.qs[e - 16] >> 4);
                CHECK_EQ(q4_0_x8_get(dst, static_cast<int>(r % 8), e), want);
            }
        }
    }
}

TEST(matmul_q4_0_x8_matches_scalar_emulation_exactly) {
    // The SIMD x8 kernels must equal the scalar emulation bit for bit (same fma per block), for
    // every token count / tile shape, with and without precomputed block sums, and the result must
    // be close to the plain double-precision reference on the unpacked weights.
    for (int64_t k : {32, 96, 224, 896}) {
        const int64_t rows = 24;
        const TestMat w = make_mat(DType::Q4_0, k, rows);
        const int64_t nb = k / 32;
        std::vector<block_q4_0x8> packed(static_cast<size_t>(rows / 8 * nb));
        repack_q4_0_x8(reinterpret_cast<const block_q4_0*>(w.bytes.data()), rows, nb, packed.data());
        MatView xv = w.view();
        xv.x8 = reinterpret_cast<const uint8_t*>(packed.data());
        for (int n_tok : {1, 2, 3, 4, 5, 7, 9}) {
            const auto xs = nasty_vec(static_cast<size_t>(n_tok * k));
            const size_t stride = act_row_bytes(DType::Q4_0, k);
            std::vector<uint8_t> act(stride * n_tok);
            std::vector<int16_t> sums(static_cast<size_t>(n_tok * nb));
            for (int t = 0; t < n_tok; ++t) {
                auto* y = reinterpret_cast<block_q8_0*>(act.data() + t * stride);
                quantize_row_q8_0(xs.data() + t * k, y, k);
                q8_block_sums(y, nb, sums.data() + t * nb);
            }
            ActView with_sums{act.data(), n_tok, k, stride, sums.data(), static_cast<size_t>(nb)};
            ActView without{act.data(), n_tok, k, stride};
            std::vector<float> a(static_cast<size_t>(n_tok) * rows, -777.f), b = a, c = a, d = a;
            matmul_range(xv, with_sums, a.data(), rows, 8, 24);
            matmul_range(xv, without, b.data(), rows, 8, 24);
            ref::matmul_range(xv, without, c.data(), rows, 8, 24);
            ref::matmul_range(w.view(), without, d.data(), rows, 8, 24);
            CHECK(std::memcmp(a.data(), c.data(), a.size() * 4) == 0);
            CHECK(std::memcmp(b.data(), c.data(), b.size() * 4) == 0);
            for (int t = 0; t < n_tok; ++t) {
                for (int64_t r = 0; r < rows; ++r) {
                    const size_t i = static_cast<size_t>(t) * rows + r;
                    if (r < 8) {
                        CHECK_EQ(a[i], -777.f);  // outside the requested range: untouched
                        continue;
                    }
                    std::vector<float> wrow(static_cast<size_t>(k)), arow(static_cast<size_t>(k));
                    dequantize_row(DType::Q4_0, w.bytes.data() + static_cast<size_t>(r) * w.view().row_bytes, wrow.data(), k);
                    dequantize_row(DType::Q8_0, act.data() + static_cast<size_t>(t) * stride, arow.data(), k);
                    CHECK_NEAR(a[i], d[i], 1e-5 * abs_sum_f32(wrow.data(), arow.data(), static_cast<int>(k)) + 1e-6);
                }
            }
            // batched == one token at a time
            std::vector<float> single(a.size(), -777.f);
            for (int t = 0; t < n_tok; ++t) {
                ActView one{act.data() + t * stride, 1, k, stride, sums.data() + t * nb, static_cast<size_t>(nb)};
                matmul_range(xv, one, single.data() + t * rows, rows, 8, 24);
            }
            CHECK(std::memcmp(a.data(), single.data(), a.size() * 4) == 0);
        }
    }
}

TEST(matmul_non_multiple_of_8_float_k) {
    // F32/F16 rows whose length is not a multiple of the vector width exercise the scalar tail.
    for (DType type : {DType::F32, DType::F16}) {
        for (int64_t k : {5, 37, 100}) {
            const TestMat w = make_mat(type, k, 6);
            const int n_tok = 5;
            const auto xs = rand_vec(static_cast<size_t>(n_tok * k));
            ActView av{xs.data(), n_tok, k, static_cast<size_t>(k) * 4};
            std::vector<float> got(static_cast<size_t>(n_tok) * 6), want(got.size());
            matmul_range(w.view(), av, got.data(), 6, 0, 6);
            ref::matmul_range(w.view(), av, want.data(), 6, 0, 6);
            for (size_t i = 0; i < got.size(); ++i) CHECK_NEAR(got[i], want[i], 1e-4);
            ActView one{xs.data(), 1, k, static_cast<size_t>(k) * 4};
            matmul_range(w.view(), one, got.data(), 6, 0, 6);
            ref::matmul_range(w.view(), one, want.data(), 6, 0, 6);
            for (int i = 0; i < 6; ++i) CHECK_NEAR(got[i], want[i], 1e-4);
        }
    }
}

TEST(fast_expf_accuracy) {
    double worst = 0;
    for (int i = 0; i < 200000; ++i) {
        const float x = -87.f + 175.f * static_cast<float>(i) / 200000.f;
        const double want = std::exp(static_cast<double>(x));
        const double got = fast_expf(x);
        worst = std::max(worst, std::fabs(got - want) / want);
    }
    CHECK(worst < 4e-7);
    CHECK_EQ(fast_expf(-200.f), 0.0f);
    CHECK_EQ(fast_expf(-std::numeric_limits<float>::infinity()), 0.0f);
    CHECK_NEAR(fast_expf(0.f), 1.0, 1e-7);
}

TEST(silu_mul_matches_formula) {
    for (int n : {1, 7, 8, 9, 31, 64, 4864}) {
        const auto g = rand_vec(n, 3.0f), u = rand_vec(n);
        std::vector<float> out(n);
        silu_mul(g.data(), u.data(), out.data(), n);
        for (int i = 0; i < n; ++i) {
            const double s = g[i] / (1.0 + std::exp(-static_cast<double>(g[i])));
            CHECK_NEAR(out[i], s * u[i], 2e-6 * std::fabs(s * u[i]) + 1e-7);
        }
    }
}

TEST(rmsnorm_matches_double_reference) {
    for (int n : {1, 5, 64, 896, 2048}) {
        const auto x = rand_vec(n, 2.0f), w = rand_vec(n);
        std::vector<float> y(n);
        rmsnorm(x.data(), w.data(), y.data(), n, 1e-6f);
        double ss = 0;
        for (float v : x) ss += static_cast<double>(v) * v;
        const double scale = 1.0 / std::sqrt(ss / n + 1e-6);
        for (int i = 0; i < n; ++i) CHECK_NEAR(y[i], x[i] * scale * w[i], 1e-5 * std::fabs(x[i] * scale * w[i]) + 1e-7);
    }
}

TEST(softmax_scaled_properties) {
    for (int n : {1, 2, 7, 8, 9, 33, 100, 255}) {
        const int n_pad = (n + 31) / 32 * 32;
        const auto s = rand_vec(n, 4.0f);
        std::vector<float> p(n_pad + 8, 99.f);
        softmax_scaled(s.data(), p.data(), n, n_pad, 0.125f);
        double sum = 0, mx = -1e30;
        for (int i = 0; i < n; ++i) mx = std::max(mx, static_cast<double>(s[i]) * 0.125f);
        double den = 0;
        for (int i = 0; i < n; ++i) den += std::exp(static_cast<double>(s[i]) * 0.125f - mx);
        for (int i = 0; i < n; ++i) {
            sum += p[i];
            CHECK_NEAR(p[i], std::exp(static_cast<double>(s[i]) * 0.125f - mx) / den, 2e-6);
        }
        CHECK_NEAR(sum, 1.0, 3e-6);
        for (int i = n; i < n_pad; ++i) CHECK_EQ(p[i], 0.0f);  // padding is zeroed
        CHECK_EQ(p[n_pad], 99.0f);                              // and nothing is written past it
    }
}

TEST(rope_matches_direct_formula) {
    const int d = 64;
    const float base = 500000.f;
    std::vector<float> ff(d / 2);
    for (int i = 0; i < d / 2; ++i) ff[i] = 1.0f + 0.5f * i;  // arbitrary Llama-3-like factors
    for (bool use_ff : {false, true}) {
        for (bool neox : {false, true}) {
            for (int pos : {0, 1, 17, 511, 4000}) {
                std::vector<float> cs(d);
                rope_table(pos, d, base, use_ff ? ff.data() : nullptr, cs.data());
                const auto x = rand_vec(d);
                auto y = x;
                rope_apply(y.data(), d, cs.data(), neox);
                for (int i = 0; i < d / 2; ++i) {
                    const double theta = pos * std::pow(static_cast<double>(base), -2.0 * i / d) / (use_ff ? ff[i] : 1.0);
                    const int ia = neox ? i : 2 * i, ib = neox ? i + d / 2 : 2 * i + 1;
                    const double ea = x[ia] * std::cos(theta) - x[ib] * std::sin(theta);
                    const double eb = x[ia] * std::sin(theta) + x[ib] * std::cos(theta);
                    // the float theta recurrence limits accuracy at large positions
                    const double tol = 2e-3 * (pos > 1000 ? 1.0 : 0.05) + 1e-5;
                    CHECK_NEAR(y[ia], ea, tol);
                    CHECK_NEAR(y[ib], eb, tol);
                }
                // rotation preserves the norm of every pair
                for (int i = 0; i < d / 2; ++i) {
                    const int ia = neox ? i : 2 * i, ib = neox ? i + d / 2 : 2 * i + 1;
                    CHECK_NEAR(y[ia] * y[ia] + y[ib] * y[ib], x[ia] * x[ia] + x[ib] * x[ib], 1e-5);
                }
            }
        }
    }
}

TEST_MAIN()

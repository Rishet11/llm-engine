// End-to-end tests of the forward pass on a tiny randomly initialised model written to a
// temporary GGUF file (no external assets). The F32 engine is checked against an independent,
// naive double-precision transformer; the quantised and batched/threaded variants are checked
// against the engine's own invariants.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "fp16.h"
#include "gguf_builder.h"
#include "llm/engine.h"
#include "llm/model.h"
#include "quant.h"
#include "test_util.h"

using namespace llm;

namespace {

constexpr int E = 64, H = 4, KVH = 2, HD = 16, FF = 128, V = 64, NL = 2;
constexpr int QD = H * HD, KD = KVH * HD;

struct Mat {
    int rows = 0, cols = 0;  // rows = outputs, cols = inputs
    std::vector<float> w;    // row-major [rows][cols]
};

struct Layer {
    Mat wq, wk, wv, wo, gate, up, down;
    std::vector<float> attn_norm, ffn_norm, bq, bk, bv;
};

struct TinyModel {
    bool qwen = false;
    Mat embd;
    std::vector<float> out_norm;
    std::vector<Layer> layers;
};

std::mt19937 rng(2024);

Mat rand_mat(int rows, int cols, float scale) {
    std::normal_distribution<float> d(0.f, scale);
    Mat m;
    m.rows = rows;
    m.cols = cols;
    m.w.resize(static_cast<size_t>(rows) * cols);
    for (auto& x : m.w) x = d(rng);
    return m;
}

std::vector<float> rand_vec(int n, float mean, float scale) {
    std::normal_distribution<float> d(mean, scale);
    std::vector<float> v(static_cast<size_t>(n));
    for (auto& x : v) x = d(rng);
    return v;
}

TinyModel make_tiny(bool qwen) {
    TinyModel t;
    t.qwen = qwen;
    t.embd = rand_mat(V, E, 0.5f);
    t.out_norm = rand_vec(E, 1.f, 0.1f);
    for (int l = 0; l < NL; ++l) {
        Layer L;
        L.wq = rand_mat(QD, E, 0.15f);
        L.wk = rand_mat(KD, E, 0.15f);
        L.wv = rand_mat(KD, E, 0.15f);
        L.wo = rand_mat(E, QD, 0.15f);
        L.gate = rand_mat(FF, E, 0.15f);
        L.up = rand_mat(FF, E, 0.15f);
        L.down = rand_mat(E, FF, 0.1f);
        L.attn_norm = rand_vec(E, 1.f, 0.1f);
        L.ffn_norm = rand_vec(E, 1.f, 0.1f);
        if (qwen) {
            L.bq = rand_vec(QD, 0.f, 0.2f);
            L.bk = rand_vec(KD, 0.f, 0.2f);
            L.bv = rand_vec(KD, 0.f, 0.2f);
        }
        t.layers.push_back(std::move(L));
    }
    return t;
}

// ---- GGUF serialisation -----------------------------------------------------------------------

void add_matrix(testutil::GGUFBuilder& b, const std::string& name, const Mat& m, DType type) {
    std::vector<uint8_t> bytes;
    const size_t rb = dtype_row_bytes(type, m.cols);
    bytes.resize(rb * static_cast<size_t>(m.rows));
    for (int r = 0; r < m.rows; ++r) {
        const float* src = m.w.data() + static_cast<size_t>(r) * m.cols;
        uint8_t* dst = bytes.data() + static_cast<size_t>(r) * rb;
        switch (type) {
            case DType::F32: std::memcpy(dst, src, rb); break;
            case DType::F16:
                for (int i = 0; i < m.cols; ++i) reinterpret_cast<uint16_t*>(dst)[i] = fp32_to_fp16(src[i]);
                break;
            case DType::Q8_0: quantize_row_q8_0(src, reinterpret_cast<block_q8_0*>(dst), m.cols); break;
            case DType::Q4_0: quantize_row_q4_0_ref(src, reinterpret_cast<block_q4_0*>(dst), m.cols); break;
            default: throw std::runtime_error("unsupported test type");
        }
    }
    b.tensor(name, {m.cols, m.rows}, type, bytes.data(), bytes.size());
}

std::string write_model(const TinyModel& t, DType type) {
    testutil::GGUFBuilder b;
    const std::string arch = t.qwen ? "qwen2" : "llama";
    b.kv_str("general.architecture", arch).kv_str("general.name", "tiny");
    b.kv_u32(arch + ".context_length", 256).kv_u32(arch + ".embedding_length", E).kv_u32(arch + ".block_count", NL);
    b.kv_u32(arch + ".feed_forward_length", FF).kv_u32(arch + ".attention.head_count", H).kv_u32(arch + ".attention.head_count_kv", KVH);
    b.kv_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f).kv_f32(arch + ".rope.freq_base", 10000.f);
    add_matrix(b, "token_embd.weight", t.embd, type);
    b.tensor_f32("output_norm.weight", {E}, t.out_norm);
    for (int l = 0; l < NL; ++l) {
        const Layer& L = t.layers[static_cast<size_t>(l)];
        const std::string p = "blk." + std::to_string(l) + ".";
        b.tensor_f32(p + "attn_norm.weight", {E}, L.attn_norm);
        b.tensor_f32(p + "ffn_norm.weight", {E}, L.ffn_norm);
        add_matrix(b, p + "attn_q.weight", L.wq, type);
        add_matrix(b, p + "attn_k.weight", L.wk, type);
        add_matrix(b, p + "attn_v.weight", L.wv, type);
        add_matrix(b, p + "attn_output.weight", L.wo, type);
        add_matrix(b, p + "ffn_gate.weight", L.gate, type);
        add_matrix(b, p + "ffn_up.weight", L.up, type);
        add_matrix(b, p + "ffn_down.weight", L.down, type);
        if (t.qwen) {
            b.tensor_f32(p + "attn_q.bias", {QD}, L.bq);
            b.tensor_f32(p + "attn_k.bias", {KD}, L.bk);
            b.tensor_f32(p + "attn_v.bias", {KD}, L.bv);
        }
    }
    char path[] = "/tmp/llm_test_model_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) throw std::runtime_error("mkstemp failed");
    close(fd);
    b.write_file(path);
    return path;
}

struct Loaded {
    std::string path;
    std::unique_ptr<Model> model;
    ~Loaded() {
        model.reset();
        std::remove(path.c_str());
    }
};

std::unique_ptr<Loaded> load_tiny(const TinyModel& t, DType type, bool repack = true) {
    auto l = std::make_unique<Loaded>();
    l->path = write_model(t, type);
    Model::LoadOptions o;
    o.load_tokenizer = false;
    o.repack_q4_0 = repack;
    l->model = Model::load(l->path, o);
    return l;
}

// ---- naive reference forward pass (double precision, dequantised weights) -----------------------

std::vector<double> matvec(const Mat& m, const std::vector<double>& x) {
    std::vector<double> y(static_cast<size_t>(m.rows), 0.0);
    for (int r = 0; r < m.rows; ++r) {
        double s = 0;
        for (int c = 0; c < m.cols; ++c) s += static_cast<double>(m.w[static_cast<size_t>(r) * m.cols + c]) * x[static_cast<size_t>(c)];
        y[static_cast<size_t>(r)] = s;
    }
    return y;
}

std::vector<double> rmsnorm_ref(const std::vector<double>& x, const std::vector<float>& w) {
    double ss = 0;
    for (double v : x) ss += v * v;
    const double s = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + 1e-5);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * s * w[i];
    return y;
}

void rope_ref(double* v, int pos, bool neox) {
    for (int i = 0; i < HD / 2; ++i) {
        const double theta = pos * std::pow(10000.0, -2.0 * i / HD);
        const double c = std::cos(theta), s = std::sin(theta);
        double& a = neox ? v[i] : v[2 * i];
        double& b = neox ? v[i + HD / 2] : v[2 * i + 1];
        const double x0 = a, x1 = b;
        a = x0 * c - x1 * s;
        b = x0 * s + x1 * c;
    }
}

// Logits of every position of `toks`.
std::vector<std::vector<double>> reference_logits(const TinyModel& t, const std::vector<int32_t>& toks) {
    std::vector<std::vector<std::vector<double>>> kc(NL), vc(NL);  // [layer][pos][KD]
    std::vector<std::vector<double>> out;
    for (size_t pos = 0; pos < toks.size(); ++pos) {
        std::vector<double> x(E);
        for (int i = 0; i < E; ++i) x[static_cast<size_t>(i)] = t.embd.w[static_cast<size_t>(toks[pos]) * E + i];
        for (int l = 0; l < NL; ++l) {
            const Layer& L = t.layers[static_cast<size_t>(l)];
            auto xn = rmsnorm_ref(x, L.attn_norm);
            auto q = matvec(L.wq, xn), k = matvec(L.wk, xn), v = matvec(L.wv, xn);
            if (t.qwen) {
                for (int i = 0; i < QD; ++i) q[static_cast<size_t>(i)] += L.bq[static_cast<size_t>(i)];
                for (int i = 0; i < KD; ++i) {
                    k[static_cast<size_t>(i)] += L.bk[static_cast<size_t>(i)];
                    v[static_cast<size_t>(i)] += L.bv[static_cast<size_t>(i)];
                }
            }
            for (int h = 0; h < H; ++h) rope_ref(q.data() + h * HD, static_cast<int>(pos), t.qwen);
            for (int h = 0; h < KVH; ++h) rope_ref(k.data() + h * HD, static_cast<int>(pos), t.qwen);
            kc[static_cast<size_t>(l)].push_back(k);
            vc[static_cast<size_t>(l)].push_back(v);
            std::vector<double> ctx(QD, 0.0);
            for (int h = 0; h < H; ++h) {
                const int kvh = h / (H / KVH);
                std::vector<double> sc(pos + 1);
                double mx = -1e300;
                for (size_t p = 0; p <= pos; ++p) {
                    double s = 0;
                    for (int d = 0; d < HD; ++d) s += q[static_cast<size_t>(h * HD + d)] * kc[static_cast<size_t>(l)][p][static_cast<size_t>(kvh * HD + d)];
                    sc[p] = s / std::sqrt(static_cast<double>(HD));
                    mx = std::max(mx, sc[p]);
                }
                double den = 0;
                for (auto& s : sc) {
                    s = std::exp(s - mx);
                    den += s;
                }
                for (size_t p = 0; p <= pos; ++p)
                    for (int d = 0; d < HD; ++d) ctx[static_cast<size_t>(h * HD + d)] += sc[p] / den * vc[static_cast<size_t>(l)][p][static_cast<size_t>(kvh * HD + d)];
            }
            const auto o = matvec(L.wo, ctx);
            for (int i = 0; i < E; ++i) x[static_cast<size_t>(i)] += o[static_cast<size_t>(i)];
            xn = rmsnorm_ref(x, L.ffn_norm);
            const auto g = matvec(L.gate, xn), u = matvec(L.up, xn);
            std::vector<double> hbuf(FF);
            for (int i = 0; i < FF; ++i) hbuf[static_cast<size_t>(i)] = g[static_cast<size_t>(i)] / (1.0 + std::exp(-g[static_cast<size_t>(i)])) * u[static_cast<size_t>(i)];
            const auto d = matvec(L.down, hbuf);
            for (int i = 0; i < E; ++i) x[static_cast<size_t>(i)] += d[static_cast<size_t>(i)];
        }
        out.push_back(matvec(t.embd, rmsnorm_ref(x, t.out_norm)));
    }
    return out;
}

std::vector<int32_t> rand_tokens(int n) {
    std::vector<int32_t> t(static_cast<size_t>(n));
    for (auto& x : t) x = static_cast<int32_t>(rng() % V);
    return t;
}

Context make_ctx(const Model& m, int threads, int n_batch, KVType kv = KVType::F32, int n_ctx = 64) {
    ContextParams p;
    p.n_ctx = n_ctx;
    p.n_threads = threads;
    p.n_batch = n_batch;
    p.kv_type = kv;
    return Context(m, p);
}

// logits of all positions, evaluated in chunks of `chunk` tokens
std::vector<float> engine_logits(const Model& m, const std::vector<int32_t>& toks, int threads, int chunk, KVType kv = KVType::F32) {
    Context ctx = make_ctx(m, threads, 64, kv);
    std::vector<float> all;
    for (size_t i = 0; i < toks.size(); i += static_cast<size_t>(chunk)) {
        const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), toks.size() - i));
        ctx.eval(toks.data() + i, n, n);
        all.insert(all.end(), ctx.logits(), ctx.logits() + static_cast<size_t>(n) * V);
    }
    return all;
}

}  // namespace

TEST(f32_engine_matches_naive_reference) {
    for (bool qwen : {false, true}) {
        const TinyModel t = make_tiny(qwen);
        auto lm = load_tiny(t, DType::F32);
        const auto toks = rand_tokens(23);
        const auto want = reference_logits(t, toks);
        for (int chunk : {1, 5, 23}) {
            const auto got = engine_logits(*lm->model, toks, 2, chunk);
            double worst = 0;
            for (size_t p = 0; p < toks.size(); ++p)
                for (int v = 0; v < V; ++v) worst = std::max(worst, std::fabs(got[p * V + v] - want[p][static_cast<size_t>(v)]));
            CHECK(worst < 2e-4);
        }
    }
}

TEST(quantised_batched_equals_token_by_token_bitwise) {
    const TinyModel t = make_tiny(true);
    for (DType type : {DType::Q8_0, DType::Q4_0}) {
        auto lm = load_tiny(t, type);
        const auto toks = rand_tokens(21);
        const auto seq = engine_logits(*lm->model, toks, 1, 1);
        for (int chunk : {2, 4, 7, 21}) {
            const auto bat = engine_logits(*lm->model, toks, 1, chunk);
            CHECK(std::memcmp(seq.data(), bat.data(), seq.size() * 4) == 0);
        }
    }
}

TEST(results_do_not_depend_on_thread_count) {
    const TinyModel t = make_tiny(false);
    for (DType type : {DType::F32, DType::F16, DType::Q8_0, DType::Q4_0}) {
        auto lm = load_tiny(t, type);
        const auto toks = rand_tokens(17);
        const auto one = engine_logits(*lm->model, toks, 1, 1, KVType::F16);
        const auto many = engine_logits(*lm->model, toks, 3, 1, KVType::F16);
        CHECK(std::memcmp(one.data(), many.data(), one.size() * 4) == 0);
        const auto b1 = engine_logits(*lm->model, toks, 1, 17, KVType::F16);
        const auto b3 = engine_logits(*lm->model, toks, 3, 17, KVType::F16);
        CHECK(std::memcmp(b1.data(), b3.data(), b1.size() * 4) == 0);
    }
}

TEST(quantised_models_track_the_f32_model) {
    const TinyModel t = make_tiny(true);
    const auto toks = rand_tokens(19);
    auto ref = load_tiny(t, DType::F32);
    const auto want = engine_logits(*ref->model, toks, 1, 1);
    float lo = 1e30f, hi = -1e30f;
    for (float v : want) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    struct Case {
        DType type;
        double tol;  // max-abs error as a fraction of the logit range
    };
    for (const Case c : {Case{DType::F16, 0.01}, Case{DType::Q8_0, 0.05}, Case{DType::Q4_0, 0.35}}) {
        auto lm = load_tiny(t, c.type);
        const auto got = engine_logits(*lm->model, toks, 1, 1);
        double worst = 0;
        for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, static_cast<double>(std::fabs(got[i] - want[i])));
        CHECK(worst < c.tol * (hi - lo));
    }
}

TEST(q4_0_repacked_and_plain_layouts_agree) {
    const TinyModel t = make_tiny(false);
    auto packed = load_tiny(t, DType::Q4_0, true);
    auto plain = load_tiny(t, DType::Q4_0, false);
    CHECK(packed->model->layers()[0].wq.x8 != nullptr);
    CHECK(plain->model->layers()[0].wq.x8 == nullptr);
    CHECK(packed->model->output().x8 != nullptr);  // tied LM head gets its own repacked copy
    CHECK(packed->model->tok_embd().x8 == nullptr);
    const auto toks = rand_tokens(13);
    const auto a = engine_logits(*packed->model, toks, 2, 1);
    const auto b = engine_logits(*plain->model, toks, 2, 1);
    double worst = 0, range = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, static_cast<double>(std::fabs(a[i] - b[i])));
        range = std::max(range, static_cast<double>(std::fabs(a[i])));
    }
    CHECK(worst < 1e-3 * range);
}

TEST(f16_kv_cache_is_close_to_f32_and_reset_is_clean) {
    const TinyModel t = make_tiny(false);
    {
        // float weights isolate the effect of the cache precision (with Q8_0 activations a rounding
        // difference can flip a quantisation step and be amplified)
        auto lm = load_tiny(t, DType::F32);
        const auto toks = rand_tokens(31);
        const auto f32 = engine_logits(*lm->model, toks, 2, 1, KVType::F32);
        const auto f16 = engine_logits(*lm->model, toks, 2, 1, KVType::F16);
        double worst = 0, range = 0;
        for (size_t i = 0; i < f32.size(); ++i) {
            worst = std::max(worst, static_cast<double>(std::fabs(f32[i] - f16[i])));
            range = std::max(range, static_cast<double>(std::fabs(f32[i])));
        }
        CHECK(worst < 3e-3 * range);
        CHECK(worst > 0);  // the F16 cache really rounds
    }
    auto lm = load_tiny(t, DType::Q8_0);
    const auto toks = rand_tokens(20);
    // evaluating the same tokens again after reset() gives the same bits
    Context ctx = make_ctx(*lm->model, 2, 8, KVType::F16);
    ctx.eval(toks.data(), 20, 1);
    const std::vector<float> first(ctx.logits(), ctx.logits() + V);
    ctx.reset();
    CHECK_EQ(ctx.n_past(), 0);
    ctx.eval(toks.data(), 20, 1);
    CHECK(std::memcmp(first.data(), ctx.logits(), V * 4) == 0);
    CHECK_EQ(ctx.n_past(), 20);
}

TEST(context_rejects_bad_input) {
    const TinyModel t = make_tiny(false);
    auto lm = load_tiny(t, DType::F32);
    Context ctx = make_ctx(*lm->model, 1, 8, KVType::F32, 16);
    const auto toks = rand_tokens(17);
    CHECK_THROWS(ctx.eval(toks.data(), 17, 1));  // more tokens than n_ctx
    const int32_t bad = V;
    CHECK_THROWS(ctx.eval(&bad, 1, 1));  // outside the vocabulary
    const int32_t neg = -1;
    CHECK_THROWS(ctx.eval(&neg, 1, 1));
    ctx.eval(toks.data(), 3, 3);  // still usable
    CHECK_EQ(ctx.n_past(), 3);
}

TEST_MAIN()

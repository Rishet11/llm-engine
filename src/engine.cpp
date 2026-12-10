#include "llm/engine.h"

#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "fp16.h"
#include "kernels.h"
#include "quant.h"
#include "threadpool.h"

#if defined(LLM_AVX2)
#include <immintrin.h>
#endif

namespace llm {

namespace {

// 64-byte aligned, zero-initialised array (large allocations come straight from the kernel
// as zero pages, so an untouched KV cache costs no resident memory).
template <typename T>
class Array {
public:
    Array() = default;
    explicit Array(size_t n) { allocate(n); }
    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;
    Array(Array&& o) noexcept : p_(o.p_), n_(o.n_), mapped_(o.mapped_) {
        o.p_ = nullptr;
        o.n_ = 0;
        o.mapped_ = false;
    }
    Array& operator=(Array&& o) noexcept {
        if (this != &o) {
            release();
            p_ = o.p_;
            n_ = o.n_;
            mapped_ = o.mapped_;
            o.p_ = nullptr;
            o.n_ = 0;
            o.mapped_ = false;
        }
        return *this;
    }
    ~Array() { release(); }
    void allocate(size_t n) {
        release();
        n_ = n;
        if (n == 0) return;
        const size_t bytes = n * sizeof(T);
        if (bytes >= (1u << 20)) {
            void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) throw std::runtime_error("out of memory (mmap of " + std::to_string(bytes) + " bytes failed)");
            p_ = static_cast<T*>(p);
            mapped_ = true;
        } else {
            const size_t padded = (bytes + 63) / 64 * 64;
            void* p = std::aligned_alloc(64, padded);
            if (!p) throw std::bad_alloc();
            std::memset(p, 0, padded);
            p_ = static_cast<T*>(p);
        }
    }
    T* data() { return p_; }
    const T* data() const { return p_; }
    size_t size() const { return n_; }
    T& operator[](size_t i) { return p_[i]; }

private:
    void release() {
        if (!p_) return;
        if (mapped_) ::munmap(p_, n_ * sizeof(T));
        else std::free(p_);
        p_ = nullptr;
        mapped_ = false;
    }
    T* p_ = nullptr;
    size_t n_ = 0;
    bool mapped_ = false;
};

inline double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void f32_to_f16_row(const float* src, uint16_t* dst, int n) {
    int i = 0;
#ifdef LLM_AVX2
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#endif
    for (; i < n; ++i) dst[i] = fp32_to_fp16(src[i]);
}

inline int round_up(int x, int m) { return (x + m - 1) / m * m; }

struct MatJob {
    const Weight* w;
    float* out;
    int64_t ldo;
    const float* bias;
};

// Activations feeding a group of matmuls; the Q8_0 form is produced lazily (once per group).
struct ActSrc {
    const float* f = nullptr;
    int n = 0;
    int64_t k = 0;
    bool q8_ready = false;
    bool sums_ready = false;  // per-block int8 sums (needed by the Q4_0 x8 kernels)
};

}  // namespace

// =============================================================================================
// Context::Impl
// =============================================================================================

struct Context::Impl {
    const Model& m;
    ContextParams P;
    const ModelConfig& c;
    ThreadPool pool;

    int n_ctx_pad = 0;
    size_t kv_elt = 2;
    std::vector<Array<uint8_t>> kcache, vcache;  // per layer
    int n_past = 0;

    // scratch (sized for n_batch tokens)
    Array<float> x, xn, q, k, v, attn_out, tmp, gate, up, hbuf, rope_tab;
    Array<uint8_t> q8buf;
    Array<int16_t> q8sums;  // per token, per block: sum of the quants
    Array<float> attn_scratch;  // per thread: scores + probabilities
    std::vector<float> logits;
    int logits_rows = 0;

    bool profiling = false;
    ProfileStats prof;
    Context::DebugHook hook;
    void dbg(const char* name, int layer, const float* data, int n, int width) {
        if (hook) hook(name, layer, data, n, width);
    }

    Impl(const Model& model, const ContextParams& p)
        : m(model), P(p), c(model.cfg()), pool(std::max(1, p.n_threads)) {
        if (P.n_ctx < 1) throw std::invalid_argument("n_ctx must be positive");
        P.n_batch = std::max(1, std::min(P.n_batch, P.n_ctx));
        n_ctx_pad = round_up(P.n_ctx, 32);
        kv_elt = P.kv_type == KVType::F16 ? 2 : 4;
        const size_t kbytes = static_cast<size_t>(c.n_head_kv) * P.n_ctx * c.head_dim * kv_elt;
        const size_t vbytes = static_cast<size_t>(c.n_head_kv) * c.head_dim * n_ctx_pad * kv_elt;
        kcache.resize(static_cast<size_t>(c.n_layer));
        vcache.resize(static_cast<size_t>(c.n_layer));
        for (int l = 0; l < c.n_layer; ++l) {
            kcache[static_cast<size_t>(l)].allocate(kbytes);
            vcache[static_cast<size_t>(l)].allocate(vbytes);
        }
        const size_t nb = static_cast<size_t>(P.n_batch);
        const int max_k = std::max({c.n_embd, c.q_dim(), c.n_ff});
        x.allocate(nb * c.n_embd);
        xn.allocate(nb * c.n_embd);
        q.allocate(nb * c.q_dim());
        k.allocate(nb * c.kv_dim());
        v.allocate(nb * c.kv_dim());
        attn_out.allocate(nb * c.q_dim());
        tmp.allocate(nb * c.n_embd);
        gate.allocate(nb * c.n_ff);
        up.allocate(nb * c.n_ff);
        hbuf.allocate(nb * c.n_ff);
        rope_tab.allocate(nb * c.rope_dims);
        q8buf.allocate(nb * act_row_bytes(DType::Q8_0, max_k));
        q8sums.allocate(nb * static_cast<size_t>(max_k / kQK));
        attn_scratch.allocate(static_cast<size_t>(pool.size()) * 2 * (n_ctx_pad + 32));
    }

    // ---- helpers ------------------------------------------------------------------------

    template <typename F>
    void for_tokens(int n, F&& fn) {
        if (n == 1) {
            fn(0);
        } else {
            pool.parallel_for(n, [&](int i, int) { fn(i); });
        }
    }

    static MatView view(const Weight& w) {
        MatView mv;
        mv.type = w.type;
        mv.k = w.k;
        mv.n = w.n;
        mv.data = w.data;
        mv.row_bytes = w.row_bytes;
        mv.x8 = w.x8;
        return mv;
    }

    ActView act_view(ActSrc& a, DType wt) {
        ActView av;
        av.n_tok = a.n;
        av.k = a.k;
        if (uses_q8_acts(wt)) {
            const size_t stride = act_row_bytes(DType::Q8_0, a.k);
            if (!a.q8_ready) {
                const double t0 = profiling ? now_sec() : 0.0;
                for_tokens(a.n, [&](int i) {
                    quantize_row_q8_0(a.f + static_cast<size_t>(i) * a.k, reinterpret_cast<block_q8_0*>(q8buf.data() + i * stride), a.k);
                });
                a.q8_ready = true;
                if (profiling) prof.quant += now_sec() - t0;
            }
            av.data = q8buf.data();
            av.stride_bytes = stride;
            if (wt == DType::Q4_0) {
                const size_t nbk = static_cast<size_t>(a.k / kQK);
                if (!a.sums_ready) {
                    const double t0 = profiling ? now_sec() : 0.0;
                    for_tokens(a.n, [&](int i) {
                        q8_block_sums(reinterpret_cast<const block_q8_0*>(q8buf.data() + i * stride), static_cast<int64_t>(nbk), q8sums.data() + i * nbk);
                    });
                    a.sums_ready = true;
                    if (profiling) prof.quant += now_sec() - t0;
                }
                av.sums = q8sums.data();
                av.sums_stride = nbk;
            }
        } else {
            av.data = a.f;
            av.stride_bytes = static_cast<size_t>(a.k) * sizeof(float);
        }
        return av;
    }

    // Runs a group of matmuls sharing one activation matrix, split into row chunks that are
    // handed out dynamically to all threads.
    void run_matmuls(const MatJob* jobs, int nj, ActSrc& act) {
        MatView mv[4];
        ActView av[4];
        int chunk[4], nchunks[4];
        int total = 0;
        const int nth = pool.size();
        for (int j = 0; j < nj; ++j) {
            mv[j] = view(*jobs[j].w);
            av[j] = act_view(act, mv[j].type);
        }
        // Decode streams every weight once per token, so long contiguous chunks (good for the
        // prefetchers) win; prefill prefers chunks that stay in the L2 cache.
        const size_t target_bytes = act.n == 1 ? (256u << 10) : (160u << 10);
        int align[4];
        for (int j = 0; j < nj; ++j) {
            align[j] = mv[j].x8 ? 8 : 4;  // chunk boundaries must keep 8-row groups intact for x8 weights
            const int rows = static_cast<int>(std::max<size_t>(align[j], (target_bytes / mv[j].row_bytes) / align[j] * align[j]));
            chunk[j] = rows;
        }
        // make sure there is enough parallel slack
        for (;;) {
            total = 0;
            for (int j = 0; j < nj; ++j) {
                nchunks[j] = static_cast<int>((mv[j].n + chunk[j] - 1) / chunk[j]);
                total += nchunks[j];
            }
            if (total >= 3 * nth) break;
            bool shrunk = false;
            for (int j = 0; j < nj; ++j) {
                if (chunk[j] > align[j]) {
                    chunk[j] = std::max(align[j], chunk[j] / 2 / align[j] * align[j]);
                    shrunk = true;
                }
            }
            if (!shrunk) break;
        }
        pool.parallel_for(total, [&](int task, int) {
            int j = 0;
            while (task >= nchunks[j]) {
                task -= nchunks[j];
                ++j;
            }
            const int64_t r0 = static_cast<int64_t>(task) * chunk[j];
            const int64_t r1 = std::min<int64_t>(mv[j].n, r0 + chunk[j]);
            matmul_range(mv[j], av[j], jobs[j].out, jobs[j].ldo, r0, r1);
            if (jobs[j].bias) {
                for (int t = 0; t < act.n; ++t) {
                    float* o = jobs[j].out + static_cast<size_t>(t) * jobs[j].ldo;
                    for (int64_t r = r0; r < r1; ++r) o[r] += jobs[j].bias[r];
                }
            }
        });
    }

    void embed_row(int32_t id, float* dst) {
        if (id < 0 || id >= c.n_vocab) throw std::out_of_range("token id " + std::to_string(id) + " is outside the vocabulary");
        const Weight& w = m.tok_embd();
        dequantize_row(w.type, w.data + static_cast<size_t>(id) * w.row_bytes, dst, c.n_embd);
    }

    // ---- attention ------------------------------------------------------------------------

    void store_kv(int layer, int n, int pos0) {
        const int hd = c.head_dim, KD = c.kv_dim();
        uint8_t* kc = kcache[static_cast<size_t>(layer)].data();
        uint8_t* vc = vcache[static_cast<size_t>(layer)].data();
        // K: rows [kv_head][pos][head_dim]
        for_tokens(n, [&](int i) {
            const int pos = pos0 + i;
            for (int g = 0; g < c.n_head_kv; ++g) {
                const float* src = k.data() + static_cast<size_t>(i) * KD + static_cast<size_t>(g) * hd;
                const size_t off = (static_cast<size_t>(g) * P.n_ctx + pos) * hd;
                if (P.kv_type == KVType::F16) f32_to_f16_row(src, reinterpret_cast<uint16_t*>(kc) + off, hd);
                else std::memcpy(reinterpret_cast<float*>(kc) + off, src, static_cast<size_t>(hd) * sizeof(float));
            }
        });
        // V is stored transposed: rows [kv_head][head_dim][pos] so that the P*V product is a
        // contiguous dot product (as in llama.cpp's non-flash-attention path).
        const int rows = KD;
        const int per_task = 16;
        const int ntask = (rows + per_task - 1) / per_task;
        auto body = [&](int task, int) {
            const int r0 = task * per_task, r1 = std::min(rows, r0 + per_task);
            for (int r = r0; r < r1; ++r) {
                if (P.kv_type == KVType::F16) {
                    uint16_t* dst = reinterpret_cast<uint16_t*>(vc) + static_cast<size_t>(r) * n_ctx_pad + pos0;
                    for (int i = 0; i < n; ++i) dst[i] = fp32_to_fp16(v[static_cast<size_t>(i) * KD + r]);
                } else {
                    float* dst = reinterpret_cast<float*>(vc) + static_cast<size_t>(r) * n_ctx_pad + pos0;
                    for (int i = 0; i < n; ++i) dst[i] = v[static_cast<size_t>(i) * KD + r];
                }
            }
        };
        if (n == 1) {
            body(0, 0);
            for (int t = 1; t < ntask; ++t) body(t, 0);
        } else {
            pool.parallel_for(ntask, body);
        }
    }

    void attention(int layer, int n, int pos0) {
        const int hd = c.head_dim, QD = c.q_dim();
        const int group = c.n_head / c.n_head_kv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const uint8_t* kc = kcache[static_cast<size_t>(layer)].data();
        const uint8_t* vc = vcache[static_cast<size_t>(layer)].data();
        const bool f16 = P.kv_type == KVType::F16;
        const size_t scratch_stride = 2 * static_cast<size_t>(n_ctx_pad + 32);
        pool.parallel_for(n * c.n_head, [&](int item, int tid) {
            const int i = item / c.n_head, h = item % c.n_head;
            const int kvh = h / group;
            const int pos = pos0 + i;
            const int n_valid = pos + 1;
            const int n_pad = round_up(n_valid, 32);
            float* s = attn_scratch.data() + static_cast<size_t>(tid) * scratch_stride;
            float* p = s + (n_ctx_pad + 32);
            const float* qh = q.data() + static_cast<size_t>(i) * QD + static_cast<size_t>(h) * hd;
            if (f16) {
                const uint16_t* kb = reinterpret_cast<const uint16_t*>(kc) + static_cast<size_t>(kvh) * P.n_ctx * hd;
                for (int t = 0; t < n_valid; ++t) s[t] = vec_dot_f16_f32(kb + static_cast<size_t>(t) * hd, qh, hd);
            } else {
                const float* kb = reinterpret_cast<const float*>(kc) + static_cast<size_t>(kvh) * P.n_ctx * hd;
                for (int t = 0; t < n_valid; ++t) s[t] = vec_dot_f32(kb + static_cast<size_t>(t) * hd, qh, hd);
            }
            softmax_scaled(s, p, n_valid, n_pad, scale);
            float* out = attn_out.data() + static_cast<size_t>(i) * QD + static_cast<size_t>(h) * hd;
            if (f16) {
                const uint16_t* vb = reinterpret_cast<const uint16_t*>(vc) + static_cast<size_t>(kvh) * hd * n_ctx_pad;
                for (int d = 0; d < hd; ++d) out[d] = vec_dot_f16_f32(vb + static_cast<size_t>(d) * n_ctx_pad, p, n_pad);
            } else {
                const float* vb = reinterpret_cast<const float*>(vc) + static_cast<size_t>(kvh) * hd * n_ctx_pad;
                for (int d = 0; d < hd; ++d) out[d] = vec_dot_f32(vb + static_cast<size_t>(d) * n_ctx_pad, p, n_pad);
            }
        });
    }

    // ---- forward pass -------------------------------------------------------------------

    void forward(const int32_t* toks, int n, int pos0, int n_tail, float* logits_dst) {
        const int E = c.n_embd, QD = c.q_dim(), KD = c.kv_dim(), F = c.n_ff, hd = c.head_dim;
        const double t_begin = profiling ? now_sec() : 0.0;
        double t_mark = t_begin;
        auto lap = [&](double ProfileStats::*field) {
            if (!profiling) return;
            const double t = now_sec();
            prof.*field += t - t_mark;
            t_mark = t;
        };

        for (int i = 0; i < n; ++i) embed_row(toks[i], x.data() + static_cast<size_t>(i) * E);
        for_tokens(n, [&](int i) {
            rope_table(pos0 + i, c.rope_dims, c.rope_freq_base, m.rope_freqs(), rope_tab.data() + static_cast<size_t>(i) * hd);
        });
        lap(&ProfileStats::embed);
        dbg("inp_embd", -1, x.data(), n, E);

        for (int l = 0; l < c.n_layer; ++l) {
            const LayerWeights& L = m.layers()[static_cast<size_t>(l)];

            // --- attention block
            for_tokens(n, [&](int i) { rmsnorm(x.data() + static_cast<size_t>(i) * E, L.attn_norm, xn.data() + static_cast<size_t>(i) * E, E, c.rms_eps); });
            lap(&ProfileStats::norm);
            dbg("attn_norm", l, xn.data(), n, E);
            {
                ActSrc act{xn.data(), n, E, false};
                MatJob jobs[3] = {{&L.wq, q.data(), QD, L.bq}, {&L.wk, k.data(), KD, L.bk}, {&L.wv, v.data(), KD, L.bv}};
                run_matmuls(jobs, 3, act);
            }
            lap(&ProfileStats::qkv);
            if (hook) {
                dbg("Qpre", l, q.data(), n, QD);
                dbg("Kpre", l, k.data(), n, KD);
            }
            for_tokens(n, [&](int i) {
                const float* cs = rope_tab.data() + static_cast<size_t>(i) * hd;
                for (int h = 0; h < c.n_head; ++h) rope_apply(q.data() + static_cast<size_t>(i) * QD + static_cast<size_t>(h) * hd, hd, cs, c.rope_neox);
                for (int h = 0; h < c.n_head_kv; ++h) rope_apply(k.data() + static_cast<size_t>(i) * KD + static_cast<size_t>(h) * hd, hd, cs, c.rope_neox);
            });
            store_kv(l, n, pos0);
            lap(&ProfileStats::rope_cache);
            if (hook) {
                dbg("Qcur", l, q.data(), n, QD);
                dbg("Kcur", l, k.data(), n, KD);
                dbg("Vcur", l, v.data(), n, KD);
            }
            attention(l, n, pos0);
            lap(&ProfileStats::attention);
            dbg("attn_ctx", l, attn_out.data(), n, QD);
            {
                ActSrc act{attn_out.data(), n, QD, false};
                MatJob job = {&L.wo, tmp.data(), E, nullptr};
                run_matmuls(&job, 1, act);
            }
            dbg("attn_out", l, tmp.data(), n, E);
            for_tokens(n, [&](int i) { vec_add(x.data() + static_cast<size_t>(i) * E, tmp.data() + static_cast<size_t>(i) * E, E); });
            lap(&ProfileStats::wo);
            dbg("ffn_inp", l, x.data(), n, E);

            // --- feed-forward block
            for_tokens(n, [&](int i) { rmsnorm(x.data() + static_cast<size_t>(i) * E, L.ffn_norm, xn.data() + static_cast<size_t>(i) * E, E, c.rms_eps); });
            lap(&ProfileStats::norm);
            dbg("ffn_norm", l, xn.data(), n, E);
            {
                ActSrc act{xn.data(), n, E, false};
                MatJob jobs[2] = {{&L.ffn_gate, gate.data(), F, nullptr}, {&L.ffn_up, up.data(), F, nullptr}};
                run_matmuls(jobs, 2, act);
            }
            for_tokens(n, [&](int i) {
                silu_mul(gate.data() + static_cast<size_t>(i) * F, up.data() + static_cast<size_t>(i) * F, hbuf.data() + static_cast<size_t>(i) * F, F);
            });
            lap(&ProfileStats::ffn_up);
            {
                ActSrc act{hbuf.data(), n, F, false};
                MatJob job = {&L.ffn_down, tmp.data(), E, nullptr};
                run_matmuls(&job, 1, act);
            }
            dbg("ffn_out", l, tmp.data(), n, E);
            for_tokens(n, [&](int i) { vec_add(x.data() + static_cast<size_t>(i) * E, tmp.data() + static_cast<size_t>(i) * E, E); });
            lap(&ProfileStats::ffn_down);
            dbg("l_out", l, x.data(), n, E);
        }

        if (n_tail > 0) {
            const int first = n - n_tail;
            for_tokens(n_tail, [&](int i) {
                rmsnorm(x.data() + static_cast<size_t>(first + i) * E, m.output_norm(), xn.data() + static_cast<size_t>(i) * E, E, c.rms_eps);
            });
            lap(&ProfileStats::norm);
            dbg("result_norm", -1, xn.data(), n_tail, E);
            ActSrc act{xn.data(), n_tail, E, false};
            MatJob job = {&m.output(), logits_dst, c.n_vocab, nullptr};
            run_matmuls(&job, 1, act);
            lap(&ProfileStats::lm_head);
            dbg("result_output", -1, logits_dst, n_tail, c.n_vocab);
        }
        if (profiling) prof.tokens += n;
    }
};

// =============================================================================================
// Context
// =============================================================================================

Context::Context(const Model& model, const ContextParams& params) : impl_(new Impl(model, params)) {}
Context::~Context() = default;

void Context::reset() { impl_->n_past = 0; }
int Context::n_past() const { return impl_->n_past; }
const float* Context::logits() const { return impl_->logits.data(); }
int Context::n_vocab() const { return impl_->c.n_vocab; }
const Model& Context::model() const { return impl_->m; }
const ContextParams& Context::params() const { return impl_->P; }
void Context::parallel_for(int n_items, const std::function<void(int)>& fn) {
    impl_->pool.parallel_for(n_items, [&](int i, int) { fn(i); });
}
void Context::set_profiling(bool on) { impl_->profiling = on; }
void Context::set_debug_hook(DebugHook hook) { impl_->hook = std::move(hook); }
const ProfileStats& Context::profile() const { return impl_->prof; }
void Context::reset_profile() { impl_->prof = ProfileStats(); }

size_t Context::kv_bytes() const {
    size_t b = 0;
    for (size_t l = 0; l < impl_->kcache.size(); ++l) b += impl_->kcache[l].size() + impl_->vcache[l].size();
    return b;
}

void Context::eval(const int32_t* tokens, int n, int n_logits) {
    Impl& s = *impl_;
    if (n < 0 || n_logits < 0 || n_logits > n) throw std::invalid_argument("eval: invalid token/logit counts");
    if (s.n_past + n > s.P.n_ctx) {
        throw std::runtime_error("context overflow: " + std::to_string(s.n_past) + " + " + std::to_string(n) + " > n_ctx " + std::to_string(s.P.n_ctx));
    }
    const size_t nv = static_cast<size_t>(s.c.n_vocab);
    if (n_logits > 0 && s.logits.size() < static_cast<size_t>(n_logits) * nv) s.logits.resize(static_cast<size_t>(n_logits) * nv);
    s.logits_rows = n_logits;

    const int first_logit_tok = n - n_logits;  // index (within this call) of the first token with logits
    for (int start = 0; start < n; start += s.P.n_batch) {
        const int m = std::min(s.P.n_batch, n - start);
        const int end = start + m;
        const int tail = std::max(0, end - std::max(start, first_logit_tok));
        float* dst = nullptr;
        if (tail > 0) {
            const int row0 = std::max(start, first_logit_tok) - first_logit_tok;  // row of the first logit produced here
            dst = s.logits.data() + static_cast<size_t>(row0) * nv;
        }
        s.forward(tokens + start, m, s.n_past, tail, dst);
        s.n_past += m;
    }
}

}  // namespace llm

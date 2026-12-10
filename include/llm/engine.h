// Inference context: KV cache, scratch buffers, thread pool, and the transformer forward pass.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "llm/model.h"

namespace llm {

enum class KVType { F16, F32 };

struct ContextParams {
    int n_ctx = 2048;            // maximum number of positions held in the KV cache
    int n_threads = 1;           // total threads incl. the caller
    int n_batch = 512;           // maximum tokens per forward pass (larger evals are split)
    KVType kv_type = KVType::F16;
};

// Per-operation timing (seconds, summed over calls) when profiling is enabled.
struct ProfileStats {
    double embed = 0, norm = 0, quant = 0, qkv = 0, rope_cache = 0, attention = 0, wo = 0, ffn_up = 0, ffn_down = 0, lm_head = 0, other = 0;
    int64_t tokens = 0;
};

class Context {
public:
    Context(const Model& model, const ContextParams& params);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    // Forgets the cached sequence (positions restart at 0).
    void reset();
    int n_past() const;

    // Appends `n` tokens at positions n_past()..n_past()+n-1. Logits are produced for the last
    // `n_logits` of them (0 <= n_logits <= n) and are available through logits() as a row-major
    // [n_logits][n_vocab] array until the next eval(). Throws if the context would overflow.
    void eval(const int32_t* tokens, int n, int n_logits);

    const float* logits() const;
    int n_vocab() const;
    const Model& model() const;
    const ContextParams& params() const;

    // Runs fn(i) for i in [0, n_items) on the context's worker threads (dynamic distribution).
    // Handy for post-processing of logits; must not be called from inside fn or concurrently.
    void parallel_for(int n_items, const std::function<void(int)>& fn);

    // Bytes held by the KV cache.
    size_t kv_bytes() const;

    // Debug hook: called after the main ops of every layer with (name, layer, data, n_tokens, width);
    // `data` is a row-major [n_tokens][width] float array valid only during the call. Names:
    // inp_embd, attn_norm, Qcur, Kcur, Vcur (post-RoPE), attn_ctx (attention output before Wo),
    // attn_out, ffn_inp, ffn_norm, ffn_out, l_out, result_norm, result_output.
    using DebugHook = std::function<void(const char*, int, const float*, int, int)>;
    void set_debug_hook(DebugHook hook);

    void set_profiling(bool on);
    const ProfileStats& profile() const;
    void reset_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace llm

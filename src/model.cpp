#include "llm/model.h"

#include <algorithm>
#include <atomic>
#include <thread>

#include <cstring>

#include "kernels.h"
#include "quant.h"

namespace llm {

namespace {

const GGUFTensorInfo& need_tensor(const GGUFFile& g, const std::string& name) {
    const GGUFTensorInfo* t = g.find_tensor(name);
    if (!t) throw GGUFError("model is missing tensor '" + name + "'");
    return *t;
}

Weight make_weight(const GGUFFile& g, const std::string& name, int64_t k, int64_t n) {
    const GGUFTensorInfo& t = need_tensor(g, name);
    if (t.n_dims != 2 || t.ne[0] != k || t.ne[1] != n) {
        throw GGUFError("tensor '" + name + "' has shape [" + std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) +
                        "], expected [" + std::to_string(k) + ", " + std::to_string(n) + "]");
    }
    if (!matmul_supported(t.type)) {
        throw GGUFError("tensor '" + name + "' has unsupported type " + dtype_info(t.type).name +
                        " (supported weight types: f32, f16, q8_0, q4_0)");
    }
    Weight w;
    w.type = t.type;
    w.k = k;
    w.n = n;
    w.data = t.data;
    w.row_bytes = dtype_row_bytes(t.type, k);
    return w;
}

const float* make_f32_vec(const GGUFFile& g, const std::string& name, int64_t n) {
    const GGUFTensorInfo& t = need_tensor(g, name);
    if (t.type != DType::F32 || t.n_dims != 1 || t.ne[0] != n) {
        throw GGUFError("tensor '" + name + "' must be a float32 vector of length " + std::to_string(n));
    }
    if (reinterpret_cast<uintptr_t>(t.data) % alignof(float) != 0) throw GGUFError("tensor '" + name + "' is misaligned");
    return reinterpret_cast<const float*>(t.data);
}

std::string quant_from_file_type(int ft) {
    switch (ft) {
        case 0: return "f32";
        case 1: return "f16";
        case 2: return "q4_0";
        case 7: return "q8_0";
        default: return "";
    }
}

}  // namespace

std::unique_ptr<Model> Model::load(const std::string& path, const LoadOptions& opts) {
    std::unique_ptr<Model> m(new Model());
    m->path_ = path;
    m->gguf_ = GGUFFile::open(path);
    const GGUFFile& g = *m->gguf_;
    ModelConfig& c = m->cfg_;

    c.arch_name = g.get_string("general.architecture", "");
    if (c.arch_name == "llama") {
        c.arch = Arch::Llama;
        c.rope_neox = false;
    } else if (c.arch_name == "qwen2") {
        c.arch = Arch::Qwen2;
        c.rope_neox = true;
    } else {
        throw GGUFError("unsupported architecture '" + c.arch_name + "' (supported: llama, qwen2)");
    }
    const std::string a = c.arch_name + ".";
    auto req_int = [&](const char* key) -> int {
        const GGUFValue* v = g.find(a + key);
        if (!v) throw GGUFError(std::string("missing metadata key '") + a + key + "'");
        return static_cast<int>(v->as_int());
    };
    c.name = g.get_string("general.name", "");
    c.n_ctx_train = req_int("context_length");
    c.n_embd = req_int("embedding_length");
    c.n_layer = req_int("block_count");
    c.n_ff = req_int("feed_forward_length");
    c.n_head = req_int("attention.head_count");
    c.n_head_kv = static_cast<int>(g.get_int(a + "attention.head_count_kv", c.n_head));
    c.head_dim = static_cast<int>(g.get_int(a + "attention.key_length", c.n_embd / c.n_head));
    if (const GGUFValue* vl = g.find(a + "attention.value_length")) {
        if (vl->as_int() != c.head_dim) throw GGUFError("different key/value head sizes are not supported");
    }
    c.rms_eps = static_cast<float>(g.get_double(a + "attention.layer_norm_rms_epsilon", 1e-5));
    c.rope_freq_base = static_cast<float>(g.get_double(a + "rope.freq_base", 10000.0));
    c.rope_dims = static_cast<int>(g.get_int(a + "rope.dimension_count", c.head_dim));
    c.file_type = static_cast<int>(g.get_int("general.file_type", -1));
    if (c.n_head <= 0 || c.n_head_kv <= 0 || c.n_head % c.n_head_kv != 0) throw GGUFError("invalid attention head counts");
    if (c.rope_dims != c.head_dim || c.rope_dims % 2 != 0) throw GGUFError("partial rotary embeddings are not supported");
    if (g.has(a + "rope.scaling.type")) {
        const std::string st = g.get_string(a + "rope.scaling.type", "none");
        if (st != "none") throw GGUFError("rope scaling type '" + st + "' is not supported (Llama-3 style scaling via rope_freqs.weight is)");
    }
    if (g.has(a + "expert_count") && g.get_int(a + "expert_count", 0) > 1) throw GGUFError("mixture-of-experts models are not supported");

    const std::string embd_name = "token_embd.weight";
    const GGUFTensorInfo& te = need_tensor(g, embd_name);
    c.n_vocab = static_cast<int>(te.ne[1]);
    m->tok_embd_ = make_weight(g, "token_embd.weight", c.n_embd, c.n_vocab);
    if (g.find_tensor("output.weight")) {
        m->output_ = make_weight(g, "output.weight", c.n_embd, c.n_vocab);
        c.tied_embeddings = false;
    } else {
        m->output_ = m->tok_embd_;
        c.tied_embeddings = true;
    }
    m->output_norm_ = make_f32_vec(g, "output_norm.weight", c.n_embd);
    if (const GGUFTensorInfo* rf = g.find_tensor("rope_freqs.weight")) {
        if (rf->type != DType::F32 || rf->ne[0] < c.rope_dims / 2) throw GGUFError("rope_freqs.weight has unexpected shape/type");
        m->rope_freqs_ = reinterpret_cast<const float*>(rf->data);
    }

    const int64_t E = c.n_embd, QD = c.q_dim(), KD = c.kv_dim(), F = c.n_ff;
    m->layers_.resize(static_cast<size_t>(c.n_layer));
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        LayerWeights& L = m->layers_[static_cast<size_t>(l)];
        L.attn_norm = make_f32_vec(g, p + "attn_norm.weight", E);
        L.ffn_norm = make_f32_vec(g, p + "ffn_norm.weight", E);
        L.wq = make_weight(g, p + "attn_q.weight", E, QD);
        L.wk = make_weight(g, p + "attn_k.weight", E, KD);
        L.wv = make_weight(g, p + "attn_v.weight", E, KD);
        L.wo = make_weight(g, p + "attn_output.weight", QD, E);
        L.ffn_gate = make_weight(g, p + "ffn_gate.weight", E, F);
        L.ffn_up = make_weight(g, p + "ffn_up.weight", E, F);
        L.ffn_down = make_weight(g, p + "ffn_down.weight", F, E);
        if (g.find_tensor(p + "attn_q.bias")) L.bq = make_f32_vec(g, p + "attn_q.bias", QD);
        if (g.find_tensor(p + "attn_k.bias")) L.bk = make_f32_vec(g, p + "attn_k.bias", KD);
        if (g.find_tensor(p + "attn_v.bias")) L.bv = make_f32_vec(g, p + "attn_v.bias", KD);
        if (g.find_tensor(p + "attn_output.bias") || g.find_tensor(p + "ffn_down.bias")) {
            throw GGUFError("attention-output / FFN biases are not supported");
        }
    }

    c.quant = quant_from_file_type(c.file_type);
    if (c.quant.empty()) c.quant = dtype_info(m->layers_[0].ffn_down.type).name;

    if (opts.repack_q4_0) {
        std::vector<Weight*> todo;
        for (auto& L : m->layers_) {
            for (Weight* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.ffn_gate, &L.ffn_up, &L.ffn_down}) todo.push_back(w);
        }
        todo.push_back(&m->output_);
        m->repack_q4_0(todo);
    }

    if (opts.load_tokenizer) {
        m->tok_ = Tokenizer::from_gguf(g);
        if (m->tok_->n_vocab() > c.n_vocab) throw GGUFError("tokenizer vocabulary is larger than the embedding matrix");
    }
    return m;
}

size_t Model::weight_bytes() const {
    size_t b = 0;
    for (const auto& L : layers_) {
        for (const Weight* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.ffn_gate, &L.ffn_up, &L.ffn_down}) b += w->row_bytes * static_cast<size_t>(w->n);
    }
    b += output_.row_bytes * static_cast<size_t>(output_.n);
    return b;
}

}  // namespace llm

namespace llm {

// Builds the 8-row interleaved copy of every eligible Q4_0 matrix (rows % 8 == 0), mirroring what
// llama.cpp's CPU backend does. The embedding lookup keeps using the original row-major data, so
// a tied output matrix gets its own repacked copy.
void Model::repack_q4_0(const std::vector<Weight*>& weights) {
    struct Job {
        Weight* w;
        block_q4_0x8* dst;
    };
    std::vector<Job> jobs;
    for (Weight* w : weights) {
        if (w->type != DType::Q4_0 || w->n % 8 != 0 || w->k % kQK != 0) continue;
        const size_t bytes = static_cast<size_t>(w->n) * w->row_bytes;
        uint8_t* buf = static_cast<uint8_t*>(std::aligned_alloc(64, (bytes + 63) / 64 * 64));
        if (!buf) throw GGUFError("out of memory while repacking Q4_0 weights");
        packed_.emplace_back(buf);
        jobs.push_back({w, reinterpret_cast<block_q4_0x8*>(buf)});
    }
    if (jobs.empty()) return;

    // Row groups of all jobs are handed out to a few threads; each group is independent.
    struct Item {
        size_t job;
        int64_t rg;
    };
    std::vector<Item> items;
    for (size_t j = 0; j < jobs.size(); ++j) {
        for (int64_t rg = 0; rg < jobs[j].w->n / 8; rg += 64) items.push_back({j, rg});
    }
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= items.size()) return;
            const Job& jb = jobs[items[i].job];
            const int64_t nb = jb.w->k / kQK;
            const int64_t rg0 = items[i].rg, rg1 = std::min<int64_t>(jb.w->n / 8, rg0 + 64);
            const block_q4_0* src = reinterpret_cast<const block_q4_0*>(jb.w->data) + rg0 * 8 * nb;
            repack_q4_0_x8(src, (rg1 - rg0) * 8, nb, jb.dst + rg0 * nb);
        }
    };
    const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned t = 1; t < hw; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
    for (const Job& jb : jobs) jb.w->x8 = reinterpret_cast<const uint8_t*>(jb.dst);
}

}  // namespace llm

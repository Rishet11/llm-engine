// Model definition: hyper-parameters read from GGUF metadata and zero-copy views of the weights.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "llm/gguf.h"
#include "llm/tokenizer.h"

namespace llm {

// A weight matrix as it sits in the (memory-mapped) GGUF: `n` rows of `k` elements.
struct Weight {
    DType type = DType::F32;
    int64_t k = 0;  // row length (ggml ne[0])
    int64_t n = 0;  // number of rows (ggml ne[1])
    const uint8_t* data = nullptr;
    size_t row_bytes = 0;
    // Q4_0 matrices used as matmul operands are repacked at load time into the 8-row interleaved
    // layout of quant.h (block_q4_0x8); null when not repacked. `data` always stays valid.
    const uint8_t* x8 = nullptr;
};

struct LayerWeights {
    Weight wq, wk, wv, wo;
    Weight ffn_gate, ffn_up, ffn_down;
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* bq = nullptr;  // optional (Qwen2)
    const float* bk = nullptr;
    const float* bv = nullptr;
};

enum class Arch { Llama, Qwen2 };

struct ModelConfig {
    std::string arch_name;
    Arch arch = Arch::Llama;
    std::string name;            // general.name (informational)
    int n_vocab = 0;             // rows of the embedding matrix = logits width
    int n_ctx_train = 0;
    int n_embd = 0;
    int n_layer = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_ff = 0;
    float rms_eps = 1e-5f;
    float rope_freq_base = 10000.f;
    int rope_dims = 0;           // number of rotated dimensions per head
    bool rope_neox = false;      // false: adjacent pairs (Llama GGUF), true: split halves (Qwen2)
    bool tied_embeddings = false;
    int file_type = -1;          // general.file_type (llama.cpp ftype)
    std::string quant;           // "f32" | "f16" | "q8_0" | "q4_0" (from file_type, else dominant weight type)

    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }
};

class Model {
public:
    // Opens `path`, validates metadata and tensor shapes/types. Throws GGUFError / TokenizerError.
    struct LoadOptions {
        bool load_tokenizer = true;
        bool repack_q4_0 = true;  // build the 8-row interleaved copy of Q4_0 matmul weights (see Weight::x8)
    };
    static std::unique_ptr<Model> load(const std::string& path, const LoadOptions& opts);
    static std::unique_ptr<Model> load(const std::string& path, bool load_tokenizer = true) {
        LoadOptions o;
        o.load_tokenizer = load_tokenizer;
        return load(path, o);
    }

    const ModelConfig& cfg() const { return cfg_; }
    const GGUFFile& gguf() const { return *gguf_; }
    const Tokenizer& tokenizer() const { return *tok_; }
    bool has_tokenizer() const { return tok_ != nullptr; }
    const std::string& path() const { return path_; }

    const Weight& tok_embd() const { return tok_embd_; }
    const Weight& output() const { return output_; }  // == tok_embd() when embeddings are tied
    const float* output_norm() const { return output_norm_; }
    const float* rope_freqs() const { return rope_freqs_; }  // may be null
    const std::vector<LayerWeights>& layers() const { return layers_; }

    // Approximate bytes of weight data read per decoded token (used for bandwidth estimates).
    size_t weight_bytes() const;

private:
    Model() = default;
    void repack_q4_0(const std::vector<Weight*>& weights);
    std::string path_;
    std::unique_ptr<GGUFFile> gguf_;
    std::unique_ptr<Tokenizer> tok_;
    ModelConfig cfg_;
    Weight tok_embd_, output_;
    const float* output_norm_ = nullptr;
    const float* rope_freqs_ = nullptr;
    std::vector<LayerWeights> layers_;
    struct AlignedFree {
        void operator()(uint8_t* p) const { std::free(p); }
    };
    std::vector<std::unique_ptr<uint8_t, AlignedFree>> packed_;  // owns the repacked copies
};

}  // namespace llm

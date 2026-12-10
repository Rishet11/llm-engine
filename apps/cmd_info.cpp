#include <cstdio>
#include <map>

#include "commands.h"
#include "common.h"

int cmd_info(int argc, char** argv) {
    cli::Args a(argc, argv, 2, {});
    auto model = llm::Model::load(cli::require_model(a));
    const llm::ModelConfig& c = model->cfg();
    std::printf("name:            %s\n", c.name.c_str());
    std::printf("architecture:    %s (rope %s)\n", c.arch_name.c_str(), c.rope_neox ? "neox" : "normal");
    std::printf("quantization:    %s (file_type %d)\n", c.quant.c_str(), c.file_type);
    std::printf("layers:          %d\n", c.n_layer);
    std::printf("embedding:       %d\n", c.n_embd);
    std::printf("heads:           %d (kv %d, head_dim %d)\n", c.n_head, c.n_head_kv, c.head_dim);
    std::printf("ffn:             %d\n", c.n_ff);
    std::printf("vocab (logits):  %d\n", c.n_vocab);
    std::printf("context (train): %d\n", c.n_ctx_train);
    std::printf("rope freq base:  %g%s\n", static_cast<double>(c.rope_freq_base), model->rope_freqs() ? " (+ rope_freqs.weight)" : "");
    std::printf("rms eps:         %g\n", static_cast<double>(c.rms_eps));
    std::printf("tied embeddings: %s\n", c.tied_embeddings ? "yes" : "no");
    std::map<std::string, std::pair<int, size_t>> by_type;
    for (const auto& t : model->gguf().tensors()) {
        auto& e = by_type[llm::dtype_info(t.type).name];
        e.first++;
        e.second += t.nbytes;
    }
    for (const auto& kv : by_type) std::printf("tensors %-6s %4d  %.1f MiB\n", kv.first.c_str(), kv.second.first, static_cast<double>(kv.second.second) / (1 << 20));
    if (model->has_tokenizer()) {
        const auto& t = model->tokenizer();
        std::printf("tokenizer:       %d tokens, pre=%s, add_bos=%d, bos=%d eos=%d\n", t.n_vocab(), t.pre_name().c_str(), t.add_bos(), t.bos(), t.eos());
    }
    return 0;
}

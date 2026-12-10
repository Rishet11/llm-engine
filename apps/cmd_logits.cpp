#include <cstdio>

#include "commands.h"
#include "common.h"
#include "npy.h"

int cmd_logits(int argc, char** argv) {
    cli::Args a(argc, argv, 2, {"no-bos", "no-parse-special"});
    auto model = llm::Model::load(cli::require_model(a));
    const auto prompts = cli::read_prompts(a.str("prompts"));
    const long long idx = a.integer({"idx"}, 0);
    if (idx < 0 || static_cast<size_t>(idx) >= prompts.size()) throw cli::UsageError("--idx out of range");
    const std::string out = a.str("out");
    if (out.empty()) throw cli::UsageError("--out is required");

    const auto ids = model->tokenizer().encode(prompts[static_cast<size_t>(idx)], !a.flag("no-bos"), !a.flag("no-parse-special"));
    llm::ContextParams cp;
    cp.n_threads = cli::get_threads(a);
    cp.n_ctx = static_cast<int>(ids.size());
    cp.n_batch = static_cast<int>(a.integer({"batch", "b"}, static_cast<long long>(ids.size())));  // whole prompt in one batch
    // F32 KV cache by default so that the dump measures the model, not the cache precision.
    cp.kv_type = cli::parse_kv_type(a.str("kv-type"), llm::KVType::F32);
    llm::Context ctx(*model, cp);
    ctx.eval(ids.data(), static_cast<int>(ids.size()), static_cast<int>(ids.size()));
    cli::write_npy_f32(out, ctx.logits(), static_cast<int64_t>(ids.size()), ctx.n_vocab());
    std::fprintf(stderr, "wrote %s: [%zu, %d] float32 (kv %s)\n", out.c_str(), ids.size(), ctx.n_vocab(), cli::kv_name(cp.kv_type));
    return 0;
}

#include <chrono>
#include <cstdio>
#include <iostream>

#include "commands.h"
#include "common.h"
#include "llm/chat.h"
#include "llm/sampler.h"

namespace {

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// ---- batch / contract mode: greedy, exact n tokens, JSON lines -------------------------------

int generate_prompts(const cli::Args& a, const llm::Model& model, const std::string& prompts_path) {
    const auto prompts = cli::read_prompts(prompts_path);
    const int n_gen = static_cast<int>(a.integer({"n", "n-predict"}, 32));
    if (n_gen < 1) throw cli::UsageError("-n must be >= 1");
    const bool add_special = !a.flag("no-bos");
    const bool parse_special = !a.flag("no-parse-special");
    const llm::Tokenizer& tok = model.tokenizer();

    std::vector<std::vector<int32_t>> ids;
    size_t max_prompt = 1;
    for (const auto& p : prompts) {
        ids.push_back(tok.encode(p, add_special, parse_special));
        max_prompt = std::max(max_prompt, ids.back().size());
    }
    llm::ContextParams cp;
    cp.n_threads = cli::get_threads(a);
    cp.n_batch = static_cast<int>(a.integer({"batch", "b"}, 1));  // contract: prompt is evaluated one token at a time
    cp.kv_type = cli::parse_kv_type(a.str("kv-type"), llm::KVType::F16);
    cp.n_ctx = static_cast<int>(max_prompt) + n_gen + 1;
    llm::Context ctx(model, cp);

    const int nv = ctx.n_vocab();
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        ctx.reset();
        std::vector<int32_t> gen;
        std::vector<float> gaps;
        if (ids[pi].empty()) throw std::runtime_error("prompt " + std::to_string(pi) + " tokenizes to nothing");
        ctx.eval(ids[pi].data(), static_cast<int>(ids[pi].size()), 1);
        for (int i = 0; i < n_gen; ++i) {
            const float* lg = ctx.logits();
            const int32_t best = llm::argmax_token(lg, nv);
            float second = -INFINITY;
            for (int j = 0; j < nv; ++j) {
                if (j != best && lg[j] > second) second = lg[j];
            }
            gaps.push_back(lg[best] - second);
            gen.push_back(best);
            if (i + 1 < n_gen) ctx.eval(&best, 1, 1);
        }
        std::string line = "{\"prompt_idx\":" + std::to_string(pi) + ",\"prompt_ids\":" + cli::json_int_array(ids[pi]) +
                           ",\"gen_ids\":" + cli::json_int_array(gen) + ",\"text\":" + cli::json_string_utf8(tok.decode(gen, true)) + ",\"gap\":[";
        for (size_t i = 0; i < gaps.size(); ++i) line += (i ? "," : "") + cli::fmt_float(gaps[i]);
        line += "]}";
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
    }
    return 0;
}

// ---- friendly mode: stream text for one prompt (optionally chat-formatted) ---------------------

int generate_text(const cli::Args& a, const llm::Model& model, const std::string& prompt) {
    const llm::Tokenizer& tok = model.tokenizer();
    const bool chat = a.flag("chat");
    std::string text = prompt;
    if (chat) {
        const llm::ChatFormat fmt = llm::detect_chat_format(tok.chat_template());
        std::vector<llm::ChatMessage> msgs;
        if (a.has("system")) msgs.push_back({"system", a.str("system")});
        msgs.push_back({"user", prompt});
        text = llm::apply_chat_template(fmt, msgs, true, tok.chat_template());
    }
    const auto ids = tok.encode(text, !a.flag("no-bos"), true);
    const int n_gen = static_cast<int>(a.integer({"n", "n-predict"}, 128));

    llm::ContextParams cp;
    cp.n_threads = cli::get_threads(a);
    cp.n_batch = static_cast<int>(a.integer({"batch", "b"}, 512));
    cp.kv_type = cli::parse_kv_type(a.str("kv-type"), llm::KVType::F16);
    cp.n_ctx = static_cast<int>(a.integer({"c", "ctx"}, static_cast<long long>(ids.size()) + n_gen + 8));
    llm::Context ctx(model, cp);

    llm::SamplerParams sp;
    sp.temperature = static_cast<float>(a.number({"temp", "temperature"}, 0.0));
    sp.top_k = static_cast<int>(a.integer({"top-k"}, 40));
    sp.top_p = static_cast<float>(a.number({"top-p"}, 0.95));
    sp.repeat_penalty = static_cast<float>(a.number({"repeat-penalty"}, 1.0));
    sp.repeat_last_n = static_cast<int>(a.integer({"repeat-last-n"}, 64));
    // --seed N (N >= 0, 0 included) is reproducible; omitting it, or --seed -1, draws a random seed
    if (const long long s = a.integer({"seed"}, -1); s >= 0) sp.seed = static_cast<uint64_t>(s);
    llm::Sampler sampler(sp);

    std::fprintf(stderr, "[%zu prompt tokens, %d threads, kv %s]\n", ids.size(), cp.n_threads, cli::kv_name(cp.kv_type));
    if (!chat) std::fwrite(prompt.data(), 1, prompt.size(), stdout);

    const auto t0 = Clock::now();
    ctx.eval(ids.data(), static_cast<int>(ids.size()), 1);
    const auto t1 = Clock::now();
    std::vector<int32_t> history = ids;
    int generated = 0;
    for (; generated < n_gen; ++generated) {
        const int32_t next = sampler.sample(ctx.logits(), ctx.n_vocab(), history);
        if (tok.is_eog(next)) break;
        const std::string piece = tok.token_to_piece(next, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        history.push_back(next);
        if (generated + 1 < n_gen) ctx.eval(&next, 1, 1);
    }
    std::fputc('\n', stdout);
    const auto t2 = Clock::now();
    std::fprintf(stderr, "[prompt: %zu tokens in %.3f s (%.1f t/s); generation: %d tokens in %.3f s (%.1f t/s)]\n", ids.size(), secs(t0, t1),
                 static_cast<double>(ids.size()) / secs(t0, t1), generated, secs(t1, t2), generated / std::max(1e-9, secs(t1, t2)));
    return 0;
}

}  // namespace

int cmd_generate(int argc, char** argv) {
    cli::Args a(argc, argv, 2, {"json", "chat", "no-bos", "no-parse-special", "no-repack"});
    auto model = cli::load_model(a);
    if (a.has("prompts")) return generate_prompts(a, *model, a.str("prompts"));
    if (a.has("prompt") || a.has("p")) return generate_text(a, *model, a.str({"prompt", "p"}));
    throw cli::UsageError("one of --prompts FILE or --prompt TEXT is required");
}

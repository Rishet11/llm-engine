// `llm bench`: prompt-processing (pp) and token-generation (tg) throughput, with the semantics of
// llama-bench (see docs/CLI_CONTRACT.md section 5).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

#include "commands.h"
#include "common.h"

namespace {

using Clock = std::chrono::steady_clock;

struct Stats {
    std::vector<double> tps;
    double mean = 0, std = 0;
    void finish() {
        mean = 0;
        for (double v : tps) mean += v;
        mean /= static_cast<double>(tps.size());
        std = 0;
        if (tps.size() > 1) {
            for (double v : tps) std += (v - mean) * (v - mean);
            std = std::sqrt(std / static_cast<double>(tps.size() - 1));
        }
    }
    std::string json(int n_tokens) const {
        std::string s = "{\"n_tokens\":" + std::to_string(n_tokens) + ",\"tps\":[";
        for (size_t i = 0; i < tps.size(); ++i) s += (i ? "," : "") + cli::fmt_double(tps[i]);
        return s + "],\"mean\":" + cli::fmt_double(mean) + ",\"std\":" + cli::fmt_double(std) + "}";
    }
};

std::vector<int32_t> random_tokens(const llm::Model& m, int n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int32_t> t(static_cast<size_t>(n));
    const int nv = m.cfg().n_vocab;
    for (auto& x : t) x = static_cast<int32_t>(rng() % static_cast<uint64_t>(nv));
    // Token 0 is BOS when the model adds one (llama-bench behaviour).
    if (!t.empty() && m.has_tokenizer() && m.tokenizer().add_bos() && m.tokenizer().bos() >= 0) t[0] = m.tokenizer().bos();
    return t;
}

void print_profile(const char* title, const llm::ProfileStats& p) {
    const double tot = p.embed + p.norm + p.quant + p.qkv + p.rope_cache + p.attention + p.wo + p.ffn_up + p.ffn_down + p.lm_head + p.other;
    std::fprintf(stderr, "profile (%s): %.3f s over %lld tokens\n", title, tot, static_cast<long long>(p.tokens));
    struct Row { const char* n; double v; } rows[] = {{"embed", p.embed}, {"norm", p.norm}, {"act-quant", p.quant}, {"qkv", p.qkv},
        {"rope+kv", p.rope_cache}, {"attention", p.attention}, {"wo", p.wo}, {"ffn gate/up", p.ffn_up}, {"ffn down", p.ffn_down},
        {"lm head", p.lm_head}, {"other", p.other}};
    for (const auto& r : rows) std::fprintf(stderr, "  %-12s %8.3f s  %5.1f%%\n", r.n, r.v, tot > 0 ? 100.0 * r.v / tot : 0.0);
}

}  // namespace

int cmd_bench(int argc, char** argv) {
    cli::Args a(argc, argv, 2, {"json", "profile", "no-repack"});
    const std::string path = cli::require_model(a);
    const int n_prompt = static_cast<int>(a.integer({"p", "n-prompt"}, 512));
    const int n_gen = static_cast<int>(a.integer({"n", "n-gen"}, 128));
    const int reps = static_cast<int>(a.integer({"r", "repetitions"}, 5));
    const int threads = cli::get_threads(a);
    if (n_prompt < 0 || n_gen < 0 || reps < 1) throw cli::UsageError("-p/-n must be >= 0 and -r >= 1");
    const llm::KVType kv = cli::parse_kv_type(a.str("kv-type"), llm::KVType::F16);
    const bool profile = a.flag("profile");

    auto model = cli::load_model(a);
    const std::string base = path.substr(path.find_last_of('/') == std::string::npos ? 0 : path.find_last_of('/') + 1);

    Stats pp, tg;
    llm::ProfileStats pp_prof, tg_prof;

    if (n_prompt > 0) {
        llm::ContextParams cp;
        cp.n_ctx = n_prompt;
        cp.n_threads = threads;
        cp.n_batch = std::min(n_prompt, 512);
        cp.kv_type = kv;
        llm::Context ctx(*model, cp);
        const auto toks = random_tokens(*model, n_prompt, 1234);
        ctx.eval(toks.data(), n_prompt, 1);  // warm-up, excluded
        ctx.set_profiling(profile);
        for (int r = 0; r < reps; ++r) {
            ctx.reset();
            const auto t0 = Clock::now();
            ctx.eval(toks.data(), n_prompt, 1);
            const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
            pp.tps.push_back(n_prompt / dt);
        }
        pp.finish();
        pp_prof = ctx.profile();
    }
    if (n_gen > 0) {
        llm::ContextParams cp;
        cp.n_ctx = n_gen;
        cp.n_threads = threads;
        cp.n_batch = 1;
        cp.kv_type = kv;
        llm::Context ctx(*model, cp);
        const auto toks = random_tokens(*model, n_gen, 4321);
        ctx.eval(toks.data(), 1, 1);  // warm-up, excluded
        ctx.set_profiling(profile);
        for (int r = 0; r < reps; ++r) {
            ctx.reset();
            const auto t0 = Clock::now();
            for (int i = 0; i < n_gen; ++i) ctx.eval(&toks[static_cast<size_t>(i)], 1, 1);
            const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
            tg.tps.push_back(n_gen / dt);
        }
        tg.finish();
        tg_prof = ctx.profile();
    }

    if (a.flag("json")) {
        std::string s = "{\"model\":" + cli::json_string_utf8(base) + ",\"quant\":\"" + model->cfg().quant + "\",\"threads\":" + std::to_string(threads);
        if (n_prompt > 0) s += ",\"pp\":" + pp.json(n_prompt);
        if (n_gen > 0) s += ",\"tg\":" + tg.json(n_gen);
        s += "}";
        std::printf("%s\n", s.c_str());
    } else {
        std::printf("model %s (%s)  threads %d  kv %s  reps %d\n", base.c_str(), model->cfg().quant.c_str(), threads, cli::kv_name(kv), reps);
        if (n_prompt > 0) std::printf("  pp%-5d %9.2f +- %6.2f tok/s\n", n_prompt, pp.mean, pp.std);
        if (n_gen > 0) std::printf("  tg%-5d %9.2f +- %6.2f tok/s\n", n_gen, tg.mean, tg.std);
    }
    if (profile) {
        if (n_prompt > 0) print_profile("pp", pp_prof);
        if (n_gen > 0) print_profile("tg", tg_prof);
    }
    return 0;
}

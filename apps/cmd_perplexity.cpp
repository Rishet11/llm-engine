// `llm perplexity`: perplexity over a text file with the algorithm of llama-perplexity
// (non-strided path, see docs/CLI_CONTRACT.md section 6).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "commands.h"
#include "common.h"

namespace {

// -log softmax(logits)[tok] as llama-perplexity computes it: float max, expf terms summed in double.
double nll_of(const float* logits, int n_vocab, int tok) {
    float mx = logits[0];
    for (int i = 1; i < n_vocab; ++i) mx = std::max(mx, logits[i]);
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum += std::exp(logits[i] - mx);
    return -static_cast<double>(logits[tok] - mx - std::log(sum));
}

}  // namespace

int cmd_perplexity(int argc, char** argv) {
    cli::Args a(argc, argv, 2, {"json", "quiet"});
    const std::string path = cli::require_model(a);
    const std::string file = a.str({"f", "file"});
    if (file.empty()) throw cli::UsageError("-f FILE is required");
    const int n_ctx = static_cast<int>(a.integer({"c", "ctx-size"}, 512));
    const long long max_chunks = a.integer({"chunks"}, -1);
    const int threads = cli::get_threads(a);
    if (n_ctx < 4) throw cli::UsageError("-c must be >= 4");
    const llm::KVType kv = cli::parse_kv_type(a.str("kv-type"), llm::KVType::F16);
    const bool quiet = a.flag("quiet") || a.flag("json");

    auto model = llm::Model::load(path, true);
    const llm::Tokenizer& tok = model->tokenizer();
    const bool add_bos = tok.add_bos();
    const std::string text = cli::read_file(file);
    const std::vector<int32_t> tokens = tok.encode(text, add_bos, false);
    if (static_cast<int>(tokens.size()) < 2 * n_ctx) throw std::runtime_error("too few tokens (" + std::to_string(tokens.size()) + ") for -c " + std::to_string(n_ctx));

    int n_chunk = static_cast<int>(tokens.size()) / n_ctx;
    if (max_chunks > 0) n_chunk = static_cast<int>(std::min<long long>(n_chunk, max_chunks));
    const int first = n_ctx / 2;  // first scored position
    if (!quiet) std::fprintf(stderr, "perplexity: %zu tokens, %d chunks of %d, scoring positions %d..%d\n", tokens.size(), n_chunk, n_ctx, first, n_ctx - 2);

    llm::ContextParams cp;
    cp.n_ctx = n_ctx;
    cp.n_threads = threads;
    cp.n_batch = 512;
    cp.kv_type = kv;
    llm::Context ctx(*model, cp);
    const int nv = ctx.n_vocab();

    constexpr int kSub = 32;  // tokens per logits batch in the scored half
    std::vector<int32_t> chunk(static_cast<size_t>(n_ctx));
    std::vector<double> nll(static_cast<size_t>(kSub));
    double sum_nll = 0, sum_nll2 = 0;
    std::vector<double> per_chunk;
    long long count = 0;
    const auto t0 = std::chrono::steady_clock::now();

    for (int c = 0; c < n_chunk; ++c) {
        std::copy(tokens.begin() + static_cast<long>(c) * n_ctx, tokens.begin() + static_cast<long>(c + 1) * n_ctx, chunk.begin());
        if (add_bos) chunk[0] = tok.bos();
        ctx.reset();
        // Positions [0, first) need no logits.
        ctx.eval(chunk.data(), first, 0);
        double chunk_sum = 0;
        int chunk_count = 0;
        for (int start = first; start < n_ctx; start += kSub) {
            const int m = std::min(kSub, n_ctx - start);
            ctx.eval(chunk.data() + start, m, m);
            // The logits of position j score the token at j+1; the last position of the chunk is unused.
            const int n_score = std::min(m, n_ctx - 1 - start);
            ctx.parallel_for(n_score, [&](int i) {
                nll[static_cast<size_t>(i)] = nll_of(ctx.logits() + static_cast<size_t>(i) * nv, nv, chunk[static_cast<size_t>(start + i + 1)]);
            });
            for (int i = 0; i < n_score; ++i) {
                const double v = nll[static_cast<size_t>(i)];
                sum_nll += v;
                sum_nll2 += v * v;
                chunk_sum += v;
                ++chunk_count;
                ++count;
            }
        }
        per_chunk.push_back(chunk_sum / chunk_count);
        if (!quiet) {
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[%d/%d] ppl %.4f  (%.1f s)\n", c + 1, n_chunk, std::exp(sum_nll / static_cast<double>(count)), el);
        }
    }

    const double mean = sum_nll / static_cast<double>(count);
    const double ppl = std::exp(mean);
    const double var = sum_nll2 / static_cast<double>(count) - mean * mean;
    const double err = count > 1 ? ppl * std::sqrt(var / static_cast<double>(count - 1)) : 0.0;

    if (a.flag("json")) {
        std::string s = "{\"ppl\":" + cli::fmt_double(ppl) + ",\"ppl_err\":" + cli::fmt_double(err) + ",\"chunks\":" + std::to_string(n_chunk) +
                        ",\"ctx\":" + std::to_string(n_ctx) + ",\"nll_per_chunk\":[";
        for (size_t i = 0; i < per_chunk.size(); ++i) s += (i ? "," : "") + cli::fmt_double(per_chunk[i]);
        s += "]}";
        std::printf("%s\n", s.c_str());
    } else {
        std::printf("Final estimate: PPL = %.4f +/- %.5f\n", ppl, err);
    }
    return 0;
}

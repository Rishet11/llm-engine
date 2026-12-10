// llama_ref: reference harness on top of libllama (llama.cpp v1.1.1), CPU only.
//
//   llama_ref gen     --model M.gguf --prompts F [-n 32] [-t T] [--fa off|on|auto] [--prompt-batch 1]
//                     [--no-repack] [--out FILE] [--meta FILE]
//        JSON lines {"prompt_idx","prompt_ids","gen_ids","text","gap","first_eog"}; greedy (argmax over the raw float logits,
//        ties -> lowest token id), exactly n tokens per prompt (no early stop), prompt evaluated --prompt-batch tokens at a
//        time (default 1, i.e. the n=1 GEMV path for every token, see docs/CLI_CONTRACT.md).
//   llama_ref tok     --model M.gguf --prompts F [--no-bos]              JSON lines {"prompt_idx","prompt_ids"}
//   llama_ref tokfile --model M.gguf --file F [--no-bos] [--no-parse-special]   {"ids":[...]}
//   llama_ref logits  --model M.gguf --prompts F --idx i --out out.npy [-t T] [--fa off|on|auto] [--prompt-batch N]
//        all-position logits of prompt i, float32 .npy [n_tokens, n_vocab]; default = the whole prompt in one ubatch (the
//        batched GEMM paths), --prompt-batch 1 = one token per decode (the n=1 GEMV paths, same numerics as `gen`)
//
// Context parameters used (numerics depend on them): n_gpu_layers=0, KV cache type f16/f16, flash_attn explicitly pinned
// (default OFF here; llama.cpp's own default is AUTO), n_batch=n_ubatch=--prompt-batch (gen, default 1; logits, default n_tokens),
// n_seq_max=1, n_threads=n_threads_batch=T, mmap on, weight repack (use_extra_bufts) on unless --no-repack.
// Everything llama.cpp logs is captured; the lines that identify the resolved configuration go into the --meta JSON.

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

// ----------------------------------------------------------------------------------------------------- helpers

static std::vector<std::string> g_log_lines;

static void log_cb(enum ggml_log_level level, const char * text, void *) {
    std::string s(text);
    g_log_lines.push_back(s);
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(2);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// prompt file: one prompt per line; escapes \n \t \r \\ decoded, other backslashes literal (docs/CLI_CONTRACT.md 1.1)
static std::vector<std::string> read_prompts(const std::string & path) {
    std::string data = read_file(path);
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < data.size()) {
        size_t nl = data.find('\n', pos);
        std::string line = data.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? data.size() : nl + 1;
        std::string d;
        for (size_t i = 0; i < line.size(); i++) {
            if (line[i] == '\\' && i + 1 < line.size()) {
                char c = line[i + 1];
                if (c == 'n') { d += '\n'; i++; continue; }
                if (c == 't') { d += '\t'; i++; continue; }
                if (c == 'r') { d += '\r'; i++; continue; }
                if (c == '\\') { d += '\\'; i++; continue; }
            }
            d += line[i];
        }
        out.push_back(d);
    }
    return out;
}

// JSON string escape; invalid UTF-8 bytes are replaced by U+FFFD so the output is always valid JSON/UTF-8
static std::string json_str(const std::string & s) {
    std::string o = "\"";
    size_t i = 0;
    auto cont = [&](size_t k) { return k < s.size() && ((unsigned char) s[k] & 0xC0) == 0x80; };
    while (i < s.size()) {
        unsigned char c = s[i];
        if (c == '"')       { o += "\\\""; i++; }
        else if (c == '\\') { o += "\\\\"; i++; }
        else if (c == '\n') { o += "\\n"; i++; }
        else if (c == '\r') { o += "\\r"; i++; }
        else if (c == '\t') { o += "\\t"; i++; }
        else if (c < 0x20)  { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; i++; }
        else if (c < 0x80)  { o += (char) c; i++; }
        else {
            size_t n = (c >= 0xF0 && c < 0xF8) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC2 && c < 0xE0) ? 2 : 0;
            bool ok = n > 0 && c < 0xF8;
            for (size_t k = 1; ok && k < n; k++) ok = cont(i + k);
            if (ok) { o.append(s, i, n); i += n; }
            else    { o += "\xEF\xBF\xBD"; i++; }
        }
    }
    return o + "\"";
}

static std::string ints_json(const std::vector<int32_t> & v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); i++) { o += (i ? "," : ""); o += std::to_string(v[i]); }
    return o + "]";
}

static std::string floats_json(const std::vector<float> & v) {
    std::string o = "[";
    char b[64];
    for (size_t i = 0; i < v.size(); i++) { snprintf(b, sizeof b, "%s%.9g", i ? "," : "", v[i]); o += b; }
    return o + "]";
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special, bool parse_special) {
    std::vector<llama_token> toks(text.size() + 8);
    int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), add_special, parse_special);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), add_special, parse_special);
    }
    if (n < 0) { fprintf(stderr, "tokenization failed\n"); exit(3); }
    toks.resize(n);
    return toks;
}

static std::string detok(const llama_vocab * vocab, const std::vector<llama_token> & t) {
    if (t.empty()) return "";
    std::string s(t.size() * 16 + 64, '\0');
    int n = llama_detokenize(vocab, t.data(), (int32_t) t.size(), &s[0], (int32_t) s.size(), false, true);
    if (n < 0) {
        s.resize(-n);
        n = llama_detokenize(vocab, t.data(), (int32_t) t.size(), &s[0], (int32_t) s.size(), false, true);
    }
    s.resize(n < 0 ? 0 : n);
    return s;
}

static void write_npy(const std::string & path, const float * data, size_t rows, size_t cols) {
    char hdr[256];
    int hl = snprintf(hdr, sizeof hdr, "{'descr': '<f4', 'fortran_order': False, 'shape': (%zu, %zu), }", rows, cols);
    std::string h(hdr, hl);
    size_t total = 10 + h.size() + 1;
    size_t pad = (64 - total % 64) % 64;
    h.append(pad, ' ');
    h += '\n';
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(2); }
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    fwrite(magic, 1, 8, f);
    uint16_t len = (uint16_t) h.size();
    fwrite(&len, 2, 1, f);
    fwrite(h.data(), 1, h.size(), f);
    fwrite(data, sizeof(float), rows * cols, f);
    fclose(f);
}

struct args_t {
    std::string cmd, model, prompts, file, out, meta;
    int  n = 32, threads = 8, idx = 0, prompt_batch = 0;   // 0 = unset: gen -> 1 token at a time, logits -> whole prompt
    std::string fa = "off";
    bool no_bos = false, no_parse_special = false, no_repack = false;
};

static args_t parse(int argc, char ** argv) {
    args_t a;
    if (argc < 2) { fprintf(stderr, "usage: llama_ref {gen|tok|tokfile|logits} --model M ...\n"); exit(1); }
    a.cmd = argv[1];
    for (int i = 2; i < argc; i++) {
        std::string k = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(1); } return argv[++i]; };
        if (k == "--model" || k == "-m") a.model = val();
        else if (k == "--prompts") a.prompts = val();
        else if (k == "--file" || k == "-f") a.file = val();
        else if (k == "--out") a.out = val();
        else if (k == "--meta") a.meta = val();
        else if (k == "-n") a.n = atoi(val().c_str());
        else if (k == "-t") a.threads = atoi(val().c_str());
        else if (k == "--idx") a.idx = atoi(val().c_str());
        else if (k == "--prompt-batch") a.prompt_batch = atoi(val().c_str());
        else if (k == "--fa") a.fa = val();
        else if (k == "--no-bos") a.no_bos = true;
        else if (k == "--no-parse-special") a.no_parse_special = true;
        else if (k == "--no-repack") a.no_repack = true;
        else { fprintf(stderr, "unknown arg %s\n", k.c_str()); exit(1); }
    }
    if (a.model.empty()) { fprintf(stderr, "--model required\n"); exit(1); }
    return a;
}

struct session {
    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_batch_ext * batch = nullptr;
    int n_vocab = 0;
    bool add_bos = false;
};

static session open_session(const args_t & a, uint32_t n_ctx, uint32_t n_batch) {
    session s;
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = !a.no_repack;
    s.model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!s.model) { fprintf(stderr, "failed to load model %s\n", a.model.c_str()); exit(4); }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_batch;
    cp.n_seq_max = 1;
    cp.n_threads = a.threads;
    cp.n_threads_batch = a.threads;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = a.fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : a.fa == "auto" ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.embeddings = false;
    s.ctx = llama_init_from_model(s.model, cp);
    if (!s.ctx) { fprintf(stderr, "failed to create context\n"); exit(4); }
    s.vocab = llama_model_get_vocab(s.model);
    s.n_vocab = llama_vocab_n_tokens(s.vocab);
    s.add_bos = llama_vocab_get_add_bos(s.vocab);
    s.batch = llama_batch_ext_init(s.ctx);
    return s;
}

static void write_meta(const args_t & a, const session & s, uint32_t n_ctx, uint32_t n_batch) {
    if (a.meta.empty()) return;
    std::string lines = "[";
    bool first = true;
    int n_repacked = 0;
    std::string fa_resolved = "n/a (pinned off)";
    for (auto & l : g_log_lines) {
        if (l.find("repack: repack tensor") != std::string::npos) { n_repacked++; continue; }
        if (l.find("Flash Attention enabled") != std::string::npos) fa_resolved = "enabled";
        if (l.find("Flash Attention not supported") != std::string::npos) fa_resolved = "disabled (unsupported)";
        if (a.fa == "off") fa_resolved = "disabled (pinned)";
        if (l.find("flash") != std::string::npos || l.find("Flash") != std::string::npos || l.find("n_ctx") != std::string::npos ||
            l.find("n_batch") != std::string::npos || l.find("n_ubatch") != std::string::npos || l.find("type_k") != std::string::npos ||
            l.find("repack") != std::string::npos || l.find("REPACK") != std::string::npos || l.find("CPU_REPACK") != std::string::npos ||
            l.find("freq_base") != std::string::npos || l.find("rope") != std::string::npos) {
            std::string t = l;
            while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
            lines += (first ? "" : ",") + json_str(t);
            first = false;
        }
    }
    lines += "]";
    std::ostringstream o;
    o << "{\"tool\":\"llama_ref\",\"llama_cpp\":\"v1.1.1 (1579b02545274244eb159d204218d8dfab37baf0)\","
      << "\"cmd\":" << json_str(a.cmd) << ",\"model\":" << json_str(a.model) << ",\"threads\":" << a.threads
      << ",\"flash_attn_requested\":" << json_str(a.fa) << ",\"type_k\":\"f16\",\"type_v\":\"f16\",\"n_gpu_layers\":0"
      << ",\"n_ctx\":" << n_ctx << ",\"n_batch\":" << n_batch << ",\"n_ubatch\":" << n_batch
      << ",\"weight_repack\":" << (a.no_repack ? "false" : "true") << ",\"n_repacked_tensors\":" << n_repacked
      << ",\"flash_attn_resolved\":" << json_str(fa_resolved)
      << ",\"n_vocab\":" << s.n_vocab << ",\"add_bos\":" << (s.add_bos ? "true" : "false")
      << ",\"bos\":" << llama_vocab_bos(s.vocab)
      << ",\"system_info\":" << json_str(llama_print_system_info())
      << ",\"relevant_log_lines\":" << lines << "}\n";
    std::ofstream f(a.meta);
    f << o.str();
}

static int decode_tokens(session & s, const llama_token * toks, int n, int pos0, bool last_logits_only, bool all_logits) {
    llama_batch_ext_clear(s.batch);
    for (int i = 0; i < n; i++) {
        int32_t idx = llama_batch_ext_add_token(s.batch, 0, toks[i]);
        if (idx < 0) { fprintf(stderr, "batch add failed (%d)\n", idx); return -100; }
        llama_pos p = pos0 + i;
        llama_batch_ext_set_pos(s.batch, idx, &p);
        bool out = all_logits || (last_logits_only && i == n - 1);
        llama_batch_ext_set_output_logits(s.batch, idx, out);
    }
    return llama_process(s.ctx, LLAMA_PROCESS_TYPE_DECODE, s.batch);
}

// ------------------------------------------------------------------------------------------------------- modes

static int do_gen(const args_t & a) {
    std::vector<std::string> prompts = read_prompts(a.prompts);
    // generous fixed context (prompts are short); the context size does not change the numerics
    // (padded/masked KV positions contribute exactly 0 to softmax and to the V sum)
    const uint32_t n_ctx = 2048;
    const int pbatch = a.prompt_batch > 0 ? a.prompt_batch : 1;
    session s = open_session(a, n_ctx, (uint32_t) pbatch);
    FILE * out = a.out.empty() ? stdout : fopen(a.out.c_str(), "w");
    if (!out) { fprintf(stderr, "cannot open %s\n", a.out.c_str()); return 2; }

    for (size_t pi = 0; pi < prompts.size(); pi++) {
        std::vector<llama_token> ids = tokenize(s.vocab, prompts[pi], s.add_bos, /*parse_special=*/true);
        if ((int) ids.size() + a.n + 1 > (int) n_ctx) { fprintf(stderr, "prompt %zu too long\n", pi); return 3; }
        llama_memory_clear(llama_get_memory(s.ctx), true);

        // prompt: --prompt-batch tokens at a time (default 1)
        int pos = 0;
        while (pos < (int) ids.size()) {
            int nb = std::min(pbatch, (int) ids.size() - pos);
            int r = decode_tokens(s, ids.data() + pos, nb, pos, /*last_logits_only=*/true, false);
            if (r != 0) { fprintf(stderr, "decode failed: %d\n", r); return 5; }
            pos += nb;
        }

        std::vector<int32_t> gen;
        std::vector<float> gap;
        int first_eog = -1;
        for (int step = 0; step < a.n; step++) {
            const float * lg = llama_get_logits_ith(s.ctx, -1);
            if (!lg) { fprintf(stderr, "no logits\n"); return 6; }
            int best = 0;
            float b1 = lg[0];
            for (int i = 1; i < s.n_vocab; i++) {
                if (lg[i] > b1) { b1 = lg[i]; best = i; }          // strict '>' => lowest index wins ties
            }
            float b2 = -INFINITY;
            for (int i = 0; i < s.n_vocab; i++) {
                if (i != best && lg[i] > b2) b2 = lg[i];
            }
            gen.push_back(best);
            gap.push_back(b1 - b2);
            if (first_eog < 0 && llama_vocab_is_eog(s.vocab, best)) first_eog = step;
            if (step + 1 < a.n) {
                llama_token t = best;
                int r = decode_tokens(s, &t, 1, (int) ids.size() + step, true, false);
                if (r != 0) { fprintf(stderr, "decode failed: %d\n", r); return 5; }
            }
        }
        std::vector<llama_token> gt(gen.begin(), gen.end());
        std::vector<int32_t> pids(ids.begin(), ids.end());
        fprintf(out, "{\"prompt_idx\":%zu,\"prompt_ids\":%s,\"gen_ids\":%s,\"text\":%s,\"gap\":%s,\"first_eog\":%d}\n", pi,
                ints_json(pids).c_str(), ints_json(gen).c_str(), json_str(detok(s.vocab, gt)).c_str(), floats_json(gap).c_str(), first_eog);
        fflush(out);
        fprintf(stderr, "prompt %zu: %zu prompt tokens, first gen ids %d %d %d\n", pi, ids.size(), gen.size() > 0 ? gen[0] : -1,
                gen.size() > 1 ? gen[1] : -1, gen.size() > 2 ? gen[2] : -1);
    }
    if (!a.out.empty()) fclose(out);
    write_meta(a, s, n_ctx, (uint32_t) pbatch);
    llama_batch_ext_free(s.batch);
    llama_free(s.ctx);
    llama_model_free(s.model);
    return 0;
}

static int do_tok(const args_t & a, bool file_mode) {
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) { fprintf(stderr, "failed to load vocab\n"); return 4; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    bool add = llama_vocab_get_add_bos(vocab) && !a.no_bos;
    if (file_mode) {
        std::string text = read_file(a.file);
        std::vector<llama_token> t = tokenize(vocab, text, add, !a.no_parse_special);
        std::vector<int32_t> v(t.begin(), t.end());
        printf("{\"ids\":%s}\n", ints_json(v).c_str());
    } else {
        std::vector<std::string> prompts = read_prompts(a.prompts);
        for (size_t i = 0; i < prompts.size(); i++) {
            std::vector<llama_token> t = tokenize(vocab, prompts[i], add, true);
            std::vector<int32_t> v(t.begin(), t.end());
            printf("{\"prompt_idx\":%zu,\"prompt_ids\":%s}\n", i, ints_json(v).c_str());
        }
    }
    llama_model_free(model);
    return 0;
}

static int do_logits(const args_t & a) {
    std::vector<std::string> prompts = read_prompts(a.prompts);
    if (a.idx < 0 || a.idx >= (int) prompts.size()) { fprintf(stderr, "bad --idx\n"); return 1; }
    if (a.out.empty()) { fprintf(stderr, "--out required\n"); return 1; }
    // need the token count first: use a vocab-only load for tokenization
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * vm = llama_model_load_from_file(a.model.c_str(), mp);
    if (!vm) return 4;
    const llama_vocab * vv = llama_model_get_vocab(vm);
    std::vector<llama_token> ids = tokenize(vv, prompts[a.idx], llama_vocab_get_add_bos(vv), true);
    llama_model_free(vm);
    uint32_t n = (uint32_t) ids.size();
    const uint32_t nb_max = a.prompt_batch > 0 ? std::min<uint32_t>((uint32_t) a.prompt_batch, n) : n;
    session s = open_session(a, n + 8, nb_max);
    std::vector<float> all((size_t) n * (size_t) s.n_vocab);
    for (uint32_t pos = 0; pos < n; pos += nb_max) {
        const uint32_t nb = std::min(nb_max, n - pos);
        int r = decode_tokens(s, ids.data() + pos, (int) nb, (int) pos, false, /*all_logits=*/true);
        if (r != 0) { fprintf(stderr, "decode failed: %d\n", r); return 5; }
        const float * lg = llama_get_logits(s.ctx);   // [nb][n_vocab], rows in batch order
        std::copy(lg, lg + (size_t) nb * (size_t) s.n_vocab, all.begin() + (size_t) pos * (size_t) s.n_vocab);
    }
    write_npy(a.out, all.data(), n, (size_t) s.n_vocab);
    fprintf(stderr, "wrote %s: [%u, %d] (ubatch %u)\n", a.out.c_str(), n, s.n_vocab, nb_max);
    write_meta(a, s, n + 8, nb_max);
    llama_batch_ext_free(s.batch);
    llama_free(s.ctx);
    llama_model_free(s.model);
    return 0;
}

int main(int argc, char ** argv) {
    args_t a = parse(argc, argv);
    if (a.cmd == "gen") return do_gen(a);
    if (a.cmd == "tok") return do_tok(a, false);
    if (a.cmd == "tokfile") return do_tok(a, true);
    if (a.cmd == "logits") return do_logits(a);
    fprintf(stderr, "unknown command %s\n", a.cmd.c_str());
    return 1;
}

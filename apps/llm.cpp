// llm - a small CPU LLM inference engine. Sub-commands: generate, tokenize, logits, bench,
// perplexity, info. See docs/CLI_CONTRACT.md for the machine-readable formats.
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

#include "cli_util.h"
#include "commands.h"

static void print_usage() {
    std::fprintf(stderr,
        "usage: llm <command> [options]\n"
        "\n"
        "commands:\n"
        "  generate    --model M.gguf (--prompts F | --prompt TEXT) [-n N] [-t T] [--json] [--chat] [-b BATCH]\n"
        "              sampling (--prompt only): [--temp T] [--top-k K] [--top-p P] [--repeat-penalty R] [--repeat-last-n N=64]\n"
        "              [--seed S] (omit or -1: random; any S >= 0, 0 included, is reproducible)\n"
        "  tokenize    --model M.gguf (--file F | --prompts F) [--no-bos] [--no-parse-special]\n"
        "  logits      --model M.gguf --prompts F --idx I --out out.npy [-t T]\n"
        "  bench       --model M.gguf [-p 512] [-n 128] [-r 5] [-t T] [--json]\n"
        "  perplexity  --model M.gguf -f FILE [-c 512] [--chunks K] [-t T] [--json]\n"
        "  info        --model M.gguf\n");
}

int main(int argc, char** argv) {
    if (argc < 2 || !std::strcmp(argv[1], "-h") || !std::strcmp(argv[1], "--help") || !std::strcmp(argv[1], "help")) {
        print_usage();
        return argc < 2 ? 2 : 0;
    }
    const std::string cmd = argv[1];
    try {
        if (cmd == "tokenize") return cmd_tokenize(argc, argv);
        if (cmd == "generate") return cmd_generate(argc, argv);
        if (cmd == "logits") return cmd_logits(argc, argv);
        if (cmd == "info") return cmd_info(argc, argv);
        if (cmd == "bench") return cmd_bench(argc, argv);
        if (cmd == "perplexity") return cmd_perplexity(argc, argv);
        std::fprintf(stderr, "llm: unknown command '%s'\n\n", cmd.c_str());
        print_usage();
        return 2;
    } catch (const cli::UsageError& e) {
        std::fprintf(stderr, "llm %s: %s\n", cmd.c_str(), e.what());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "llm %s: error: %s\n", cmd.c_str(), e.what());
        return 1;
    }
}

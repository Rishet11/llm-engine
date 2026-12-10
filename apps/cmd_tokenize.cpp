#include <cstdio>

#include "cli_util.h"
#include "commands.h"
#include "llm/gguf.h"
#include "llm/tokenizer.h"

int cmd_tokenize(int argc, char** argv) {
    cli::Args a(argc, argv, 2, {"no-bos", "no-parse-special", "json"});
    const std::string model = a.str({"model", "m"});
    if (model.empty()) throw cli::UsageError("--model is required");
    const bool add_special = !a.flag("no-bos");
    const bool parse_special = !a.flag("no-parse-special");

    auto gguf = llm::GGUFFile::open(model);
    auto tok = llm::Tokenizer::from_gguf(*gguf);

    if (a.has("prompts")) {
        const auto prompts = cli::read_prompts(a.str("prompts"));
        for (size_t i = 0; i < prompts.size(); ++i) {
            const auto ids = tok->encode(prompts[i], add_special, parse_special);
            std::printf("{\"prompt_idx\":%zu,\"prompt_ids\":%s}\n", i, cli::json_int_array(ids).c_str());
        }
        return 0;
    }
    if (a.has("file") || a.has("f")) {
        const std::string text = cli::read_file(a.str({"file", "f"}));
        const auto ids = tok->encode(text, add_special, parse_special);
        std::printf("{\"ids\":%s}\n", cli::json_int_array(ids).c_str());
        return 0;
    }
    throw cli::UsageError("one of --file or --prompts is required");
}

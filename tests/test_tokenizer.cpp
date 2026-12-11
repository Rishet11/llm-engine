#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gguf_builder.h"
#include "llm/gguf.h"
#include "llm/tokenizer.h"
#include "test_util.h"
#include "unicode.h"

using namespace llm;

namespace {

struct PretokCase {
    const char* text;
    std::vector<std::string> llama3;
    std::vector<std::string> qwen2;
};
const std::vector<PretokCase> kPretok = {
#include "pretok_cases.inc"
};

struct GoldenCase {
    const char* text;
    std::vector<int32_t> qwen;
    std::vector<int32_t> llama;
};
const std::vector<GoldenCase> kGolden = {
#include "tokenizer_golden.inc"
};

std::vector<std::string> split_to_strings(uni::PreTokenizer kind, const std::string& text) {
    std::vector<uint32_t> cpts;
    std::vector<size_t> starts;
    uni::decode_utf8(text, cpts, starts);
    const auto lens = uni::split_words(kind, cpts);
    std::vector<std::string> out;
    size_t pos = 0;
    for (size_t l : lens) {
        out.push_back(text.substr(starts[pos], starts[pos + l] - starts[pos]));
        pos += l;
    }
    return out;
}

}  // namespace

TEST(unicode_classes) {
    CHECK(uni::is_letter('a') && uni::is_letter('Z') && uni::is_letter(0xE9) && uni::is_letter(0x4E2D));
    CHECK(!uni::is_letter('1') && !uni::is_letter(' ') && !uni::is_letter('_'));
    CHECK(uni::is_number('7') && uni::is_number(0x0663) && uni::is_number(0xB2));
    CHECK(!uni::is_number('x'));
    CHECK(uni::is_whitespace(' ') && uni::is_whitespace('\t') && uni::is_whitespace(0x3000) && uni::is_whitespace(0x85));
    CHECK(!uni::is_whitespace('a') && !uni::is_whitespace(0x200B));
}

TEST(utf8_roundtrip_and_invalid) {
    std::vector<uint32_t> cp;
    std::vector<size_t> st;
    const std::string s = "a\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80";
    uni::decode_utf8(s, cp, st);
    CHECK_EQ(cp.size(), 4u);
    CHECK_EQ(cp[1], 0xE9u);
    CHECK_EQ(cp[3], 0x1F600u);
    CHECK_EQ(st.back(), s.size());
    std::string re;
    for (uint32_t c : cp) uni::append_utf8(re, c);
    CHECK_EQ(re, s);
    // invalid bytes decode one at a time, nothing is dropped
    const std::string bad = "x\xFF\xC3(\xE4\xB8";
    uni::decode_utf8(bad, cp, st);
    CHECK_EQ(st.back(), bad.size());
    CHECK_EQ(cp.size(), 6u);
    CHECK_EQ(cp[1], 0xFFFDu);
}

TEST(gpt2_byte_alphabet) {
    // printable ASCII maps to itself, space to U+0120, newline to U+010A
    CHECK_EQ(uni::byte_to_utf8('a'), std::string("a"));
    CHECK_EQ(uni::byte_to_utf8(' '), std::string("\xC4\xA0"));
    CHECK_EQ(uni::byte_to_utf8('\n'), std::string("\xC4\x8A"));
    for (int b = 0; b < 256; ++b) {
        std::vector<uint32_t> cp;
        std::vector<size_t> st;
        uni::decode_utf8(uni::byte_to_utf8(static_cast<uint8_t>(b)), cp, st);
        CHECK_EQ(cp.size(), 1u);
        CHECK_EQ(uni::utf8_cp_to_byte(cp[0]), b);
    }
    CHECK_EQ(uni::utf8_cp_to_byte(0x4E2D), -1);
}

TEST(pretokenizer_matches_python_regex) {
    size_t bad = 0;
    for (const auto& c : kPretok) {
        const auto l3 = split_to_strings(uni::PreTokenizer::Llama3, c.text);
        const auto q2 = split_to_strings(uni::PreTokenizer::Qwen2, c.text);
        if (l3 != c.llama3) {
            ++bad;
            std::printf("  llama3 mismatch for \"%s\"\n", c.text);
        }
        if (q2 != c.qwen2) {
            ++bad;
            std::printf("  qwen2 mismatch for \"%s\"\n", c.text);
        }
    }
    CHECK_EQ(bad, 0u);
    CHECK(kPretok.size() > 100);
}

// ---- synthetic vocabulary ---------------------------------------------------------------------

namespace {

// Byte-alphabet tokens + a few merges + two special tokens.
std::vector<uint8_t> make_tiny_vocab_gguf(const std::string& pre, bool with_bos) {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(uni::byte_to_utf8(static_cast<uint8_t>(b)));
        types.push_back(1);
    }
    const std::string G = uni::byte_to_utf8(' ');  // "Ġ"
    std::vector<std::string> merges;
    auto add_merge = [&](const std::string& l, const std::string& r) {
        merges.push_back(l + " " + r);
        tokens.push_back(l + r);
        types.push_back(1);
    };
    add_merge("h", "e");            // he   rank 0
    add_merge("l", "l");            // ll   rank 1
    add_merge("he", "ll");          // hell rank 2
    add_merge("hell", "o");         // hello rank 3
    add_merge(G, "w");              // Ġw   rank 4
    add_merge("o", "r");            // or   rank 5
    add_merge(G + "w", "or");       // Ġwor rank 6
    tokens.push_back("<|im_start|>");
    types.push_back(3);
    tokens.push_back("<|bos|>");
    types.push_back(3);
    const int bos_id = static_cast<int>(tokens.size()) - 1;

    testutil::GGUFBuilder b;
    b.kv_str("general.architecture", "llama")
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str("tokenizer.ggml.pre", pre)
        .kv_str_arr("tokenizer.ggml.tokens", tokens)
        .kv_i32_arr("tokenizer.ggml.token_type", types)
        .kv_str_arr("tokenizer.ggml.merges", merges)
        .kv_u32("tokenizer.ggml.bos_token_id", bos_id)
        .kv_u32("tokenizer.ggml.eos_token_id", bos_id);
    if (with_bos) b.kv_bool("tokenizer.ggml.add_bos_token", true);
    return b.build();
}

}  // namespace

TEST(bpe_merges_special_tokens_and_bos) {
    const auto img = make_tiny_vocab_gguf("qwen2", false);
    auto g = GGUFFile::from_memory(img.data(), img.size());
    auto tok = Tokenizer::from_gguf(*g);
    const int hello = tok->find_token("hello");
    const int wor = tok->find_token(uni::byte_to_utf8(' ') + "wor");
    const int im = tok->find_token("<|im_start|>");
    CHECK(hello >= 0 && wor >= 0 && im >= 0);
    const int d = tok->find_token("d");
    // "hello world": hello + Ġwor + l + d
    auto ids = tok->encode("hello world", true, true);
    CHECK((ids == std::vector<int32_t>{hello, wor, tok->find_token("l"), d}));
    CHECK_EQ(tok->decode(ids), std::string("hello world"));
    // qwen2 default: no BOS
    CHECK(!tok->add_bos());
    // special tokens parsed (or not)
    ids = tok->encode("a<|im_start|>hello", true, true);
    CHECK((ids == std::vector<int32_t>{tok->find_token("a"), im, hello}));
    ids = tok->encode("<|im_start|>", true, false);
    CHECK(ids.size() > 1);  // spelled out as ordinary bytes when parse_special=false
    CHECK_EQ(tok->decode(ids), std::string("<|im_start|>"));
    CHECK_EQ(tok->decode(std::vector<int32_t>{im}, false), std::string(""));
    CHECK_EQ(tok->decode(std::vector<int32_t>{im}, true), std::string("<|im_start|>"));
    // multi-byte characters survive a round trip through byte-level BPE
    const std::string utf = "caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80";
    CHECK_EQ(tok->decode(tok->encode(utf, true, true)), utf);
    CHECK(tok->encode("", true, true).empty());
}

TEST(llama3_default_bos_and_ignore_merges) {
    const auto img = make_tiny_vocab_gguf("llama-bpe", false);
    auto g = GGUFFile::from_memory(img.data(), img.size());
    auto tok = Tokenizer::from_gguf(*g);
    CHECK(tok->add_bos());  // llama-bpe defaults to add_bos = true
    auto ids = tok->encode("hello", true, true);
    CHECK_EQ(ids.size(), 2u);
    CHECK_EQ(ids[0], tok->bos());
    CHECK_EQ(ids[1], tok->find_token("hello"));
    ids = tok->encode("hello", false, true);  // --no-bos
    CHECK_EQ(ids.size(), 1u);
}

TEST(tokenizer_rejects_unsupported) {
    testutil::GGUFBuilder b;
    b.kv_str("tokenizer.ggml.model", "llama");
    const auto img = b.build();
    auto g = GGUFFile::from_memory(img.data(), img.size());
    CHECK_THROWS(Tokenizer::from_gguf(*g));
}

// ---- real models: reported as SKIPPED when the GGUFs are not present (LLM_REQUIRE_MODELS=1 makes that a failure) ------

namespace {
// $LLM_MODELS_DIR, else $LLM_ASSETS/models, else /tmp/llm-assets/models (see scripts/setup_assets.sh)
std::string models_dir() {
    if (const char* e = std::getenv("LLM_MODELS_DIR")) return e;
    if (const char* a = std::getenv("LLM_ASSETS")) return std::string(a) + "/models";
    return "/tmp/llm-assets/models";
}
void run_golden(const char* file, bool qwen) {
    const std::string path = models_dir() + "/" + file;
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        std::fclose(f);
    } else {
        SKIP(path + " not found (set LLM_MODELS_DIR or LLM_ASSETS)");
        return;
    }
    auto g = GGUFFile::open(path);
    auto tok = Tokenizer::from_gguf(*g);
    for (const auto& c : kGolden) {
        const auto ids = tok->encode(c.text, /*add_special=*/true, /*parse_special=*/true);
        const auto& want = qwen ? c.qwen : c.llama;
        if (ids != want) std::printf("  mismatch for text \"%.40s\"\n", c.text);
        CHECK(ids == want);
    }
}
}  // namespace

TEST(golden_ids_qwen2_5) { run_golden("qwen2.5-0.5b-instruct-q8_0.gguf", true); }
TEST(golden_ids_llama3_2) { run_golden("llama-3.2-1b-instruct-q8_0.gguf", false); }

TEST_MAIN()

// Byte-level BPE tokenizer (GGUF tokenizer.ggml.model == "gpt2") for the Llama-3 and Qwen2
// families. Behaviour mirrors llama.cpp's tokenizer: special-token partitioning, hand-written
// pre-tokenizer regexes, rank-ordered pair merging with a bigram queue, "ignore_merges" for
// Llama-3, and GPT-2 byte<->unicode (de)mapping.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "llm/gguf.h"

namespace llm {

struct TokenizerError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Tokenizer {
public:
    enum Attr : uint32_t {
        kNormal = 1u << 0,
        kUnknown = 1u << 1,
        kControl = 1u << 2,
        kUserDefined = 1u << 3,
        kUnused = 1u << 4,
        kByte = 1u << 5,
    };

    static std::unique_ptr<Tokenizer> from_gguf(const GGUFFile& gguf);
    ~Tokenizer();

    // Text -> ids. `add_special` adds BOS/EOS iff the model asks for them
    // (tokenizer.ggml.add_bos_token / add_eos_token). `parse_special` recognises literal
    // control tokens such as <|im_start|> inside the text and emits them as single ids.
    std::vector<int32_t> encode(const std::string& text, bool add_special, bool parse_special) const;

    // Ids -> bytes. Control/unknown tokens are rendered only when `special` is true.
    std::string decode(const int32_t* ids, size_t n, bool special = false) const;
    std::string decode(const std::vector<int32_t>& ids, bool special = false) const {
        return decode(ids.data(), ids.size(), special);
    }
    std::string token_to_piece(int32_t id, bool special = false) const;

    int32_t n_vocab() const { return static_cast<int32_t>(tokens_.size()); }
    const std::string& token_text(int32_t id) const { return tokens_.at(static_cast<size_t>(id)); }
    uint32_t token_attr(int32_t id) const { return attrs_.at(static_cast<size_t>(id)); }
    // Returns -1 if `text` is not a token.
    int32_t find_token(const std::string& text) const;

    int32_t bos() const { return bos_; }
    int32_t eos() const { return eos_; }
    int32_t eot() const { return eot_; }
    int32_t unk() const { return unk_; }
    int32_t pad() const { return pad_; }
    bool add_bos() const { return add_bos_; }
    bool add_eos() const { return add_eos_; }
    // End-of-generation token (eos, eot, <|im_end|>, <|eot_id|>, ...).
    bool is_eog(int32_t id) const { return eog_.count(id) != 0; }
    const std::string& pre_name() const { return pre_name_; }
    const std::string& chat_template() const { return chat_template_; }

private:
    Tokenizer();
    struct Impl;
    std::unique_ptr<Impl> impl_;

    std::vector<std::string> tokens_;
    std::vector<uint32_t> attrs_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    int32_t bos_ = -1, eos_ = -1, eot_ = -1, unk_ = -1, pad_ = -1;
    bool add_bos_ = false, add_eos_ = false;
    std::unordered_set<int32_t> eog_;
    std::string pre_name_;
    std::string chat_template_;
};

}  // namespace llm

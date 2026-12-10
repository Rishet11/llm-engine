#include "llm/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <queue>

#include "unicode.h"

namespace llm {

struct Tokenizer::Impl {
    uni::PreTokenizer pre = uni::PreTokenizer::Llama3;
    bool ignore_merges = false;
    std::unordered_map<std::string, int32_t> merge_rank;  // key: "left right" exactly as in GGUF
    std::vector<int32_t> special_cache;                   // token ids matched in raw text
};

Tokenizer::Tokenizer() : impl_(new Impl()) {}
Tokenizer::~Tokenizer() = default;

namespace {

uint32_t attr_from_type(int64_t t) {
    switch (t) {
        case 1: return Tokenizer::kNormal;
        case 2: return Tokenizer::kUnknown;
        case 3: return Tokenizer::kControl;
        case 4: return Tokenizer::kUserDefined;
        case 5: return Tokenizer::kUnused;
        case 6: return Tokenizer::kByte;
        default: return Tokenizer::kNormal;
    }
}

}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::from_gguf(const GGUFFile& g) {
    std::unique_ptr<Tokenizer> t(new Tokenizer());
    const std::string model = g.get_string("tokenizer.ggml.model", "");
    if (model != "gpt2") {
        throw TokenizerError("unsupported tokenizer.ggml.model '" + model +
                             "' (this engine implements byte-level BPE, i.e. 'gpt2')");
    }
    const GGUFValue* toks = g.find("tokenizer.ggml.tokens");
    if (!toks || !toks->is_array() || toks->elem_type != GGUFValueType::STRING) {
        throw TokenizerError("GGUF has no tokenizer.ggml.tokens string array");
    }
    t->tokens_ = toks->str_arr;
    const size_t n = t->tokens_.size();
    t->attrs_.assign(n, kNormal);
    if (const GGUFValue* ty = g.find("tokenizer.ggml.token_type")) {
        if (!ty->is_array() || ty->count != n) throw TokenizerError("tokenizer.ggml.token_type has wrong length");
        for (size_t i = 0; i < n; ++i) t->attrs_[i] = attr_from_type(ty->arr_int(i));
    }
    t->token_to_id_.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) t->token_to_id_.emplace(t->tokens_[i], static_cast<int32_t>(i));

    // Pre-tokenizer selection (names as written by llama.cpp's converter).
    t->pre_name_ = g.get_string("tokenizer.ggml.pre", "");
    const std::string& pre = t->pre_name_;
    bool default_add_bos = false;
    if (pre == "llama-bpe" || pre == "llama3" || pre == "llama-v3" || pre == "falcon3" || pre == "falcon-h1" ||
        pre == "midm-2.0" || pre == "jina-v5-nano") {
        t->impl_->pre = uni::PreTokenizer::Llama3;
        t->impl_->ignore_merges = true;
        default_add_bos = true;
    } else if (pre == "qwen2" || pre == "deepseek-r1-qwen" || pre == "kormo" || pre == "f2llmv2" ||
               pre == "domyn-edge") {
        t->impl_->pre = uni::PreTokenizer::Qwen2;
    } else {
        throw TokenizerError("unsupported tokenizer.ggml.pre '" + pre + "' (supported: llama-bpe, qwen2)");
    }

    // Merges.
    const GGUFValue* merges = g.find("tokenizer.ggml.merges");
    if (!merges || !merges->is_array() || merges->elem_type != GGUFValueType::STRING) {
        throw TokenizerError("GGUF has no tokenizer.ggml.merges string array");
    }
    t->impl_->merge_rank.reserve(merges->str_arr.size() * 2);
    for (size_t i = 0; i < merges->str_arr.size(); ++i) {
        const std::string& m = merges->str_arr[i];
        const size_t sp = m.find(' ', 1);
        if (sp == std::string::npos) throw TokenizerError("malformed BPE merge entry '" + m + "'");
        t->impl_->merge_rank.emplace(m, static_cast<int32_t>(i));  // first occurrence wins
    }

    auto id_key = [&](const char* key) -> int32_t {
        const GGUFValue* v = g.find(key);
        if (!v) return -1;
        const int64_t id = v->as_int();
        return (id >= 0 && id < static_cast<int64_t>(n)) ? static_cast<int32_t>(id) : -1;
    };
    t->bos_ = id_key("tokenizer.ggml.bos_token_id");
    t->eos_ = id_key("tokenizer.ggml.eos_token_id");
    t->eot_ = id_key("tokenizer.ggml.eot_token_id");
    t->unk_ = id_key("tokenizer.ggml.unknown_token_id");
    t->pad_ = id_key("tokenizer.ggml.padding_token_id");
    t->add_bos_ = g.get_bool("tokenizer.ggml.add_bos_token", default_add_bos);
    t->add_eos_ = g.get_bool("tokenizer.ggml.add_eos_token", false);
    if (t->add_bos_ && t->bos_ < 0) throw TokenizerError("model asks for BOS but defines no BOS token");
    if (t->add_eos_ && t->eos_ < 0) throw TokenizerError("model asks for EOS but defines no EOS token");
    t->chat_template_ = g.get_string("tokenizer.chat_template", "");

    // Special tokens matched in raw text: control / user-defined / unknown, longest text first.
    for (size_t i = 0; i < n; ++i) {
        if (t->attrs_[i] & (kControl | kUserDefined | kUnknown)) t->impl_->special_cache.push_back(static_cast<int32_t>(i));
    }
    std::stable_sort(t->impl_->special_cache.begin(), t->impl_->special_cache.end(), [&](int32_t a, int32_t b) {
        return t->tokens_[a].size() > t->tokens_[b].size();
    });

    // End-of-generation set (same texts llama.cpp treats as EOG, plus the declared eos/eot ids).
    static const char* kEogTexts[] = {"<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>",
                                      "<EOT>", "_<EOT>", "<|end_of_text|>", "<|eom_id|>", "<|end_of_turn|>"};
    if (t->eos_ >= 0) t->eog_.insert(t->eos_);
    if (t->eot_ >= 0) t->eog_.insert(t->eot_);
    for (const char* s : kEogTexts) {
        auto it = t->token_to_id_.find(s);
        if (it != t->token_to_id_.end() && (t->attrs_[it->second] & (kControl | kUserDefined))) t->eog_.insert(it->second);
    }
    return t;
}

int32_t Tokenizer::find_token(const std::string& text) const {
    auto it = token_to_id_.find(text);
    return it == token_to_id_.end() ? -1 : it->second;
}

// ---------------------------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------------------------

namespace {

struct Symbol {
    int prev, next;
    size_t off, len;  // byte range in the (byte-encoded) word
};

struct Bigram {
    int left, right;
    int rank;
    size_t size;
};
struct BigramCmp {  // priority_queue top = lowest rank, then leftmost
    bool operator()(const Bigram& l, const Bigram& r) const {
        return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
    }
};

}  // namespace

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_special, bool parse_special) const {
    std::vector<int32_t> out;

    // 1. Partition raw text around special tokens.
    struct Fragment {
        bool is_token;
        int32_t token;
        size_t off, len;
    };
    std::vector<Fragment> frags;
    if (!text.empty()) frags.push_back({false, -1, 0, text.size()});
    for (int32_t sid : impl_->special_cache) {
        const uint32_t attr = attrs_[sid];
        if (!parse_special && (attr & (kControl | kUnknown))) continue;
        const std::string& stext = tokens_[sid];
        if (stext.empty()) continue;
        std::vector<Fragment> next;
        next.reserve(frags.size() + 4);
        for (const Fragment& f : frags) {
            if (f.is_token) {
                next.push_back(f);
                continue;
            }
            size_t cur = f.off;
            const size_t end = f.off + f.len;
            while (true) {
                const size_t m = cur < end ? text.find(stext, cur) : std::string::npos;
                if (m == std::string::npos || m + stext.size() > end) {
                    if (cur < end) next.push_back({false, -1, cur, end - cur});
                    break;
                }
                if (m > cur) next.push_back({false, -1, cur, m - cur});
                next.push_back({true, sid, 0, 0});
                cur = m + stext.size();
            }
        }
        frags.swap(next);
    }

    if (add_special && add_bos_) out.push_back(bos_);

    // 2. Pre-tokenize + BPE each raw fragment.
    std::vector<uint32_t> cpts;
    std::vector<size_t> starts;
    std::string word, key;
    std::vector<Symbol> syms;
    for (const Fragment& f : frags) {
        if (f.is_token) {
            out.push_back(f.token);
            continue;
        }
        const std::string piece = text.substr(f.off, f.len);
        uni::decode_utf8(piece, cpts, starts);
        const std::vector<size_t> words = uni::split_words(impl_->pre, cpts);

        size_t cp_pos = 0;
        for (size_t wlen : words) {
            const size_t b0 = starts[cp_pos], b1 = starts[cp_pos + wlen];
            cp_pos += wlen;

            // byte-level alphabet
            word.clear();
            for (size_t b = b0; b < b1; ++b) word += uni::byte_to_utf8(static_cast<uint8_t>(piece[b]));

            syms.clear();
            if (impl_->ignore_merges) {
                auto it = token_to_id_.find(word);
                if (it != token_to_id_.end()) {
                    out.push_back(it->second);
                    continue;
                }
            }
            // one symbol per (UTF-8) character of the encoded word
            for (size_t off = 0; off < word.size();) {
                const size_t cl = std::min(word.size() - off, uni::utf8_seq_len(static_cast<uint8_t>(word[off])));
                const int idx = static_cast<int>(syms.size());
                syms.push_back({idx - 1, off + cl == word.size() ? -1 : idx + 1, off, cl});
                off += cl;
            }

            std::priority_queue<Bigram, std::vector<Bigram>, BigramCmp> queue;
            auto add_bigram = [&](int l, int r) {
                if (l < 0 || r < 0) return;
                key.assign(word, syms[l].off, syms[l].len);
                key.push_back(' ');
                key.append(word, syms[r].off, syms[r].len);
                auto it = impl_->merge_rank.find(key);
                if (it == impl_->merge_rank.end()) return;
                queue.push({l, r, it->second, syms[l].len + syms[r].len});
            };
            for (int i = 1; i < static_cast<int>(syms.size()); ++i) add_bigram(i - 1, i);

            while (!queue.empty()) {
                const Bigram bg = queue.top();
                queue.pop();
                Symbol& L = syms[bg.left];
                Symbol& R = syms[bg.right];
                if (L.len == 0 || R.len == 0 || L.len + R.len != bg.size) continue;  // stale entry
                L.len += R.len;
                R.len = 0;
                L.next = R.next;
                if (R.next >= 0) syms[R.next].prev = bg.left;
                add_bigram(L.prev, bg.left);
                add_bigram(bg.left, L.next);
            }

            for (int i = 0; i >= 0 && !syms.empty(); i = syms[i].next) {
                const Symbol& s = syms[i];
                if (s.len == 0) continue;
                auto it = token_to_id_.find(word.substr(s.off, s.len));
                if (it != token_to_id_.end()) {
                    out.push_back(it->second);
                } else {
                    // Fall back to single-byte-alphabet tokens, as llama.cpp does.
                    size_t p = s.off;
                    const size_t pe = s.off + s.len;
                    while (p < pe) {
                        const size_t cl = std::min(pe - p, uni::utf8_seq_len(static_cast<uint8_t>(word[p])));
                        auto bt = token_to_id_.find(word.substr(p, cl));
                        if (bt != token_to_id_.end()) out.push_back(bt->second);
                        p += cl;
                    }
                }
            }
        }
    }
    if (add_special && add_eos_) out.push_back(eos_);
    return out;
}

// ---------------------------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------------------------

std::string Tokenizer::token_to_piece(int32_t id, bool special) const {
    if (id < 0 || id >= n_vocab()) return std::string();
    const uint32_t attr = attrs_[id];
    const std::string& text = tokens_[id];
    if (attr & (kControl | kUnknown)) return special ? text : std::string();
    if (attr & kUserDefined) return text;
    if (attr & kUnused) return std::string();
    // Normal / byte tokens: reverse the GPT-2 byte alphabet.
    std::vector<uint32_t> cpts;
    std::vector<size_t> starts;
    uni::decode_utf8(text, cpts, starts);
    std::string out;
    out.reserve(cpts.size());
    for (uint32_t cp : cpts) {
        const int b = uni::utf8_cp_to_byte(cp);
        if (b >= 0) {
            out.push_back(static_cast<char>(b));
        } else {
            uni::append_utf8(out, cp);  // not in the alphabet: pass through unchanged
        }
    }
    return out;
}

std::string Tokenizer::decode(const int32_t* ids, size_t n, bool special) const {
    std::string out;
    for (size_t i = 0; i < n; ++i) out += token_to_piece(ids[i], special);
    return out;
}

}  // namespace llm

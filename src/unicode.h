// Unicode helpers for the byte-level BPE tokenizer: UTF-8 decoding, the \p{L} / \p{N} / \s
// classes (from the generated tables), the GPT-2 byte<->unicode map, and the hand-written
// pre-tokenizer ("word splitter") implementations of the Llama-3 and Qwen2 regexes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llm {
namespace uni {

bool is_letter(uint32_t cp);      // \p{L}
bool is_number(uint32_t cp);      // \p{N}
bool is_whitespace(uint32_t cp);  // \s (Unicode White_Space)

// Appends the UTF-8 encoding of `cp` to `out`.
void append_utf8(std::string& out, uint32_t cp);
std::string cpt_to_utf8(uint32_t cp);

// Length in bytes of the UTF-8 sequence introduced by lead byte `b` (1 for invalid lead bytes).
size_t utf8_seq_len(uint8_t b);

// Decodes `text` into code points. `starts[i]` is the byte offset of code point i and
// `starts.back()` (one extra entry) equals text.size(). Invalid / truncated sequences decode
// one byte at a time to U+FFFD so that no input byte is ever lost.
void decode_utf8(const std::string& text, std::vector<uint32_t>& cpts, std::vector<size_t>& starts);

// GPT-2 byte-level BPE alphabet: every byte maps to a printable code point.
const std::string& byte_to_utf8(uint8_t b);   // UTF-8 encoding of the mapped code point
int utf8_cp_to_byte(uint32_t cp);              // reverse map, -1 if cp is not in the alphabet

enum class PreTokenizer { Llama3, Qwen2 };

// Splits `cpts` into pre-tokenizer "words"; returns each word's length in code points.
// Faithful port of llama.cpp's unicode_regex_split_custom_llama3 / _qwen2, i.e. of:
//   llama3: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//   qwen2:  same but \p{N} (single digit) instead of \p{N}{1,3}
std::vector<size_t> split_words(PreTokenizer kind, const std::vector<uint32_t>& cpts);

}  // namespace uni
}  // namespace llm

#include "unicode.h"

#include <array>
#include <unordered_map>

#include "unicode_tables.h"

namespace llm {
namespace uni {

namespace {

template <size_t N>
bool in_ranges(const uint32_t (&table)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < table[mid][0]) {
            hi = mid;
        } else if (cp > table[mid][1]) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

// Flag cache for the Latin-1 range, which dominates real text.
enum : uint8_t { kLetter = 1, kNumber = 2, kSpace = 4 };

struct AsciiTable {
    std::array<uint8_t, 256> flags{};
    AsciiTable() {
        for (uint32_t cp = 0; cp < 256; ++cp) {
            uint8_t f = 0;
            if (in_ranges(unicode_tables::kLetterRanges, cp)) f |= kLetter;
            if (in_ranges(unicode_tables::kNumberRanges, cp)) f |= kNumber;
            if (in_ranges(unicode_tables::kWhitespaceRanges, cp)) f |= kSpace;
            flags[cp] = f;
        }
    }
};

const AsciiTable& ascii_table() {
    static const AsciiTable t;
    return t;
}

}  // namespace

bool is_letter(uint32_t cp) {
    if (cp < 256) return ascii_table().flags[cp] & kLetter;
    return in_ranges(unicode_tables::kLetterRanges, cp);
}
bool is_number(uint32_t cp) {
    if (cp < 256) return ascii_table().flags[cp] & kNumber;
    return in_ranges(unicode_tables::kNumberRanges, cp);
}
bool is_whitespace(uint32_t cp) {
    if (cp < 256) return ascii_table().flags[cp] & kSpace;
    return in_ranges(unicode_tables::kWhitespaceRanges, cp);
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string cpt_to_utf8(uint32_t cp) {
    std::string s;
    append_utf8(s, cp);
    return s;
}

size_t utf8_seq_len(uint8_t b) {
    if (b < 0x80) return 1;
    if ((b & 0xE0) == 0xC0) return 2;
    if ((b & 0xF0) == 0xE0) return 3;
    if ((b & 0xF8) == 0xF0) return 4;
    return 1;
}

void decode_utf8(const std::string& text, std::vector<uint32_t>& cpts, std::vector<size_t>& starts) {
    cpts.clear();
    starts.clear();
    cpts.reserve(text.size());
    starts.reserve(text.size() + 1);
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t b = static_cast<uint8_t>(text[i]);
        starts.push_back(i);
        if (b < 0x80) {
            cpts.push_back(b);
            ++i;
            continue;
        }
        const size_t len = utf8_seq_len(b);
        uint32_t cp = 0xFFFD;
        size_t used = 1;
        if (len > 1 && i + len <= n) {
            uint32_t v = b & (0xFF >> (len + 1));
            bool ok = true;
            for (size_t k = 1; k < len; ++k) {
                const uint8_t c = static_cast<uint8_t>(text[i + k]);
                if ((c & 0xC0) != 0x80) {
                    ok = false;
                    break;
                }
                v = (v << 6) | (c & 0x3F);
            }
            static const uint32_t kMin[5] = {0, 0, 0x80, 0x800, 0x10000};
            if (ok && v >= kMin[len] && v <= 0x10FFFF && !(v >= 0xD800 && v <= 0xDFFF)) {
                cp = v;
                used = len;
            }
        }
        cpts.push_back(cp);
        i += used;
    }
    starts.push_back(n);
}

// ---------------------------------------------------------------------------------------------
// GPT-2 byte <-> unicode alphabet
// ---------------------------------------------------------------------------------------------

namespace {

struct ByteMap {
    std::array<std::string, 256> to_utf8;
    std::unordered_map<uint32_t, int> from_cp;
    ByteMap() {
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            const uint32_t cp = direct ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
            to_utf8[b] = cpt_to_utf8(cp);
            from_cp[cp] = b;
        }
    }
};

const ByteMap& byte_map() {
    static const ByteMap m;
    return m;
}

}  // namespace

const std::string& byte_to_utf8(uint8_t b) { return byte_map().to_utf8[b]; }

int utf8_cp_to_byte(uint32_t cp) {
    const auto& m = byte_map().from_cp;
    auto it = m.find(cp);
    return it == m.end() ? -1 : it->second;
}

// ---------------------------------------------------------------------------------------------
// Pre-tokenizer
// ---------------------------------------------------------------------------------------------

std::vector<size_t> split_words(PreTokenizer kind, const std::vector<uint32_t>& cpts) {
    constexpr uint32_t kOut = 0xFFFFFFFFu;
    const size_t end = cpts.size();
    const size_t max_digits = kind == PreTokenizer::Llama3 ? 3 : 1;

    std::vector<size_t> words;
    words.reserve(end / 3 + 1);

    auto cpt_at = [&](size_t p) -> uint32_t { return p < end ? cpts[p] : kOut; };
    auto letter_at = [&](size_t p) { return p < end && is_letter(cpts[p]); };
    auto number_at = [&](size_t p) { return p < end && is_number(cpts[p]); };
    auto space_at = [&](size_t p) { return p < end && is_whitespace(cpts[p]); };
    auto lower = [](uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };

    size_t prev_end = 0;
    auto add_token = [&](size_t e) {
        if (e > prev_end) words.push_back(e - prev_end);
        prev_end = e;
    };

    size_t pos = 0;
    while (pos < end) {
        const uint32_t cpt = cpts[pos];

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == '\'' && pos + 1 < end) {
            const uint32_t n1 = lower(cpt_at(pos + 1));
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                pos += 2;
                add_token(pos);
                continue;
            }
            if (pos + 2 < end) {
                const uint32_t n2 = lower(cpt_at(pos + 2));
                if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                    pos += 3;
                    add_token(pos);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if (!(cpt == '\r' || cpt == '\n' || is_number(cpt))) {
            if (is_letter(cpt) || letter_at(pos + 1)) {
                ++pos;
                while (letter_at(pos)) ++pos;
                add_token(pos);
                continue;
            }
        }

        // \p{N}{1,3} (llama3)  /  \p{N} (qwen2)
        if (is_number(cpt)) {
            size_t ini = pos;
            while (number_at(pos)) {
                if (++pos - ini >= max_digits) {
                    add_token(pos);
                    ini = pos;
                }
            }
            add_token(pos);
            continue;
        }

        // ' '?[^\s\p{L}\p{N}]+[\r\n]*
        {
            const uint32_t probe = (cpt == ' ') ? cpt_at(pos + 1) : cpt;
            const bool probe_valid = (cpt == ' ') ? (pos + 1 < end) : true;
            auto is_other = [&](uint32_t c, bool valid) {
                return valid && !(is_whitespace(c) || is_letter(c) || is_number(c));
            };
            if (is_other(probe, probe_valid) || (cpt == ' ' && !probe_valid)) {
                // note: a lone trailing ' ' also lands here (flags2 == 0 in llama.cpp) and is emitted
                // as a single-space word, identical to what \s+ would produce.
                if (cpt == ' ') ++pos;
                while (pos < end && !(is_whitespace(cpts[pos]) || is_letter(cpts[pos]) || is_number(cpts[pos]))) ++pos;
                while (pos < end && (cpts[pos] == '\r' || cpts[pos] == '\n')) ++pos;
                add_token(pos);
                continue;
            }
        }

        size_t num_ws = 0;
        size_t last_end_rn = 0;
        while (space_at(pos + num_ws)) {
            const uint32_t c2 = cpts[pos + num_ws];
            if (c2 == '\r' || c2 == '\n') last_end_rn = pos + num_ws + 1;
            ++num_ws;
        }

        // \s*[\r\n]+
        if (last_end_rn > 0) {
            pos = last_end_rn;
            add_token(pos);
            continue;
        }
        // \s+(?!\S)
        if (num_ws > 1 && cpt_at(pos + num_ws) != kOut) {
            pos += num_ws - 1;
            add_token(pos);
            continue;
        }
        // \s+
        if (num_ws > 0) {
            pos += num_ws;
            add_token(pos);
            continue;
        }
        // no match: single code point
        add_token(++pos);
    }
    return words;
}

}  // namespace uni
}  // namespace llm

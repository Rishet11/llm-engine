// Small helpers shared by the CLI sub-commands: argument parsing, JSON output, prompt files.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cli {

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Parses "--name value", "-n value", "--flag" and "--name=value". Names are stored without dashes.
class Args {
public:
    // `bool_flags` lists options that never take a value.
    Args(int argc, char** argv, int first, const std::set<std::string>& bool_flags) {
        for (int i = first; i < argc; ++i) {
            std::string a = argv[i];
            if (a.size() < 2 || a[0] != '-') {
                positional_.push_back(a);
                continue;
            }
            std::string name = a.substr(a[1] == '-' ? 2 : 1);
            const size_t eq = name.find('=');
            if (eq != std::string::npos) {
                values_[name.substr(0, eq)] = name.substr(eq + 1);
                continue;
            }
            if (bool_flags.count(name)) {
                flags_.insert(name);
                continue;
            }
            if (i + 1 >= argc) throw UsageError("option '" + a + "' needs a value");
            values_[name] = argv[++i];
        }
    }
    bool flag(const std::string& n) const { return flags_.count(n) != 0; }
    bool has(const std::string& n) const { return values_.count(n) != 0; }
    std::string str(const std::string& n, const std::string& def = "") const {
        auto it = values_.find(n);
        return it == values_.end() ? def : it->second;
    }
    // Looks the value up under any of the given names.
    std::string str(std::initializer_list<const char*> names, const std::string& def = "") const {
        for (const char* n : names) {
            auto it = values_.find(n);
            if (it != values_.end()) return it->second;
        }
        return def;
    }
    long long integer(std::initializer_list<const char*> names, long long def) const {
        for (const char* n : names) {
            auto it = values_.find(n);
            if (it != values_.end()) {
                char* end = nullptr;
                const long long v = std::strtoll(it->second.c_str(), &end, 10);
                if (end == it->second.c_str() || *end) throw UsageError("option '" + std::string(n) + "' expects an integer");
                return v;
            }
        }
        return def;
    }
    double number(std::initializer_list<const char*> names, double def) const {
        for (const char* n : names) {
            auto it = values_.find(n);
            if (it != values_.end()) {
                char* end = nullptr;
                const double v = std::strtod(it->second.c_str(), &end);
                if (end == it->second.c_str() || *end) throw UsageError("option '" + std::string(n) + "' expects a number");
                return v;
            }
        }
        return def;
    }
    const std::vector<std::string>& positional() const { return positional_; }

private:
    std::map<std::string, std::string> values_;
    std::set<std::string> flags_;
    std::vector<std::string> positional_;
};

inline std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open '" + path + "'");
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Prompt file: one prompt per line, escapes \n \t \r \\ decoded (docs/CLI_CONTRACT.md 1.1).
inline std::vector<std::string> read_prompts(const std::string& path) {
    const std::string raw = read_file(path);
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t nl = raw.find('\n', pos);
        if (nl == std::string::npos) nl = raw.size();
        const std::string line = raw.substr(pos, nl - pos);
        pos = nl + 1;
        std::string p;
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '\\' && i + 1 < line.size()) {
                const char c = line[i + 1];
                if (c == 'n') { p += '\n'; ++i; continue; }
                if (c == 't') { p += '\t'; ++i; continue; }
                if (c == 'r') { p += '\r'; ++i; continue; }
                if (c == '\\') { p += '\\'; ++i; continue; }
            }
            p += line[i];
        }
        out.push_back(std::move(p));
    }
    return out;
}

inline void json_escape(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    out += b;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

// Emits `s` as a JSON string; bytes that are not valid UTF-8 become U+FFFD so the line stays valid JSON.
inline std::string json_string_utf8(const std::string& s) {
    std::string clean;
    clean.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 0;
        bool ok = len > 0 && i + len <= s.size();
        for (size_t k = 1; ok && k < len; ++k) ok = (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80;
        if (ok) {
            clean.append(s, i, len);
            i += len;
        } else {
            clean += "\xEF\xBF\xBD";
            ++i;
        }
    }
    std::string out;
    json_escape(out, clean);
    return out;
}

template <typename T>
inline std::string json_int_array(const std::vector<T>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    return s + "]";
}

inline std::string fmt_double(double v) {
    char b[48];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}
inline std::string fmt_float(float v) {
    char b[48];
    std::snprintf(b, sizeof b, "%.9g", static_cast<double>(v));
    return b;
}

}  // namespace cli

// Shared option handling for the sub-commands.
#pragma once

#include <thread>

#include "cli_util.h"
#include "llm/engine.h"
#include "llm/model.h"

namespace cli {

inline int default_threads() {
    const unsigned hc = std::thread::hardware_concurrency();
    return hc == 0 ? 1 : static_cast<int>(hc);
}

inline int get_threads(const Args& a) {
    const long long t = a.integer({"t", "threads"}, default_threads());
    if (t < 1 || t > 1024) throw UsageError("--threads must be in [1, 1024]");
    return static_cast<int>(t);
}

inline std::string require_model(const Args& a) {
    const std::string m = a.str({"model", "m"});
    if (m.empty()) throw UsageError("--model is required");
    return m;
}

inline llm::KVType parse_kv_type(const std::string& s, llm::KVType def) {
    if (s.empty()) return def;
    if (s == "f16") return llm::KVType::F16;
    if (s == "f32") return llm::KVType::F32;
    throw UsageError("--kv-type must be f16 or f32");
}

inline const char* kv_name(llm::KVType t) { return t == llm::KVType::F16 ? "f16" : "f32"; }

}  // namespace cli

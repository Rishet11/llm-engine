// Test helper: serialises a small GGUF v3 image in memory (and optionally to disk) so that the
// loader, tokenizer and the whole forward pass can be exercised without any model assets.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "llm/gguf.h"

namespace testutil {

class GGUFBuilder {
public:
    using VT = llm::GGUFValueType;

    GGUFBuilder& kv_u32(const std::string& k, uint32_t v) { return scalar(k, VT::UINT32, &v, 4); }
    GGUFBuilder& kv_i32(const std::string& k, int32_t v) { return scalar(k, VT::INT32, &v, 4); }
    GGUFBuilder& kv_u64(const std::string& k, uint64_t v) { return scalar(k, VT::UINT64, &v, 8); }
    GGUFBuilder& kv_f32(const std::string& k, float v) { return scalar(k, VT::FLOAT32, &v, 4); }
    GGUFBuilder& kv_f64(const std::string& k, double v) { return scalar(k, VT::FLOAT64, &v, 8); }
    GGUFBuilder& kv_bool(const std::string& k, bool v) {
        uint8_t b = v ? 1 : 0;
        return scalar(k, VT::BOOL, &b, 1);
    }
    GGUFBuilder& kv_str(const std::string& k, const std::string& v) {
        begin_kv(k, VT::STRING);
        put_str(kv_, v);
        return *this;
    }
    GGUFBuilder& kv_str_arr(const std::string& k, const std::vector<std::string>& v) {
        begin_kv(k, VT::ARRAY);
        put<uint32_t>(kv_, static_cast<uint32_t>(VT::STRING));
        put<uint64_t>(kv_, v.size());
        for (const auto& s : v) put_str(kv_, s);
        return *this;
    }
    GGUFBuilder& kv_i32_arr(const std::string& k, const std::vector<int32_t>& v) {
        begin_kv(k, VT::ARRAY);
        put<uint32_t>(kv_, static_cast<uint32_t>(VT::INT32));
        put<uint64_t>(kv_, v.size());
        for (int32_t x : v) put<int32_t>(kv_, x);
        return *this;
    }
    GGUFBuilder& kv_f32_arr(const std::string& k, const std::vector<float>& v) {
        begin_kv(k, VT::ARRAY);
        put<uint32_t>(kv_, static_cast<uint32_t>(VT::FLOAT32));
        put<uint64_t>(kv_, v.size());
        for (float x : v) put<float>(kv_, x);
        return *this;
    }

    // Adds a tensor; `ne` lists dimensions innermost first (GGUF order); `bytes` is raw data.
    GGUFBuilder& tensor(const std::string& name, const std::vector<int64_t>& ne, llm::DType type,
                        const void* data, size_t nbytes) {
        T t;
        t.name = name;
        t.ne = ne;
        t.type = type;
        t.data.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + nbytes);
        tensors_.push_back(std::move(t));
        return *this;
    }
    GGUFBuilder& tensor_f32(const std::string& name, const std::vector<int64_t>& ne,
                            const std::vector<float>& v) {
        return tensor(name, ne, llm::DType::F32, v.data(), v.size() * 4);
    }

    GGUFBuilder& alignment(uint32_t a) {
        align_ = a;
        return kv_u32("general.alignment", a);
    }

    std::vector<uint8_t> build() const {
        std::vector<uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        put<uint32_t>(out, 3);
        put<uint64_t>(out, tensors_.size());
        put<uint64_t>(out, n_kv_);
        out.insert(out.end(), kv_.begin(), kv_.end());
        // tensor infos
        uint64_t off = 0;
        std::vector<uint64_t> offsets;
        for (const auto& t : tensors_) {
            put_str(out, t.name);
            put<uint32_t>(out, static_cast<uint32_t>(t.ne.size()));
            for (int64_t d : t.ne) put<uint64_t>(out, static_cast<uint64_t>(d));
            put<uint32_t>(out, static_cast<uint32_t>(t.type));
            off = (off + align_ - 1) / align_ * align_;
            offsets.push_back(off);
            put<uint64_t>(out, off);
            off += t.data.size();
        }
        while (out.size() % align_) out.push_back(0);
        const size_t base = out.size();
        for (size_t i = 0; i < tensors_.size(); ++i) {
            out.resize(base + offsets[i], 0);
            out.insert(out.end(), tensors_[i].data.begin(), tensors_[i].data.end());
        }
        return out;
    }

    void write_file(const std::string& path) const {
        const auto img = build();
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + path);
        std::fwrite(img.data(), 1, img.size(), f);
        std::fclose(f);
    }

private:
    struct T {
        std::string name;
        std::vector<int64_t> ne;
        llm::DType type;
        std::vector<uint8_t> data;
    };
    template <typename X>
    static void put(std::vector<uint8_t>& o, X v) {
        uint8_t b[sizeof(X)];
        std::memcpy(b, &v, sizeof(X));
        o.insert(o.end(), b, b + sizeof(X));
    }
    static void put_str(std::vector<uint8_t>& o, const std::string& s) {
        put<uint64_t>(o, s.size());
        o.insert(o.end(), s.begin(), s.end());
    }
    void begin_kv(const std::string& k, VT t) {
        put_str(kv_, k);
        put<uint32_t>(kv_, static_cast<uint32_t>(t));
        ++n_kv_;
    }
    GGUFBuilder& scalar(const std::string& k, VT t, const void* p, size_t n) {
        begin_kv(k, t);
        kv_.insert(kv_.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
        return *this;
    }

    std::vector<uint8_t> kv_;
    uint64_t n_kv_ = 0;
    std::vector<T> tensors_;
    uint32_t align_ = 32;
};

}  // namespace testutil

// Minimal NumPy .npy (v1.0) writer for float32 C-order matrices.
#pragma once

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace cli {

inline void write_npy_f32(const std::string& path, const float* data, int64_t rows, int64_t cols) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write '" + path + "'");
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " + std::to_string(cols) + "), }";
    // total header (magic 6 + version 2 + len 2 + dict + '\n') must be a multiple of 64
    size_t total = 10 + dict.size() + 1;
    const size_t pad = (64 - total % 64) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');
    const uint16_t hlen = static_cast<uint16_t>(dict.size());
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    bool ok = std::fwrite(magic, 1, 8, f) == 8;
    const unsigned char len_le[2] = {static_cast<unsigned char>(hlen & 0xFF), static_cast<unsigned char>(hlen >> 8)};
    ok = ok && std::fwrite(len_le, 1, 2, f) == 2;
    ok = ok && std::fwrite(dict.data(), 1, dict.size(), f) == dict.size();
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    ok = ok && std::fwrite(data, sizeof(float), n, f) == n;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) throw std::runtime_error("failed writing '" + path + "'");
}

}  // namespace cli

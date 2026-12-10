// Block-quantised formats used by the engine (layouts identical to ggml's) and the
// quantisation / dequantisation routines.
#pragma once

#include <cstddef>
#include <cstdint>

#include "llm/gguf.h"

namespace llm {

constexpr int kQK = 32;  // elements per Q4_0 / Q8_0 block

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;         // fp16 scale
    uint8_t qs[kQK / 2];  // nibbles: low nibble = element j, high nibble = element j+16 (stored value = q + 8)
};
struct block_q8_0 {
    uint16_t d;         // fp16 scale
    int8_t qs[kQK];
};
#pragma pack(pop)
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 layout");
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 layout");

// Activation quantisation, bit-compatible with ggml's AVX2 quantize_row_q8_0
// (d = amax/127 stored as fp16, q = round-to-nearest-even(x * 127/amax)).
// k must be a multiple of 32. The scalar version computes exactly the same values.
void quantize_row_q8_0(const float* x, block_q8_0* y, int64_t k);
void quantize_row_q8_0_ref(const float* x, block_q8_0* y, int64_t k);

// Reference Q4_0 quantiser (ggml's quantize_row_q4_0_ref); used by tests and tools only.
void quantize_row_q4_0_ref(const float* x, block_q4_0* y, int64_t k);

// Dequantise one row of `n` elements of `type` (F32/F16/Q4_0/Q8_0) into floats.
void dequantize_row(DType type, const void* src, float* dst, int64_t n);

}  // namespace llm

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

// Q4_0 weights re-laid out for the 8-row kernels. For every group of 8 consecutive rows and every
// 32-element block position there is one block_q4_0x8: the 8 fp16 scales followed by 128 bytes
// arranged as 4 vectors of 32 bytes; 32-bit lane r of vector g holds bytes 4g..4g+3 of row r's
// packed block (so one 256-bit load feeds all eight rows with the same activation bytes).
struct block_q4_0x8 {
    uint16_t d[8];
    uint8_t qs[128];
};
static_assert(sizeof(block_q4_0x8) == 8 * sizeof(block_q4_0), "block_q4_0x8 layout");

// Repacks `n_rows` rows (n_rows % 8 == 0) of `nb` blocks each into dst[(n_rows/8) * nb].
void repack_q4_0_x8(const block_q4_0* src, int64_t n_rows, int64_t nb, block_q4_0x8* dst);
// Element `e` (0..31) of block `b` of row `r` (0..7) of a repacked block, as the stored value q+8.
int q4_0_x8_get(const block_q4_0x8& b, int r, int e);

// Activation quantisation, bit-compatible with ggml's AVX2 quantize_row_q8_0
// (d = amax/127 stored as fp16, q = round-to-nearest-even(x * 127/amax)).
// k must be a multiple of 32. The scalar version computes exactly the same values.
void quantize_row_q8_0(const float* x, block_q8_0* y, int64_t k);
void quantize_row_q8_0_ref(const float* x, block_q8_0* y, int64_t k);

// sums[i] = sum of the 32 quants of block i (used by the Q4_0 x8 kernels to fold in the -8 offset).
void q8_block_sums(const block_q8_0* y, int64_t nb, int16_t* sums);

// Reference Q4_0 quantiser (ggml's quantize_row_q4_0_ref); used by tests and tools only.
void quantize_row_q4_0_ref(const float* x, block_q4_0* y, int64_t k);

// Dequantise one row of `n` elements of `type` (F32/F16/Q4_0/Q8_0) into floats.
void dequantize_row(DType type, const void* src, float* dst, int64_t n);

}  // namespace llm

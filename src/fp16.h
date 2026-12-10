// IEEE half <-> single conversions (hardware F16C when available, bit-exact software otherwise).
#pragma once

#include <cstdint>
#include <cstring>

#if !defined(LLM_FORCE_SCALAR) && defined(__F16C__) && defined(__AVX__)
#include <immintrin.h>
#define LLM_HAVE_F16C 1
#endif

namespace llm {

inline float fp16_to_fp32_soft(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // subnormal: normalise
            int e = -1;
            do {
                ++e;
                man <<= 1;
            } while ((man & 0x400u) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);  // inf / nan
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Round-to-nearest-even single -> half.
inline uint16_t fp32_to_fp16_soft(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs = x & 0x7FFFFFFFu;
    if (abs >= 0x7F800000u) {  // inf / nan
        return static_cast<uint16_t>(sign | 0x7C00u | (abs > 0x7F800000u ? (0x200u | ((abs >> 13) & 0x3FFu)) : 0u));
    }
    if (abs >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> inf (after rounding)
    if (abs < 0x38800000u) {                                                 // subnormal half or zero
        if (abs < 0x33000000u) return static_cast<uint16_t>(sign);          // rounds to zero
        const int e = static_cast<int>(abs >> 23);                           // 102..112
        const uint32_t m = (abs & 0x7FFFFFu) | 0x800000u;
        const int shift = 126 - e;                                           // 14..24
        uint32_t half = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = ((abs >> 13) - (112u << 10));  // rebias exponent
    const uint32_t rem = abs & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
}

#ifdef LLM_HAVE_F16C
inline float fp16_to_fp32(uint16_t h) { return _cvtsh_ss(h); }
inline uint16_t fp32_to_fp16(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
#else
inline float fp16_to_fp32(uint16_t h) { return fp16_to_fp32_soft(h); }
inline uint16_t fp32_to_fp16(float f) { return fp32_to_fp16_soft(f); }
#endif

}  // namespace llm

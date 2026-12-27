// bun-engine - ggml's TQ1_0 blocks (the ternary Muse files) as PTQ1_0 blocks, the ternary format the boards compute.
//
// Both hold one of -1, 0, +1 per weight, five to a byte, and one fp16 scale per block. TQ1_0 has 256 weights per scale, PTQ1_0 128, so one block
// becomes two with the same scale: no weight changes, only the order inside the bytes. 54 bytes become 56 (+3.7 %).
// This is the first step towards ternary Muse layers on the boards (docs/muse.md); dense_ffn.cpp does not use it yet.
#pragma once

#include <cstdint>

#include "bun_engine/tensor_types.hpp"

namespace bun_engine {

struct BlockTQ1_0 {  // block_tq1_0 of ggml-common.h
    uint8_t qs[48];
    uint8_t qh[4];
    ggml_half d;
};
static_assert(sizeof(BlockTQ1_0) == 54);

namespace tq1 {

// digit n (0: the first) of a byte that holds base-3 digits as a fraction of 243
inline uint8_t digit(uint8_t q, int n) {
    constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
    return static_cast<uint8_t>((static_cast<uint16_t>(static_cast<uint8_t>(q * pow3[n])) * 3) >> 8);
}
inline uint8_t pack(const uint8_t* t, int stride, int count) {  // the byte ggml's quantizer writes; fewer than 5 digits: zeros behind them
    unsigned q = 0;
    for (int n = 0; n < 5; ++n) q = q * 3 + (n < count ? t[n * stride] : 0u);
    return static_cast<uint8_t>((q * 256 + 242) / 243);
}
inline void trits(const BlockTQ1_0& b, uint8_t* t) {  // 0, 1, 2 for -1, 0, +1, in the order of the weights
    for (int n = 0; n < 5; ++n) for (int m = 0; m < 32; ++m) *t++ = digit(b.qs[m], n);
    for (int n = 0; n < 5; ++n) for (int m = 0; m < 16; ++m) *t++ = digit(b.qs[32 + m], n);
    for (int n = 0; n < 4; ++n) for (int m = 0; m < 4; ++m) *t++ = digit(b.qh[m], n);
}
inline void to_ptq1(const BlockTQ1_0& in, BlockPTQ1_0 out[2]) {
    uint8_t t[256];
    trits(in, t);
    for (int h = 0; h < 2; ++h) {
        const uint8_t* x = t + 128 * h;
        for (int m = 0; m < 16; ++m) out[h].qs[m] = pack(x + m, 16, 5);
        for (int m = 0; m < 8; ++m) out[h].qs[16 + m] = pack(x + 80 + m, 8, 5);
        for (int m = 0; m < 2; ++m) out[h].qh[m] = pack(x + 120 + m, 2, 4);
        out[h].d = in.d;
    }
}

}  // namespace tq1
}  // namespace bun_engine

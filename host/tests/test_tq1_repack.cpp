// TQ1_0 -> PTQ1_0: every weight of the new blocks, read by the host's own PTQ1_0 reader, equals ggml's reading of the old one.
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "bun_engine/kernels.hpp"
#include "bun_engine/tq1_repack.hpp"

using namespace bun_engine;

namespace {
float half(ggml_half h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp(1.f + m / 1024.f, e - 15) : std::ldexp(m / 1024.f, -14);
    return h >> 15 ? -v : v;
}
// dequantize_row_tq1_0 of ggml-quants.c, written down again
void ggml_read(const BlockTQ1_0& x, float* y) {
    const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    auto one = [&](uint8_t q, int n) { q = static_cast<uint8_t>(q * pow3[n]); return static_cast<float>(((uint16_t(q) * 3) >> 8) - 1) * half(x.d); };
    for (int n = 0; n < 5; ++n) for (int m = 0; m < 32; ++m) *y++ = one(x.qs[m], n);
    for (int n = 0; n < 5; ++n) for (int m = 0; m < 16; ++m) *y++ = one(x.qs[32 + m], n);
    for (int n = 0; n < 4; ++n) for (int m = 0; m < 4; ++m) *y++ = one(x.qh[m], n);
}
}  // namespace

int main() {
    std::mt19937 rng(4);
    long wrong = 0, weights = 0;
    // every byte a file can hold (0 .. 255, not only the 243 that a quantizer writes), then random blocks
    for (int i = 0; i < 20000; ++i) {
        BlockTQ1_0 b;
        for (int m = 0; m < 48; ++m) b.qs[m] = static_cast<uint8_t>(i < 256 ? i : rng());
        for (int m = 0; m < 4; ++m) b.qh[m] = static_cast<uint8_t>(i < 256 ? i : rng());
        b.d = static_cast<ggml_half>(((rng() & 1) << 15) | ((5 + rng() % 20) << 10) | (rng() & 1023));
        BlockPTQ1_0 p[2];
        tq1::to_ptq1(b, p);
        float want[256], got[256];
        ggml_read(b, want);
        kern::dequant_row_ptq1_0(p, got, 256);
        for (int k = 0; k < 256; ++k, ++weights) wrong += want[k] != got[k];
    }
    std::printf("%ld weights, %ld wrong\n[%s] tq1 repack\n", weights, wrong, wrong ? "FAIL" : "PASS");
    return wrong != 0;
}

// Reference arithmetic of the new core and the packers of its weight layout (nc_mvu_ch.sv). Compile with -ffp-contract=off.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nc {
struct Q4K { uint16_t d, dmin; uint8_t ls[8], lm[8]; uint8_t q[256]; };      // one ggml block_q4_K, unpacked
struct Q8 { uint16_t d; uint8_t ls[8]; int8_t q[256]; };                     // 256 weights of 8 bit
struct Act { float d; int8_t q[256]; };                                      // 256 activations of one token
using Word = std::vector<uint8_t>;                                          // 72 bytes

inline float half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp(1024.f + m, e - 25) : std::ldexp(float(m), -24);
    return (h & 0x8000) ? -v : v;
}
inline void put(uint8_t* w, int bit, int n, uint32_t v) {
    for (int i = 0; i < n; i++) if (v >> i & 1) w[(bit + i) / 8] |= uint8_t(1u << ((bit + i) % 8));
}
// weights in rows x blocks order -> channel words. rows: a multiple of 8 (4)
inline std::vector<uint8_t> pack4(const std::vector<Q4K>& w, int rows, int nb) {
    std::vector<uint8_t> o(size_t(rows) * nb * 2 * 72, 0);
    uint8_t* p = o.data();
    for (int g = 0; g < rows / 8; g++) for (int b = 0; b < nb; b++) for (int pr = 0; pr < 4; pr++) for (int h = 0; h < 2; h++) for (int r = 0; r < 2; r++, p += 72) {
        const Q4K& x = w[size_t(g * 8 + pr * 2 + r) * nb + b];
        for (int j = 0; j < 128; j++) put(p, 4 * j, 4, (x.q[128 * h + j] ^ 8) & 15);
        for (int s = 0; s < 4; s++) { put(p, 512 + 12 * s, 6, x.ls[4 * h + s]); put(p, 518 + 12 * s, 6, x.lm[4 * h + s]); }
        put(p, 560, 16, h ? x.dmin : x.d);
    }
    return o;
}
inline std::vector<uint8_t> pack8(const std::vector<Q8>& w, int rows, int nb) {
    std::vector<uint8_t> o(size_t(rows) * nb * 4 * 72, 0);
    uint8_t* p = o.data();
    for (int g = 0; g < rows / 4; g++) for (int b = 0; b < nb; b++) for (int r = 0; r < 4; r++) for (int h = 0; h < 2; h++, p += 144) {
        const Q8& x = w[size_t(g * 4 + r) * nb + b];
        for (int j = 0; j < 128; j++) {
            const int v = x.q[128 * h + j];
            put(p, 4 * j, 4, (v ^ 8) & 15);
            put(p + 72, 4 * j, 4, (v >> 4) & 15);
        }
        for (int s = 0; s < 4; s++) put(p, 512 + 12 * s, 6, x.ls[4 * h + s]);
        put(p, 560, 16, h ? 0 : x.d);
    }
    return o;
}
// one row times one token, in exactly the order of the hardware
template <class F> float row(int nb, const Act* a, F&& block) {
    float acc = 0;
    for (int b = 0; b < nb; b++) {
        float d, dm; int64_t i1, i2;
        block(b, a[b], d, dm, i1, i2);
        const float dd = d * a[b].d, dmd = dm * a[b].d;
        const float x = float(i1) * dd, m = float(i2) * dmd, y = x - m;
        acc = acc + y;
    }
    return acc;
}
inline float row4(const Q4K* w, int nb, const Act* a) {
    return row(nb, a, [&](int b, const Act& v, float& d, float& dm, int64_t& i1, int64_t& i2) {
        d = half(w[b].d); dm = half(w[b].dmin); i1 = i2 = 0;
        for (int s = 0; s < 8; s++) { int64_t q = 0, k = 0; for (int j = 32 * s; j < 32 * s + 32; j++) { q += w[b].q[j] * v.q[j]; k += v.q[j]; } i1 += q * w[b].ls[s]; i2 += k * w[b].lm[s]; }
    });
}
inline float row8(const Q8* w, int nb, const Act* a) {
    return row(nb, a, [&](int b, const Act& v, float& d, float& dm, int64_t& i1, int64_t& i2) {
        d = half(w[b].d); dm = 0; i1 = i2 = 0;
        for (int s = 0; s < 8; s++) { int64_t q = 0; for (int j = 32 * s; j < 32 * s + 32; j++) q += w[b].q[j] * v.q[j]; i1 += q * w[b].ls[s]; }
    });
}
}  // namespace nc

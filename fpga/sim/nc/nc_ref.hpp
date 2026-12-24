// Reference arithmetic of the new core and the packers of its weight layout (nc_mvu_ch.sv). Compile with -ffp-contract=off.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "tritfabric/iq3_tables.hpp"
#include "tritfabric/iq3s_table.hpp"

namespace nc {
struct Q4K { uint16_t d, dmin; uint8_t ls[8], lm[8]; uint8_t q[256]; };      // one ggml block_q4_K, unpacked
struct Q8 { uint16_t d; uint16_t ls[8]; int8_t q[256]; };                    // 256 weights of 8 bit: q * ls[j / 32] * d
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
        for (int s = 0; s < 4; s++) { put(p, 512 + 12 * s, 8, x.ls[4 * h + s] & 255); put(p + 72, 512 + 12 * s, 8, x.ls[4 * h + s] >> 8); }
        put(p, 560, 16, h ? 0 : x.d);
    }
    return o;
}
// ---- ggml's compact formats, straight from the bytes of the file (rows x blocks) ----------------------------------------------------------
enum Fmt { kQ4K = 0, kQ8 = 1, kIQ3XXS = 2, kIQ3S = 3, kIQ4XS = 4, kQ6K = 5 };                 // nc_pkg::fmt_e
inline size_t ggml_bytes(int f) { return f == kIQ3XXS ? 98 : f == kIQ3S ? 110 : f == kIQ4XS ? 136 : f == kQ6K ? 210 : f == kQ8 ? 272 : 144; }      // per 256 weights
inline size_t nc_words(int f, size_t rows, size_t nb) { const size_t b = rows * nb; return f == kIQ3XXS ? b / 8 * 11 : f == kIQ3S ? b / 16 * 25 : f == kQ8 ? 4 * b : f == kQ6K ? 3 * b : 2 * b; }   // per channel
inline bool wide(int f) { return f == kQ8 || f == kIQ4XS || f == kQ6K; }
inline int rows_step(int f) { return wide(f) ? 4 : 8; }
// 8 blocks of ggml's Q8_0 -> one block with integer scales: s_k = ls_k * d. Exact if the largest scale is below 2^-8 (every fp16 number is a
// multiple of 2^-24, so weights up to 0.49) or the 8 scales lie within a factor of 32; else the small ones are rounded.
inline uint16_t to_half(float v) {                                          // v >= 0, exactly representable or rounded to nearest
    if (v <= 0) return 0;
    int e; const float m = std::frexp(v, &e);                              // v = m 2^e, m in [0.5, 1)
    if (e < -13) return uint16_t(std::lround(std::ldexp(v, 24)));
    int q = int(std::lround(std::ldexp(m, 11))); if (q == 2048) { q = 1024; e++; }
    return uint16_t((e + 14) << 10 | (q - 1024));
}
inline void q8_block(const uint8_t* x, Q8& o) {
    float s[8], mx = 0; for (int k = 0; k < 8; k++) { s[k] = half(uint16_t(x[34 * k] | x[34 * k + 1] << 8)); mx = std::max(mx, s[k]); for (int j = 0; j < 32; j++) o.q[32 * k + j] = int8_t(x[34 * k + 2 + j]); }
    int e; std::frexp(mx, &e);                                             // mx < 2^e: d = 2^(e - 16), so ls < 65536
    const float d = mx > 0 ? std::ldexp(1.f, std::max(e - 16, -24)) : 0;
    o.d = to_half(d);
    for (int k = 0; k < 8; k++) o.ls[k] = uint16_t(mx > 0 ? std::lround(s[k] / d) : 0);
}
// IQ3_S: nb must be even. Only the order of the bits changes.
inline std::vector<uint8_t> pack_ggml(int f, const uint8_t* src, int rows, int nb) {
    const size_t bb = ggml_bytes(f);
    std::vector<uint8_t> o(nc_words(f, size_t(rows), size_t(nb)) * 72, 0);
    if (f == kIQ4XS) {
        uint8_t* p = o.data();
        for (int g = 0; g < rows / 4; g++) for (int b = 0; b < nb; b++) for (int r = 0; r < 4; r++) for (int h = 0; h < 2; h++, p += 72) {
            const uint8_t* x = src + (size_t(g * 4 + r) * nb + b) * bb;
            const uint32_t sh = x[2] | x[3] << 8;
            for (int s = 0; s < 4; s++) {
                const int k = 4 * h + s; const uint8_t* q = x + 8 + 16 * k;
                for (int j = 0; j < 16; j++) { put(p, 128 * s + 4 * j, 4, q[j] & 15); put(p, 128 * s + 64 + 4 * j, 4, q[j] >> 4); }
                put(p, 512 + 12 * s, 6, ((x[4 + k / 2] >> 4 * (k & 1)) & 15) | (sh >> 2 * k & 3) << 4);
            }
            if (!h) { p[70] = x[0]; p[71] = x[1]; }                                              // bit 560
        }
        return o;
    }
    if (f == kQ6K) {
        uint8_t* p = o.data();
        for (int g = 0; g < rows / 4; g++) for (int b = 0; b < nb; b++) for (int r = 0; r < 4; r++, p += 216) for (int h = 0; h < 2; h++) {
            const uint8_t* x = src + (size_t(g * 4 + r) * nb + b) * bb;                                 // ql[128], qh[64], scales[16], d
            for (int j = 0; j < 128; j++) {
                const int i = 128 * h + j, k = i % 128, lo = x[i / 128 * 64 + k % 64] >> (k / 64 * 4) & 15, hi = x[128 + i / 128 * 32 + k % 32] >> (k / 32 * 2) & 3;
                put(p, 880 * h + 6 * j, 6, uint32_t((lo | hi << 4) - 32) & 63);
            }
            for (int k = 0; k < 8; k++) put(p, 880 * h + 768 + 8 * k, 8, x[192 + 8 * h + k]);
            if (!h) put(p, 832, 16, uint32_t(x[208] | x[209] << 8));
        }
        return o;
    }
    if (f == kQ8) {                                                                                      // 8 blocks of 32: fp16 scale, int8
        std::vector<Q8> w(size_t(rows) * nb);
        for (size_t i = 0; i < w.size(); i++) q8_block(src + i * bb, w[i]);
        return pack8(w, rows, nb);
    }
    const bool s9 = f == kIQ3S; const int cyc = s9 ? 880 : 784, per = s9 ? 432 : 384;
    const size_t unit = s9 ? 25 * 72 : 11 * 72; const int ub = s9 ? 2 : 1;                       // blocks per unit
    for (int g = 0; g < rows / 8; g++) for (int b = 0; b < nb; b++) for (int c = 0; c < 8; c++) for (int r = 0; r < 2; r++) {
        uint8_t* p = &o[(size_t(g) * (nb / ub) + b / ub) * unit];
        const int pr = c / 2, h = c & 1, at = (b % ub * 8 + c) * cyc + r * per;
        const uint8_t *x = src + (size_t(g * 8 + pr * 2 + r) * nb + b) * bb, *qs = x + 2;
        for (int k = 32 * h; k < 32 * h + 32; k++) {
            if (s9) put(p, at + 9 * (k - 32 * h), 9, qs[k] | uint32_t(qs[64 + k / 8] >> (k & 7) & 1) << 8);
            else put(p, at + 8 * (k - 32 * h), 8, qs[k]);
        }
        for (int i = 0; i < 16; i++) put(p, at + (s9 ? 288 : 256) + 8 * i, 8, (s9 ? qs + 72 : qs + 64)[16 * h + i]);   // signs (XXS: with the scales)
        if (s9) { put(p, at + 416, 8, qs[104 + 2 * h]); put(p, at + 424, 8, qs[105 + 2 * h]); }
        if (r == h) put(p, (b % ub * 8 + c) * cyc + 2 * per, 16, uint32_t(x[0] | x[1] << 8));
    }
    return o;
}
// ggml's dequantize_row_*: weight = scale * ls[j / 32] * w[j]   (3 bit: w = twice the magnitude, 2 .. 30 and 31)
struct Dec { float scale; int ls[16]; int w[256]; };                                    // Q6_K: ls[j / 16]
inline Dec decode(int f, const uint8_t* x) {
    Dec o; o.scale = half(uint16_t(x[0] | x[1] << 8));
    if (f == kQ6K) {
        o.scale = half(uint16_t(x[208] | x[209] << 8));
        for (int k = 0; k < 16; k++) o.ls[k] = int8_t(x[192 + k]);
        for (int i = 0; i < 256; i++) {
            const int k = i % 128, lo = x[i / 128 * 64 + k % 64] >> (k / 64 * 4) & 15, hi = x[128 + i / 128 * 32 + k % 32] >> (k / 32 * 2) & 3;
            o.w[i] = (lo | hi << 4) - 32;
        }
        return o;
    }
    if (f == kQ8) {
        Q8 w; q8_block(x, w); o.scale = half(w.d);
        for (int k = 0; k < 8; k++) o.ls[k] = w.ls[k];
        for (int i = 0; i < 256; i++) o.w[i] = w.q[i];
        return o;
    }
    if (f == kIQ4XS) {
        static const int nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};       // ggml: kvalues_iq4nl
        for (int b = 0; b < 8; b++) {
            o.ls[b] = (((x[4 + b / 2] >> 4 * (b % 2)) & 15) | ((x[2] | x[3] << 8) >> 2 * b & 3) << 4) - 32;
            for (int j = 0; j < 16; j++) { o.w[32 * b + j] = nl[x[8 + 16 * b + j] & 15]; o.w[32 * b + 16 + j] = nl[x[8 + 16 * b + j] >> 4]; }
        }
        return o;
    }
    o.scale *= .5f;
    const uint8_t* qs = x + 2;
    for (int b = 0; b < 8; b++) for (int l = 0; l < 4; l++) {
        uint32_t g[2]; uint8_t sg;
        if (f == kIQ3XXS) {
            uint32_t a; std::memcpy(&a, qs + 64 + 4 * b, 4);
            o.ls[b] = int(2 * (a >> 28) + 1); sg = tritfabric::iq3::kSigns[a >> 7 * l & 127];
            for (int k = 0; k < 2; k++) g[k] = tritfabric::iq3::kGrid[qs[8 * b + 2 * l + k]];
        } else {
            o.ls[b] = 2 * ((qs[104 + b / 2] >> 4 * (b & 1)) & 15) + 1; sg = qs[72 + 4 * b + l];
            g[0] = tritfabric::iq3::kIq3sGrid[qs[8 * b + 2 * l] | ((uint32_t(qs[64 + b]) << (8 - 2 * l)) & 256)];
            g[1] = tritfabric::iq3::kIq3sGrid[qs[8 * b + 2 * l + 1] | ((uint32_t(qs[64 + b]) << (7 - 2 * l)) & 256)];
        }
        for (int j = 0; j < 8; j++) { const int m = g[j / 4] >> 8 * (j & 3) & 255, v = f == kIQ3XXS ? m / 2 : 2 * m; o.w[32 * b + 8 * l + j] = sg >> j & 1 ? -v : v; }
    }
    return o;
}
// one row times one token, in exactly the order of the hardware
template <class F> float row(int nb, const Act* a, float acc, F&& block) {                 // acc: the old result, or 0
    for (int b = 0; b < nb; b++) {
        float d, dm; int64_t i1, i2;
        block(b, a[b], d, dm, i1, i2);
        const float dd = d * a[b].d, dmd = dm * a[b].d;
        const float x = float(i1) * dd, m = float(i2) * dmd, y = x - m;
        acc = acc + y;
    }
    return acc;
}
inline float row4(const Q4K* w, int nb, const Act* a, float old = 0) {
    return row(nb, a, old, [&](int b, const Act& v, float& d, float& dm, int64_t& i1, int64_t& i2) {
        d = half(w[b].d); dm = half(w[b].dmin); i1 = i2 = 0;
        for (int s = 0; s < 8; s++) { int64_t q = 0, k = 0; for (int j = 32 * s; j < 32 * s + 32; j++) { q += w[b].q[j] * v.q[j]; k += v.q[j]; } i1 += q * w[b].ls[s]; i2 += k * w[b].lm[s]; }
    });
}
inline float row8(const Q8* w, int nb, const Act* a, float old = 0) {
    return row(nb, a, old, [&](int b, const Act& v, float& d, float& dm, int64_t& i1, int64_t& i2) {
        d = half(w[b].d); dm = 0; i1 = i2 = 0;
        for (int s = 0; s < 8; s++) { int64_t q = 0; for (int j = 32 * s; j < 32 * s + 32; j++) q += w[b].q[j] * v.q[j]; i1 += q * w[b].ls[s]; }
    });
}
inline float row_ggml(int f, const uint8_t* x, int nb, const Act* a, float old = 0) {
    return row(nb, a, old, [&](int b, const Act& v, float& d, float& dm, int64_t& i1, int64_t& i2) {
        const Dec w = decode(f, x + size_t(b) * ggml_bytes(f)); d = w.scale; dm = 0; i1 = i2 = 0;
        const int n = f == kQ6K ? 16 : 32;
        for (int s = 0; s < 256 / n; s++) { int64_t q = 0; for (int j = n * s; j < n * s + n; j++) q += w.w[j] * v.q[j]; i1 += q * w.ls[s]; }
    });
}
}  // namespace nc

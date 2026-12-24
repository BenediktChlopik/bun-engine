// Matrix unit alone, all weight formats, short rows too (256 / 512 columns: the `down` matrices of the experts), words arriving in fits and
// starts. The 3-bit weights are random bytes in ggml's own layout; the reference decodes them the way ggml does (nc_ref.hpp).
#include "Vnc_mvu.h"
#include "nc_ref.hpp"
#include "verilated.h"

#include <cstdio>
#include <deque>
#include <random>
using namespace nc;

int main() {
    Vnc_mvu u; std::mt19937_64 rng(3); auto rnd = [&](uint64_t n) { return uint32_t(rng() % n); };
    std::vector<uint8_t> mem[2]; uint32_t base[2] = {5, 9}, avail[2] = {5, 9}; std::deque<std::pair<bool, uint32_t>> pipe[2]; uint64_t cyc = 0; bool bad = false;
    auto tick = [&] {
        u.clk = 0; u.eval();
        bool rq[2]; uint32_t rb[2];
        for (int c = 0; c < 2; c++) { rq[c] = u.win_req[c]; rb[c] = u.win_base[c]; }
        u.clk = 1; u.eval(); cyc++;
        for (int c = 0; c < 2; c++) {                                          // answer 3 cycles after the request
            pipe[c].push_back({rq[c], rb[c]});
            const auto p = pipe[c].size() > 2 ? pipe[c][pipe[c].size() - 3] : std::pair<bool, uint32_t>{false, 0};
            if (pipe[c].size() > 8) pipe[c].pop_front();
            u.win_valid[c] = p.first;
            for (int k = 0; k < 4; k++) {
                uint32_t w[18]; std::memset(w, 0xEE, 72);
                const uint32_t i = p.second - base[c] + uint32_t(k);
                if (p.first && i < mem[c].size() / 72 && int32_t(avail[c] - p.second) > k) std::memcpy(w, &mem[c][size_t(i) * 72], 72);
                for (int q = 0; q < 18; q++) u.win_data[c][18 * k + q] = w[q];
            }
        }
        u.eval();
    };
    u.rst_n = 0; u.start = u.aw_v = u.or_re = 0;
    for (int i = 0; i < 60; i++) { for (int c = 0; c < 2; c++) u.avail[c] = avail[c]; tick(); }
    u.rst_n = 1;
    static const char* name[] = {"Q4_K", "8 bit", "IQ3_XXS", "IQ3_S", "IQ4_XS"}; long rows_done[5] = {}, jobs = 0; double full[5] = {};
    for (int it = 0; it < 260 && !bad; it++) {
        const int f = it < 5 ? it : int(rnd(5)), nbs[] = {1, 2, 2, 4, 8, 8, 16, 32}, big = it < 5;
        int nb = big ? 8 : nbs[rnd(8)]; if (f == kIQ3S && nb == 1) nb = 2;
        const int R = big ? 512 : rows_step(f) * int(1 + rnd(nb > 8 ? 3 : 12)), B = big ? 8 : int(1 + rnd(8)); const bool extreme = !big && rnd(4) == 0;
        std::vector<Act> act(size_t(8) * nb);
        for (int t = 0; t < 8; t++) for (int b = 0; b < nb; b++) {
            Act& a = act[size_t(t) * nb + b];
            a.d = t < B ? std::ldexp(1.f + float(rnd(1 << 23)) / float(1 << 23), int(rnd(12)) - 10) : 0; for (auto& q : a.q) q = t >= B ? int8_t(0) : extreme ? (rnd(2) ? 127 : -127) : int8_t(int(rnd(255)) - 127);
            for (int h = 0; h < 2; h++) {
                u.aw_v = 1; u.aw_tok = t; u.aw_line = 2 * b + h;
                std::memcpy(u.aw_data.data(), a.q + 128 * h, 128); std::memcpy(&u.aw_data[32], &a.d, 4);
                int16_t s[8]; for (int k = 0; k < 8; k++) { s[k] = 0; for (int j = 0; j < 16; j++) s[k] = int16_t(s[k] + a.q[128 * h + 16 * k + j]); }
                std::memcpy(&u.aw_data[33], s, 16); tick();
            }
        }
        u.aw_v = 0;
        std::vector<uint8_t> raw[2]; std::vector<Q4K> w4[2]; std::vector<Q8> w8[2];
        for (int c = 0; c < 2; c++) {
            const size_t n = size_t(R) * nb;
            if (f == kQ4K) { w4[c].resize(n); for (auto& w : w4[c]) { w.d = uint16_t(0x0400 + rnd(0x3000)); w.dmin = uint16_t(0x0400 + rnd(0x3000)); for (auto& x : w.ls) x = uint8_t(rnd(64)); for (auto& x : w.lm) x = uint8_t(rnd(64)); for (auto& x : w.q) x = uint8_t(rnd(16)); } mem[c] = pack4(w4[c], R, nb); }
            else if (f == kNC8) { w8[c].resize(n); for (auto& w : w8[c]) { w.d = uint16_t(0x0400 + rnd(0x3000)); for (auto& x : w.ls) x = uint8_t(rnd(64)); for (auto& x : w.q) x = int8_t(rnd(256)); } mem[c] = pack8(w8[c], R, nb); }
            else {
                raw[c].resize(n * ggml_bytes(f)); for (auto& x : raw[c]) x = uint8_t(rng());
                for (size_t i = 0; i < n; i++) {
                    const uint16_t d = uint16_t(0x0400 + rnd(0x3000)) | uint16_t(rnd(2) << 15); std::memcpy(&raw[c][i * ggml_bytes(f)], &d, 2);
                    if (extreme && f == kIQ3XXS) for (int k = 0; k < 64; k++) if (rnd(2)) raw[c][i * 98 + 2 + size_t(k)] = 237;        // the entry with two outermost levels
                }
                mem[c] = pack_ggml(f, raw[c].data(), R, nb);
            }
            if (mem[c].size() != nc_words(f, size_t(R), size_t(nb)) * 72) { std::printf("FAIL: size\n"); return 1; }
        }
        u.start = 1; u.fmt = f; u.n_blk = nb; u.n_grp = R / rows_step(f);
        for (int c = 0; c < 2; c++) u.ring_base[c] = base[c];
        const uint32_t words = uint32_t(mem[0].size() / 72); const uint64_t c0 = cyc; int n = 0; bool fin = false;
        if (big) for (int c = 0; c < 2; c++) avail[c] = base[c] + words;
        while (!fin && n++ < 200000) {
            for (int c = 0; c < 2; c++) { if (!big && rnd(3)) avail[c] += std::min(rnd(4), base[c] + words - avail[c]); u.avail[c] = avail[c]; if (int32_t(u.rel[c] - avail[c]) > 0) { std::printf("FAIL: released too much\n"); return 1; } }
            tick(); u.start = 0; fin = u.done;
        }
        if (!fin) { std::printf("FAIL: %s hangs\n", name[f]); return 1; }
        if (big) full[f] = 2.0 * R * nb * 256 / double(cyc - c0);
        for (int t = 0; t < B && !bad; t++) for (int c = 0; c < 2 && !bad; c++) for (int r = 0; r < R && !bad; r += 8) {
            u.or_re = 1; u.or_ch = c; u.or_tok = t; u.or_row8 = r / 8; tick(); tick(); tick();
            for (int i = 0; i < 8 && r + i < R; i++) {
                const size_t at = size_t(r + i) * nb; const Act* a = &act[size_t(t) * nb];
                const float e = f == kQ4K ? row4(&w4[c][at], nb, a) : f == kNC8 ? row8(&w8[c][at], nb, a) : row_ggml(f, &raw[c][at * ggml_bytes(f)], nb, a);
                float g; const uint32_t w = u.or_data[i]; std::memcpy(&g, &w, 4); rows_done[f]++;
                if (std::memcmp(&e, &g, 4)) { std::printf("FAIL: %s, %d columns, token %d channel %d row %d: %.9g, expected %.9g\n", name[f], nb * 256, t, c, r + i, g, e); bad = true; break; }
            }
        }
        u.or_re = 0; jobs++;
        for (int c = 0; c < 2; c++) { base[c] += words; avail[c] = base[c]; u.avail[c] = avail[c]; }
        for (int i = 0; i < 4; i++) tick();
    }
    if (bad) return 1;
    std::printf("PASS mvu: %ld jobs, every result bit for bit as ggml's weights demand it\n", jobs);
    for (int f = 0; f < 5; f++) std::printf("  %-8s %7ld results, %.2f bits per weight in DDR4, up to %3.0f weights per cycle\n", name[f], rows_done[f], double(nc_words(f, 16, 2)) * 576 / (32 * 256), full[f]);
    return 0;
}

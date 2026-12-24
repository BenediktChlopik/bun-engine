// Quantizer against double precision: sets back to back, pauses, huge and tiny blocks, zero blocks. Off by one only where x / d is a tie.
#include "Vnc_quant.h"
#include "verilated.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>

struct Set { float x[8][4][256]; double d[8][4]; int seen = 0; };
int main() {
    Vnc_quant u;
    std::mt19937_64 rng(17);
    std::normal_distribution<float> nd;
    std::deque<Set*> out, sc;
    long n = 0, ties = 0; int sets = 0, nd_ = 0; bool bad = false; double wd = 0; int first = -1, cyc = 0, last = 0;
    auto tick = [&] {
        u.clk = 0; u.eval(); u.clk = 1; u.eval(); cyc++;
        if (u.d_v) {
            float d; const uint32_t w = u.d_d; std::memcpy(&d, &w, 4);
            Set* s = sc.front();
            const double e = s->d[u.d_tok][u.d_s], err = e ? std::fabs(d / e - 1) : std::fabs(d);
            wd = std::max(wd, err); if (!(err < 5e-7)) { if (!bad) std::printf("FAIL: scale %g, expected %g\n", d, e); bad = true; }
            if (++nd_ == 32) { nd_ = 0; sc.pop_front(); }
        }
        if (u.o_v) {
            if (first < 0) first = cyc;
            last = cyc;
            Set* s = out.front();
            if (u.o_tok != unsigned(s->seen % 8) || u.o_beat != unsigned(s->seen / 8)) { if (!bad) std::printf("FAIL: order\n"); bad = true; }
            for (int k = 0; k < 4; k++) for (int i = 0; i < 4; i++) {
                const double d = s->d[u.o_tok][k], y = d ? s->x[u.o_tok][k][u.o_beat * 4 + i] / d : 0;
                const int e = int(std::nearbyint(y)), g = int8_t(u.o_q[k][i]); n++;
                if (g != e) {
                    if (std::abs(g - e) == 1 && std::fabs(std::fabs(y - std::floor(y)) - .5) < 1e-4) ties++;
                    else { if (!bad) std::printf("FAIL: %d, expected %g\n", g, y); bad = true; }
                }
            }
            if (++s->seen == 512) { out.pop_front(); delete s; sets++; }
        }
    };
    u.rst_n = 0; u.i_v = 0;
    for (int i = 0; i < 60; i++) tick();
    u.rst_n = 1;
    const int total = 300;
    int run0 = 0;
    for (int k = 0; k < total && !bad; k++) {
        Set* s = new Set;
        for (auto& t : s->x) for (auto& b : t) { const float sc_ = rng() % 20 ? std::exp(8 * nd(rng)) : 0; for (float& v : b) v = nd(rng) * sc_; if (rng() % 9 == 0) b[rng() % 256] *= 300; }
        for (int t = 0; t < 8; t++) for (int b = 0; b < 4; b++) { float m = 0; for (float v : s->x[t][b]) m = std::max(m, std::fabs(v)); s->d[t][b] = double(m) / 127; }
        out.push_back(s); sc.push_back(s);
        const bool gaps = k >= 100;                       // the first 100 sets without any pause
        for (int b = 0; b < 64; b++) for (int t = 0; t < 8; t++) {
            while (gaps && rng() % 10 == 0) { u.i_v = 0; tick(); }
            u.i_v = 1;
            for (int c = 0; c < 4; c++) for (int i = 0; i < 4; i++) std::memcpy(&u.i_d[c][i], &s->x[t][c][4 * b + i], 4);
            tick();
        }
        if (k == 99) run0 = cyc;
    }
    u.i_v = 0;
    for (int i = 0; i < 1300; i++) tick();
    if (sets != total) { std::printf("FAIL: %d of %d sets\n", sets, total); bad = true; }
    if (!bad) std::printf("PASS quant: %ld values, %ld ties the other way; scale error %.1e; 100 sets without a pause in %d cycles (51200 + pipeline)\n", n, ties, wd, run0 - 60);
    return bad;
}

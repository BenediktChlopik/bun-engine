// Hyper-connection unit against double precision: the three passes in random order, back to back or with gaps, 4 to 8 tokens.
#include "Vnc_hc.h"
#include "verilated.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

static uint32_t bits(double x) { const float f = float(x); uint32_t w; std::memcpy(&w, &f, 4); return w; }
static double val(uint32_t w) { float f; std::memcpy(&f, &w, 4); return f; }
struct Exp { int op, tok; double y[4][4], mag; };
int main() {
    Vnc_hc u;
    std::mt19937_64 rng(11);
    std::normal_distribution<double> nd;
    std::deque<Exp> q;
    double worst[3] = {}, wss = 0; long n[3] = {}; bool bad = false;
    auto tick = [&] {
        u.clk = 0; u.eval(); u.clk = 1; u.eval();
        if (!u.o_v) return;
        const Exp e = q.front(); q.pop_front();
        if (int(u.o_op) != e.op || int(u.o_tok) != e.tok) { if (!bad) std::printf("FAIL: order\n"); bad = true; }
        for (int s = 0; s < (e.op == 1 ? 1 : 4); s++) for (int i = 0; i < 4; i++) {
            const double err = std::fabs(val(u.o_d[s][i]) - e.y[s][i]) / (e.op == 0 ? std::fabs(e.y[s][i]) + 1e-30 : e.mag);
            worst[e.op] = std::max(worst[e.op], err); n[e.op]++;
            if (!(err < 2e-6)) { if (!bad) std::printf("FAIL: op %d token %d: %.9g, expected %.9g\n", e.op, e.tok, val(u.o_d[s][i]), e.y[s][i]); bad = true; }
        }
    };
    u.rst_n = 0; u.i_v = u.s_we = 0;
    for (int i = 0; i < 60; i++) tick();
    u.rst_n = 1;
    for (int pass = 0; pass < 400 && !bad; pass++) {
        const int op = int(rng() % 3), T = 4 + int(rng() % 5), beats = 1 + int(rng() % 128);
        double sc[8][4], po[8][4], ss[8][4] = {};
        // the scalars of the pass before are still in use for one cycle after its last beat only
        for (int k = 0; k < 2; k++) for (int t = 0; t < T; t++) {
            u.s_we = 1; u.s_post = k; u.s_tok = t;
            for (int s = 0; s < 4; s++) { double& x = (k ? po : sc)[t][s]; x = float(std::exp(nd(rng))); if (k) x = float(2 / (1 + std::exp(-nd(rng)))); u.s_d[s] = bits(x); }
            tick();
        }
        u.s_we = 0;
        const double scale = std::exp(2 * nd(rng));
        for (int b = 0; b < beats; b++) for (int t = 0; t < T; t++) {
            while (rng() % 16 == 0) { u.i_v = 0; tick(); }
            Exp e{op, t, {}, 0};
            u.i_v = 1; u.i_first = b == 0; u.i_op = op; u.i_tok = t;
            for (int i = 0; i < 4; i++) {
                const double x = float(nd(rng) * scale); u.i_x[i] = bits(x);
                for (int s = 0; s < 4; s++) {
                    const double r = float(nd(rng) * scale), w = float(1 + .3 * nd(rng)), g = float(4 * nd(rng));
                    u.i_r[s][i] = bits(r); u.i_w[s][i] = bits(w); u.i_g[s][i] = bits(g);
                    const double y = r * sc[t][s] * w;
                    if (op == 0) e.y[s][i] = y;
                    if (op == 1) { e.y[0][i] += .25 * y / (1 + std::exp(-g)); e.mag = std::max(e.mag, std::fabs(y)); }
                    if (op == 2) { e.y[s][i] = r + x * po[t][s]; e.mag = std::max({e.mag, std::fabs(r), std::fabs(x * po[t][s])}); }
                    ss[t][s] += op == 2 ? std::pow(e.y[s][i], 2) : r * r;
                }
            }
            q.push_back(e);
            tick();
        }
        u.i_v = 0;
        for (int i = 0; i < 30; i++) tick();
        if (op != 1) for (int t = 0; t < T; t++) {
            u.ss_tok = t; tick();
            for (int s = 0; s < 4; s++) {
                const double err = std::fabs(val(u.ss[s]) / ss[t][s] - 1); wss = std::max(wss, err);
                if (!(err < 3e-6)) { if (!bad) std::printf("FAIL: sum of squares op %d token %d copy %d: %.9g, expected %.9g\n", op, t, s, val(u.ss[s]), ss[t][s]); bad = true; }
            }
        }
    }
    if (!q.empty() && !bad) for (int i = 0; i < 60; i++) tick();
    if (!q.empty()) { std::printf("FAIL: %zu results missing\n", q.size()); bad = true; }
    if (!bad) std::printf("PASS hc: %ld + %ld + %ld values; largest relative error: norm %.1e, gate and mean %.1e, new residual %.1e, sums of squares %.1e\n", n[0], n[1], n[2], worst[0],
                          worst[1], worst[2], wss);
    return bad;
}

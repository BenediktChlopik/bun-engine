// GDN unit: many steps of up to 8 tokens with random acceptance, against the token-by-token recurrence in double precision, and the
// same recurrence in fp32 (what the host does today) for comparison. Two heads take turns in the two buffer banks.
#include "Vnc_gdn.h"
#include "verilated.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

constexpr int D = 128, B = 8;
using Mat = std::vector<double>;
struct Tok { double k[D], q[D], v[D], a, b; };
struct Head {
    std::vector<float> mem = std::vector<float>(D * D, 0.f);        // as in DDR4, [j][i] = S[i][j]
    Mat R = Mat(D * D, 0.0);                                        // f64, the same order
    std::vector<float> N = std::vector<float>(D * D, 0.f);          // fp32 token by token
    std::vector<Tok> tok, prev;
    float pd[B][D] = {};
    int m = 0;
};
static Vnc_gdn* u;
static uint64_t cyc = 0;
static void tick() { u->clk = 0; u->eval(); u->clk = 1; u->eval(); cyc++; }
static void load(int bank, int sel, int t, int c, const float* x, int n) {
    u->ld_v = 1; u->ld_bank = bank; u->ld_sel = sel; u->ld_tok = t; u->ld_chunk = c;
    uint32_t w[8] = {};
    std::memcpy(w, x, 4 * n);
    for (int i = 0; i < 8; i++) u->ld_data[i] = w[i];
}
struct Ld { int bank, sel, t, c, n; float x[8]; };

int main(int argc, char** argv) {
    const int steps = argc > 1 ? std::atoi(argv[1]) : 200;
    const double limit = 2e-4;                 // k and q in 1.17 fixed point: about 2.5e-5 of their length
    u = new Vnc_gdn;
    std::mt19937_64 rng(5);
    std::normal_distribution<double> nd;
    auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    u->rst_n = 0; u->ld_v = u->start = u->si_v = 0;
    for (int i = 0; i < 40; i++) tick();
    u->rst_n = 1;
    std::vector<Head> hs(2);
    double worst = 0, worst32 = 0, sumsq = 0, sumsq32 = 0, wstate = 0; uint64_t nvec = 0, run = 0, jobs = 0;
    auto prepare = [&](int h, int bank, std::vector<Ld>& q) {
        Head& x = hs[h];
        const int nt = rng() % 4 ? B : 1 + int(rng() % B);
        x.prev = x.tok; x.tok.assign(B, Tok{});
        for (int t = 0; t < nt; t++) {
            Tok& z = x.tok[t];
            double nk = 0, nq = 0;
            for (int i = 0; i < D; i++) { z.k[i] = nd(rng) + (t ? 1.5 * x.tok[0].k[i] * 11 : 0); nk += z.k[i] * z.k[i]; }
            for (int i = 0; i < D; i++) z.k[i] = float(z.k[i] / std::sqrt(nk));
            for (int i = 0; i < D; i++) { z.q[i] = nd(rng) + 20 * z.k[i]; nq += z.q[i] * z.q[i]; }
            for (int i = 0; i < D; i++) { z.q[i] = float(z.q[i] / std::sqrt(nq)); z.v[i] = float(nd(rng) * 3); }
            if (rng() % 50 == 0) { std::fill(z.k, z.k + D, 0.0); z.k[rng() % D] = rng() % 2 ? 1 : -1; }       // +-1 saturates by 2^-17
            z.a = float(uni(0.9, 1.0)); z.b = float(uni(0.05, 0.95));
            if (rng() % 40 == 0) z.a = float(uni(0.0, 0.2));
        }
        auto vec = [&](int sel, int t, auto&& f) {
            for (int c = 0; c < D / 8; c++) { Ld l{bank, sel, t, c, 8, {}}; for (int i = 0; i < 8; i++) l.x[i] = float(f(8 * c + i)); q.push_back(l); }
        };
        for (int t = 0; t < B; t++) {
            if (!x.prev.empty()) { vec(0, t, [&](int i) { return x.prev[t].k[i]; }); vec(1, t, [&](int i) { return x.pd[t][i]; }); }
            vec(2, t, [&](int i) { return x.tok[t].k[i]; });
            vec(3, t, [&](int i) { return x.tok[t].q[i]; });
            vec(4, t, [&](int i) { return x.tok[t].v[i]; });
            q.push_back(Ld{bank, 5, t, 0, 3, {x.prev.empty() ? 1.f : float(x.prev[t].a), float(x.tok[t].a), float(x.tok[t].b)}});
        }
        return nt;
    };
    std::vector<Ld> q; size_t qp = 0;
    int nts[2];
    auto feed = [&] { if (qp < q.size()) { const Ld& l = q[qp++]; load(l.bank, l.sel, l.t, l.c, l.x, l.n); } else u->ld_v = 0; };
    nts[0] = prepare(0, 0, q);
    while (qp < q.size()) { feed(); tick(); }
    for (int s = 0; s < steps; s++) {
        const int h = s & 1, bank = h;
        Head& x = hs[h];
        // the other head loads while this one runs; its last results are complete
        while (qp < q.size()) { feed(); tick(); }
        u->ld_v = 0; tick(); tick();
        u->start = 1; u->start_bank = bank; u->start_m = x.m;
        const uint64_t c0 = cyc;
        tick(); u->start = 0;
        q.clear(); qp = 0;
        nts[1 - h] = prepare(1 - h, 1 - h, q);
        std::vector<float> nm; nm.reserve(D * D);
        std::vector<float> o(B * D), d(B * D);
        int in = 0, rows = 0; bool fin = false;
        const bool stall = s % 3 == 2;
        for (int g = 0; g < 200000 && !fin; g++) {
            const int beat = in;
            const bool v = in < D * D / 8 && !(stall && rng() % 3 == 0);
            u->si_v = v;
            if (in < D * D / 8) {
                const int grp = beat >> 7, ch = beat >> 3 & 15, r = beat & 7;
                uint32_t w[8]; std::memcpy(w, &x.mem[size_t((grp * 8 + r) * D + ch * 8)], 32);
                for (int i = 0; i < 8; i++) u->si_d[i] = w[i];
            }
            feed();
            u->clk = 0; u->eval();
            if (v && u->si_r) in++;
            u->clk = 1; u->eval(); cyc++;
            if (u->so_v) for (int i = 0; i < 8; i++) { float f; uint32_t w = u->so_d[i]; std::memcpy(&f, &w, 4); nm.push_back(f); }
            if (u->o_v) {
                rows++;
                for (int t = 0; t < B; t++) {
                    const uint32_t a = u->o_o[t], b = u->o_d[t];
                    std::memcpy(&o[size_t(t) * D + u->o_row], &a, 4); std::memcpy(&d[size_t(t) * D + u->o_row], &b, 4);
                }
            }
            fin = u->done;
        }
        if (!stall) { run += cyc - c0; jobs++; }
        if (!fin || rows != D || nm.size() != size_t(D) * D) { std::printf("FAIL: step %d ended with %d rows, %zu state values\n", s, rows, nm.size()); return 1; }
        for (int i = 0; i < D * D; i++) { const int b = i / 8, g = b >> 7, c = b >> 3 & 15, r = b & 7; x.mem[size_t((g * 8 + r) * D + c * 8 + i % 8)] = nm[i]; }
        std::memcpy(x.pd, d.data(), sizeof x.pd);
        // the state now contains exactly the accepted tokens so far
        double es = 0, ns = 0;
        for (int i = 0; i < D * D; i++) { es += std::pow(x.mem[i] - x.R[i], 2); ns += x.R[i] * x.R[i]; }
        if (ns > 0) wstate = std::max(wstate, std::sqrt(es / ns));
        const int m = 1 + int(rng() % nts[h]);
        Mat R = x.R, keep; std::vector<float> N = x.N, keepn;
        for (int t = 0; t < nts[h]; t++) {
            const Tok& z = x.tok[t];
            double e = 0, e32 = 0, n = 0;
            for (int j = 0; j < D; j++) {
                double p = 0, y = 0; float pf = 0, yf = 0; double* r = &R[size_t(j) * D]; float* f = &N[size_t(j) * D];
                for (int i = 0; i < D; i++) { r[i] *= z.a; p += r[i] * z.k[i]; f[i] *= float(z.a); pf += f[i] * float(z.k[i]); }
                const double dl = (z.v[j] - p) * z.b; const float df = (float(z.v[j]) - pf) * float(z.b);
                for (int i = 0; i < D; i++) { r[i] += z.k[i] * dl; y += r[i] * z.q[i]; f[i] += float(z.k[i]) * df; yf += f[i] * float(z.q[i]); }
                e += std::pow(o[size_t(t) * D + j] - y, 2); e32 += std::pow(yf - y, 2); n += y * y;
            }
            const double rel = std::sqrt(e / n), rel32 = std::sqrt(e32 / n);
            worst = std::max(worst, rel); worst32 = std::max(worst32, rel32); sumsq += rel * rel; sumsq32 += rel32 * rel32; nvec++;
            if (!(rel < limit)) { std::printf("FAIL: step %d token %d: relative error %.2e\n", s, t, rel); return 1; }
            if (t == m - 1) { keep = R; keepn = N; }
        }
        x.R = keep; x.N = keepn; x.m = m;
    }
    std::printf("PASS gdn: %d steps, %llu output vectors; error against f64: rms %.1e, largest %.1e (fp32 token by token: %.1e, %.1e); state %.1e; %.0f cycles per head and step\n",
                steps, (unsigned long long)nvec, std::sqrt(sumsq / nvec), worst, std::sqrt(sumsq32 / nvec), worst32, wstate, double(run) / jobs);
    return 0;
}

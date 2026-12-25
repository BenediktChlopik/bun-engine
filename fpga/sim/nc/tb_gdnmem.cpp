// GDN unit with its states in DDR4, next to the matrix unit that streams weights from the same DDR4: the results must stay right over many steps
// (state read, updated, written back), every matrix must give the right result, and the weights must get all the bandwidth that the states leave.
// The states are those of 4 users (2 heads each) with token and accepted counts of their own; users begin new chats in between (start_fresh), and
// the memory holds old data at the start.   tb_gdnmem [steps]
#include "Vnc_gdn_sys.h"
#include "nc_ref.hpp"
#include "verilated.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

constexpr int D = 128, B = 8;
using Mat = std::vector<double>;
struct Tok { double k[D], q[D], v[D], a, b; };
struct Head {
    Mat R = Mat(D * D, 0.0);                                        // f64, the same order
    std::vector<float> N = std::vector<float>(D * D, 0.f);          // fp32 token by token
    std::vector<Tok> tok, prev;
    float pd[B][D] = {};
    int m = 0;
};
static Vnc_gdn_sys* u;
static uint64_t cyc = 0;
// two channels at 266.67 MHz: refresh, random gaps, 10 lost cycles whenever the direction changes
struct Ch { std::vector<uint32_t> state; std::deque<std::pair<uint64_t, uint32_t>> q; uint64_t cyc = 0, w = 0, r = 0, x = 0, block = 0; bool wr = false; } ch[2];
constexpr uint32_t kState = 4096, kHeads = 8;                    // kHeads / 2 users with 2 heads each
// four Q6_K matrices of 2 x 256 rows and 2,048 columns, their results for 8 tokens
constexpr uint32_t kWeights = 1 << 20, kRows = 256, kBlk = 8, kWords = 6144, kMats = 4;
static std::vector<uint8_t> wmem[2]; static std::vector<uint32_t> want_y[kMats][2];
static std::mt19937_64 mrng(9);
static double tc = 0, td = 0;
static void ddr() {
    u->ch_clk[0] = u->ch_clk[1] = 0; u->eval();
    for (int c = 0; c < 2; c++) {
        Ch& k = ch[c]; const uint32_t a = u->ch_addr[c];
        if (u->ch_ready[c] && u->ch_read[c]) { k.q.push_back({k.cyc + 24 + mrng() % 8, a}); (a < kWeights ? k.r : k.w)++; k.wr = false; }
        if (u->ch_ready[c] && u->ch_write[c]) { for (int i = 0; i < 16; i++) k.state[size_t(a - kState) * 16 + i] = u->ch_wdata[c][i]; k.x++; k.wr = true; }
        k.cyc++;
    }
    u->ch_clk[0] = u->ch_clk[1] = 1; u->eval();
    for (int c = 0; c < 2; c++) {
        Ch& k = ch[c]; const bool rf = k.cyc % 2080 < 93, v = !k.q.empty() && k.q.front().first <= k.cyc && !rf;
        if (v) { const uint32_t a = k.q.front().second; k.q.pop_front(); if (a >= kWeights) std::memcpy(&u->ch_rdata[c][0], &wmem[c][size_t(a - kWeights) * 72], 72); else for (int i = 0; i < 18; i++) u->ch_rdata[c][i] = i < 16 ? k.state[size_t(a - kState) * 16 + i] : 0; }
        u->ch_rvalid[c] = v;
        const bool want_w = u->ch_write[c], want_r = u->ch_read[c];
        if ((want_w && !k.wr) || (want_r && k.wr)) { if (!k.block) k.block = k.cyc + 10; } else k.block = 0;
        u->ch_ready[c] = !rf && mrng() % 100 != 0 && (!k.block || k.cyc >= k.block);
    }
    u->eval();
}
static uint32_t next_m = 0, rows_seen = 0; static uint64_t checked = 0; static bool bad = false, waits = false; static uint64_t hold = 0;
static void feed_weights() {                                        // an endless chain of matrices
    u->jv = 0;
    if (!u->jr) return;
    uint64_t j[4] = {}; int b = 0; const auto f = [&](uint64_t v, int k) { for (int i = 0; i < k; i++, b++) j[b / 64] |= (v >> i & 1) << (b % 64); };
    f(next_m, 10); f(0, 9); f(0, 64); f(1, 1); f(1, 1); f(0, 1); f(0, 8); f(255, 8); f(0, 4); f(kRows / 4, 13); f(kBlk, 6); f(0, 1); f(nc::kQ6K, 3);
    std::memcpy(u->job.data(), j, sizeof(u->job)); u->jv = 1; u->addr[0] = u->addr[1] = kWeights + kWords * next_m; u->words = kWords; next_m = (next_m + 1) % kMats;
}
static bool weights = true;
static void tick() {
    while (td <= tc) { ddr(); td += 1e6 / 266.6667; }
    u->fence_ok = cyc >= hold; if (weights) feed_weights(); else u->jv = 0;
    u->clk = 0; u->eval(); u->clk = 1; u->eval(); tc += 5000; cyc++;
    if (u->st_v) {
        for (int c = 0; c < 2; c++) for (int t = 0; t < 8; t++, checked++) if (u->st_row >= kRows || u->st_y[c][t] != want_y[u->st_tag][c][size_t(u->st_row) * 8 + t]) bad = true;
        rows_seen++;
    }
    if (u->jd_v) { if (rows_seen != kRows) bad = true; rows_seen = 0; if (waits && mrng() % 3 == 0) hold = cyc + 15000; }           // longer than it takes to fill the ring
}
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
    u = new Vnc_gdn_sys;
    for (auto& c : ch) { c.state.resize(size_t(512) * kHeads * 16); for (auto& x : c.state) { const float f = float(int(mrng() % 2001) - 1000) / 7; std::memcpy(&x, &f, 4); } }      // old data
    if (argc > 2) weights = false;
    std::mt19937_64 rng(5);
    std::vector<nc::Act> act(8 * kBlk); for (auto& a : act) { a.d = std::ldexp(1.f + float(rng() % 1000) / 1000, -9); for (auto& x : a.q) x = int8_t(int(rng() % 255) - 127); }
    for (uint32_t m = 0; m < kMats; m++) for (int c = 0; c < 2; c++) {
        const size_t bb = nc::ggml_bytes(nc::kQ6K); std::vector<uint8_t> w(kRows * kBlk * bb); for (auto& x : w) x = uint8_t(rng());
        for (size_t i = 0; i < w.size(); i += bb) { const uint16_t h = nc::to_half(std::ldexp(1.f + float(rng() % 1000) / 1000, -14)); std::memcpy(&w[i + 208], &h, 2); }
        const auto p = nc::pack_ggml(nc::kQ6K, w.data(), kRows, kBlk); wmem[c].insert(wmem[c].end(), p.begin(), p.end());
        for (uint32_t r = 0; r < kRows; r++) for (int t = 0; t < 8; t++) { const float y = nc::row_ggml(nc::kQ6K, &w[size_t(r) * kBlk * bb], kBlk, &act[size_t(t) * kBlk]); uint32_t b; std::memcpy(&b, &y, 4); want_y[m][c].push_back(b); }
    }
    if (wmem[0].size() != size_t(kWords) * kMats * 72) { std::printf("FAIL: size of a matrix\n"); return 1; }
    std::normal_distribution<double> nd;
    auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    u->rst_n = u->ch_rst_n[0] = u->ch_rst_n[1] = 0; u->ld_v = u->start = u->start_fresh = u->want = u->aw_v = 0;
    const bool w0 = weights; weights = false; for (int i = 0; i < 60; i++) tick();
    u->rst_n = u->ch_rst_n[0] = u->ch_rst_n[1] = 1; for (int i = 0; i < 40; i++) tick();
    for (int t = 0; t < 8; t++) for (uint32_t b = 0; b < kBlk; b++) for (int h = 0; h < 2; h++) {
        const nc::Act& a = act[size_t(t) * kBlk + b]; u->aw_v = 1; u->aw_tok = t; u->aw_line = 2 * b + h; std::memcpy(u->aw_data.data(), a.q + 128 * h, 128); std::memcpy(&u->aw_data[32], &a.d, 4);
        int16_t s[8]; for (int k = 0; k < 8; k++) { s[k] = 0; for (int j = 0; j < 16; j++) s[k] = int16_t(s[k] + a.q[128 * h + 16 * k + j]); } std::memcpy(&u->aw_data[33], s, 16); tick();
    }
    u->aw_v = 0; weights = w0;
    std::vector<Head> hs(kHeads); std::deque<int> asked; int next_ask = 0;
    const auto ask = [&] { u->want = 0; if (asked.size() < 6) { u->want_addr[0] = u->want_addr[1] = kState + 512u * uint32_t(next_ask % int(kHeads)); u->want = 1; u->eval(); if (u->want_r) { asked.push_back(next_ask % int(kHeads)); next_ask++; } } };
    double worst = 0, worst32 = 0, sumsq = 0, sumsq32 = 0; uint64_t nvec = 0;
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
    std::vector<bool> fresh(kHeads, true); int chats = 0;
    int nts[2];
    auto feed = [&] { if (qp < q.size()) { const Ld& l = q[qp++]; load(l.bank, l.sel, l.t, l.c, l.x, l.n); } else u->ld_v = 0; };
    nts[0] = prepare(0, 0, q);
    while (qp < q.size()) { feed(); ask(); tick(); } u->want = 0;
    uint64_t c_all = 0, w_all = 0, sx_all = 0, d_all = 0; const int timed = steps * 3 / 4; double sec = 0, gb = 0, st = 0, cmds = 0;     // the last quarter: matrices that have to wait, full ring
    for (int s = 0; s < steps; s++) {
        const int h = s % int(kHeads), bank = s & 1, nx = (s + 1) % int(kHeads);
        Head& x = hs[h];
        // the other head loads while this one runs; its last results are complete
        while (qp < q.size()) { feed(); ask(); tick(); }
        u->ld_v = 0; u->want = 0; tick(); tick();
        if (s == 8) { c_all = cyc; w_all = ch[0].w; sx_all = ch[0].r + ch[0].x; d_all = ch[0].cyc; }
        if (s == timed) {
            sec = double(cyc - c_all) / 200e6; gb = 2.0 * double(ch[0].w - w_all) * 72 / 1e9; st = 2.0 * double(ch[0].r + ch[0].x - sx_all) * 72 / 1e9;
            cmds = double(ch[0].w - w_all + ch[0].r + ch[0].x - sx_all) / double(ch[0].cyc - d_all); waits = true;
        }
        if (s >= int(kHeads) && rng() % 12 == 0) fresh[h / 2 * 2] = fresh[h / 2 * 2 + 1] = true;     // a user begins a new chat
        u->start = 1; u->start_bank = bank; u->start_m = x.m; u->start_fresh = fresh[h];                   // with fresh, m must count as 0
        if (fresh[h]) { fresh[h] = false; chats++; std::fill(x.R.begin(), x.R.end(), 0.0); std::fill(x.N.begin(), x.N.end(), 0.f); }
        tick(); u->start = u->start_fresh = 0;
        q.clear(); qp = 0;
        const int nt = nts[bank]; nts[1 - bank] = prepare(nx, 1 - bank, q);
        if (asked.empty() || asked.front() != h) { std::printf("FAIL: order of the states\n"); return 1; } asked.pop_front();
        std::vector<float> o(B * D), d(B * D);
        int rows = 0; bool fin = false;
        for (int g = 0; g < 200000 && !fin; g++) {
            feed(); ask(); tick();
            if (u->o_v) {
                rows++;
                for (int t = 0; t < B; t++) {
                    const uint32_t a = u->o_o[t], b = u->o_d[t];
                    std::memcpy(&o[size_t(t) * D + u->o_row], &a, 4); std::memcpy(&d[size_t(t) * D + u->o_row], &b, 4);
                }
            }
            fin = u->done;
        }
        if (!fin || rows != D) { std::printf("FAIL: job %d ended with %d rows\n", s, rows); return 1; }
        std::memcpy(x.pd, d.data(), sizeof x.pd);
        const int m = 1 + int(rng() % nt);
        Mat R = x.R, keep; std::vector<float> N = x.N, keepn;
        for (int t = 0; t < nt; t++) {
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
    if (bad || (weights && checked == 0)) { std::printf("FAIL: results of the matrices\n"); return 1; }
    if (chats < int(kHeads) + 2) { std::printf("FAIL: only %d new chats\n", chats); return 1; }
    std::printf("PASS gdnmem: %d jobs, %u heads of 4 users, %d new chats, states in DDR4; error against f64: rms %.1e, largest %.1e; %.0f cycles per head\n", steps, kHeads, chats, std::sqrt(sumsq / nvec), worst, sec * 200e6 / (timed - 8));
    if (weights) std::printf("  meanwhile %.1f GB/s of weights, %llu results of the matrices bit for bit; states %.1f GB/s (512 of 576 bits used); DDR4 commands in %.0f %% of the cycles\n", gb / sec, (unsigned long long)checked, st / sec, 100 * cmds);
    return 0;
}

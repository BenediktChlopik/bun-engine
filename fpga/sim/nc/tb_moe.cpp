// The complete expert layer (nc_moe.sv) behind the model of two DDR4 channels: x in, y out. The weights are random bytes in ggml's own formats, mixed as in
// Unsloth's UD-IQ3_XXS file. The reference decodes them like ggml and computes with doubles; only the 8-bit activations are quantized the same way.
//   tb_moe full             one board has all rows, with router and shared expert; also with a part of the experts, or all of them, computed by somebody else
//   tb_moe share N          one board has 1 / N of the rows (its h rows, zeros for those of the others): what a layer costs on N boards, experts only
#include "Vnc_moe.h"
#include "nc_ref.hpp"
#include "verilated.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <set>
#include <string>
using namespace nc;
static std::mt19937_64 rng(5);
static uint64_t rnd(uint64_t n) { return rng() % n; }
static double nd() { static std::normal_distribution<double> d; return d(rng); }

struct Mat { int f = 0, nb = 0, rows = 0; uint32_t at = 0, words = 0; };                     // rows per channel; address and size per channel (of expert 0)
struct Mem { uint8_t* p = nullptr; size_t words = 0; };                                      // one channel, lazily touched
struct Raw { std::vector<uint8_t> c[2]; };                                                   // ggml blocks per channel

struct Tb {
    Vnc_moe t; Mem m[2]; struct Ch { std::deque<std::pair<uint64_t, uint32_t>> q; uint64_t cyc = 0, beats = 0; } ch[2]; double tc = 0, td = 0, pc; uint64_t cyc = 0;
    explicit Tb(double mhz) : pc(1e6 / mhz) {}
    void ddr() {                                                                             // 266.67 MHz, 72 bytes per beat, refresh 350 ns every 7.8 us, 1 % random gaps
        t.ch_clk[0] = t.ch_clk[1] = 0; t.eval();
        for (int c = 0; c < 2; c++) { Ch& k = ch[c]; if (t.ch_read[c] && t.ch_ready[c]) k.q.push_back({k.cyc + 24 + rnd(8), t.ch_addr[c]}); k.cyc++; }
        t.ch_clk[0] = t.ch_clk[1] = 1; t.eval();
        for (int c = 0; c < 2; c++) {
            Ch& k = ch[c]; const bool refresh = k.cyc % 2080 < 93, v = !k.q.empty() && k.q.front().first <= k.cyc && !refresh;
            if (v) { const uint32_t a = k.q.front().second; k.q.pop_front(); k.beats++; if (a < m[c].words) std::memcpy(&t.ch_rdata[c][0], m[c].p + size_t(a) * 72, 72); }
            t.ch_rvalid[c] = v; t.ch_ready[c] = !refresh && rnd(100) != 0;
        }
        t.eval();
    }
    void tick() { while (td <= tc) { ddr(); td += 1e6 / 266.6667; } t.clk = 0; t.eval(); t.clk = 1; t.eval(); tc += pc; cyc++; }
};
// random ggml blocks with weights of about the given size
static void fill(std::vector<uint8_t>& v, int f, size_t n, double size) {
    static const double unit[] = {0, 74, 47 * 2.3, 47 * 1.8, 1400, 1250};                    // rms of ls * w for random bytes, roughly
    const size_t bb = ggml_bytes(f); v.resize(n * bb);
    for (auto& x : v) x = uint8_t(rng());
    for (size_t i = 0; i < n; i++) {
        uint8_t* x = &v[i * bb]; const auto put16 = [&](int at, double s) { const uint16_t h = to_half(float(s)); std::memcpy(x + at, &h, 2); }; const double u = .7 + .6 * double(rnd(1000)) / 1000;
        if (f == kQ4K) { put16(0, size * u / 145); put16(2, size * u / 145 * 7.5); }
        else if (f == kQ8) for (int s = 0; s < 8; s++) put16(34 * s, size * u / unit[f]);
        else put16(f == kQ6K ? 208 : 0, size * u / unit[f]);
    }
}
static std::vector<Q4K> q4(const std::vector<uint8_t>& b) {
    std::vector<Q4K> v(b.size() / 144);
    for (size_t i = 0; i < v.size(); i++) {
        const uint8_t* y = &b[i * 144]; Q4K& o = v[i]; std::memcpy(&o.d, y, 2); std::memcpy(&o.dmin, y + 2, 2);
        for (int s = 0; s < 4; s++) { o.ls[s] = y[4 + s] & 63; o.lm[s] = y[8 + s] & 63; o.ls[4 + s] = uint8_t(y[12 + s] & 15) | uint8_t(y[4 + s] >> 6 << 4); o.lm[4 + s] = uint8_t(y[12 + s] >> 4) | uint8_t(y[8 + s] >> 6 << 4); }
        for (int q = 0; q < 256; q++) o.q[q] = y[16 + q / 64 * 32 + q % 32] >> (q / 32 % 2 * 4) & 15;
    }
    return v;
}
static float mul(const Mat& m, const std::vector<uint8_t>& b, int r, const Act* a) {                 // one row
    if (m.f == kQ4K) { static thread_local const uint8_t* key = nullptr; static thread_local std::vector<Q4K> v; if (key != b.data()) { v = q4(b); key = b.data(); } return row4(&v[size_t(r) * m.nb], m.nb, a); }
    return row_ggml(m.f, &b[size_t(r) * m.nb * ggml_bytes(m.f)], m.nb, a);
}
static std::vector<Act> quant(const std::vector<double>& x) {
    std::vector<Act> o(x.size() / 256);
    for (size_t b = 0; b < o.size(); b++) {
        double mx = 0; for (int i = 0; i < 256; i++) mx = std::max(mx, std::fabs(x[b * 256 + i]));
        o[b].d = float(mx / 127); for (int i = 0; i < 256; i++) o[b].q[i] = int8_t(mx > 0 ? std::nearbyint(x[b * 256 + i] * 127 / mx) : 0);
    }
    return o;
}

struct Result { uint64_t cyc; int distinct, pairs; double gb, util; bool ok; };
// kind: formats of gate + up and of down
static Result layer(double mhz, int fgu, int fdn, int N, int B, bool router, double alike, int want, bool check, double away = 0) {     // away: share of the experts that somebody else computes
    const int fsh = kQ8;
    Tb tb(mhz); auto& t = tb.t; const int part = N > 1 ? 1 : 0, Rgu = 512 / N, Rdn = 1024 / N, off = part * Rgu;
    Mat rt, sg, sd, eg, ed; uint32_t at = 100;
    const auto place = [&](Mat& m, int f, int nb, int rows, int n) { m.f = f; m.nb = nb; m.rows = rows; m.words = uint32_t(nc_words(f, size_t(rows), size_t(nb))); m.at = at; at += m.words * uint32_t(n); };
    place(rt, kQ8, 8, 132, 1); place(sg, fsh, 8, Rgu, 1); place(sd, fsh, 2, Rdn, 1); place(eg, fgu, 8, Rgu, 256); place(ed, fdn, 2, Rdn, 256);
    for (auto& m : tb.m) { m.words = at + 100; m.p = static_cast<uint8_t*>(std::calloc(m.words, 72)); }
    const auto store = [&](const Mat& m, const Raw& r, int e) {
        for (int c = 0; c < 2; c++) {
            const auto w = m.f == kQ4K ? pack4(q4(r.c[c]), m.rows, m.nb) : pack_ggml(m.f, r.c[c].data(), m.rows, m.nb);
            std::memcpy(tb.m[c].p + size_t(m.at + m.words * uint32_t(e)) * 72, w.data(), w.size());
        }
    };
    const auto make = [&](const Mat& m, double size) { Raw r; for (auto& c : r.c) fill(c, m.f, size_t(m.rows) * m.nb, size); return r; };
    // tokens: alike = share of a common direction (tokens that follow each other choose similar experts)
    std::vector<double> base(2048); for (auto& v : base) v = nd();
    std::vector<std::vector<double>> x(size_t(B), std::vector<double>(2048)); std::vector<std::vector<Act>> xq(static_cast<size_t>(B));
    for (int b = 0; b < B; b++) { for (int i = 0; i < 2048; i++) x[b][i] = std::sqrt(alike) * base[i] + std::sqrt(1 - alike) * nd(); xq[b] = quant(x[b]); }
    // router
    int sel[8][8]; double p[8][9] = {}; Raw rr; std::set<int> dist;
    if (router) {
        rr = make(rt, .06); store(rt, rr, 0);
        for (int b = 0; b < B; b++) {
            double lg[257]; for (int c = 0; c < 2; c++) for (int r = 0; r < 128; r++) lg[128 * c + r] = mul(rt, rr.c[c], r, xq[b].data());
            lg[256] = mul(rt, rr.c[0], 128, xq[b].data());
            int id[256]; for (int i = 0; i < 256; i++) id[i] = i;
            std::stable_sort(id, id + 256, [&](int a, int c) { return lg[a] > lg[c]; });
            double s = 0; for (int k = 0; k < 8; k++) { sel[b][k] = id[k]; p[b][k] = std::exp(lg[id[k]] - lg[id[0]]); s += p[b][k]; }
            for (int k = 0; k < 8; k++) p[b][k] /= s;
            p[b][8] = 1 / (1 + std::exp(-lg[256]));
        }
    } else {                                                                                  // a set of `want` distinct experts in total
        std::vector<int> pool; { std::vector<int> all(256); for (int i = 0; i < 256; i++) all[i] = i; std::shuffle(all.begin(), all.end(), rng); pool.assign(all.begin(), all.begin() + want); }
        size_t next = 0;
        for (int b = 0; b < B; b++) { std::set<int> s; while (s.size() < 8) s.insert(next < pool.size() && (rnd(100) < uint64_t(100 * want / (8 * B))) ? pool[next++] : next ? pool[rnd(next)] : pool[next++]);
            int k = 0; double q = 0; for (int e : s) { sel[b][k] = e; p[b][k] = float(.05 + double(rnd(1000)) / 1000); q += p[b][k++]; } for (k = 0; k < 8; k++) p[b][k] = float(p[b][k] / q); }
    }
    bool aw[256]; for (int e = 0; e < 256; e++) { aw[e] = double(rnd(1000)) < 1000 * away; if (e % 32 == 0) t.away[size_t(e / 32)] = 0; t.away[size_t(e / 32)] |= uint32_t(aw[e]) << (e % 32); }
    for (int b = 0; b < B; b++) for (int k = 0; k < 8; k++) if (!aw[sel[b][k]]) dist.insert(sel[b][k]);
    std::vector<Raw> gu(256), dn(256); Raw su, sdn;
    for (int e : dist) { gu[e] = make(eg, .03); store(eg, gu[e], e); dn[e] = make(ed, .04); store(ed, dn[e], e); }
    if (router) { su = make(sg, .03); store(sg, su, 0); sdn = make(sd, .04); store(sd, sdn, 0); }
    // ---- hardware
    t.rst_n = 0; t.ch_rst_n[0] = t.ch_rst_n[1] = 0; t.start = t.xw_v = t.le_we = t.lp_we = t.or_re = 0;
    for (int i = 0; i < 100; i++) tb.tick();
    t.rst_n = 1; t.ch_rst_n[0] = t.ch_rst_n[1] = 1; for (int i = 0; i < 40; i++) tb.tick();
    for (int b = 0; b < B; b++) for (int i = 0; i < 8; i++) for (int h = 0; h < 2; h++) {
        const Act& a = xq[b][i]; t.xw_v = 1; t.xw_tok = b; t.xw_line = 2 * i + h; std::memcpy(t.xw_data.data(), a.q + 128 * h, 128); std::memcpy(&t.xw_data[32], &a.d, 4);
        int16_t s[8]; for (int k = 0; k < 8; k++) { s[k] = 0; for (int j = 0; j < 16; j++) s[k] = int16_t(s[k] + a.q[128 * h + 16 * k + j]); } std::memcpy(&t.xw_data[33], s, 16); tb.tick();
    }
    t.xw_v = 0;
    const auto bitsof = [](auto& dst, std::vector<std::pair<uint64_t, int>> f) { std::vector<uint32_t> w(sizeof(dst) / 4, 0); int b = 0; for (auto [v, n] : f) for (int i = 0; i < n; i++, b++) w[size_t(b / 32)] |= uint32_t(v >> i & 1) << (b % 32); std::memcpy(&dst, w.data(), sizeof(dst)); };
    if (!router) {
        int n = 0; for (int e : dist) {
            uint64_t mask = 0, k = 0; for (int b = 0; b < B; b++) for (int i = 0; i < 8; i++) if (sel[b][i] == e) { mask |= 1u << b; k |= uint64_t(i) << (4 * b); }
            t.le_we = 1; t.le_idx = n++; t.le_d = uint64_t(e) | mask << 8 | k << 16; tb.tick();
        }
        t.le_we = 0; t.le_n = n;
        for (int b = 0; b < B; b++) for (int k = 0; k < 8; k++) { t.lp_we = 1; t.lp_tok = b; t.lp_k = k; const float f = float(p[b][k]); std::memcpy(&t.lp_d, &f, 4); tb.tick(); }
        t.lp_we = 0;
    }
    std::vector<std::pair<uint64_t, int>> cfg = {{64, 8}, {0, 8}, {uint64_t(off), 10}, {uint64_t(Rgu), 10}, {router, 1}, {router, 1}, {(1u << B) - 1, 8}};
    for (const Mat* m : {&ed, &eg, &sd, &sg, &rt}) for (auto f : std::vector<std::pair<uint64_t, int>>{{m->words, 16}, {m->at, 25}, {m->at, 25}, {uint64_t(m->rows / rows_step(m->f)), 13}, {uint64_t(m->nb), 6}, {uint64_t(m->f), 3}}) cfg.push_back(f);
    bitsof(t.cfg, cfg);
    t.start = 1; tb.tick(); t.start = 0;
    const uint64_t c0 = tb.cyc, b0 = tb.ch[0].beats; bool fin = false; const uint64_t d0 = tb.ch[0].cyc;
    while (!fin && tb.cyc - c0 < 3000000) { tb.tick(); fin = t.done; }
    Result res{tb.cyc - c0, int(dist.size()), 8 * B, 0, 0, fin}; const uint64_t beats = tb.ch[0].beats - b0;
    res.gb = 2.0 * double(beats) * 72 / 1e9; res.util = double(beats) / double(tb.ch[0].cyc - d0);
    if (!fin) { std::printf("  FAIL: does not end\n"); return res; }
    if (int(t.n_ex) != int(dist.size())) { std::printf("  FAIL: %d distinct experts, expected %zu\n", int(t.n_ex), dist.size()); res.ok = false; }
    if (check) {
        double e2 = 0, s2 = 0, worst = 0;
        for (int b = 0; b < B; b++) {
            std::vector<double> y(size_t(2 * Rdn), 0.0);
            const auto expert = [&](const Mat& mg, const Raw& g, const Mat& md, const Raw& d, double w) {
                std::vector<double> h(512, 0.0);
                for (int r = 0; r < Rgu; r++) { const double a = mul(mg, g.c[0], r, xq[b].data()), u = mul(mg, g.c[1], r, xq[b].data()); h[size_t(off + r)] = a / (1 + std::exp(-a)) * u; }
                const auto hq = quant(h);
                for (int c = 0; c < 2; c++) for (int r = 0; r < Rdn; r++) y[size_t(c * Rdn + r)] += w * double(mul(md, d.c[c], r, hq.data()));
            };
            for (int k = 0; k < 8; k++) if (!aw[sel[b][k]]) expert(eg, gu[sel[b][k]], ed, dn[sel[b][k]], p[b][k]);
            if (router) expert(sg, su, sd, sdn, p[b][8]);
            double et = 0, st = 0;
            for (int c = 0; c < 2; c++) for (int r = 0; r < Rdn; r += 8) {
                t.or_re = 1; t.or_ch = c; t.or_tok = b; t.or_row8 = r / 8; tb.tick(); t.or_re = 0; for (int i = 0; i < 3; i++) tb.tick();
                for (int i = 0; i < 8; i++) { float f; const uint32_t w = t.or_data[i]; std::memcpy(&f, &w, 4); const double z = y[size_t(c * Rdn + r + i)]; et += (f - z) * (f - z); st += z * z; }
            }
            e2 += et; s2 += st; worst = std::max(worst, std::sqrt(et / st));
        }
        const double rel = std::sqrt(e2 / s2); if (!(worst < 3e-3)) res.ok = false;
        std::printf("  %s: relative error against doubles %.1e, worst token %.1e\n", res.ok ? "correct" : "FAIL", rel, worst);
    }
    for (auto& m : tb.m) std::free(m.p);
    return res;
}
int main(int argc, char** argv) {
    static const char* name[] = {"Q4_K", "Q8_0", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q6_K"}; const std::string mode = argc > 1 ? argv[1] : "full"; bool ok = true;
    const int kinds[3][3] = {{kIQ3XXS, kIQ3S, 24}, {kIQ4XS, kQ4K, 8}, {kIQ3S, kIQ4XS, 8}};                 // gate + up, down, layers in the UD-IQ3_XXS file
    if (mode == "full") {
        const int nk = argc > 2 ? std::atoi(argv[2]) : 3;
        for (int k = 0; k < nk; k++) for (int B : {8, 3}) {
            if (k && B == 3) continue;
            const Result r = layer(200, kinds[k][0], kinds[k][1], 1, B, true, B == 8 ? .5 : .3, 0, true);
            std::printf("  router, shared expert (Q8_0), %d experts (%s / %s) for %d tokens, 1 board: %llu cycles, DDR4 busy %.0f %%\n", r.distinct, name[kinds[k][0]], name[kinds[k][1]], B, (unsigned long long)r.cyc, 100 * r.util);
            ok &= r.ok;
        }
        for (double a : {.6, 1.0}) {
            const Result r = layer(200, kIQ3XXS, kIQ3S, 1, 8, true, .5, 0, true, a);
            std::printf("  the same with %.0f %% of the experts on a GPU: %d experts here, %llu cycles\n", 100 * a, r.distinct, (unsigned long long)r.cyc);
            ok &= r.ok;
        }
    } else {
        const int N = argc > 2 ? std::atoi(argv[2]) : 4; double total[2] = {};
        for (int v = 0; v < 2; v++) for (int k = 0; k < 3; k++) {
            const int B = v ? 4 : 8, want = v ? 26 : 45;                                                    // 70 % / 81 % of the 8 B choices are distinct
            const Result r = layer(200, kinds[k][0], kinds[k][1], N, B, false, 0, want, k == 0 || v);
            std::printf("  %d experts (%s / %s) for %d tokens, 1 of %d boards: %llu cycles, %.1f GB/s, DDR4 busy %.0f %%\n", r.distinct, name[kinds[k][0]], name[kinds[k][1]], B, N, (unsigned long long)r.cyc,
                        r.gb / (double(r.cyc) / 200e6), 100 * r.util);
            total[v] += double(r.cyc) * kinds[k][2]; ok &= r.ok;
        }
        std::printf("  all 40 layers of UD-IQ3_XXS on %d boards at 200 MHz: %.1f ms for 8 tokens (45 experts per layer), %.1f ms for 4 (26)\n", N, total[0] / 200e3, total[1] / 200e3);
    }
    std::printf(ok ? "PASS moe %s\n" : "FAIL moe %s\n", mode.c_str());
    return !ok;
}

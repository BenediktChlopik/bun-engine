// Output unit (nc_topk.sv): the K best tokens of every position. By hand: streams as the matrix unit sends them (one or two rows per cycle, any
// lanes, ties, NaN, infinities, -0, padding rows), back to back or with gaps, the reaction to `stall` 40 cycles late. With the matrix unit: an
// output matrix streams into it, wide and narrow. Every rank of every position and channel must be what a sort of all scores gives.
#include "Vnc_topk_sim.h"
#include "nc_ref.hpp"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <deque>
#include <optional>
#include <random>
using namespace nc;

static constexpr int K = 64, LATE = 40;
static uint32_t bits(float f) { uint32_t w; std::memcpy(&w, &f, 4); return w; }
static float flt(uint32_t w) { float f; std::memcpy(&f, &w, 4); return f; }

struct Cand { float y; uint32_t id; };
struct Ref {
    std::vector<Cand> c[2][8];
    void add(int ch, int pos, float y, uint32_t id) { if (y == y) c[ch][pos].push_back({y == 0 ? 0.f : y, id}); }      // NaN is never ranked
};
struct Entry { uint16_t row; bool two; uint8_t en; uint8_t tok[8]; float y[2][8]; };

int main() {
    Vnc_topk_sim u; std::mt19937_64 rng(11); auto rnd = [&](uint64_t n) { return uint32_t(rng() % n); };
    uint64_t cyc = 0; std::vector<uint8_t> ring[2]; uint32_t avail = 0; std::deque<std::pair<bool, uint32_t>> pipe;
    auto tick = [&] {
        u.clk = 0; u.eval();
        const bool rq = u.win_req[0]; const uint32_t rb = u.win_base[0];
        u.clk = 1; u.eval(); cyc++;
        pipe.push_back({rq, rb}); if (pipe.size() > 8) pipe.pop_front();
        const auto p = pipe.size() > 2 ? pipe[pipe.size() - 3] : std::pair<bool, uint32_t>{false, 0};          // the ring answers 3 cycles later
        for (int c = 0; c < 2; c++) {
            u.win_valid[c] = p.first;
            for (int k = 0; k < 4; k++) {
                uint32_t w[18]; std::memset(w, 0xEE, 72);
                const uint32_t i = p.second + uint32_t(k);
                if (p.first && int32_t(avail - i) > 0) std::memcpy(w, &ring[c][size_t(i) * 72], 72);
                for (int q = 0; q < 18; q++) u.win_data[c][18 * k + q] = w[q];
            }
        }
        u.eval();
    };
    u.rst_n = 0; u.clear = u.by_hand = u.h_v = u.rd_re = u.aw_v = u.job_v = 0; u.avail[0] = u.avail[1] = 0;
    for (int i = 0; i < 80; i++) tick();
    u.rst_n = 1; tick();

    long checked = 0; bool bad = false;
    auto new_step = [&](const uint32_t base[2], const uint32_t rows[2]) {
        for (int i = 0; u.busy; i++) { tick(); if (i > 100000) { std::printf("FAIL: busy for ever\n"); std::exit(1); } }
        u.clear = 1; tick(); u.clear = 0;
        for (int c = 0; c < 2; c++) { u.base[c] = base[c]; u.rows[c] = uint16_t(rows[c]); }
        u.eval();
    };
    auto check = [&](Ref& r, const char* what) {
        for (int i = 0; u.busy; i++) { tick(); if (i > 100000) { std::printf("FAIL: %s: busy for ever\n", what); std::exit(1); } }
        std::deque<std::array<int, 3>> asked;
        for (int c = 0; c < 2; c++) for (int t = 0; t < 8; t++) std::stable_sort(r.c[c][t].begin(), r.c[c][t].end(), [](const Cand& a, const Cand& b) { return a.y > b.y || (a.y == b.y && a.id < b.id); });
        for (int i = 0, n = 2 * 8 * K; i < n || !asked.empty(); i++) {
            u.rd_re = i < n;
            if (i < n) { u.rd_ch = i / (8 * K); u.rd_tok = i / K % 8; u.rd_rank = i % K; asked.push_back({i / (8 * K), i / K % 8, i % K}); }
            tick();
            if (u.rd_v) {
                const auto [c, t, k] = asked.front(); asked.pop_front();
                const auto& v = r.c[c][t]; const bool ok = size_t(k) < v.size();
                if (bool(u.rd_ok) != ok || (ok && (u.rd_score != bits(v[size_t(k)].y) || u.rd_id != v[size_t(k)].id))) {
                    if (!bad) std::printf("FAIL: %s: channel %d position %d rank %d: %d %.9g id %u, expected %d %.9g id %u (%zu candidates)\n", what, c, t, k, int(u.rd_ok), flt(u.rd_score), unsigned(u.rd_id),
                                          int(ok), ok ? v[size_t(k)].y : 0.f, ok ? v[size_t(k)].id : 0u, v.size());
                    bad = true;
                }
                checked++;
            }
            if (i > n + 100) { std::printf("FAIL: %s: readout does not answer\n", what); std::exit(1); }
        }
        u.rd_re = 0;
    };

    // ---- 1. streams by hand -------------------------------------------------------------------------------------------------------
    u.by_hand = 1; long by_hand = 0;
    for (int step = 0; step < 60 && !bad; step++) {
        const bool two = rnd(3) == 0; const int few = rnd(4) == 0;
        uint32_t base[2] = {rnd(200000), rnd(200000)}, rows[2] = {1 + rnd(few ? 70u : 400u), 1 + rnd(few ? 70u : 400u)};
        const uint32_t R = (std::max(rows[0], rows[1]) + 7) / 8 * 8 + 8 * rnd(2);
        const uint8_t act = uint8_t(rnd(3) ? 255 : rng() | 1); const int levels = 1 + int(rnd(3));
        const auto score = [&]() -> float {
            const uint32_t k = rnd(100);
            if (k < 2) return flt(0x7fc00000u | rnd(1000));             // NaN
            if (k < 3) return flt(0x7f800000u);                          // +inf
            if (k < 4) return flt(0xff800000u);                          // -inf
            if (k < 6) return -0.f;
            if (levels == 1) return float(int(rnd(5)) - 2);              // many ties
            if (levels == 2) return float(int(rnd(2000)) - 1000) / 64.f;
            float f = flt(uint32_t(rng())); return f == f ? f : 1.f;    // any bit pattern
        };
        std::deque<Entry> q; Ref r;
        const int passes = two ? 2 : 1; const uint32_t sel = rnd(16);
        for (int pass = 0; pass < passes; pass++) for (uint32_t row = 0; row < R; row += two ? 2 : 1) {
            Entry e{}; e.row = uint16_t(row); e.two = two;
            for (int l = 0; l < 8; l++) {
                const int p = l & 3, s = (sel >> p & 1) ^ pass;
                e.tok[l] = uint8_t(two ? 4 * s + p : l);
                if (act >> e.tok[l] & 1) e.en |= uint8_t(1 << l);
                for (int c = 0; c < 2; c++) e.y[c][l] = score();
                const uint32_t rl = row + (two && l >= 4);
                if (act >> e.tok[l] & 1) for (int c = 0; c < 2; c++) if (rl < rows[c]) r.add(c, e.tok[l], e.y[c][l], base[c] + rl);
            }
            q.push_back(e);
        }
        new_step(base, rows);
        const uint32_t pace = rnd(3) ? 100 : 5 + rnd(60);             // back to back, or with gaps
        std::deque<std::optional<Entry>> flight(LATE);
        for (int i = 0; !q.empty() || std::any_of(flight.begin(), flight.end(), [](const auto& x) { return x.has_value(); }); i++) {
            if (!q.empty() && !u.stall && rnd(100) < pace) { flight.push_back(q.front()); q.pop_front(); } else flight.push_back(std::nullopt);
            const auto e = flight.front(); flight.pop_front();
            u.h_v = e.has_value();
            if (e) {
                u.h_row = e->row; u.h_two = e->two; u.h_en = e->en; u.h_tok = 0;
                for (int l = 0; l < 8; l++) { u.h_tok |= uint32_t(e->tok[l]) << 3 * l; for (int c = 0; c < 2; c++) u.h_y[c][l] = bits(e->y[c][l]); }
            }
            tick();
            if (i > 200000) { std::printf("FAIL: hangs in step %d\n", step); return 1; }
        }
        u.h_v = 0; u.eval();
        check(r, "by hand"); by_hand++;
    }

    // ---- 2. behind the matrix unit -------------------------------------------------------------------------------------------------
    u.by_hand = 0;
    std::vector<Act> act[8]; for (auto& a : act) a.assign(8, Act{});
    for (int t = 0; t < 8; t++) for (int b = 0; b < 8; b++) {
        Act& a = act[t][b];
        a.d = std::ldexp(1.f + float(rnd(1 << 23)) / float(1 << 23), int(rnd(12)) - 10); for (auto& q : a.q) q = int8_t(int(rnd(255)) - 127);
        for (int h = 0; h < 2; h++) {
            u.aw_v = 1; u.aw_tok = t; u.aw_line = 2 * b + h;
            std::memcpy(u.aw_data.data(), a.q + 128 * h, 128); std::memcpy(&u.aw_data[32], &a.d, 4);
            int16_t s[8]; for (int k = 0; k < 8; k++) { s[k] = 0; for (int j = 0; j < 16; j++) s[k] = int16_t(s[k] + a.q[128 * h + 16 * k + j]); }
            std::memcpy(&u.aw_data[33], s, 16); tick();
        }
    }
    u.aw_v = 0;
    struct Run { int f, nb, R, x2; };
    char lines[1024] = {}; int at = 0;
    for (const Run run : {Run{kIQ3XXS, 8, 512, 0}, Run{kQ8, 8, 256, 0}, Run{kIQ3XXS, 8, 512, 1}, Run{kIQ3XXS, 1, 512, 0}, Run{kQ8, 2, 256, 0}}) {
        if (bad) break;
        const uint32_t sel = rnd(16); uint32_t en = 255;
        if (run.x2) for (int p = 0; p < 4; p++) en &= ~(1u << (sel >> p & 1 ? p : p + 4));
        const uint32_t base[2] = {0, 124160}, rows[2] = {uint32_t(run.R) - 3, uint32_t(run.R)};
        std::vector<uint8_t> raw[2]; const uint32_t start = uint32_t(ring[0].size() / 72);
        Ref r;
        for (int c = 0; c < 2; c++) {
            raw[c].resize(size_t(run.R) * run.nb * ggml_bytes(run.f)); for (auto& x : raw[c]) x = uint8_t(rng());
            for (size_t i = 0; i < size_t(run.R) * run.nb; i++) {            // small scales: finite results
                uint8_t* x = &raw[c][i * ggml_bytes(run.f)];
                if (run.f == kQ8) for (int s = 0; s < 8; s++) { const uint16_t d = uint16_t(rnd(0x1c00)); std::memcpy(x + 34 * s, &d, 2); }
                else { const uint16_t d = uint16_t(0x0400 + rnd(0x3000)) | uint16_t(rnd(2) << 15); std::memcpy(x, &d, 2); }
            }
            const auto w = pack_ggml(run.f, raw[c].data(), run.R, run.nb);
            ring[c].insert(ring[c].end(), w.begin(), w.end());
            for (int t = 0; t < 8; t++) if (en >> t & 1) for (uint32_t i = 0; i < rows[c]; i++)
                r.add(c, t, row_ggml(run.f, &raw[c][size_t(i) * run.nb * ggml_bytes(run.f)], run.nb, act[t].data()), base[c] + i);
        }
        const uint32_t end = uint32_t(ring[0].size() / 72);
        new_step(base, rows);
        uint64_t w[4] = {}; int b = 0;                                                                   // job_t, from the last field to the first
        const auto f = [&](uint64_t v, int k) { for (int i = 0; i < k; i++, b++) w[b / 64] |= (v >> i & 1) << (b % 64); };
        f(7, 10); f(0, 9); for (int t = 0; t < 8; t++) f(0, 8); f(0, 1); f(1, 1); f(0, 1); f(0, 8); f(en, 8); f(sel, 4); f(uint64_t(run.R / rows_step(run.f)), 13); f(uint64_t(run.nb), 6); f(uint64_t(run.x2), 1); f(uint64_t(run.f), 3);
        std::memcpy(u.job.data(), w, sizeof(u.job));
        u.job_v = 1; u.eval();
        for (int i = 0; !u.job_r; i++) { tick(); if (i > 1000) { std::printf("FAIL: job not taken\n"); return 1; } }
        avail = std::min(end, start + 2048); u.avail[0] = u.avail[1] = avail; tick(); u.job_v = 0;
        const uint64_t c0 = cyc; uint64_t matrix = 0;
        for (int i = 0; !u.idle || u.busy; i++) {
            avail = std::min(end, uint32_t(u.rel[0]) + 2048); u.avail[0] = u.avail[1] = avail; tick();
            if (u.idle && !matrix) matrix = cyc - c0;
            if (i > 200000) { std::printf("FAIL: the matrix job hangs\n"); return 1; }
        }
        if (!matrix) matrix = cyc - c0;
        at += std::snprintf(lines + at, sizeof(lines) - size_t(at), "  %s K %4d, 2 x %d rows%s: matrix %llu cycles, ranked after %llu\n", run.f == kQ8 ? "Q8_0   " : "IQ3_XXS", 256 * run.nb, run.R,
                            run.x2 ? ", x2" : "", static_cast<unsigned long long>(matrix), static_cast<unsigned long long>(cyc - c0));
        check(r, run.nb >= 8 ? "matrix" : "matrix, narrow rows");
    }
    if (bad) return 1;
    std::printf("PASS topk: %ld streams by hand and 5 output matrices, %ld ranks match a full sort\n%s", by_hand, checked, lines);
    return 0;
}

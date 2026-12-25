// The way of one board of N through the layers of the model, without the experts (tb_moe does those): the real matrix unit, the real unit for the linear attention and
// the DDR4 that they share. How much of the DDR4 speed is left when a matrix has to wait for the one before it, for the exchange between the boards and for norms?
//   tb_chain [boards 1-4] [1: linear attention only after its matrix, 0 (default): alongside]
// Weights and states are not checked here (tb_mvu and tb_gdnmem do that). The waiting times of units that are not in this test come from their own tests:
// exchange 829 cycles for 4 KiB on 4 boards (tb_xchg), 16 values per cycle in the hyper-connections and the quantizer. 8 tokens, file quality of UD-IQ3_XXS.
// Not in here: the sparse attention itself (no unit yet), the output matrix, the experts.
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
using namespace nc;

enum Split { ROWS, COLS };                                                          // how the boards share a matrix
struct M { const char* name; int f, cols, rows; Split s; double gap; bool gdn = false; };      // gap: cycles from the last result of the matrix before it to its start; gdn: waits for the linear attention

int main(int argc, char** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 4; const bool after = argc > 2 && std::atoi(argv[2]); const int B = 8; const double mhz = 200;
    Vnc_gdn_sys t; std::mt19937_64 rng(1); const auto rnd = [&](uint64_t n) { return rng() % n; };
    const auto xchg = [&](double bytes) { return N == 1 ? 0.0 : 260 + bytes / N * (N - 1) / 32 * 1.5; };                 // bytes of the whole vector, all tokens
    const double part = 2048.0 / N, quant = 570, norm = part * B / 4 + 58 + 512, post = part * B / 4, sums = xchg(16 * B * N) + 40, silu = 256 * B / 16 + 190;
    const std::vector<M> head = {{"hc_attn_down", kQ8, 8192, 260, COLS, post + sums + norm}, {"hc_attn_up", kQ8, 256, 8192, ROWS, xchg(260 * B * 4 * N) + silu}};
    const std::vector<M> gdn = {{"attn_qkv_gate", kQ6K, 2048, 12288, ROWS, 60 + xchg(2048 * B * 2) + quant}, {"ssm_out", kQ8, 4096, 2048, ROWS, xchg(4096 * B * 2) + quant, true}};
    const std::vector<M> att = {{"attn_q, k, v, index", kQ8, 2048, 8192 + 1024 + 640, ROWS, 60 + xchg(2048 * B * 2) + quant}, {"attn_output", kQ8, 4096, 2048, ROWS, xchg(4096 * B * 2) + quant}};
    const std::vector<M> tail = {{"hc_ffn_down", kQ8, 8192, 260, COLS, 60 + sums + norm}, {"hc_ffn_up", kQ8, 256, 8192, ROWS, xchg(260 * B * 4 * N) + silu},
                                 {"router, shared gate + up", kQ8, 2048, 264 + 1024, ROWS, 60 + xchg(2048 * B * 2) + quant}, {"shared down", kQ8, 512, 2048, ROWS, 800}};
    // a warm-up layer, then the pattern of the model: 3 x linear, 1 x sparse attention, twice
    std::vector<M> list; std::vector<size_t> layer; const auto add = [&](const std::vector<M>& v) { list.insert(list.end(), v.begin(), v.end()); };
    for (int l = 0; l < 9; l++) { layer.push_back(list.size()); add(head); add(l && l % 4 == 0 ? att : gdn); add(tail); }
    layer.push_back(list.size());

    struct Ch { std::deque<std::pair<uint64_t, uint32_t>> q; uint64_t cyc = 0, block = 0; bool wr = false; } ch[2]; double tc = 0, td = 0; const double pc = 1e6 / mhz; uint64_t cyc = 0;
    const auto ddr = [&] {                                                            // refresh, random gaps, 10 lost cycles whenever the direction changes
        t.ch_clk[0] = t.ch_clk[1] = 0; t.eval();
        for (int c = 0; c < 2; c++) {
            Ch& k = ch[c];
            if (t.ch_ready[c] && t.ch_read[c]) { k.q.push_back({k.cyc + 24 + rnd(8), t.ch_addr[c]}); k.wr = false; } else if (t.ch_ready[c] && t.ch_write[c]) k.wr = true;
            k.cyc++;
        }
        t.ch_clk[0] = t.ch_clk[1] = 1; t.eval();
        for (int c = 0; c < 2; c++) {
            Ch& k = ch[c]; const bool rf = k.cyc % 2080 < 93, v = !k.q.empty() && k.q.front().first <= k.cyc && !rf;
            if (v) k.q.pop_front();
            t.ch_rvalid[c] = v;
            if ((t.ch_write[c] && !k.wr) || (t.ch_read[c] && k.wr)) { if (!k.block) k.block = k.cyc + 10; } else k.block = 0;
            t.ch_ready[c] = !rf && rnd(100) != 0 && (!k.block || k.cyc >= k.block);
        }
        t.eval();
    };
    std::vector<uint64_t> end(list.size(), 0), rows_at; size_t pushed = 0, started = 0, done = 0; uint32_t addr = 1 << 20;
    // linear attention: 32 heads, this board does every N-th; a head may start 300 cycles after its last row of k, q, v (norm, loading)
    const int heads = (32 + N - 1) / N; int asked = 0, ran = 0, fin = 0, need = 0; uint64_t gdn_end = 0; std::deque<uint64_t> avail; int cur_rows = 0; bool whole = false;
    const auto tick = [&] {
        while (td <= tc) { ddr(); td += 1e6 / 266.6667; }
        t.clk = 0; t.eval(); t.clk = 1; t.eval(); tc += pc; cyc++;
        if (t.st_v && list[size_t(t.st_tag)].f == kQ6K) {                                  // rows of both channels
            cur_rows = (int(t.st_row) + 1) * 2;
            while (need < heads && cur_rows >= (need % heads + 1) * 384) { need++; avail.push_back(cyc + 300); }
        }
        if (t.jd_v) { end[done] = cyc; if (list[done].f == kQ6K) { while (need < heads) { need++; avail.push_back(cyc + 300); } whole = true; } done++; }
        if (t.done) { fin++; if (fin == heads) gdn_end = cyc; }
    };
    t.rst_n = t.ch_rst_n[0] = t.ch_rst_n[1] = 0; t.jv = t.ld_v = t.want = t.start = t.fence_ok = t.aw_v = 0; for (int i = 0; i < 100; i++) tick();
    t.rst_n = t.ch_rst_n[0] = t.ch_rst_n[1] = 1; for (int i = 0; i < 40; i++) tick();
    std::vector<double> words(layer.size(), 0), gaps(layer.size(), 0); size_t li = 0;
    int first_ask = heads;                                                             // the states of the first layer
    while (done < list.size() && cyc < 6000000) {
        t.jv = 0;
        if (pushed < list.size() && t.jr) {
            const M& m = list[pushed]; const int step = rows_step(m.f) * 2, local = m.s == COLS ? m.rows : m.gdn || m.f != kQ6K ? (m.rows + N - 1) / N : heads * 384, cols = m.s == COLS ? 8192 / N : m.cols;
            const int r = (local + step - 1) / step * step / 2, nb = (cols + 255) / 256; const uint32_t w = uint32_t(nc_words(m.f, size_t(r), size_t(nb)));
            uint64_t j[4] = {}; int b = 0; const auto f = [&](uint64_t v, int k) { for (int i = 0; i < k; i++, b++) j[b / 64] |= (v >> i & 1) << (b % 64); };
            f(pushed, 10); f(0, 9); f(0, 64); f(1, 1); f(1, 1); f(0, 1); f(0, 8); f(255, 8); f(0, 4); f(uint64_t(r / rows_step(m.f)), 13); f(uint64_t(nb), 6); f(0, 1); f(uint64_t(m.f), 3);
            std::memcpy(t.job.data(), j, sizeof(t.job)); t.jv = 1; t.addr[0] = t.addr[1] = addr; t.words = w; addr += w; if (addr > (1u << 24)) addr = 1 << 20;
            while (li + 1 < layer.size() && pushed >= layer[li + 1]) li++;
            words[li] += w; gaps[li] += m.gap + (m.gdn ? 2491 + 300 : 0); pushed++;
        }
        // states: asked for as soon as the matrix before the linear attention runs
        t.want = 0; const bool in_gdn = started > 0 && started < list.size() + 1 && list[started - 1].f == kQ6K;
        if (first_ask == heads && in_gdn && asked == 0) first_ask = 0;
        if (in_gdn && asked < heads) { t.want_addr[0] = t.want_addr[1] = 4096 + 512 * uint32_t(asked); t.want = 1; t.eval(); if (t.want_r) asked++; }
        t.start = 0;
        if (!t.busy && (!after || whole) && !avail.empty() && cyc >= avail.front() && ran < asked && !t.done) { t.start = 1; t.start_bank = ran & 1; t.start_m = 0; ran++; avail.pop_front(); }
        // the matrix at the head of the queue: may it start?
        bool ok = started == 0;
        if (started && started < list.size() && done >= started) { const M& m = list[started]; ok = m.gdn ? fin == heads && double(cyc) >= double(std::max(gdn_end, end[started - 1])) + m.gap : double(cyc) >= double(end[started - 1]) + m.gap; }
        t.fence_ok = ok; t.eval();
        const bool go = t.head_v && ok && done >= started;
        if (go) { if (list[started].gdn) { asked = ran = fin = need = 0; cur_rows = 0; whole = false; } started++; }             // with .fence it starts only when the unit is idle, so it does now
        tick();
    }
    if (done != list.size()) { std::printf("FAIL chain: %zu of %zu matrices, %d of %d heads\n", done, list.size(), fin, heads); return 1; }
    const auto span = [&](size_t a, size_t b) { return double(end[layer[b] - 1] - end[layer[a] - 1]); };
    const auto ideal = [&](size_t a, size_t b, bool states) { double w = 0; for (size_t l = a; l < b; l++) w += words[l] + (states && l % 4 ? 2.0 * 512 * heads : 0); return w * 144 / 36.3e9 * mhz * 1e6; };
    double g = 0; for (size_t l = 1; l < 9; l++) g += gaps[l]; g /= 8;
    const double c4 = span(1, 9) / 2, i4 = ideal(1, 9, true) / 2;
    std::printf("  %d board%s, linear attention %s its matrix: layer %6.0f cycles (sparse attention: %6.0f), DDR4 alone %6.0f; %.0f cycles of waiting per layer, %.0f %% of them hidden\n", N, N > 1 ? "s" : "", after ? "after" : "alongside",
                (span(1, 4) + span(5, 8)) / 6, (span(4, 5) + span(8, 9)) / 2, i4 / 4, g, 100 * (1 - (c4 - i4) / 4 / g));
    std::printf("  %d board%s: 40 layers without experts, sparse attention and output matrix: %.2f ms for 8 tokens (DDR4 alone %.2f)\nPASS chain\n", N, N > 1 ? "s" : "", c4 * 10 / (mhz * 1e3), i4 * 10 / (mhz * 1e3));
    return 0;
}

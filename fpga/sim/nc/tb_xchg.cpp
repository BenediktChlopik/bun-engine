// Up to 4 exchange units behind a model of PCIe: DMA engines, a switch with random delays, packets that overtake each other, split beats.
// Boards start, stall and release at random times. Every value that arrives is checked. tb_xchg N [dead]
#include "Vnc_xchg_sim.h"
#include "verilated.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

struct Packet { uint64_t at; uint32_t addr; uint32_t n; uint32_t d[8][8]; };
struct Desc { uint64_t src, dst; uint32_t beats; };
struct Board {
    int st = 0; uint64_t round = 0, wait = 0, t0 = 0; int len[4] = {}; int tx = 0;
    int cs = 0, ca = 0; std::deque<std::pair<int, int>> chk;       // reads in flight
    std::deque<Desc> q; uint32_t rd = 0, wr = 0; int open = 0; Packet p{}; uint64_t link = 0;   // DMA engine
    std::vector<Packet> in; int beat = 0, half = 0; int cur = -1;
};
static uint32_t val(uint64_t r, int s, int b, int w) { uint64_t x = r * 0x9E3779B97F4A7C15ull ^ uint64_t(s * 131071 + b * 8 + w) * 0xD6E8FEB86659FD93ull; x ^= x >> 29; return uint32_t(x * 0xBF58476D1CE4E5B9ull >> 32); }

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 4;
    const bool dead = argc > 2;                                    // board 1 stops after 50 rounds
    const uint64_t rounds = dead ? 60 : 3000, timed = dead ? 0 : 1000;     // the last 1000: 4 KiB per board, no pauses, to measure
    Vnc_xchg_sim u;
    std::mt19937_64 rng(n);
    std::vector<Board> bd(4);
    auto lens = [&](uint64_t r, int s) { if (s >= n) return 0; if (r >= rounds) return 128; const uint32_t h = val(r, s, 999, 0); return h % 11 == 0 ? 0 : h % 7 == 0 ? 512 : int(1 + h / 77 % 200); };
    uint64_t cyc = 0, sum = 0, cnt = 0, worst = 0, checked = 0;
    u.rst_n = 0; u.boards = n; u.clk = 0;
    for (int i = 0; i < 4; i++) { u.start[i] = u.release_i[i] = u.tx_v[i] = u.dsc_r[i] = u.m_rd[i] = u.w_we[i] = 0; }
    for (int i = 0; i < 8; i++) { u.clk = 0; u.eval(); u.clk = 1; u.eval(); }
    u.rst_n = 1;
    const uint64_t total = rounds + timed;
    for (;; cyc++) {
        bool all = true;
        u.clk = 0;
        for (int i = 0; i < n; i++) {
            Board& b = bd[i];
            const bool fast = b.round >= rounds;
            u.start[i] = u.release_i[i] = u.tx_v[i] = u.w_we[i] = 0;
            if (b.round < total) all = false;
            // ---- the core of board i
            if (b.st == 0 && b.round < total && !(dead && i == 1 && b.round == 50) && cyc >= b.wait) {
                for (int s = 0; s < 4; s++) u.len[i][s] = b.len[s] = lens(b.round, s);
                u.start[i] = 1; b.st = 1; b.tx = 0; b.t0 = cyc;
            } else if (b.st == 1) {
                u.tx_v[i] = b.tx < b.len[i] && (fast || rng() % 4);
                for (int w = 0; w < 8; w++) u.tx_d[i][w] = val(b.round, i, b.tx, w);
                if (u.ready[i]) { b.st = 2; b.cs = b.ca = 0; if (fast) { sum += cyc - b.t0; cnt++; worst = std::max(worst, cyc - b.t0); } b.wait = fast ? cyc : cyc + rng() % 100; }
            }
            if (b.st == 2) {
                while (b.cs < 4 && b.ca >= b.len[b.cs]) { b.cs++; b.ca = 0; }
                if (b.cs < 4) { u.rd_src[i] = b.cs; u.rd_a[i] = b.ca; b.chk.push_back({b.cs, b.ca}); b.ca++; }
                else if (b.chk.empty() && cyc >= b.wait) { u.release_i[i] = 1; b.st = 3; }
                else b.chk.push_back({-1, 0});
                if (b.cs >= 4 && !b.chk.empty() && b.chk.size() >= 1 && b.chk.back().first == -1) { bool any = false; for (auto& c : b.chk) any |= c.first >= 0; if (!any) b.chk.clear(); }
            } else if (b.st == 3) { b.round++; b.st = 0; b.wait = fast ? cyc : cyc + (rng() % 5 ? 0 : rng() % 600); }
            // ---- DMA engine: one descriptor after the other, bursts of 256 bytes, one beat per cycle on the link
            u.dsc_r[i] = rng() % 3 != 0;
            u.m_rd[i] = 0;
            if (!b.q.empty() && b.open == 0 && b.rd < b.q.front().beats) {
                const int k = std::min<uint32_t>(8, b.q.front().beats - b.rd);
                u.m_rd[i] = 1; u.m_n[i] = k; u.m_a[i] = ((b.q.front().src - 0x100000) >> 5) + b.rd;
            }
            // ---- packets that have arrived at board i, in any order; a beat may come in two halves
            if (b.cur < 0) for (int tries = 0; tries < 4 && !b.in.empty(); tries++) { const int c = int(rng() % b.in.size()); if (b.in[c].at <= cyc) { b.cur = c; b.beat = 0; b.half = rng() % 8 == 0; break; } }
            if (b.cur >= 0 && (fast || rng() % 8)) {
                Packet& p = b.in[b.cur];
                u.w_we[i] = 1; u.w_a[i] = p.addr + b.beat;
                u.w_be[i] = b.half == 0 ? 0xFFFFFFFFu : b.half == 1 ? 0x00000FFFu : 0xFFFFF000u;
                for (int w = 0; w < 8; w++) u.w_d[i][w] = b.half == 1 && w >= 3 ? 0xDEADBEEF : b.half == 2 && w < 3 ? 0xDEADBEEF : p.d[b.beat][w];
                if (b.half == 1) b.half = 2;
                else { if (b.half == 2) b.half = 0; if (++b.beat == int(p.n)) { b.in.erase(b.in.begin() + b.cur); b.cur = -1; } }
            }
        }
        if (all) break;
        u.eval();
        // what the clock edge takes
        struct Take { bool dsc, rd, tx; } tk[4];
        for (int i = 0; i < n; i++) {
            tk[i] = {bool(u.dsc_v[i] && u.dsc_r[i]), bool(u.m_rd[i] && !u.m_wait[i]), bool(u.tx_v[i] && u.tx_r[i])};
            if (tk[i].dsc) bd[i].q.push_back({u.dsc_src[i], u.dsc_dst[i], u.dsc_dw[i] / 8});
            if (tk[i].tx) bd[i].tx++;
        }
        u.clk = 1; u.eval();
        for (int i = 0; i < n; i++) {
            Board& b = bd[i];
            if (tk[i].rd) { b.open = u.m_n[i]; b.p.n = b.open; b.p.addr = uint32_t(b.q.front().dst & 0x1FFFF) / 32 + b.rd; b.rd += b.open; }
            if (u.m_v[i]) {
                for (int w = 0; w < 8; w++) b.p.d[b.p.n - b.open][w] = u.m_d[i][w];
                if (--b.open == 0) {
                    const int to = int((b.q.front().dst - 0x4000000000ull) >> 24);
                    if (to == i || to < 0 || to >= n) { std::printf("FAIL: board %d writes to board %d\n", i, to); return 1; }
                    b.link = std::max(b.link, cyc) + b.p.n;
                    b.p.at = b.link + 100 + rng() % 100;                   // 0.5 - 1 us through the switch at 200 MHz
                    bd[to].in.push_back(b.p);
                    if (b.rd == b.q.front().beats) { b.q.pop_front(); b.rd = 0; }
                }
            }
            if (b.st == 2 && b.chk.size() >= 2) {                          // two cycles after the address
                const auto c = b.chk.front(); b.chk.pop_front();
                if (c.first >= 0) for (int w = 0; w < 8; w++) {
                    checked++;
                    if (u.rd_d[i][w] != val(b.round, c.first, c.second, w)) { std::printf("FAIL: round %llu board %d: wrong value from board %d, beat %d\n", (unsigned long long)b.round, i, c.first, c.second); return 1; }
                }
            }
            if (u.timeout[i]) {
                if (dead && bd[1].round == 50) { std::printf("PASS xchg: a stopped board is reported by the others (timeout)\n"); return 0; }
                std::printf("FAIL: timeout, board %d round %llu\n", i, (unsigned long long)b.round); return 1;
            }
        }
        if (cyc > 40000000) { std::printf("FAIL: hangs\n"); return 1; }
    }
    if (dead) { std::printf("FAIL: the stopped board went unnoticed\n"); return 1; }
    std::printf("PASS xchg: %d board%s, %llu rounds, %llu values; 4 KiB per board: %.0f cycles on average, %llu at most (1 us of random delay in the switch = 200 cycles)\n", n, n > 1 ? "s" : "",
                (unsigned long long)total, (unsigned long long)checked, double(sum) / cnt, (unsigned long long)worst);
    return 0;
}

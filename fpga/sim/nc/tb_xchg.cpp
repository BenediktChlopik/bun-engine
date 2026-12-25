// Up to 4 exchange units behind a model of PCIe: DMA engines, a switch with random delays, packets that overtake each other, split beats.
// Boards start, stall and release at random times. Every value that arrives is checked.
// GPUs: they see host memory only (writes of one board arrive there in order), wait for the flags of all boards, check the data, answer in shuffled pieces.
//   tb_xchg N [dead | number of GPUs 1-2]
#include "Vnc_xchg_sim.h"
#include "verilated.h"

#include <algorithm>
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
    int ga = 0; std::deque<int> gchk; uint64_t host[2] = {};         // mailbox reads; last arrival in host memory per GPU
};
struct Gpu { uint64_t k = 0, r = 0, at = 0; int st = 0; std::vector<uint32_t> mem = std::vector<uint32_t>(4 * 1025 * 8, 0); std::deque<Packet> in[4]; };
static uint32_t val(uint64_t r, int s, int b, int w) { uint64_t x = r * 0x9E3779B97F4A7C15ull ^ uint64_t(s * 131071 + b * 8 + w) * 0xD6E8FEB86659FD93ull; x ^= x >> 29; return uint32_t(x * 0xBF58476D1CE4E5B9ull >> 32); }

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 4;
    const bool dead = argc > 2 && !std::strcmp(argv[2], "dead");      // board 1 stops after 50 rounds
    const int gpus = argc > 2 && !dead ? std::atoi(argv[2]) : 0;
    const uint64_t rounds = dead ? 60 : 3000, timed = dead ? 0 : 1000;     // the last 1000: 4 KiB per board, no pauses, to measure
    Vnc_xchg_sim u;
    std::mt19937_64 rng(n);
    std::vector<Board> bd(4);
    auto lens = [&](uint64_t r, int s) { if (s >= n) return 0; if (r >= rounds) return 128; const uint32_t h = val(r, s, 999, 0); return h % 11 == 0 ? 0 : h % 7 == 0 ? 512 : int(1 + h / 77 % 200); };
    // rounds that also go to the GPUs, and the length of the answers; in the timed part all of them: 4 KiB per board there, 16 KiB per board back
    const auto togpu = [&](uint64_t r) { return gpus && (r >= rounds || val(r, 77, 1, 0) % 4 == 0); };
    const auto glen = [&](uint64_t r) { return r >= rounds ? 512 : val(r, 77, 2, 0) % 9 == 0 ? 0 : val(r, 77, 2, 0) % 7 == 0 ? 1024 : int(1 + val(r, 77, 3, 0) % 600); };
    std::vector<Gpu> gp(2); uint64_t gsum = 0, gcnt = 0, ganswers = 0;
    uint64_t cyc = 0, sum = 0, cnt = 0, worst = 0, checked = 0;
    u.rst_n = 0; u.boards = n; u.clk = 0;
    for (int i = 0; i < 4; i++) { u.start[i] = u.release_i[i] = u.tx_v[i] = u.dsc_r[i] = u.m_rd[i] = u.w_we[i] = u.g_release[i] = 0; u.to_gpu[i] = 0; u.g_len[i] = 0; }
    for (int i = 0; i < 8; i++) { u.clk = 0; u.eval(); u.clk = 1; u.eval(); }
    u.rst_n = 1;
    const uint64_t total = rounds + timed;
    for (;; cyc++) {
        bool all = true;
        u.clk = 0;
        for (int i = 0; i < n; i++) {
            Board& b = bd[i];
            const bool fast = b.round >= rounds;
            u.start[i] = u.release_i[i] = u.tx_v[i] = u.w_we[i] = u.g_release[i] = 0; u.to_gpu[i] = 0;
            if (b.round < total) all = false;
            // ---- the core of board i
            if (b.st == 0 && b.round < total && !(dead && i == 1 && b.round == 50) && cyc >= b.wait) {
                for (int s = 0; s < 4; s++) u.len[i][s] = b.len[s] = lens(b.round, s);
                u.start[i] = 1; b.st = 1; b.tx = 0; b.t0 = cyc; if (togpu(b.round)) { u.to_gpu[i] = (1 << gpus) - 1; u.g_len[i] = glen(b.round); }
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
            } else if (b.st == 3) {
                if (togpu(b.round)) { b.st = 4; b.ga = 0; } else b.st = 6;
            } else if (b.st == 4) {                                        // the answers of the GPUs
                if (int(u.g_ready[i]) == (1 << gpus) - 1) {
                    for (const Packet& p : b.in) if (p.addr >= 4096) { std::printf("FAIL: board %d takes an answer that is not complete\n", i); return 1; }
                    b.st = 5; if (fast) { gsum += cyc - b.t0; gcnt++; } }
            } else if (b.st == 5) {
                if (b.ga < glen(b.round)) { u.g_a[i] = b.ga; b.gchk.push_back(b.ga++); }
                else if (b.gchk.empty()) { u.g_release[i] = 1; b.st = 6; }
                else b.gchk.push_back(-1);
                if (!b.gchk.empty() && b.gchk.front() == -1) b.gchk.clear();
            }
            if (b.st == 6) { b.round++; b.st = 0; b.wait = fast ? cyc + 1 : cyc + 1 + (rng() % 5 ? 0 : rng() % 600); }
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
                    const uint64_t dst = b.q.front().dst; const int to = dst >> 36 == 5 ? 100 + int(dst >> 24 & 15) : int((dst - 0x4000000000ull) >> 24);
                    if (to < 100 && (to == i || to < 0 || to >= n)) { std::printf("FAIL: board %d writes to board %d\n", i, to); return 1; }
                    b.link = std::max(b.link, cyc) + b.p.n;
                    b.p.at = b.link + 100 + rng() % 100;                   // 0.5 - 1 us through the switch at 200 MHz
                    if (to >= 100) {                                        // host memory: in order
                        if (int(dst >> 20 & 15) != i || to - 100 >= gpus) { std::printf("FAIL: board %d writes to a wrong buffer\n", i); return 1; }
                        b.p.addr = uint32_t(dst & 0xFFFFF) / 32 + b.rd - b.p.n; b.p.at = b.host[to - 100] = std::max(b.host[to - 100], b.p.at); gp[size_t(to - 100)].in[i].push_back(b.p);
                    } else bd[to].in.push_back(b.p);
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
        for (int h = 0; h < gpus; h++) {
            Gpu& g = gp[size_t(h)];
            for (int s = 0; s < n; s++) while (!g.in[s].empty() && g.in[s].front().at <= cyc) { const Packet& p = g.in[s].front(); for (uint32_t b = 0; b < p.n; b++) std::memcpy(&g.mem[(size_t(s) * 1025 + p.addr + b) * 8], p.d[b], 32); g.in[s].pop_front(); }
            if (g.st == 0) { while (g.r < total && !togpu(g.r)) g.r++; if (g.r < total) g.st = 1; }
            else if (g.st == 1 && cyc % 200 == uint64_t(h) * 60) {          // one look per us
                bool here = true; for (int s = 0; s < n; s++) for (int w = 0; w < 8; w++) here &= g.mem[(size_t(s) * 1025 + 1024) * 8 + w] == g.k + 1;
                if (here) {
                    for (int s = 0; s < n; s++) for (int b = 0; b < lens(g.r, s); b++) for (int w = 0; w < 8; w++) if (g.mem[(size_t(s) * 1025 + b) * 8 + w] != val(g.r, s, b, w)) { std::printf("FAIL: GPU %d, round %llu: wrong value from board %d\n", h, (unsigned long long)g.r, s); return 1; }
                    g.st = 2; g.at = cyc + (g.r >= rounds ? 0 : rng() % 3000);
                }
            } else if (g.st == 2 && cyc >= g.at) {
                for (int i = 0; i < n; i++) {
                    std::vector<Packet> out; for (int b = 0; b < std::max(1, glen(g.r));) { Packet p{}; p.n = uint32_t(std::min<int>(g.r >= rounds ? 2 : 1 + int(rng() % 2), std::max(1, glen(g.r)) - b)); p.addr = 4096 + 1024 * h + b; for (uint32_t x = 0; x < p.n; x++) for (int w = 0; w < 8; w++) p.d[x][w] = val(g.r, 200 + 4 * h + i, b + int(x), w); b += int(p.n); out.push_back(p); }
                    std::shuffle(out.begin(), out.end(), rng); uint64_t l = cyc; for (auto& p : out) { l += p.n; p.at = l + 100 + rng() % 100; bd[size_t(i)].in.push_back(p); }
                }
                g.k++; g.r++; g.st = 0; ganswers++;
            }
        }
        for (int i = 0; i < n; i++) {                                       // mailbox data, two cycles after the address
            Board& b = bd[i];
            if (b.st == 5 && b.gchk.size() >= 2) {
                const int a = b.gchk.front(); b.gchk.pop_front();
                if (a >= 0) for (int h = 0; h < gpus; h++) for (int w = 0; w < 8; w++) { checked++; if (u.g_d[i][h][w] != val(b.round, 200 + 4 * h + i, a, w)) { std::printf("FAIL: round %llu board %d: wrong value from GPU %d, beat %d\n", (unsigned long long)b.round, i, h, a); return 1; } }
            }
        }
        if (cyc > 80000000) { std::printf("FAIL: hangs\n"); return 1; }
    }
    if (dead) { std::printf("FAIL: the stopped board went unnoticed\n"); return 1; }
    std::printf("PASS xchg: %d board%s, %llu rounds, %llu values; 4 KiB per board: %.0f cycles on average, %llu at most (1 us of random delay in the switch = 200 cycles)\n", n, n > 1 ? "s" : "",
                (unsigned long long)total, (unsigned long long)checked, double(sum) / cnt, (unsigned long long)worst);
    if (gpus) std::printf("  %d GPU%s: %llu answers; from the start of a round to the complete answer (16 KiB per board and GPU) %.0f cycles without computing time\n", gpus, gpus > 1 ? "s" : "", (unsigned long long)ganswers, double(gsum) / double(gcnt));
    return 0;
}

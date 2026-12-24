// Matrix unit alone: random jobs back to back in all weight formats, normal and x2, short rows too (256 / 512 columns: the `down` matrices of the
// experts), results that add up over several jobs, weights that arrive in fits and starts. The weights are random bytes in ggml's own layout;
// the reference decodes them the way ggml does (nc_ref.hpp) and computes in the order of the hardware. Everything must agree bit for bit.
#include "Vnc_mvu.h"
#include "nc_ref.hpp"
#include "verilated.h"

#include <cstdio>
#include <deque>
#include <map>
#include <random>
using namespace nc;

struct Job { int f, x2, nb, R, sel, en, old, mem, strm, line[8], obase, tag, words; std::vector<uint8_t> raw[2]; };
static uint32_t bits(float f) { uint32_t w; std::memcpy(&w, &f, 4); return w; }
int main() {
    Vnc_mvu u; std::mt19937_64 rng(3); auto rnd = [&](uint64_t n) { return uint32_t(rng() % n); };
    static const char* name[] = {"Q4_K", "Q8_0", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q6_K"};
    std::vector<uint8_t> ring[2]; uint32_t avail = 0; std::deque<std::pair<bool, uint32_t>> pipe; bool bad = false; uint64_t cyc = 0;
    std::vector<Act> act[8]; for (auto& a : act) a.assign(128, Act{});                          // per token 128 blocks of 256 = 256 lines
    std::map<std::pair<int, int>, float> mem[2]; std::deque<Job> done_q; std::map<int, std::vector<std::array<float, 2>>> want; long checked = 0;
    auto tick = [&] {
        u.clk = 0; u.eval();
        const bool rq = u.win_req[0]; const uint32_t rb = u.win_base[0];
        u.clk = 1; u.eval(); cyc++;
        pipe.push_back({rq, rb}); if (pipe.size() > 8) pipe.pop_front();
        const auto p = pipe.size() > 2 ? pipe[pipe.size() - 3] : std::pair<bool, uint32_t>{false, 0};       // answer 3 cycles after the request
        for (int c = 0; c < 2; c++) {
            u.win_valid[c] = p.first;
            for (int k = 0; k < 4; k++) {
                uint32_t w[18]; std::memset(w, 0xEE, 72);
                const uint32_t i = p.second + uint32_t(k);
                if (p.first && int32_t(avail - i) > 0) std::memcpy(w, &ring[c][size_t(i) * 72], 72);
                for (int q = 0; q < 18; q++) u.win_data[c][18 * k + q] = w[q];
            }
        }
        if (u.st_v) for (int l = 0; l < 8; l++) if (u.st_en >> l & 1) {                                    // the stream, against the expected rows
            const int t = u.st_tok >> 3 * l & 7, row = u.st_row + (u.st_two && l >= 4), key = int(u.st_tag) << 16 | t << 13 | row;
            const auto it = want.find(key);
            if (it == want.end() || bits(it->second[0][0]) != u.st_y[0][l] || bits(it->second[0][1]) != u.st_y[1][l]) { if (!bad) std::printf("FAIL: stream, job %d token %d row %d\n", int(u.st_tag), t, row); bad = true; }
            else { want.erase(it); checked += 2; }
        }
        if (u.jd_v) { if (done_q.empty() || done_q.front().tag != int(u.jd_tag)) { std::printf("FAIL: order of the jobs\n"); bad = true; } else done_q.pop_front(); }
        u.eval();
    };
    u.rst_n = 0; u.job_v = u.aw_v = u.or_re = u.stall = 0; u.fence_ok = 1;
    for (int i = 0; i < 80; i++) tick();
    u.rst_n = 1;
    auto fill = [&](int t, int line0, int nb, bool extreme) {
        for (int b = 0; b < nb; b++) {
            Act& a = act[t][line0 / 2 + b];
            a.d = std::ldexp(1.f + float(rnd(1 << 23)) / float(1 << 23), int(rnd(12)) - 10); for (auto& q : a.q) q = extreme ? (rnd(2) ? 127 : -127) : int8_t(int(rnd(255)) - 127);
            for (int h = 0; h < 2; h++) {
                u.aw_v = 1; u.aw_tok = t; u.aw_line = line0 + 2 * b + h;
                std::memcpy(u.aw_data.data(), a.q + 128 * h, 128); std::memcpy(&u.aw_data[32], &a.d, 4);
                int16_t s[8]; for (int k = 0; k < 8; k++) { s[k] = 0; for (int j = 0; j < 16; j++) s[k] = int16_t(s[k] + a.q[128 * h + 16 * k + j]); }
                std::memcpy(&u.aw_data[33], s, 16); tick();
            }
        }
        u.aw_v = 0;
    };
    double full[2][6] = {}; int tag = 0; long jobs = 0, per[2][6] = {};
    for (int it = 0; it < 72 && !bad; it++) {
        // one round: activations, then a chain of jobs without a gap between them
        const bool big = it < 12, extreme = !big && rnd(4) == 0;
        for (int t = 0; t < 8; t++) fill(t, 0, 128, extreme);
        std::vector<Job> js; const int n = big ? 1 : 2 + int(rnd(7));
        for (int c = 0; c < 2; c++) ring[c].resize(size_t(avail) * 72);
        for (int k = 0; k < n; k++) {
            Job j; j.f = big ? it % 6 : int(rnd(6)); j.x2 = big ? it / 6 : int(rnd(2)); j.tag = tag++ & 1023;
            const int nbs[] = {1, 2, 2, 2, 4, 8, 8, 16};
            j.nb = big ? 8 : nbs[rnd(8)]; if (j.f == kIQ3S && j.nb == 1) j.nb = 2;
            const int minrows = std::max(rows_step(j.f), (16 / (j.nb * (j.x2 ? 4 : 8)) + 1) * rows_step(j.f));        // at least 16 cycles (nc_mvu_ch: old results)
            j.R = big ? 512 : minrows + rows_step(j.f) * int(rnd(12)); j.sel = int(rnd(16)); j.en = big ? 255 : int(rng() & 255); j.old = int(rng() & 255);
            if (j.x2) for (int p = 0; p < 4; p++) j.en &= ~(1 << (j.sel >> p & 1 ? p : p + 4));
            j.mem = big || rnd(4) != 0; j.strm = big || !j.mem || rnd(2); j.obase = int(rnd(2)) * 16;
            for (int t = 0; t < 8; t++) j.line[t] = 2 * int(rnd(uint32_t(129 - j.nb)));
            const size_t nw = size_t(j.R) * j.nb;
            for (int c = 0; c < 2; c++) {
                j.raw[c].resize(nw * ggml_bytes(j.f)); for (auto& x : j.raw[c]) x = uint8_t(rng());
                for (size_t i = 0; i < nw; i++) {
                    uint8_t* x = &j.raw[c][i * ggml_bytes(j.f)];
                    const auto d16 = [&](int at) { const uint16_t d = uint16_t(0x0400 + rnd(0x3000)) | uint16_t(j.f == kQ4K ? 0 : rnd(2) << 15); std::memcpy(x + at, &d, 2); };
                    if (j.f == kQ8) for (int s = 0; s < 8; s++) { const uint16_t d = uint16_t(rnd(0x1c00)); std::memcpy(x + 34 * s, &d, 2); }      // scales below 2^-8, subnormal ones too
                    else d16(j.f == kQ6K ? 208 : 0);
                    if (j.f == kQ4K) d16(2);
                    if (extreme && j.f == kIQ3XXS) for (int q = 0; q < 64; q++) if (rnd(2)) x[2 + q] = 237;                    // the entry with two outermost levels
                }
                std::vector<uint8_t> w;
                if (j.f == kQ4K) {                                                                                               // ggml's bytes -> fields -> words
                    std::vector<Q4K> v(nw);
                    for (size_t i = 0; i < nw; i++) {
                        const uint8_t* x = &j.raw[c][i * 144]; Q4K& o = v[i]; std::memcpy(&o.d, x, 2); std::memcpy(&o.dmin, x + 2, 2);
                        for (int s = 0; s < 4; s++) { o.ls[s] = x[4 + s] & 63; o.lm[s] = x[8 + s] & 63; o.ls[4 + s] = uint8_t(x[12 + s] & 15) | uint8_t(x[4 + s] >> 6 << 4); o.lm[4 + s] = uint8_t(x[12 + s] >> 4) | uint8_t(x[8 + s] >> 6 << 4); }
                        for (int q = 0; q < 256; q++) o.q[q] = x[16 + q / 64 * 32 + q % 32] >> (q / 32 % 2 * 4) & 15;
                    }
                    w = pack4(v, j.R, j.nb);
                } else w = pack_ggml(j.f, j.raw[c].data(), j.R, j.nb);
                if (w.size() != nc_words(j.f, size_t(j.R), size_t(j.nb)) * 72) { std::printf("FAIL: size\n"); return 1; }
                ring[c].insert(ring[c].end(), w.begin(), w.end()); j.words = int(w.size() / 72);
            }
            // what must come out
            for (int t = 0; t < 8; t++) if (j.en >> t & 1) for (int r = 0; r < j.R; r++) {
                std::array<float, 2> e;
                for (int c = 0; c < 2; c++) {
                    float& m = mem[c][{t, r + 8 * j.obase}];
                    const Act* a = &act[t][j.line[t] / 2]; const uint8_t* x = &j.raw[c][size_t(r) * j.nb * ggml_bytes(j.f)];
                    const float s0 = j.mem && (j.old >> t & 1) ? m : 0.f;
                    if (j.f == kQ4K) {
                        std::vector<Q4K> v(size_t(j.nb));
                        for (int b = 0; b < j.nb; b++) { const uint8_t* y = x + 144 * b; Q4K& o = v[size_t(b)]; std::memcpy(&o.d, y, 2); std::memcpy(&o.dmin, y + 2, 2);
                            for (int s = 0; s < 4; s++) { o.ls[s] = y[4 + s] & 63; o.lm[s] = y[8 + s] & 63; o.ls[4 + s] = uint8_t(y[12 + s] & 15) | uint8_t(y[4 + s] >> 6 << 4); o.lm[4 + s] = uint8_t(y[12 + s] >> 4) | uint8_t(y[8 + s] >> 6 << 4); }
                            for (int q = 0; q < 256; q++) o.q[q] = y[16 + q / 64 * 32 + q % 32] >> (q / 32 % 2 * 4) & 15; }
                        e[size_t(c)] = row4(v.data(), j.nb, a, s0);
                    } else e[size_t(c)] = row_ggml(j.f, x, j.nb, a, s0);
                    if (j.mem) m = e[size_t(c)];
                }
                if (j.strm) want[j.tag << 16 | t << 13 | (r + 8 * j.obase)] = {e};
            }
            per[j.x2][j.f]++; jobs++; js.push_back(j);
        }
        const uint32_t end = uint32_t(ring[0].size() / 72); size_t at = 0; const uint64_t c0 = cyc; int guard = 0;
        done_q.insert(done_q.end(), js.begin(), js.end());
        while (at < js.size() || !done_q.empty()) {
            // the ring holds 2,048 words: at most that far ahead of what the unit has released
            if (big) avail = std::min(end, uint32_t(u.rel[0]) + 2048);
            else if (rnd(3)) avail += std::min({rnd(6), end - avail, uint32_t(u.rel[0]) + 2048 - avail});
            for (int c = 0; c < 2; c++) { u.avail[c] = avail; if (int32_t(u.rel[c] - avail) > 0) { std::printf("FAIL: released too much\n"); return 1; } }
            u.stall = !big && rnd(8) == 0;
            u.job_v = at < js.size();
            if (u.job_v) {
                const Job& j = js[at]; uint64_t w[4] = {}; int b = 0;                                         // job_t, from the last field to the first
                const auto f = [&](uint64_t v, int k) { for (int i = 0; i < k; i++, b++) w[b / 64] |= (v >> i & 1) << (b % 64); };
                f(uint64_t(j.tag), 10); f(uint64_t(j.obase), 9); for (int t = 0; t < 8; t++) f(uint64_t(j.line[t]), 8); f(0, 1); f(uint64_t(j.strm), 1); f(uint64_t(j.mem), 1);
                f(uint64_t(j.old), 8); f(uint64_t(j.en), 8); f(uint64_t(j.sel), 4); f(uint64_t(j.R / rows_step(j.f)), 13); f(uint64_t(j.nb), 6); f(uint64_t(j.x2), 1); f(uint64_t(j.f), 3);
                std::memcpy(u.job.data(), w, sizeof(u.job));
            }
            u.eval(); const bool take = u.job_v && u.job_r;
            tick(); if (take) at++;
            if (guard++ > 100000) { std::printf("FAIL: hangs in round %d\n", it); return 1; }
            if (bad) return 1;
        }
        u.job_v = 0; u.stall = 0;
        if (big) full[js[0].x2][js[0].f] = 2.0 * js[0].R * js[0].nb * 256 / double(cyc - c0);
        if (!want.empty()) { std::printf("FAIL: %zu results are missing in the stream\n", want.size()); return 1; }
        for (int i = 0; i < 4; i++) tick();
        // the whole result memory, 8 rows of a token at a time
        for (int c = 0; c < 2 && !bad; c++) for (int t = 0; t < 8 && !bad; t++) for (int r = 0; r < 640 && !bad; r += 8) {
            u.or_re = 1; u.or_ch = c; u.or_tok = t; u.or_row8 = r / 8; tick(); u.or_re = 0; tick(); tick(); tick();
            for (int i = 0; i < 8; i++) {
                const auto m = mem[c].find({t, r + i});
                if (m == mem[c].end()) continue;
                checked++;
                if (bits(m->second) != u.or_data[i]) {
                    float g; const uint32_t w = u.or_data[i]; std::memcpy(&g, &w, 4);
                    std::printf("FAIL: round %d, token %d channel %d row %d: %.9g, expected %.9g\n", it, t, c, r + i, g, m->second);
                    for (const Job& j : js) std::printf("  job %d: %s x2 %d, %d blocks, %d rows from %d, sel %x en %02x old %02x mem %d\n", j.tag, name[j.f], j.x2, j.nb, j.R, 8 * j.obase, j.sel, j.en, j.old, j.mem);
                    bad = true; break;
                }
            }
        }
    }
    if (bad) return 1;
    std::printf("PASS mvu: %ld jobs back to back, %ld results bit for bit as ggml's weights demand it\n  format    bits per weight in DDR4   weights per cycle: normal   x2\n", jobs, checked);
    for (int f = 0; f < 6; f++) std::printf("  %-8s  %5.2f %34.0f %7.0f\n", name[f], double(nc_words(f, 16, 2)) * 576 / (32 * 256), full[0][f], full[1][f]);
    return 0;
}

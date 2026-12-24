// nc_probe_core against the reference (bit for bit) and its speed behind two DDR4 channels. usage: tb_probe [core MHz]
#include "Vnc_probe_core.h"
#include "nc_ref.hpp"
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <random>
#include <string>
using namespace nc;
static std::mt19937_64 rng(7);
static uint64_t rnd(uint64_t n) { return rng() % n; }

struct Ddr {                                           // one channel: 266.67 MHz, 72 bytes per beat, in order, about 95 % usable
    std::map<uint32_t, const uint8_t*> mem; const uint8_t* base = nullptr; uint32_t at = 0, words = 0;
    std::deque<std::pair<uint64_t, uint32_t>> q; uint64_t cyc = 0;
};
struct Tb {
    Vnc_probe_core t; Ddr d[2]; double tc = 0, td = 0, pc, pd = 1e6 / 266.6667;
    explicit Tb(double mhz) : pc(1e6 / mhz) { t.rst_n = 0; t.ch0_rst_n = 0; t.ch1_rst_n = 0; for (int i = 0; i < 40; i++) core([] {}); t.rst_n = 1; t.ch0_rst_n = 1; t.ch1_rst_n = 1; for (int i = 0; i < 40; i++) core([] {}); }
    void ddr() {
        // refresh: 350 ns every 7.8 us; the rest is lost to random gaps
        t.ch0_clk = 0; t.ch1_clk = 0; t.eval();
        for (int c = 0; c < 2; c++) {
            Ddr& m = d[c]; const bool rd = c ? t.ch1_read : t.ch0_read, rdy = c ? t.ch1_ready : t.ch0_ready; const uint32_t a = c ? t.ch1_addr : t.ch0_addr;
            if (rd && rdy) m.q.push_back({m.cyc + 24 + rnd(8), a});
            m.cyc++;
        }
        t.ch0_clk = 1; t.ch1_clk = 1; t.eval();
        for (int c = 0; c < 2; c++) {
            Ddr& m = d[c]; const bool refresh = m.cyc % 2080 < 93; const bool v = !m.q.empty() && m.q.front().first <= m.cyc && !refresh;
            uint32_t* w = c ? t.ch1_rdata.data() : t.ch0_rdata.data();
            if (v) { const uint32_t a = m.q.front().second - m.at; m.q.pop_front(); if (a < m.words) memcpy(w, m.base + size_t(a) * 72, 72); else memset(w, 0xEE, 72); }
            (c ? t.ch1_rvalid : t.ch0_rvalid) = v; (c ? t.ch1_ready : t.ch0_ready) = !refresh && rnd(100) != 0;
        }
        t.eval();
    }
    template <class F> void core(F&& f) {                // one core clock; f sets the inputs after the edge
        while (td <= tc) { ddr(); td += pd; }
        t.clk = 0; t.eval(); t.clk = 1; t.eval(); f(); t.eval(); tc += pc;
    }
};

static int run(Tb& tb, int K, int R, int B, int f, bool extreme, double mhz, bool x2 = false) {
    const int nb = K / 256; const bool m8 = f == kQ8; auto& t = tb.t;
    std::vector<Act> act(size_t(B) * nb); std::vector<uint8_t> wire;
    for (auto& a : act) {
        a.d = std::ldexp(1.f + rnd(1 << 23) / float(1 << 23), int(rnd(12)) - 10);
        for (auto& q : a.q) q = extreme ? (rnd(2) ? 127 : -127) : int8_t(int(rnd(255)) - 127);
        const size_t at = wire.size(); wire.resize(at + 292); memcpy(&wire[at], &a.d, 4); memcpy(&wire[at + 4], a.q, 256);
        for (int k = 0; k < 16; k++) { int16_t s = 0; for (int j = 0; j < 16; j++) s = int16_t(s + a.q[16 * k + j]); memcpy(&wire[at + 260 + 2 * k], &s, 2); }
    }
    std::vector<Q4K> w4[2]; std::vector<Q8> w8[2]; std::vector<uint8_t> mem[2], raw[2];
    for (int c = 0; c < 2; c++) {
        if (m8) { w8[c].resize(size_t(R) * nb); for (auto& w : w8[c]) { w.d = uint16_t(0x0400 + rnd(0x3000)) | (rnd(2) << 15); for (auto& x : w.ls) x = extreme ? 65535 : rnd(65536); for (auto& x : w.q) x = extreme ? (rnd(2) ? 127 : -128) : int8_t(rnd(256)); } mem[c] = pack8(w8[c], R, nb); }
        else if (f != kQ4K) {
            raw[c].resize(size_t(R) * nb * ggml_bytes(f)); for (auto& x : raw[c]) x = uint8_t(rng());
            for (size_t i = 0; i < raw[c].size(); i += ggml_bytes(f)) { const uint16_t v = uint16_t(0x0400 + rnd(0x3000)) | uint16_t(rnd(2) << 15); memcpy(&raw[c][i + (f == kQ6K ? 208 : 0)], &v, 2); }
            mem[c] = pack_ggml(f, raw[c].data(), R, nb);
        } else { w4[c].resize(size_t(R) * nb); for (auto& w : w4[c]) { w.d = 0x0400 + rnd(0x3000); w.dmin = 0x0400 + rnd(0x3000); for (auto& x : w.ls) x = extreme ? 63 : rnd(64); for (auto& x : w.lm) x = extreme ? 63 : rnd(64); for (auto& x : w.q) x = extreme ? 15 * rnd(2) : rnd(16); } mem[c] = pack4(w4[c], R, nb); }
        tb.d[c].base = mem[c].data(); tb.d[c].at = uint32_t(1000 + 77 * c + rnd(1 << 20)); tb.d[c].words = uint32_t(mem[c].size() / 72);
    }
    uint32_t ds[16] = {}; static uint32_t seq = 100; seq++;
    ds[0] = seq; ds[1] = 0x11 | 2 << 8; ds[2] = uint32_t(B) | uint32_t(x2 << 5 | f << 2 | 2) << 16; ds[3] = uint32_t(R); ds[4] = uint32_t(K); ds[5] = tb.d[0].at; ds[6] = tb.d[1].at; ds[7] = tb.d[0].words; ds[8] = tb.d[1].words;
    memcpy(t.desc.data(), ds, 64); t.desc_valid = 1; size_t sent = 0; std::vector<float> out; bool fin = false; bool acc = false; int n = 0;
    while (!fin && n++ < 3000000) {
        const bool take = t.act_wr_valid && t.act_wr_ready, dt = t.desc_valid && t.desc_ready, ov = t.out_rd_valid && t.out_rd_ready;
        if (ov) for (int i = 0; i < t.out_rd_nwords; i++) { float f; memcpy(&f, &t.out_rd_data[i], 4); out.push_back(f); }
        tb.core([&] {
            if (take) sent += 32; if (dt) acc = true; t.desc_valid = !acc;
            t.act_wr_valid = acc && sent < wire.size() && rnd(8) != 0; if (t.act_wr_valid) memcpy(t.act_wr_data.data(), &wire[sent], 32);
            t.out_rd_ready = rnd(4) != 0;
        });
        fin = t.done;
    }
    int bad = 0; double worst = 0;
    if (!fin || t.err_flags || t.done_seq != seq || out.size() != size_t(B) * 2 * R) { printf("  no result: done %d err %08x words %zu\n", fin, t.err_flags, out.size()); return 1; }
    size_t i = 0;
    for (int b = 0; b < B; b++) for (int c = 0; c < 2; c++) for (int r = 0; r < R; r++, i++) {
        const float e = f > kQ8 ? row_ggml(f, &raw[c][size_t(r) * nb * ggml_bytes(f)], nb, &act[size_t(b) * nb]) : m8 ? row8(&w8[c][size_t(r) * nb], nb, &act[size_t(b) * nb]) : row4(&w4[c][size_t(r) * nb], nb, &act[size_t(b) * nb]);
        if (memcmp(&e, &out[i], 4)) { if (bad++ < 3) printf("  token %d channel %d row %d: %g, expected %g\n", b, c, r, out[i], e); }
        worst = std::max(worst, double(std::fabs(e)));
    }
    const double bytes = double(mem[0].size() + mem[1].size()), sec = double(t.cycles) / (mhz * 1e6);
    static const char* name[] = {"Q4_K   ", "Q8_0   ", "IQ3_XXS", "IQ3_S  ", "IQ4_XS ", "Q6_K   "};
    printf("%s K %4d, 2 x %4d rows, %d token%s%s%s: %s, %7lld cycles, %5.1f GB/s, %4.0f GMAC/s\n", name[f], K, R, B, B > 1 ? "s" : " ", x2 ? " x2" : "", extreme ? ", largest values" : "",
           bad ? "WRONG" : "bit-exact", (long long)t.cycles, bytes / sec / 1e9, 2.0 * R * K * B / sec / 1e9);
    return bad != 0;
}
int main(int argc, char** argv) {
    const double mhz = argc > 1 ? atof(argv[1]) : 175; printf("core clock %.0f MHz\n", mhz); Tb tb(mhz); int bad = 0;
    for (int e = 0; e < 2; e++) {
        bad |= run(tb, 2048, 64, 8, kQ4K, e, mhz); bad |= run(tb, 4096, 24, 5, kQ4K, e, mhz); bad |= run(tb, 8192, 8, 1, kQ4K, e, mhz);
        bad |= run(tb, 8192, 36, 8, kQ8, e, mhz); bad |= run(tb, 2048, 8, 3, kQ8, e, mhz, true);
        for (int f : {kIQ3XXS, kIQ3S, kIQ4XS, kQ6K}) { bad |= run(tb, 2048, 16, 4, f, e, mhz, true); bad |= run(tb, 2048, 24, 8, f, e, mhz); bad |= run(tb, 6144, 8, 3, f, e, mhz); }
    }
    for (int f = 0; f < 6; f++) if (argc < 3) { bad |= run(tb, 2048, 3072, 8, f, false, mhz); bad |= run(tb, 2048, 3072, 4, f, false, mhz, true); }
    puts(bad ? "[FAIL] nc_probe" : "[PASS] nc_probe"); return bad;
}

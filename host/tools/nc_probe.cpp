// Tests for the new FPGA core on real boards (fpga/rtl/nc/README.md).
//
//   nc_probe --live [--rows N]   one board with the PROBE bitstream (fpga/shell/make_nc_probe.sh): random weights in Q4_K, Q8_0, Q6_K, IQ4_XS,
//                                IQ3_S and IQ3_XXS; every result is compared with the reference bit for bit. Goal: >= 30 GB/s with 3 bit, 8 tokens.
//                                Overwrites the board's DDR4.
//   nc_probe --p2p               two boards with ANY bun-engine bitstream: board A writes 16 bytes straight into board B. Goal: < 10 us.
//                                Writes only into B's scratch RAM.
//   nc_probe --mock              no board: upload, descriptors and result order against the software model of today's core
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>

#include "nc_ref.hpp"
#include "bun_engine/fpga_protocol.hpp"
#include "bun_engine/fpga_transport.hpp"

using namespace bun_engine::fpga;

namespace {
constexpr uint32_t kWord = 72;
std::mt19937_64 rng(1);

void upload(FpgaRing& ring, uint32_t addr, const std::vector<uint8_t> (&mem)[2]) {
    const uint32_t words = static_cast<uint32_t>(mem[0].size() / kWord), step = static_cast<uint32_t>((4u << 20) / (2 * kWord)) / 16 * 16;
    for (uint32_t at = 0; at < words; at += step) {
        const uint32_t n = std::min(step, words - at);
        ring.arena_reset();
        auto b = ring.arena_alloc(size_t(n) * 2 * kWord);
        if (!b) throw std::runtime_error("no DMA buffer");
        for (int c = 0; c < 2; c++) std::memcpy(b.va + size_t(c) * n * kWord, &mem[c][size_t(at) * kWord], size_t(n) * kWord);
        TfFpgaDesc d{};
        d.op = kOpDmaH2dDdr;
        d.ch0_word_addr = d.ch1_word_addr = addr + at;
        d.ch0_word_count = d.ch1_word_count = n;
        d.host_act_bus_addr = b.bus;
        const RingResult r = ring.run1(d);
        if (r.err_flags) throw std::runtime_error("upload failed, error flags " + std::to_string(r.err_flags));
    }
}

// ggml's own block layout for today's core (only for --mock)
std::vector<uint8_t> ggml4(const std::vector<nc::Q4K>& w) {
    std::vector<uint8_t> o(w.size() * 144);
    for (size_t i = 0; i < w.size(); i++) {
        uint8_t* p = &o[i * 144]; const auto& x = w[i];
        std::memcpy(p, &x.d, 2); std::memcpy(p + 2, &x.dmin, 2);
        for (int s = 0; s < 4; s++) {
            p[4 + s] = uint8_t(x.ls[s] | (x.ls[4 + s] >> 4) << 6); p[8 + s] = uint8_t(x.lm[s] | (x.lm[4 + s] >> 4) << 6);
            p[12 + s] = uint8_t((x.ls[4 + s] & 15) | (x.lm[4 + s] & 15) << 4);
        }
        for (int j = 0; j < 256; j += 64) for (int l = 0; l < 32; l++) p[16 + j / 2 + l] = uint8_t(x.q[j + l] | x.q[j + 32 + l] << 4);
    }
    return o;
}

// one job; returns GB/s of the matrix unit, or a negative number if a result is wrong
double job(FpgaRing& ring, int K, int rows, int B, int f, bool mock, double clk, bool x2 = false) {
    const bool m8 = f == nc::kQ8; const int nb = K / 256; auto rnd = [&](uint64_t n) { return uint32_t(rng() % n); };
    std::vector<nc::Act> act(size_t(B) * nb); std::vector<uint8_t> wire(act.size() * 292);
    for (size_t i = 0; i < act.size(); i++) {
        auto& a = act[i]; a.d = std::ldexp(1.f + float(rnd(1 << 23)) / float(1 << 23), -7);
        for (auto& q : a.q) q = int8_t(int(rnd(255)) - 127);
        std::memcpy(&wire[i * 292], &a.d, 4); std::memcpy(&wire[i * 292 + 4], a.q, 256);
        for (int k = 0; k < 16; k++) { int16_t s = 0; for (int j = 0; j < 16; j++) s = int16_t(s + a.q[16 * k + j]); std::memcpy(&wire[i * 292 + 260 + 2 * size_t(k)], &s, 2); }
    }
    std::vector<nc::Q4K> w4[2]; std::vector<nc::Q8> w8[2]; std::vector<uint8_t> mem[2], raw[2];
    for (int c = 0; c < 2; c++) {
        if (m8) { w8[c].resize(size_t(rows) * nb); for (auto& w : w8[c]) { w.d = uint16_t(0x1000 + rnd(0x1000)); for (auto& x : w.ls) x = uint16_t(rnd(65536)); for (auto& x : w.q) x = int8_t(rnd(256)); } mem[c] = nc::pack8(w8[c], rows, nb); }
        else if (f != nc::kQ4K) {
            const size_t bb = nc::ggml_bytes(f); raw[c].resize(size_t(rows) * nb * bb);
            for (auto& x : raw[c]) x = uint8_t(rng());
            for (size_t i = 0; i < raw[c].size(); i += bb) { const uint16_t v = uint16_t(0x1000 + rnd(0x1000)); std::memcpy(&raw[c][i + (f == nc::kQ6K ? 208 : 0)], &v, 2); }
            mem[c] = nc::pack_ggml(f, raw[c].data(), rows, nb);
        } else { w4[c].resize(size_t(rows) * nb); for (auto& w : w4[c]) { w.d = uint16_t(0x1000 + rnd(0x1000)); w.dmin = uint16_t(0x1000 + rnd(0x1000)); for (auto& x : w.ls) x = uint8_t(rnd(64)); for (auto& x : w.lm) x = uint8_t(rnd(64)); for (auto& x : w.q) x = uint8_t(rnd(16)); } mem[c] = mock ? ggml4(w4[c]) : nc::pack4(w4[c], rows, nb); }
    }
    upload(ring, 4096, mem);
    ring.arena_reset();
    auto in = ring.arena_alloc(wire.size()), out = ring.arena_alloc(size_t(B) * 2 * size_t(rows) * 4);
    if (!in || !out) throw std::runtime_error("no DMA buffer");
    std::memcpy(in.va, wire.data(), wire.size());
    TfFpgaDesc d{};
    d.op = kOpGemmQ4k; d.act_fmt = kActQ8_K; d.batch_B = uint16_t(B);
    d.aux16 = mock ? 0 : uint16_t(2 | f << 2 | x2 << 5); d.rows_per_ch = uint32_t(rows); d.cols_K = uint32_t(K);
    d.ch0_word_addr = d.ch1_word_addr = 4096; d.ch0_word_count = d.ch1_word_count = uint32_t(mem[0].size() / kWord);
    d.host_act_bus_addr = in.bus; d.host_out_bus_addr = out.bus;
    const RingResult r = ring.run1(d);
    if (r.err_flags) throw std::runtime_error("job failed, error flags " + std::to_string(r.err_flags) + (mock ? "" : " (is the PROBE bitstream loaded?)"));
    const float* y = reinterpret_cast<const float*>(out.va); size_t bad = 0; double e2 = 0, s2 = 0;
    for (int b = 0; b < B; b++) for (int c = 0; c < 2; c++) for (int i = 0; i < rows; i++, y++) {
        const float e = f > nc::kQ8 ? nc::row_ggml(f, &raw[c][size_t(i) * nb * nc::ggml_bytes(f)], nb, &act[size_t(b) * nb]) : m8 ? nc::row8(&w8[c][size_t(i) * nb], nb, &act[size_t(b) * nb]) : nc::row4(&w4[c][size_t(i) * nb], nb, &act[size_t(b) * nb]);
        bad += std::memcmp(&e, y, 4) != 0; e2 += double(e - *y) * (e - *y); s2 += double(e) * e;
    }
    const double rel = std::sqrt(e2 / s2), gbs = double(mem[0].size() * 2) / (double(r.cycles) / clk) / 1e9;
    const bool ok = mock ? rel < 1e-5 : bad == 0;              // today's core rounds once per row, the new one after every block
    static const char* name[] = {"Q4_K   ", "Q8_0   ", "IQ3_XXS", "IQ3_S  ", "IQ4_XS ", "Q6_K   "};
    std::printf("%s, %d tokens%s, 2 x %d rows x %d: %s (error %.1e)", name[f], B, x2 ? " (x2)" : "", rows, K, ok ? "correct" : "WRONG", rel);
    if (!mock) std::printf(", %.1f GB/s, %.0f GMAC/s", gbs, 2.0 * rows * K * B / (double(r.cycles) / clk) / 1e9);
    std::printf("\n");
    return ok ? gbs : -1;
}

int p2p() {
#ifndef _WIN32
    const auto ids = find_fpga_bdfs();
    if (ids.size() < 2) { std::printf("two boards are needed, %zu found\n", ids.size()); return 2; }
    LinuxVfioOptions oa, ob; oa.bdf = ids[0]; ob.bdf = ids[1];
    LinuxVfioTransport a(oa), b(ob); a.open(); b.open();
    const uint64_t bar = a.map_peer(b); constexpr uint32_t kAt = 0x8000;
    FpgaRing ring; ring.open(a);
    std::vector<double> t; using clk = std::chrono::steady_clock;
    for (int i = 0; i < 1000; i++) {
        b.write32(kAt, 0);
        (void)b.read32(kAt);
        TfFpgaDesc d{}; d.op = kOpNop;
        const uint32_t seq = ring.enqueue(d, nullptr, bar + kAt);   // A -> B
        ring.enqueue(d);                                              // A -> host, so that the batch ends normally
        const auto t0 = clk::now(); const RingTicket tk = ring.doorbell(); bool seen = false;
        while (clk::now() - t0 < std::chrono::milliseconds(20)) if (b.read32(kAt) == seq) { seen = true; break; }
        const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
        const RingResult r = ring.wait(tk);
        if (!seen || r.err_flags) { std::printf("[FAIL] the write did not arrive (try %d, error flags %08x): this mainboard may not forward writes between slots\n", i, r.err_flags); return 1; }
        t.push_back(us);
    }
    std::sort(t.begin(), t.end());
    std::printf("doorbell -> board A -> board B -> seen by the CPU: median %.1f us, 99 %% below %.1f us (contains two trips of the CPU; the exchange itself is shorter)\n", t[500], t[990]);
    std::printf(t[500] < 10 ? "[PASS] below 10 us\n" : "[FAIL] the goal is below 10 us\n");
    return t[500] >= 10;
#else
    return 2;
#endif
}
}  // namespace

int main(int argc, char** argv) {
    bool live = false, mock = false, peer = false; int rows = 3072;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--live") live = true; else if (a == "--mock") mock = true; else if (a == "--p2p") peer = true;
        else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]) / 8 * 8; else live = mock = peer = false;
    }
    if (live + mock + peer != 1 || rows < 8 || rows > 4096) { std::printf("usage: nc_probe --live [--rows 8..4096] | --p2p | --mock\n"); return 2; }
    try {
        if (peer) return p2p();
        std::unique_ptr<FpgaTransport> t;
#ifndef _WIN32
        if (live) t = std::make_unique<LinuxVfioTransport>();
#endif
        if (!t) t = std::make_unique<MockFpgaTransport>(MockOptions{});
        t->open(); FpgaRing ring; ring.open(*t);
        const double clk = t->read32(reg::kClkHz); bool ok = true; double best = 0;
        if (mock) { ok &= job(ring, 2048, 64, 8, nc::kQ4K, true, clk) > 0; ok &= job(ring, 2048, 24, 3, nc::kQ4K, true, clk) > 0; }
        else {
            std::printf("core clock %.0f MHz, %.1f C\n", clk / 1e6, t->read_temp_c());
            ok &= job(ring, 2048, rows, 1, nc::kQ4K, false, clk) > 0; ok &= job(ring, 2048, rows, 8, nc::kQ4K, false, clk) > 0;
            for (int f : {nc::kQ8, nc::kQ6K, nc::kIQ4XS, nc::kIQ3S, nc::kIQ3XXS}) for (bool x2 : {true, false}) { best = job(ring, 2048, rows, x2 ? 4 : 8, f, false, clk, x2); ok &= best > 0; }
            std::printf("%.1f C\n%s\n", t->read_temp_c(), best >= 30 ? "goal of 30 GB/s with IQ3_XXS and 8 tokens: met" : "goal of 30 GB/s with IQ3_XXS and 8 tokens: NOT met");
            ok &= best >= 30;
        }
        std::printf(ok ? "[PASS] nc_probe\n" : "[FAIL] nc_probe\n");
        return !ok;
    } catch (const std::exception& e) { std::printf("[FAIL] %s\n", e.what()); return 1; }
}

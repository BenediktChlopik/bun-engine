// UD-IQ3_XXS experts on the boards' Q4_K engine: (1) the conversion against ggml's own decoder, (2) 1..3 mock boards against a
// plain float expert FFN computed from ggml's decoding of the ORIGINAL 3-bit weights. The mock refuses what tf_matrix_core refuses.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml.h"
#include "bun_engine/kernels.hpp"
#include "bun_engine/kquant_experts.hpp"

using namespace bun_engine;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("[FAIL] " __VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static std::vector<uint8_t> random_blocks(ggml_type t, int64_t n_blocks, std::mt19937& rng, float d) {
    const size_t bb = ggml_type_size(t);
    std::vector<uint8_t> v(bb * static_cast<size_t>(n_blocks));
    for (uint8_t& b : v) b = static_cast<uint8_t>(rng());
    std::uniform_real_distribution<float> u(0.7f, 1.3f);
    for (int64_t i = 0; i < n_blocks; ++i) {
        const uint16_t a = kern::fp32_to_fp16(d * u(rng));
        std::memcpy(&v[static_cast<size_t>(i) * bb], &a, 2);
        if (t == GGML_TYPE_Q4_K) {
            const uint16_t m = kern::fp32_to_fp16(7.5f * d);
            std::memcpy(&v[static_cast<size_t>(i) * bb + 2], &m, 2);
        }
    }
    return v;
}

// The rule that the layout of the down matrices is about: 512 columns are refused, 2,048 are not (tf_matrix_core.sv, row_bytes[4:0]).
static void check_column_rule() {
    fpga::MockFpgaTransport t;
    t.open();
    fpga::FpgaRing r;
    r.open(t);
    for (const uint32_t cols : {512u, 1024u, 2048u, 4096u}) {
        const auto a = r.arena_alloc(cols / 256 * 292), o = r.arena_alloc(64);
        std::memset(a.va, 0, a.bytes);
        fpga::TfFpgaDesc d{};
        d.op = fpga::kOpGemmQ4k;
        d.act_fmt = fpga::kActQ8_K;
        d.batch_B = 1;
        d.rows_per_ch = 8;
        d.cols_K = cols;
        d.ch0_word_count = d.ch1_word_count = 8 * cols / 128;
        d.host_act_bus_addr = a.bus;
        d.host_out_bus_addr = o.bus;
        const uint32_t err = r.run1(d).err_flags;
        CHECK(cols >= 2048 ? err == 0 : (err & fpga::kErrBadShape) != 0, "%u columns: error flags %x", cols, err);
    }
    r.close();
    t.close();
}

int main(int argc, char**) {
    check_column_rule();
    std::mt19937 rng(11);
    for (const ggml_type t : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_K}) {
        const int64_t nb = 4000, n = nb * 256;
        const auto src = random_blocks(t, nb, rng, 0.003f);
        std::vector<BlockQ4_K> q(static_cast<size_t>(nb));
        kq::to_q4k(t, src.data(), q.data(), nb);
        std::vector<float> a(static_cast<size_t>(n)), b(a);
        ggml_get_type_traits(t)->to_float(src.data(), a.data(), n);
        ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(q.data(), b.data(), n);
        double e2 = 0, s2 = 0;
        int64_t outer = 0;
        for (int64_t i = 0; i < n; ++i) {
            const double d = b[static_cast<size_t>(i)] - a[static_cast<size_t>(i)];
            e2 += d * d;
            s2 += static_cast<double>(a[static_cast<size_t>(i)]) * a[static_cast<size_t>(i)];
            outer += std::fabs(d) > 0.02 * std::fabs(a[static_cast<size_t>(i)]);
        }
        const double rel = std::sqrt(e2 / s2);
        std::printf("%-8s -> q4_k: relative RMS change %.5f, %.2f %% of the weights moved by more than 2 %%\n", ggml_type_name(t), rel, 100.0 * static_cast<double>(outer) / static_cast<double>(n));
        CHECK(rel < (t == GGML_TYPE_Q4_K ? 1e-12 : t == GGML_TYPE_IQ3_S ? 5e-4 : 0.02), "%s: conversion error too large", ggml_type_name(t));
    }
    CHECK(!kq::convertible(GGML_TYPE_Q3_K) && !kq::convertible(GGML_TYPE_IQ2_XS), "types that the conversion does not know are refused");
    {   // IQ4_XS is quantized a second time. Bell-shaped weights, quantized by ggml itself, so that the numbers can be compared
        const int64_t nb = 4000, n = nb * 256;
        std::vector<float> w(static_cast<size_t>(n)), y(w);
        std::normal_distribution<float> nd;
        for (int64_t i = 0; i < nb; ++i) {
            const float s = 0.01f * std::exp(0.3f * nd(rng));
            for (int64_t j = 0; j < 256; ++j) w[static_cast<size_t>(i * 256 + j)] = s * nd(rng);
        }
        const auto rms = [&](const std::vector<float>& a) {
            double e = 0, s = 0;
            for (size_t i = 0; i < w.size(); ++i) e += std::pow(double(a[i]) - w[i], 2), s += double(w[i]) * w[i];
            return 100 * std::sqrt(e / s);
        };
        double err[4];
        std::vector<uint8_t> src;
        const ggml_type types[] = {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS};
        for (int k = 0; k < 4; ++k) {
            src.resize(ggml_row_size(types[k], n));
            ggml_quantize_chunk(types[k], w.data(), src.data(), 0, 1, n, nullptr);
            ggml_get_type_traits(types[k])->to_float(src.data(), y.data(), n);
            err[k] = rms(y);
        }
        std::vector<BlockQ4_K> q(static_cast<size_t>(nb));
        const auto t0 = std::chrono::steady_clock::now();
        kq::to_q4k(GGML_TYPE_IQ4_XS, src.data(), q.data(), nb);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(q.data(), y.data(), n);
        const double conv = rms(y);
        std::printf("quantization error on bell-shaped weights: iq3_xxs %.1f %%, iq3_s %.1f %%, q4_K %.1f %%, iq4_xs %.1f %%, iq4_xs converted for the boards %.1f %% (%.0f M weights/s per thread)\n",
                    err[0], err[1], err[2], err[3], conv, static_cast<double>(n) / dt / 1e6);
        CHECK(conv < 1.4 * err[3] && conv < err[1], "iq4_xs: conversion error too large");
    }

    // one expert set, layers 3 and 7
    const int64_t ne = int64_t{kq::kNExp} * kq::kE * kq::kFF;
    // the layers 0-23 of the UD-IQ3_XXS file, or with an argument the layers 24-31
    const ggml_type tg = argc > 1 ? GGML_TYPE_IQ4_XS : GGML_TYPE_IQ3_XXS, td = argc > 1 ? GGML_TYPE_Q4_K : GGML_TYPE_IQ3_S;
    const auto gate = random_blocks(tg, ne / 256, rng, 0.0008f), up = random_blocks(tg, ne / 256, rng, 0.0008f), down = random_blocks(td, ne / 256, rng, 0.0008f);
    const int T = 70, K = 8;
    std::vector<float> x(static_cast<size_t>(T) * kq::kE), ref(static_cast<size_t>(T * K) * kq::kE);
    std::normal_distribution<float> nd;
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> sel(static_cast<size_t>(T) * 256, -7);
    for (int t = 0; t < T; ++t)
        for (int k = 0, e = static_cast<int>(rng() % 256); k < K; ++k, e = (e + 37) % 256) sel[static_cast<size_t>(t * 256 + k)] = e;
    const size_t per = static_cast<size_t>(kq::kE) * kq::kFF;
    std::vector<float> g(per), u(per), d(per);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const size_t e = static_cast<size_t>(sel[static_cast<size_t>(t * 256 + k)]);
            const auto dec = [&](ggml_type ty, const std::vector<uint8_t>& s, std::vector<float>& o) { ggml_get_type_traits(ty)->to_float(s.data() + s.size() / 256 * e, o.data(), static_cast<int64_t>(per)); };
            dec(tg, gate, g), dec(tg, up, u), dec(td, down, d);
            std::vector<double> h(kq::kFF);
            for (int r = 0; r < kq::kFF; ++r) {
                double a = 0, b = 0;
                for (int i = 0; i < kq::kE; ++i) {
                    const double xi = x[static_cast<size_t>(t * kq::kE + i)];
                    a += xi * g[static_cast<size_t>(r * kq::kE + i)];
                    b += xi * u[static_cast<size_t>(r * kq::kE + i)];
                }
                h[static_cast<size_t>(r)] = a / (1 + std::exp(-a)) * b;
            }
            for (int r = 0; r < kq::kE; ++r) {
                double a = 0;
                for (int i = 0; i < kq::kFF; ++i) a += h[static_cast<size_t>(i)] * d[static_cast<size_t>(r * kq::kFF + i)];
                ref[static_cast<size_t>((t * K + k) * kq::kE + r)] = static_cast<float>(a);
            }
        }
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8}) {
        const kq::RowPlan full = kq::plan_rows(kq::layer_capacity(n), n, {.allow = false}), all = kq::plan_rows(40, n);
        std::printf("%d board(s): %d layers without the CPU; all 40 layers with %.1f %% of the weights on the CPU (%d gate / up rows, %d of 512 down row pairs)\n", n, kq::layer_capacity(n),
                    100 * all.cpu_share(), all.cpu_gu(), all.cpu_dn());
        CHECK(full.cpu_gu() == 0 && full.cpu_dn() == 0 && full.cpu_share() == 0, "the capacity needs no CPU rows");
        CHECK(all.cpu_gu() == 0 || all.cpu_dn() > 480, "down rows go to the CPU before gate / up rows");
        for (const auto* p : {&full, &all})
            for (int c = 0; c < n; ++c) {
                const int g = p->gu[static_cast<size_t>(c) + 1] - p->gu[static_cast<size_t>(c)], d = p->dn[static_cast<size_t>(c) + 1] - p->dn[static_cast<size_t>(c)];
                CHECK(g > 0 && d >= 0 && g % 4 == 0 && d % 4 == 0 &&
                          static_cast<uint64_t>(p == &all ? 40 : kq::layer_capacity(n)) * 256 * static_cast<uint64_t>(16 * g + 8 * d) + 8 <= fpga::kDdrWordsPerCh, "rows fit the board");
            }
        // the same table comes from scripts/bun_engine_layers.py (capacity(n, share), 41 = 40 layers + the MTP layer)
        static constexpr int kCap[3][8] = {{10, 21, 31, 41, 41, 41, 41, 41}, {21, 41, 41, 41, 41, 41, 41, 41}, {41, 41, 41, 41, 41, 41, 41, 41}};
        static constexpr double kShare[3] = {0, 0.5, 0.75};
        for (int i = 0; i < 3; ++i)
            CHECK(kq::layer_capacity(n, kShare[i], 41) == kCap[i][n - 1], "%d boards, CPU share %.2f: %d layers", n, kShare[i], kq::layer_capacity(n, kShare[i], 41));
    }
    for (int n : {2, 3, 4}) {  // with a measured CPU speed, down rows move to the CPU only where that helps
        const kq::RowPlan a = kq::plan_rows(40, n), slow = kq::plan_rows(40, n, {.speed = 1e6}), fast = kq::plan_rows(40, n, {.speed = 30e9});
        const kq::RowPlan poor = kq::plan_rows(40, n, {.speed = 30e9, .extra_ram = size_t{1} << 30});
        CHECK(poor.cpu_bytes(40) <= a.cpu_bytes(40) + (size_t{1} << 30) && poor.cpu_dn() >= a.cpu_dn() && poor.cpu_dn() <= fast.cpu_dn(), "%d boards: the RAM limit holds", n);
        CHECK(fast.gu == a.gu && fast.cpu_dn() >= a.cpu_dn(), "only down rows move");
        CHECK(n < 3 || (slow.dn == a.dn && fast.cpu_dn() > a.cpu_dn()), "%d boards: a slow CPU gets nothing more, a fast one does", n);
        std::printf("%d board(s): down row pairs on the CPU: %d, with 30 GB/s %d\n", n, a.cpu_dn(), fast.cpu_dn());
    }
    CHECK(kq::layer_capacity(1) == 10 && kq::layer_capacity(2) == 21 && kq::layer_capacity(3) == 31 && kq::layer_capacity(4) == 40, "layer capacity");
    std::vector<float> first, first_one;
    // rounds 4 and 5 plan 40 layers (2 loaded), so the CPU computes its share of the rows; round 6 uses the arithmetic of the RTL
    std::vector<int> shuffled(kq::kNExp);
    std::iota(shuffled.begin(), shuffled.end(), 0);
    std::shuffle(shuffled.begin(), shuffled.end(), std::mt19937(5));
    std::vector<std::vector<int>> groups;
    for (int e = 0; e < kq::kNExp; e += kq::kGroup) groups.emplace_back(shuffled.begin() + e, shuffled.begin() + e + kq::kGroup);
    // 7: round 3 with down rows moved to the CPU; 8: round 4 with other experts sharing the down matrices
    for (int round = 1; round <= 8; ++round) {
        const int n = round <= 3 ? round : round == 5 ? 1 : 3;
        const kq::CpuOptions cpu{.speed = round == 7 ? 1e12 : 0};
        const bool dsp = round == 6;
        std::vector<int> planned{3, 7};
        if (round == 4 || round == 5 || round == 7 || round == 8)
            for (int l = 0; l < 40; ++l)
                if (l != 3 && l != 7) planned.push_back(l);
        std::vector<std::unique_ptr<fpga::FpgaTransport>> bs;
        for (int i = 0; i < n; ++i) {
            fpga::MockOptions mo;
            mo.compute_threads = 2;
            mo.unpack_cache_bytes = 0;
            mo.numerics = dsp ? fpga::MockNumerics::kDsp : fpga::MockNumerics::kM3;
            bs.push_back(std::make_unique<fpga::MockFpgaTransport>(mo));
        }
        kq::KquantExperts ex(std::move(bs), planned, 2, cpu);
        CHECK((ex.rows().cpu_share() > 0) == (round == 4 || round == 5 || round == 7 || round == 8), "CPU rows only when the boards are full");
        if (round == 8) {  // as scripts/expert_groups.py writes them; there is no layer 99
            const auto file = std::filesystem::temp_directory_path() / "bun_engine_test_groups.json";
            {
                std::ofstream f(file);
                std::string list;
                for (const auto& g : groups) list += (list.empty() ? "[[" : ",[") + std::to_string(g[0]) + "," + std::to_string(g[1]) + "," + std::to_string(g[2]) + "," + std::to_string(g[3]) + "]";
                f << "{\"group\": 4, \"layers\": {\"7\": " << list << "], \"99\": []}, \"touched\": {\"found\": 2.2}}\n";
            }
            CHECK(ex.order_from(file) == 1, "one planned layer is in the file");
            std::filesystem::remove(file);
        }
        ex.load(7, kq::Part::Down, td, down.data());
        CHECK(!ex.ready(7), "a layer without gate / up is not ready");
        ex.load(7, kq::Part::Up, tg, up.data());
        ex.load(7, kq::Part::Gate, tg, gate.data());
        CHECK(ex.ready(7) && !ex.ready(3), "layer 7 is ready, layer 3 is not");
        std::vector<float> out(ref.size());
        ex.compute(7, T, x.data(), kq::kE, sel.data(), 256, K, out.data());
        double e2 = 0, s2 = 0;
        for (size_t i = 0; i < ref.size(); ++i) e2 += (out[i] - ref[i]) * (out[i] - ref[i]), s2 += ref[i] * ref[i];
        const double rel = std::sqrt(e2 / s2);
        std::printf("%d board(s), CPU share %.2f: expert outputs vs float FFN on the original weights: relative error %.4f\n", n, ex.rows().cpu_share(), rel);
        CHECK(rel < (argc > 1 ? 0.12 : 0.04), "%d boards: outputs differ", n);
        if (round == 1) first = out;
        else if (round == 8) {  // the same results, up to the rounding of other down jobs
            double far = 0;
            for (size_t i = 0; i < out.size(); ++i) far = std::max(far, std::fabs(static_cast<double>(out[i]) - first[i]));
            CHECK(far < 1e-2 * std::sqrt(s2 / static_cast<double>(ref.size())), "grouped experts: worst difference %.3g", far);
            std::printf("  grouped experts: worst difference to experts 0-3, 4-7, ...: %.3g\n", far);
        } else if (!dsp) CHECK(!std::memcmp(first.data(), out.data(), out.size() * sizeof(float)), "round %d differs from one board", round);
        std::vector<float> one(static_cast<size_t>(K) * kq::kE);
        ex.compute(7, 1, x.data() + 5 * kq::kE, kq::kE, sel.data() + 5 * 256, 256, K, one.data());
        if (round == 1) first_one = one;
        else if (!dsp && round != 8) CHECK(one == first_one, "round %d: one token differs from one board", round);
        double w = 0;
        for (size_t i = 0; i < one.size(); ++i) w = std::max(w, std::fabs(static_cast<double>(one[i]) - out[static_cast<size_t>(5 * K * kq::kE) + i]));
        std::vector<int32_t> some(sel);  // cache misses only: the other slots are -1 and must come back as zero
        for (size_t i = 0; i < some.size(); ++i)
            if ((i * 7 + static_cast<size_t>(round)) % 5 != 0) some[i] = -1;
        std::vector<float> part(out.size(), 1.0f);
        ex.compute(7, T, x.data(), kq::kE, some.data(), 256, K, part.data());
        const double tol = 1e-2 * std::sqrt(s2 / static_cast<double>(ref.size()));  // as below: other job sizes round differently
        double worst = 0;
        bool zero = true;
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < K; ++k)
                for (int i = 0; i < kq::kE; ++i) {
                    const size_t at = static_cast<size_t>((t * K + k) * kq::kE + i);
                    if (some[static_cast<size_t>(t * 256 + k)] < 0) zero = zero && part[at] == 0.0f;
                    else worst = std::max(worst, std::fabs(static_cast<double>(part[at]) - out[at]));
                }
        CHECK(zero && worst < tol, "misses only: zero elsewhere %d, worst difference %.3g (tolerance %.3g)", zero, worst, tol);
        std::printf("  misses only: worst difference %.3g, tolerance %.3g\n", worst, tol);
        std::fill(some.begin(), some.end(), -1);
        ex.compute(7, 1, x.data(), kq::kE, some.data(), 256, K, one.data());
        CHECK(std::all_of(one.begin(), one.end(), [](float v) { return v == 0.0f; }), "no miss at all");
        // experts of one group share a down job: all four, two, and single ones; each must come out as if it were alone
        const int32_t mix[8] = {7, 4, 200, 6, 5, 201, 255, 0};
        std::vector<float> together(one.size()), alone(one.size());
        ex.compute(7, 1, x.data(), kq::kE, mix, 8, K, together.data());
        double apart = 0;
        for (int k = 0; k < K; ++k) {
            std::vector<int32_t> s(static_cast<size_t>(K), -1);
            s[static_cast<size_t>(k)] = mix[k];
            ex.compute(7, 1, x.data(), kq::kE, s.data(), K, K, alone.data());
            for (size_t i = static_cast<size_t>(k) * kq::kE; i < static_cast<size_t>(k + 1) * kq::kE; ++i) apart = std::max(apart, std::fabs(static_cast<double>(together[i]) - alone[i]));
        }
        CHECK(apart < tol, "experts that share a down job: worst difference %.3g (tolerance %.3g)", apart, tol);
        std::printf("  shared down jobs: worst difference %.3g\n", apart);
        CHECK(w < 1e-3 * std::sqrt(s2 / static_cast<double>(ref.size())) * 10, "decode and batch agree");
    }
    {   // groups that do not hold every expert once, or that come too late, are refused
        std::vector<std::unique_ptr<fpga::FpgaTransport>> bs;
        bs.push_back(std::make_unique<fpga::MockFpgaTransport>(fpga::MockOptions{}));
        kq::KquantExperts ex(std::move(bs), {3}, 1, {.speed = 0});
        const auto refused = [&](const std::vector<std::vector<int>>& g) {
            try {
                ex.order(3, g);
            } catch (const std::logic_error&) {  // std::invalid_argument is one
                return true;
            }
            return false;
        };
        auto twice = groups, missing = groups, wide = groups;
        twice[1][0] = twice[0][0];
        missing.pop_back();
        wide[0].push_back(wide[1].back());
        wide[1].pop_back();
        CHECK(refused(twice) && refused(missing) && refused(wide), "bad groups were taken");
        ex.load(3, kq::Part::Gate, tg, gate.data());
        CHECK(refused(groups), "groups after the weights were taken");
    }
    // one wrong bit in board memory must stop the upload, wherever it is
    for (const int64_t word : {int64_t{8 + 24 * 512 * 77 + 3}, int64_t{8 + 24 * 512 * 77 + 4 * 16 * 512 + 5}}) {  // a gate / up row, a down row
        fpga::MockOptions mo;
        mo.flip_ch1_word = word;
        std::vector<std::unique_ptr<fpga::FpgaTransport>> bs;
        bs.push_back(std::make_unique<fpga::MockFpgaTransport>(mo));
        kq::KquantExperts ex(std::move(bs), {3}, 2);
        std::string what;
        try {
            ex.load(3, kq::Part::Down, td, down.data());
            ex.load(3, kq::Part::Up, tg, up.data());
            ex.load(3, kq::Part::Gate, tg, gate.data());
        } catch (const std::runtime_error& e) {
            what = e.what();
        }
        CHECK(what.find("read-back") != std::string::npos && !ex.ready(3), "a wrong bit at word %lld was not noticed (%s)", static_cast<long long>(word), what.c_str());
    }
    std::printf("%s kquant experts\n", g_fail ? "[FAIL]" : "[PASS]");
    return g_fail != 0;
}

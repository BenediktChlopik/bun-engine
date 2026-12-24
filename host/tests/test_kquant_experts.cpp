// UD-IQ3_XXS experts on the boards' Q4_K engine: (1) the conversion against ggml's own decoder, (2) 1..3 mock boards against a
// plain float expert FFN computed from ggml's decoding of the ORIGINAL 3-bit weights.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "tritfabric/kernels.hpp"
#include "tritfabric/kquant_experts.hpp"

using namespace tritfabric;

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

int main() {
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
    CHECK(!kq::convertible(GGML_TYPE_IQ4_XS) && !kq::convertible(GGML_TYPE_Q3_K), "types without an evenly spaced 32-block grid are refused");

    // one expert set, layers 3 and 7
    const int64_t ne = int64_t{kq::kNExp} * kq::kE * kq::kFF;
    const ggml_type tg = GGML_TYPE_IQ3_XXS, td = GGML_TYPE_IQ3_S;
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
    std::vector<float> first;
    for (int n = 1; n <= 3; ++n) {
        std::vector<std::unique_ptr<fpga::FpgaTransport>> bs;
        for (int i = 0; i < n; ++i) {
            fpga::MockOptions mo;
            mo.compute_threads = 2;
            mo.unpack_cache_bytes = 0;
            bs.push_back(std::make_unique<fpga::MockFpgaTransport>(mo));
        }
        kq::KquantExperts ex(std::move(bs), {3, 7}, 2);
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
        std::printf("%d board(s): expert outputs vs float FFN on the original IQ3 weights: relative error %.4f\n", n, rel);
        CHECK(rel < 0.04, "%d boards: outputs differ", n);
        if (n == 1) first = out;
        else CHECK(!std::memcmp(first.data(), out.data(), out.size() * sizeof(float)), "%d boards differ from one board", n);
        std::vector<float> one(static_cast<size_t>(K) * kq::kE);
        ex.compute(7, 1, x.data() + 5 * kq::kE, kq::kE, sel.data() + 5 * 256, 256, K, one.data());
        double w = 0;
        for (size_t i = 0; i < one.size(); ++i) w = std::max(w, std::fabs(static_cast<double>(one[i]) - out[static_cast<size_t>(5 * K * kq::kE) + i]));
        CHECK(w < 1e-3 * std::sqrt(s2 / static_cast<double>(ref.size())) * 10, "decode and batch agree");
    }
    std::printf("%s kquant experts\n", g_fail ? "[FAIL]" : "[PASS]");
    return g_fail != 0;
}

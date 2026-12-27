// check.cpp - runs patches/strata/07's kernel on the CPU (host_cuda.hpp) and compares it with the attention in FP64.
// Random paged int8 K/V, shuffled cells, prompt lengths around the 32-cell chunk, 8 and 12 query heads per KV head.
#include "host_cuda.hpp"
#include "qsa_prompt_attn_f16.cuh"

#include <algorithm>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

namespace strata::kernels::f16pa {
alignas(16) unsigned char smem_raw[64 * 1024];   // the block's shared memory: one block runs at a time
}

#ifndef LIMIT
#define LIMIT 0.02   // relative L2 error of a head's output against FP64
#endif

namespace {

constexpr int HD = 256, PAGE = 64, KV_HEADS = 2;

struct Result { double worst = 0.0, sum2 = 0.0; long n = 0; };

template <int G>
bool run_case(int n_cells, int cap, float q_scale, unsigned seed, Result& res) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const int n_q = 2, n_head = KV_HEADS * G, pages = 5, rows = pages * KV_HEADS * PAGE, positions = pages * PAGE;

    std::vector<int32_t> page_table{3, 0, 4, 1, 2};
    std::vector<int8_t> k(rows * (size_t) HD), v(rows * (size_t) HD);
    std::vector<uint16_t> ks(rows * 4), vs(rows * 4);
    auto code = [&] { return (int8_t) std::max(-127.0f, std::min(127.0f, std::round(normal(rng) * 40.0f))); };
    for (auto& x : k) x = code();
    for (auto& x : v) x = code();
    auto scale = [&] { return __half_as_ushort(__float2half_rn((0.5f + std::fabs(normal(rng))) / 40.0f)); };
    for (auto& x : ks) x = scale();
    for (auto& x : vs) x = scale();

    // a few dimensions far larger than the rest, as real queries have
    std::vector<float> q(n_q * (size_t) n_head * HD), out(q.size(), 1234.0f);
    for (size_t i = 0; i < q.size(); ++i) q[i] = normal(rng) * q_scale * (i % 97 == 0 ? 8.0f : 1.0f);

    std::vector<int32_t> ids(n_q * (size_t) cap), steps(n_q * 4, 0);
    std::vector<int> perm(positions);
    for (int i = 0; i < positions; ++i) perm[i] = i;
    for (int qi = 0; qi < n_q; ++qi) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int c = 0; c < cap; ++c) ids[qi * (size_t) cap + c] = perm[c];
        steps[qi * 4 + 3] = n_cells;
    }
    const float scale_log2 = 1.4426950408889634f / std::sqrt((float) HD);

    for (int qi = 0; qi < n_q; ++qi)
        for (int kvh = 0; kvh < KV_HEADS; ++kvh) {
            Block b;
            block = &b;
            std::memset(strata::kernels::f16pa::smem_raw, 0x7f, sizeof(strata::kernels::f16pa::smem_raw));
            std::vector<std::thread> threads;
            for (int t = 0; t < 128; ++t)
                threads.emplace_back([&, t] {
                    blockIdx = {qi, kvh, 0};
                    threadIdx = {t, 0, 0};
                    strata::kernels::f16pa::prompt_attn_f16_kernel<G>(
                        q.data(), k.data(), ks.data(), v.data(), vs.data(), page_table.data(), ids.data(), steps.data(), 4,
                        3, KV_HEADS, PAGE, scale_log2, out.data(), cap);
                });
            for (auto& th : threads) th.join();
        }

    bool ok = true;
    for (int qi = 0; qi < n_q; ++qi)
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qr = &q[((size_t) qi * n_head + h) * HD];
            std::vector<double> s(n_cells), ref(HD, 0.0);
            std::vector<size_t> row(n_cells);
            double mx = -1e300, z = 0.0;
            for (int c = 0; c < n_cells; ++c) {
                const int cell = ids[qi * (size_t) cap + c];
                row[c] = ((size_t) page_table[cell / PAGE] * KV_HEADS + kvh) * PAGE + cell % PAGE;
                double d = 0.0;
                for (int i = 0; i < HD; ++i)
                    d += (double) qr[i] * k[row[c] * HD + i] * __half2float(__ushort_as_half(ks[row[c] * 4 + i / 64]));
                s[c] = d / 16.0;
                mx = std::max(mx, s[c]);
            }
            for (int c = 0; c < n_cells; ++c) {
                const double p = std::exp(s[c] - mx);
                z += p;
                for (int i = 0; i < HD; ++i)
                    ref[i] += p * v[row[c] * HD + i] * __half2float(__ushort_as_half(vs[row[c] * 4 + i / 64]));
            }
            double e2 = 0.0, r2 = 0.0;
            for (int i = 0; i < HD; ++i) {
                const double want = n_cells ? ref[i] / z : 0.0, got = out[((size_t) qi * n_head + h) * HD + i];
                if (!std::isfinite(got)) ok = false;
                e2 += (got - want) * (got - want);
                r2 += want * want;
            }
            const double rel = r2 > 0.0 ? std::sqrt(e2 / r2) : std::sqrt(e2);
            res.worst = std::max(res.worst, rel);
            res.sum2 += rel * rel;
            ++res.n;
        }
    return ok;
}

}  // namespace

int main() {
    // q_scale sets how sharp the attention is: the scores' spread is about q_scale nats
    const struct { int n, cap; float q_scale; } cases[] = {
        {0, 32, 1.0f}, {1, 32, 1.0f}, {31, 32, 1.0f}, {32, 32, 1.0f}, {33, 64, 1.0f}, {70, 96, 1.0f},
        {200, 224, 0.3f}, {200, 224, 3.0f}, {96, 96, 8.0f}};
    int failed = 0;
    Result res;
    unsigned seed = 1;
    for (const auto& c : cases) {
        for (int g : {8, 12}) {
            Result one;
            const bool finite = g == 8 ? run_case<8>(c.n, c.cap, c.q_scale, seed, one)
                                       : run_case<12>(c.n, c.cap, c.q_scale, seed, one);
            ++seed;
            const bool ok = finite && one.worst < LIMIT;
            std::printf("%s  G=%-2d cells %3d of %3d, q x %-4g  worst relative error %.2e\n", ok ? "ok  " : "FAIL", g, c.n,
                        c.cap, c.q_scale, one.worst);
            failed += !ok;
            res.worst = std::max(res.worst, one.worst);
            res.sum2 += one.sum2;
            res.n += one.n;
        }
    }
    std::printf("%s: %ld head outputs, worst %.2e, rms %.2e, limit %g\n", failed ? "FAIL" : "PASS", res.n, res.worst,
                std::sqrt(res.sum2 / res.n), (double) LIMIT);
    return failed != 0;
}

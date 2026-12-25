#include "bun_engine/balance.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "bun_engine/kernels.hpp"
#include "bun_engine/tensor_types.hpp"

namespace bun_engine::balance {
using namespace bun_engine::kern;

Result solve(const Rates& r) {
    if (!(r.host_rows_per_s > 0.0 && r.gpu_rows_per_s > 0.0 && r.gpu_latency_s >= 0.0))
        throw std::invalid_argument("balance::solve: rates must be positive");
    Result o;
    o.speedup = r.gpu_rows_per_s / r.host_rows_per_s;
    o.base_share = std::clamp(r.gpu_rows_per_s / (r.gpu_rows_per_s + r.host_rows_per_s), 0.05, 0.95);
    o.lat_rows = r.gpu_latency_s * r.host_rows_per_s;
    return o;
}

double share_for_rows(const Result& r, int64_t M) {
    if (M <= 0) return 0.0;
    const double s = r.base_share * std::max(0.0, 1.0 - r.lat_rows / static_cast<double>(M));
    return s < 0.05 ? 0.0 : s;
}

std::vector<uint8_t> synthetic_q4k(int64_t rows, int64_t k) {
    if (k % QK_K != 0 || rows <= 0) throw std::invalid_argument("synthetic_q4k: k must be a multiple of 256");
    const int64_t nb = k / QK_K;
    std::vector<uint8_t> w(static_cast<size_t>(rows * nb) * sizeof(BlockQ4_K));
    uint64_t s = 0x9E3779B97F4A7C15ull;
    auto rnd = [&s]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (size_t i = 0; i < w.size(); i += 8) {
        const uint64_t v = rnd();
        std::memcpy(&w[i], &v, std::min<size_t>(8, w.size() - i));
    }
    for (int64_t b = 0; b < rows * nb; ++b) {  // d and dmin: fp16 0.01 (a random half could be inf / NaN)
        uint8_t* p = &w[static_cast<size_t>(b) * sizeof(BlockQ4_K)];
        const uint16_t h = 0x2122;
        std::memcpy(p, &h, 2);
        std::memcpy(p + 2, &h, 2);
    }
    return w;
}

double host_rows_per_s(ThreadPool& pool, const uint8_t* w, int64_t rows, int64_t k, int reps) {
    WeightRef ref;
    ref.type = GgmlType::Q4_K;
    ref.data = w;
    ref.n_in = k;
    ref.n_out = rows;
    ref.row_bytes = static_cast<size_t>(k / QK_K) * sizeof(BlockQ4_K);
    std::vector<float> x(static_cast<size_t>(k));
    for (int64_t i = 0; i < k; ++i) x[static_cast<size_t>(i)] = 0.25f * static_cast<float>((i * 7) % 13 - 6);
    std::vector<uint8_t> scratch(act_scratch_bytes(GgmlType::Q4_K, k, 1));
    std::vector<float> y(static_cast<size_t>(rows));
    const void* xq = quantize_acts(GgmlType::Q4_K, x.data(), k, k, 1, scratch.data(), &pool);
    for (int i = 0; i < 2; ++i) matmul_preq(ref, xq, 1, y.data(), rows, &pool);  // warm-up: page-in, caches, spin
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) matmul_preq(ref, xq, 1, y.data(), rows, &pool);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
    return static_cast<double>(rows) / dt;
}

Calibration calibrate(ThreadPool& pool, const GpuProbe& gpu, int64_t rows, int64_t k, int host_reps) {
    const std::vector<uint8_t> w = synthetic_q4k(rows, k);  // ~75 MiB at the default size: larger than any L3, like the real weights
    Calibration c;
    c.rates.host_rows_per_s = host_rows_per_s(pool, w.data(), rows, k, host_reps);
    const auto g = gpu(w.data(), rows, k);
    c.rates.gpu_rows_per_s = g.first;
    c.rates.gpu_latency_s = g.second;
    c.result = solve(c.rates);
    return c;
}

}  // namespace bun_engine::balance

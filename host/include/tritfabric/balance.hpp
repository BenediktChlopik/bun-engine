// TritFabric - auto-balance of host and GPU in GPU-only mode (docs/gpu-pool.md).
//
// Every trunk matmul is split by rows: the GPU takes a share s of the rows, the host computes the rest at the same
// time, then both sync. A matrix of M rows costs the host (1-s)*M/rh seconds and the GPU L + s*M/rg seconds
// (rh, rg = rows per second, L = fixed cost of one GPU call). Both are done together when
//     s(M) = rg / (rg + rh) * (1 - L*rh / M)
// so the share is a class constant `base = rg / (rg + rh)` times a per-matrix factor that keeps small matrices (where
// the call latency dominates) on the host. This header measures rh, rg and L at start-up and solves for them.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "tritfabric/thread_pool.hpp"

namespace tritfabric::balance {

struct Rates {
    double host_rows_per_s = 0.0;
    double gpu_rows_per_s = 0.0;
    double gpu_latency_s = 0.0;
};

struct Result {
    double base_share = 0.0;  // GPU share of a large matrix = rg / (rg + rh), clamped to [0.05, 0.95]
    double lat_rows = 0.0;    // GPU call latency in host rows (PlanOptions::gpu_lat_rows)
    double speedup = 0.0;     // rg / rh
};

Result solve(const Rates& r);

// Share of a matrix of M rows (what shard_row_split applies), for reports and tests.
double share_for_rows(const Result& r, int64_t M);

// Synthetic Q4_K matrix (valid fp16 scales, random quants), rows x k, 144 bytes per 256 weights.
std::vector<uint8_t> synthetic_q4k(int64_t rows, int64_t k);

// Rows per second of the host kernels on that matrix, 1 token, on `pool` (the engine's decode thread count).
double host_rows_per_s(ThreadPool& pool, const uint8_t* w, int64_t rows, int64_t k, int reps);

// GPU probe: (weights, rows, k) -> measured rates (CUDA: accel::probe_gpu_rates; tests pass a fake).
using GpuProbe = std::function<std::pair<double, double>(const uint8_t*, int64_t, int64_t)>;  // {rows_per_s, latency_s}

struct Calibration {
    Rates rates;
    Result result;
};
Calibration calibrate(ThreadPool& pool, const GpuProbe& gpu, int64_t rows = 32768, int64_t k = 4096, int host_reps = 8);

}  // namespace tritfabric::balance

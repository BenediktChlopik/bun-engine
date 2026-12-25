// GPU-only auto-balance: the solver, the per-matrix latency scaling in shard_row_split, and the calibration pipeline
// (real host measurement, fake GPU probe: the CUDA probe itself needs a GPU).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>

#include "bun_engine/balance.hpp"
#include "bun_engine/fpga_packer.hpp"
#include "bun_engine/tensor_types.hpp"

using namespace bun_engine;

static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("[FAIL] %s (%s:%d)\n", msg, __FILE__, __LINE__); ++g_fail; } } while (0)

int main() {
    {   // equal finish: no latency -> share = rg / (rg + rh)
        const balance::Result r = balance::solve({10e6, 40e6, 0.0});
        CHECK(std::fabs(r.base_share - 0.8) < 1e-12 && std::fabs(r.speedup - 4.0) < 1e-12 && r.lat_rows == 0.0, "4x faster GPU -> share 0.8");
        const balance::Result s = balance::solve({20e6, 20e6, 0.0});
        CHECK(std::fabs(s.base_share - 0.5) < 1e-12, "equal engines -> 0.5");
        const balance::Result g = balance::solve({20e6, 2e9, 0.0});
        CHECK(g.base_share == 0.95, "share is capped at 0.95 (the host keeps some rows)");
    }
    {   // the share solves host_time == gpu_time for every matrix size
        const balance::Rates rt{12e6, 50e6, 60e-6};
        const balance::Result r = balance::solve(rt);
        for (int64_t M : {2048, 4096, 8192, 16384, 248320}) {
            const double s = balance::share_for_rows(r, M);
            const double th = (1.0 - s) * static_cast<double>(M) / rt.host_rows_per_s;
            const double tg = rt.gpu_latency_s + s * static_cast<double>(M) / rt.gpu_rows_per_s;
            if (s > 0.0) CHECK(std::fabs(th - tg) < 1e-3 * th, "host and GPU finish together");
        }
        CHECK(balance::share_for_rows(r, 300) == 0.0, "a matrix below the latency break-even stays on the host");
        CHECK(balance::share_for_rows(r, 100000) > balance::share_for_rows(r, 4096), "bigger matrix -> bigger GPU share");
    }
    {   // shard_row_split applies the same factor
        fpga::PlanOptions o;
        const balance::Result r = balance::solve({12e6, 50e6, 60e-6});
        o.split = fpga::default_split_for_gpu_only(r.base_share);
        o.shard_count = 1;
        o.gpu_shard = 0;
        o.gpu_lat_rows = r.lat_rows;
        for (int64_t M : {4096, 8192, 16384}) {
            const fpga::ShardSplit s = fpga::shard_row_split("blk.3.attn_q.weight", GgmlType::Q4_K, M, false, o);
            const double got = static_cast<double>(s.dev_end - s.dev_begin) / static_cast<double>(M);
            CHECK(std::fabs(got - balance::share_for_rows(r, M)) < 0.01, "shard_row_split share == solver share");
        }
        const fpga::ShardSplit tiny = fpga::shard_row_split("blk.3.attn_k.weight", GgmlType::Q4_K, 256, false, o);
        CHECK(tiny.dev_end == tiny.dev_begin, "tiny matrix: no GPU rows");
        const fpga::ShardSplit iq = fpga::shard_row_split("blk.3.x.weight", GgmlType::IQ3_XXS, 300, false, o);
        CHECK(iq.host_end == 0 && iq.dev_end == 300, "IQ3_XXS stays all on the GPU whatever the latency");
        o.gpu_lat_rows = 0.0;
        const fpga::ShardSplit plain = fpga::shard_row_split("blk.3.attn_q.weight", GgmlType::Q4_K, 8192, false, o);
        CHECK(std::fabs(static_cast<double>(plain.dev_end - plain.dev_begin) / 8192.0 - r.base_share) < 0.01, "gpu_lat_rows = 0 leaves the class share alone");
    }
    {   // calibration pipeline: real host kernels, fake GPU (4x the measured host speed, 50 us per call)
        ThreadPoolOptions to;
        to.n_threads = 2;
        ThreadPool pool(to);
        double host_seen = 0.0;
        const balance::Calibration c = balance::calibrate(pool, [&](const uint8_t* w, int64_t rows, int64_t k) {
            CHECK(w != nullptr && rows == 8192 && k == 2048, "probe gets the synthetic matrix");
            host_seen = 1.0;
            return std::make_pair(4.0 * 1e7, 50e-6);
        }, 8192, 2048, 4);
        CHECK(host_seen == 1.0, "GPU probe was called");
        CHECK(c.rates.host_rows_per_s > 1e4 && c.rates.host_rows_per_s < 1e10, "host speed measured");
        CHECK(std::fabs(c.result.base_share - 4e7 / (4e7 + c.rates.host_rows_per_s)) < 1e-9, "share follows the measured host rate");
        CHECK(std::fabs(c.result.lat_rows - 50e-6 * c.rates.host_rows_per_s) < 1e-6, "latency in host rows");
        std::printf("host %.2f Mrows/s on 2 threads (Q4_K, k=2048) -> with a 40 Mrows/s GPU: share %.2f, latency %.0f host rows\n",
                    c.rates.host_rows_per_s / 1e6, c.result.base_share, c.result.lat_rows);
    }
    std::printf("%s balance\n", g_fail ? "[FAIL]" : "[PASS]");
    return g_fail ? 1 : 0;
}

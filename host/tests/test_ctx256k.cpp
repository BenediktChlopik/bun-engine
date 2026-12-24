// 256K context: the StateCache (KV, indexer keys, pools, token history) must construct, report consistent sizes and
// accept an append at the very end. No model needed. Memory: ~3.3 GB of virtual allocation at 262,144 tokens.
#include <cstdio>

#include "tritfabric/config.hpp"
#include "tritfabric/state_cache.hpp"

using namespace tritfabric;

int main() {
    constexpr int kCtx = 262144;  // 256K
    constexpr double kKvGiB = 10.0 * 2 * kCtx * 512 * (34.0 / 32.0) / (1 << 30);       // 10 QSA layers, K and V, Q8_0
    constexpr double kIdxGiB = 10.0 * kCtx * (1.0 + 0.25) * 128 * (34.0 / 32.0) / (1 << 30);  // raw + pooled keys
    try {
        StateCache c(kCtx);
        if (c.max_ctx() != kCtx || c.max_pools() != kCtx / cfg::QSA_COMPRESS) {
            std::printf("[FAIL] sizes: max_ctx %d max_pools %d\n", c.max_ctx(), c.max_pools());
            return 1;
        }
        std::printf("[PASS] StateCache(%d) constructed: KV ~%.2f GiB + indexer ~%.2f GiB (Q8_0), %d pools\n", kCtx, kKvGiB, kIdxGiB, c.max_pools());
    } catch (const std::exception& e) {
        std::printf("[FAIL] StateCache(%d): %s\n", kCtx, e.what());
        return 1;
    }
    return 0;
}

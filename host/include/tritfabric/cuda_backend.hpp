// TritFabric - NVIDIA GPU as one more device of the accelerator pool (docs/gpu-pool.md).
//
// The GPU is shard `plan.shard_index` of a weighted shard set (fpga_packer.hpp: PlanOptions::shard_weights): next to
// the FPGA boards it owns one consecutive slice of every trunk / lm_head matrix's device rows, sized by its weight.
// It computes F32 / BF16 / Q4_K / Q6_K rows straight from their GGUF encoding (weights are uploaded once, lazily, on the
// first submit of each matrix, from MatmulDescriptor::weight_host) and returns the f32 outputs. It holds no routed
// experts (those stay on the FPGAs / host), so MoE offload is not supported here.
//
// Compiled only with -DTRITFABRIC_CUDA=ON (needs the CUDA toolkit). Not bit-identical to the host kernels.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "tritfabric/fpga_device_iface.hpp"
#include "tritfabric/fpga_packer.hpp"

namespace tritfabric::accel {

struct CudaOptions {
    int device = 0;
    int64_t vram_budget_mb = 0;  // 0 = 85 % of the free VRAM at construction
    bool quiet = false;          // no statistics line on destruction (calibration probes)
    fpga::PlanOptions plan;      // the pool's plan (split, shard_index = this GPU's shard, shard_count, shard_weights)
};

class CudaBackend final : public AcceleratorBackend {
public:
    explicit CudaBackend(const CudaOptions& o);
    ~CudaBackend() override;
    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    const char* name() const noexcept override;
    RowSplit plan_rows(const char* name, int32_t matrix_id, GgmlType type, int64_t n_rows, int64_t n_in) override;
    void submit(const MatmulDescriptor* descs, int n) override;
    void wait() override;
    bool supports_tickets() const noexcept override { return true; }
    uint64_t take_ticket() override;
    void wait_ticket(uint64_t ticket) override;

    std::string device_name() const;
    int64_t planned_bytes() const;  // VRAM the planned slices will occupy
    int64_t budget_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Measured speed of the GPU on a Q4_K matrix of `rows` x `k` (host weights `w`, 1 token): rows per second for a large
// matrix and the fixed cost of one call (a 64-row matrix), both including the activation / output transfers.
struct GpuRates {
    double rows_per_s = 0.0;
    double latency_s = 0.0;
};
GpuRates probe_gpu_rates(int device, const uint8_t* w, int64_t rows, int64_t k, int reps = 20);

}  // namespace tritfabric::accel

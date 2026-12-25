// bun-engine - the routed experts as a stand-alone service (docs/bantam.md).
//
// Bantam (llama.cpp on the GPU) computes everything but the routed experts; this class computes those: resident experts
// on the FPGA boards, the rest (only with a single board, whose DDR4 holds ~68 % of them) with the host's PTQ1_0 kernels.
// No trunk row ever goes to a board, so two boards hold all 10,240 experts and the host computes none.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bun_engine/engine.hpp"
#include "bun_engine/fpga_session.hpp"
#include "bun_engine/moe_ptq1.hpp"
#include "bun_engine/thread_pool.hpp"

namespace bun_engine {

struct ExpertServerOptions {
    std::string model;            // the original AitherZeal GGUF (owner of the PTQ1_0 experts)
    fpga::FpgaCliOptions fpga;    // mode Off = every expert on the host (no board; for tests and as a fallback)
    std::string hotness;          // expert ranking; only matters when the experts do not all fit on the boards
    int threads = 4;
    int max_tokens = 128;         // tokens per device batch (larger requests are cut)
};

struct ExpertStats {
    uint64_t calls = 0, slots = 0, device_slots = 0;
    double ms = 0.0;
};

class ExpertServer {
public:
    explicit ExpertServer(const ExpertServerOptions& o);
    ~ExpertServer();

    // Unweighted expert outputs of layer `il`: x = T rows of 2048 floats (ldx apart), sel(t, k) = sel[t * ld_sel + k] for
    // k < n_used (a multiple of 8), out[(t * n_used + k) * 2048 ...] = FFN_expert(x[t]). x and out must not overlap.
    void compute(int il, int T, const float* x, int64_t ldx, const int32_t* sel, int64_t ld_sel, int n_used, float* out);

    const ExpertStats& stats() const { return st_; }
    int resident_experts() const { return resident_; }  // on the boards, of 10,240

private:
    ExpertServerOptions o_;
    std::unique_ptr<Qwen4Model> model_;
    std::unique_ptr<ThreadPool> pool_;
    std::unique_ptr<fpga::FpgaSession> fpga_;
    std::unique_ptr<moe::RoutedMoe> moe_;
    std::vector<moe::ExpertSet> experts_;
    std::vector<int32_t> sel_;
    std::vector<uint8_t> on_dev_;
    std::vector<float> slots_;
    ExpertStats st_;
    int resident_ = 0;
};

}  // namespace bun_engine

#include "tritfabric/expert_server.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace tritfabric {

ExpertServer::ExpertServer(const ExpertServerOptions& o) : o_(o) {
    if (o_.model.empty()) throw std::runtime_error("no expert model given (TRITFABRIC_EXPERTS=<AitherZeal ... .gguf>)");
    o_.threads = std::max(1, o_.threads);
    o_.max_tokens = std::max(1, o_.max_tokens);
    model_ = std::make_unique<Qwen4Model>(o_.model);
    ThreadPoolOptions po;
    po.n_threads = o_.threads;
    po.pin_threads = false;  // llama.cpp's own threads share the cores
    po.spin_us = 200;
    pool_ = std::make_unique<ThreadPool>(po);
    experts_.reserve(cfg::N_LAYERS);
    for (const LayerWeights& lw : model_->w.layers) experts_.push_back(moe::expert_set(*lw.ffn_gate_exps, *lw.ffn_up_exps, *lw.ffn_down_exps));
    moe_ = std::make_unique<moe::RoutedMoe>(o_.max_tokens, o_.threads);

    if (o_.fpga.active()) {
        if (o_.fpga.gpu) throw std::runtime_error("--gpu does not apply here: Bantam owns the GPU");
        fpga::FpgaCliOptions f = o_.fpga;
        for (double& s : f.split.frac) s = 0.0;  // experts only: no trunk / lm_head row on a board
        f.split.out_frac = -1.0;
        f.split_given = true;
        f.prefill = fpga::FpgaCliOptions::Prefill::Off;
        fpga_ = std::make_unique<fpga::FpgaSession>(f, *model_, o_.model, o_.hotness, o_.threads);
        for (int c = 0; c < fpga_->n_cards(); ++c) {
            fpga_->card_backend(c).set_pool(pool_.get());
            resident_ += static_cast<int>(fpga_->card_map(c).n_slots);
        }
    }
    const size_t S = static_cast<size_t>(o_.max_tokens) * moe::kTopK;
    sel_.resize(S);
    on_dev_.resize(S);
}

ExpertServer::~ExpertServer() = default;

void ExpertServer::compute(int il, int T, const float* x, int64_t ldx, const int32_t* sel, int64_t ld_sel, int n_used, float* out) {
    constexpr int K8 = moe::kTopK;
    constexpr size_t E = static_cast<size_t>(moe::kE);
    if (il < 0 || il >= cfg::N_LAYERS || T < 1 || n_used < K8 || n_used % K8 != 0) throw std::invalid_argument("ExpertServer::compute: bad shape");
    const auto t0 = std::chrono::steady_clock::now();
    accel::AcceleratorBackend* dev = fpga_ ? fpga_->accel() : nullptr;
    const moe::ExpertSet& es = experts_[static_cast<size_t>(il)];
    // llama.cpp's warm-up pass selects all 256 experts per token: groups of 8 keep the kernels' and the ring's shapes
    const bool direct = n_used == K8;
    if (!direct) slots_.resize(static_cast<size_t>(o_.max_tokens) * K8 * E);
    for (int g = 0; g < n_used; g += K8) {
        for (int b = 0; b < T; b += o_.max_tokens) {
            const int n = std::min(o_.max_tokens, T - b);
            for (int t = 0; t < n; ++t)
                for (int k = 0; k < K8; ++k) {
                    const int32_t e = sel[(b + t) * ld_sel + g + k];
                    if (e < 0 || e >= cfg::N_EXPERTS) throw std::out_of_range("ExpertServer::compute: expert id out of range");
                    sel_[static_cast<size_t>(t * K8 + k)] = e;
                }
            const float* xb = x + b * ldx;
            float* dst = direct ? out + static_cast<size_t>(b) * K8 * E : slots_.data();
            const int S = n * K8;
            std::fill(on_dev_.begin(), on_dev_.begin() + S, uint8_t{0});
            const int n_dev = dev && dev->supports_moe_offload() ? dev->submit_moe_hot_experts(il, n, xb, ldx, sel_.data(), on_dev_.data(), dst) : 0;
            if (n_dev < S) moe_->forward_split_host(*pool_, es, n, xb, ldx, sel_.data(), on_dev_.data(), 0);
            if (n_dev > 0) dev->wait_moe_hot_experts();
            if (n_dev < S)
                for (int s = 0; s < S; ++s)
                    if (!on_dev_[static_cast<size_t>(s)]) std::memcpy(dst + static_cast<size_t>(s) * E, moe_->host_slot(s), E * sizeof(float));
            if (!direct)
                for (int t = 0; t < n; ++t)
                    std::memcpy(out + (static_cast<size_t>(b + t) * static_cast<size_t>(n_used) + static_cast<size_t>(g)) * E,
                                dst + static_cast<size_t>(t) * K8 * E, K8 * E * sizeof(float));
            st_.slots += static_cast<uint64_t>(S);
            st_.device_slots += static_cast<uint64_t>(n_dev);
        }
    }
    ++st_.calls;
    st_.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace tritfabric

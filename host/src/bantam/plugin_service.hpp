// The experts / feed-forward layers behind the plugin: one instance per process. Boards are opened by the first weight or the first MoE
// layer, because llama-fit-params and --list-devices only enumerate devices and must not touch a board.
#pragma once

#include <memory>
#include <mutex>
#include <string>

#include "ggml.h"
#include "tritfabric/dense_ffn.hpp"
#include "tritfabric/expert_server.hpp"
#include "tritfabric/kquant_experts.hpp"

namespace tritfabric::plugin {

struct Service {
    std::mutex mu;  // held by the callers

    dense::DenseFfn& dense(dense::Shape s);  // dense mode
    // Second and third mode. Failing must stop the program: the weights have no other home.
    kq::KquantExperts& kquant();
    bool has(int il) const { return kq_ && kq_->ready(il); }
    void adopt(int il, const ggml_tensor* gate, const ggml_tensor* up, const ggml_tensor* down);  // third mode: copy a layer from host memory to the boards
    ExpertServer* ptq1();                    // PTQ1_0 mode; nullptr after an error
    ~Service();                              // prints the statistics

private:
    std::unique_ptr<ExpertServer> srv_;
    std::unique_ptr<kq::KquantExperts> kq_;
    std::unique_ptr<dense::DenseFfn> ffn_;
    std::string error_;
};
Service& service();

}  // namespace tritfabric::plugin

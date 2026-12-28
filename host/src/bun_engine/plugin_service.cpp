#include "plugin_service.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "plugin_ops.hpp"

namespace bun_engine::plugin {

namespace {

int threads() { return std::atoi(env("BUN_ENGINE_THREADS", "4").c_str()); }

fpga::FpgaCliOptions board_options() {
    fpga::FpgaCliOptions f;
    std::vector<std::string> words{"bun-engine"};
    std::istringstream is(env("BUN_ENGINE_FPGA"));
    for (std::string w; is >> w;) words.push_back(w);
    std::vector<char*> argv;
    for (std::string& w : words) argv.push_back(w.data());
    for (int i = 1; i < static_cast<int>(argv.size()); ++i)
        if (!fpga::parse_fpga_option(static_cast<int>(argv.size()), argv.data(), i, f))
            throw std::invalid_argument(std::string("BUN_ENGINE_FPGA: unknown option ") + argv[static_cast<size_t>(i)]);
    return f;
}

std::vector<std::unique_ptr<fpga::FpgaTransport>> open_boards(const fpga::FpgaCliOptions& f) {
    if (!f.active()) throw std::runtime_error("BUN_ENGINE_LAYERS / _FFN_LAYERS need a board (BUN_ENGINE_FPGA=\"--fpga --fpga-cards N\")");
    std::vector<std::unique_ptr<fpga::FpgaTransport>> t;
    for (int i = 0; i < f.cards; ++i) {
        if (f.mode == fpga::FpgaCliOptions::Mode::Mock) {
            fpga::MockOptions mo;
            mo.numerics = f.mock_dsp ? fpga::MockNumerics::kDsp : fpga::MockNumerics::kM3;
            mo.compute_threads = 2;
            mo.unpack_cache_bytes = 0;
            mo.temp_c = f.mock_temp_c;
            mo.hot_after = f.mock_hot_after;
            mo.fail_after = f.mock_fail_after;
            t.push_back(std::make_unique<fpga::MockFpgaTransport>(mo));
        } else {
            fpga::LinuxVfioOptions lo;
            lo.index = i;
            t.push_back(std::make_unique<fpga::LinuxVfioTransport>(lo));
        }
    }
    return t;
}

// RAM that the experts may take without pushing out the rest of the model
size_t spare_ram() {
    std::ifstream f("/proc/meminfo");
    for (std::string key, unit; f >> key;) {
        size_t kib = 0;
        f >> kib;
        std::getline(f, unit);
        if (key == "MemAvailable:") return kib * 1024 > kq::kReservedRam ? kib * 1024 - kq::kReservedRam : 0;
    }
    return 0;
}

}  // namespace

dense::DenseFfn& Service::dense(dense::Shape s) {
    if (!ffn_) {
        const auto f = board_options();
        ffn_ = std::make_unique<dense::DenseFfn>(open_boards(f), ffn_layers(), s, threads());
        std::fprintf(stderr, "[bun-engine] %zu feed-forward layers (%d x %d) go to %d FPGA board(s)\n", ffn_layers().size(), s.n_embd, s.n_ff, f.cards);
    }
    if (!(ffn_->shape() == s)) throw std::runtime_error("feed-forward layers of different shapes");
    return *ffn_;
}

kq::KquantExperts& Service::kquant() {
    if (kq_) return *kq_;
    const auto f = board_options();
    kq::CpuOptions cpu;
    cpu.allow = env("BUN_ENGINE_CPU_ROWS", "1") != "0";
    const std::string bw = env("BUN_ENGINE_CPU_BW", "0");
    cpu.speed = bw == "auto" ? kq::CpuOptions::kMeasure : 1e9 * std::max(0.0, std::atof(bw.c_str()));
    cpu.extra_ram = spare_ram();
    auto ex = std::make_unique<kq::KquantExperts>(open_boards(f), kq_layers(), threads(), cpu);
    if (const std::string path = env("BUN_ENGINE_EXPERT_GROUPS"); !path.empty())
        std::fprintf(stderr, "[bun-engine] experts of %d layers grouped as in %s\n", ex->order_from(path), path.c_str());
    kq_ = std::move(ex);
    const kq::RowPlan& p = kq_->rows();
    std::fprintf(stderr, "[bun-engine] %zu expert layers go to %d FPGA board(s), %.0f %% of their weights to the CPU (%.1f GiB of RAM)\n", kq_layers().size(), f.cards,
                 100.0 * p.cpu_share(), static_cast<double>(p.cpu_bytes(static_cast<int>(kq_layers().size()))) / (1 << 30));
    if (p.cpu_speed > 0)
        std::fprintf(stderr, "[bun-engine] CPU: %.1f GB/s on Q4_K rows with %d threads%s\n", p.cpu_speed / 1e9, threads(), p.moved ? ", so it takes more rows than the boards leave over" : "");
    return *kq_;
}

void Service::adopt(int il, const ggml_tensor* gate, const ggml_tensor* up, const ggml_tensor* down) {
    using kq::Part;
    const std::pair<Part, const ggml_tensor*> parts[] = {{Part::Gate, gate}, {Part::Up, up}, {Part::Down, down}};
    for (const auto& [part, w] : parts) {
        int l = -1;
        if (weight_role(w, &l) == Role::None || l != il || !w->data) throw std::runtime_error("the experts of this layer are not in host memory");
        kquant().load(il, part, w->type, static_cast<const uint8_t*>(w->data));
    }
}

Service::~Service() {
    if (ffn_ && ffn_->stats().calls) {
        const auto& s = ffn_->stats();
        std::fprintf(stderr, "[bun-engine] FFN: %llu layer calls on the FPGAs, %llu tokens x layers, %.3f ms per call, %.3f ms of it waiting for the boards\n",
                     static_cast<unsigned long long>(s.calls), static_cast<unsigned long long>(s.tokens), s.ms / static_cast<double>(s.calls), s.wait_ms / static_cast<double>(s.calls));
    }
    if (kq_) {
        const auto& s = kq_->stats();
        std::fprintf(stderr, "[bun-engine] experts: %llu MoE layer calls on the FPGAs, %llu expert runs, %.1f ms (%.3f ms per call, %.3f ms of it waiting for the boards)\n",
                     static_cast<unsigned long long>(s.calls), static_cast<unsigned long long>(s.runs), s.ms, s.calls ? s.ms / static_cast<double>(s.calls) : 0.0,
                     s.calls ? s.wait_ms / static_cast<double>(s.calls) : 0.0);
    }
    if (!srv_) return;
    const auto& s = srv_->stats();
    std::fprintf(stderr, "[bun-engine] experts: %llu MoE layer calls, %llu expert runs, %.1f %% on the FPGAs, %.1f ms (%.3f ms per call)\n",
                 static_cast<unsigned long long>(s.calls), static_cast<unsigned long long>(s.slots),
                 s.slots ? 100.0 * static_cast<double>(s.device_slots) / static_cast<double>(s.slots) : 0.0, s.ms,
                 s.calls ? s.ms / static_cast<double>(s.calls) : 0.0);
}
    ExpertServer* Service::ptq1() {
        if (srv_) return srv_.get();
        if (!error_.empty()) return nullptr;
        try {
            ExpertServerOptions o;
            o.model = env("BUN_ENGINE_EXPERTS");
            o.hotness = env("BUN_ENGINE_HOTNESS");
            o.threads = std::atoi(env("BUN_ENGINE_THREADS", "4").c_str());
            o.fpga = board_options();
            srv_ = std::make_unique<ExpertServer>(o);
            if (o.fpga.active())
                std::fprintf(stderr, "[bun-engine] experts on %d FPGA board(s): %d of %d resident%s\n", o.fpga.cards, srv_->resident_experts(),
                             cfg::N_LAYERS * cfg::N_EXPERTS,
                             srv_->resident_experts() < cfg::N_LAYERS * cfg::N_EXPERTS ? ", the rest runs on the host CPU" : "");
            else
                std::fprintf(stderr, "[bun-engine] experts on the host CPU (BUN_ENGINE_FPGA is empty: no board in use)\n");
        } catch (const std::exception& e) {
            error_ = e.what();
            std::fprintf(stderr, "[bun-engine] ERROR: the expert backend did not start: %s\n", error_.c_str());
        }
        return srv_.get();
    }

Service& service() {
    static Service s;
    return s;
}

}  // namespace bun_engine::plugin

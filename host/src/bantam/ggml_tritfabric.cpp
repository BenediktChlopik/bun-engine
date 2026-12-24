// libggml-tritfabric.so - TritFabric as an out-of-tree ggml backend (docs/bantam.md).
//
// Bantam's llama.cpp loads it through GGML_BACKEND_PATH, llama.cpp's own hook for external backends: neither Bantam nor
// llama.cpp is patched. It registers one ACCEL device that claims exactly four ops per MoE layer,
//     up = MUL_MAT_ID(ffn_up_exps, x, ids)   gate = MUL_MAT_ID(ffn_gate_exps, x, ids)
//     h  = SWIGLU(gate, up)                  down = MUL_MAT_ID(ffn_down_exps, h, ids)
// and computes them as ONE fused expert FFN (what an FPGA descriptor does) when it reaches `down`. The router, the
// router-weighted sum, the shared expert and the whole trunk stay with the other backends, i.e. on the GPU.
//
// llama.cpp builds with linked-in backends (Bantam's) read GGML_BACKEND_PATH only when a device option is parsed: the
// launcher passes a no-op `-ot` rule for that.
//
// The expert tensors llama.cpp sees are placeholders (scripts/make_trunk_gguf.py: type q1_0, poisoned with NaN); the real
// PTQ1_0 experts come from TRITFABRIC_EXPERTS. up / gate / h are never materialised, only `down` is.
//
// Environment:
//   TRITFABRIC_EXPERTS   the original AitherZeal GGUF (required)
//   TRITFABRIC_FPGA      options of tritfabric's --fpga family, e.g. "--fpga --fpga-cards 3 --fpga-images DIR"
//                        ("" = no board, experts on the host CPU)
//   TRITFABRIC_HOTNESS   expert ranking (needed with --fpga)
//   TRITFABRIC_THREADS   host threads of the expert path (default 4)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "tritfabric/expert_server.hpp"

namespace {

using tritfabric::ExpertServer;
using tritfabric::ExpertServerOptions;

constexpr int64_t kEmbd = tritfabric::moe::kE, kFf = tritfabric::moe::kFF, kNExp = tritfabric::moe::kNExp;

std::string env(const char* k, const char* dflt = "") {
    const char* v = std::getenv(k);
    return v && *v ? v : dflt;
}

bool is_view_op(ggml_op op) { return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE; }

// ---- which ops are ours ---------------------------------------------------------------------------

enum class Role { None, Up, Gate, Down };

Role weight_role(const ggml_tensor* w, int* il) {
    if (!w || w->type != GGML_TYPE_Q1_0 || w->ne[2] != kNExp) return Role::None;  // only the placeholders
    int l = -1, n = 0;
    char kind[8] = {};
    if (std::sscanf(w->name, "blk.%d.ffn_%7[a-z]_exps.weight%n", &l, kind, &n) != 2 || n == 0 || l < 0 || l >= tritfabric::cfg::N_LAYERS) return Role::None;
    if (il) *il = l;
    const bool in = w->ne[0] == kEmbd && w->ne[1] == kFf;
    if (in && !std::strcmp(kind, "up")) return Role::Up;
    if (in && !std::strcmp(kind, "gate")) return Role::Gate;
    if (w->ne[0] == kFf && w->ne[1] == kEmbd && !std::strcmp(kind, "down")) return Role::Down;
    return Role::None;
}

Role op_role(const ggml_tensor* op, int* il = nullptr) {
    if (!op || op->op != GGML_OP_MUL_MAT_ID || op->src[3] || op->src[4]) return Role::None;  // no per-expert scales
    return weight_role(op->src[0], il);
}

bool is_expert_glu(const ggml_tensor* op) {
    if (op->op != GGML_OP_GLU || ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU || op->op_params[1] != 0) return false;
    int a = -1, b = -2;
    return op_role(op->src[0], &a) == Role::Gate && op_role(op->src[1], &b) == Role::Up && a == b;
}

// ---- the experts (one instance per process, opened on the first MoE layer: llama-fit-params and --list-devices only
// ---- enumerate devices and must not touch a board)

struct Service {
    std::mutex mu;
    std::unique_ptr<ExpertServer> srv;
    std::string error;
    ~Service() {
        if (!srv) return;
        const auto& s = srv->stats();
        std::fprintf(stderr, "[tritfabric] experts: %llu MoE layer calls, %llu expert runs, %.1f %% on the FPGAs, %.1f ms (%.3f ms per call)\n",
                     static_cast<unsigned long long>(s.calls), static_cast<unsigned long long>(s.slots),
                     s.slots ? 100.0 * static_cast<double>(s.device_slots) / static_cast<double>(s.slots) : 0.0, s.ms,
                     s.calls ? s.ms / static_cast<double>(s.calls) : 0.0);
    }
    ExpertServer* get() {
        if (srv) return srv.get();
        if (!error.empty()) return nullptr;
        try {
            ExpertServerOptions o;
            o.model = env("TRITFABRIC_EXPERTS");
            o.hotness = env("TRITFABRIC_HOTNESS");
            o.threads = std::atoi(env("TRITFABRIC_THREADS", "4").c_str());
            std::vector<std::string> words{"tritfabric"};
            std::istringstream is(env("TRITFABRIC_FPGA"));
            for (std::string w; is >> w;) words.push_back(w);
            std::vector<char*> argv;
            for (std::string& w : words) argv.push_back(w.data());
            for (int i = 1; i < static_cast<int>(argv.size()); ++i)
                if (!tritfabric::fpga::parse_fpga_option(static_cast<int>(argv.size()), argv.data(), i, o.fpga))
                    throw std::invalid_argument(std::string("TRITFABRIC_FPGA: unknown option ") + argv[static_cast<size_t>(i)]);
            srv = std::make_unique<ExpertServer>(o);
            if (o.fpga.active())
                std::fprintf(stderr, "[tritfabric] experts on %d FPGA board(s): %d of %d resident%s\n", o.fpga.cards, srv->resident_experts(),
                             tritfabric::cfg::N_LAYERS * tritfabric::cfg::N_EXPERTS,
                             srv->resident_experts() < tritfabric::cfg::N_LAYERS * tritfabric::cfg::N_EXPERTS ? ", the rest runs on the host CPU" : "");
            else
                std::fprintf(stderr, "[tritfabric] experts on the host CPU (TRITFABRIC_FPGA is empty: no board in use)\n");
        } catch (const std::exception& e) {
            error = e.what();
            std::fprintf(stderr, "[tritfabric] ERROR: the expert backend did not start: %s\n", error.c_str());
        }
        return srv.get();
    }
};

Service& service() {
    static Service s;
    return s;
}

// ---- backend --------------------------------------------------------------------------------------

struct Context {
    // x of the layer in flight: the graph allocator may reuse its memory once `up` and `gate` are done, before `down` runs
    std::vector<float> x;
    int il = -1;
    int64_t n_tokens = 0;
};

const char* be_name(ggml_backend_t) { return "TRITFABRIC"; }
void be_free(ggml_backend_t b) {
    delete static_cast<Context*>(b->context);
    delete b;
}

const float* row_f32(const ggml_tensor* t, int64_t i2) { return reinterpret_cast<const float*>(static_cast<const char*>(t->data) + i2 * static_cast<int64_t>(t->nb[2])); }

ggml_status be_compute(ggml_backend_t b, ggml_cgraph* g) {
    Context& c = *static_cast<Context*>(b->context);
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        ggml_tensor* n = ggml_graph_node(g, i);
        if (n->op == GGML_OP_NONE || is_view_op(n->op) || ggml_is_empty(n)) continue;
        int il = -1;
        const Role r = op_role(n, &il);
        if (r == Role::Up || r == Role::Gate) {
            const ggml_tensor* x = n->src[1];  // [2048, 1, T]
            if (c.il == il && c.n_tokens == x->ne[2]) continue;  // second of the pair, same x
            c.il = il;
            c.n_tokens = x->ne[2];
            c.x.resize(static_cast<size_t>(c.n_tokens * kEmbd));
            for (int64_t t = 0; t < c.n_tokens; ++t) std::memcpy(c.x.data() + t * kEmbd, row_f32(x, t), static_cast<size_t>(kEmbd) * sizeof(float));
        } else if (r == Role::Down) {
            const ggml_tensor* ids = n->src[2];  // [n_used, T], possibly a strided view of the argsort
            if (c.il != il || c.n_tokens != ids->ne[1]) {
                std::fprintf(stderr, "[tritfabric] ERROR: layer %d: down projection without its gate / up\n", il);
                return GGML_STATUS_FAILED;
            }
            c.il = -1;  // consumed, also when the computation fails
            std::lock_guard<std::mutex> lock(service().mu);
            ExpertServer* s = service().get();
            if (!s) return GGML_STATUS_FAILED;
            try {
                s->compute(il, static_cast<int>(c.n_tokens), c.x.data(), kEmbd, static_cast<const int32_t*>(ids->data),
                           static_cast<int64_t>(ids->nb[1] / sizeof(int32_t)), static_cast<int>(ids->ne[0]), static_cast<float*>(n->data));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[tritfabric] ERROR: layer %d: %s\n", il, e.what());
                return GGML_STATUS_FAILED;
            }
        } else if (!is_expert_glu(n)) {
            std::fprintf(stderr, "[tritfabric] ERROR: unexpected op %s (%s)\n", ggml_op_name(n->op), n->name);
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

ggml_guid_t be_guid() {
    static ggml_guid g = {0x74, 0x72, 0x69, 0x74, 0x66, 0x61, 0x62, 0x72, 0x69, 0x63, 0x2d, 0x65, 0x78, 0x70, 0x72, 0x74};
    return &g;
}

// ---- device ---------------------------------------------------------------------------------------

const char* dev_name(ggml_backend_dev_t) { return "TRITFABRIC"; }
const char* dev_desc(ggml_backend_dev_t) { return "TritFabric routed experts (Microsoft FPGA 1768 / host PTQ1_0)"; }
void dev_memory(ggml_backend_dev_t, size_t* f, size_t* t) { *f = *t = 0; }
enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }
void dev_props(ggml_backend_dev_t d, ggml_backend_dev_props* p) {
    p->name = dev_name(d);
    p->description = dev_desc(d);
    p->type = dev_type(d);
    dev_memory(d, &p->memory_free, &p->memory_total);
    p->caps = {};
}
ggml_backend_t dev_init(ggml_backend_dev_t d, const char*) {
    ggml_backend_i i{};
    i.get_name = be_name;
    i.free = be_free;
    i.graph_compute = be_compute;
    return new ggml_backend{be_guid(), i, d, new Context};
}
// plain host memory, like the BLAS backend: no buffer type of our own, `-cmoe` finds the experts where it always puts them
ggml_backend_buffer_type_t dev_buft(ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); }
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return ggml_backend_buft_is_host(b); }
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) {
    if (op->op == GGML_OP_NONE || is_view_op(op->op)) return true;
    const Role r = op_role(op);
    if (r != Role::None) {
        const ggml_tensor *x = op->src[1], *ids = op->src[2];
        if (op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || ids->ne[0] % 8 != 0 || ids->ne[2] != 1) return false;
        return r == Role::Down ? x->ne[1] == ids->ne[0] : x->ne[1] == 1;
    }
    return is_expert_glu(op);
}

ggml_backend_dev_t device();

const char* reg_name(ggml_backend_reg_t) { return "TRITFABRIC"; }
size_t reg_count(ggml_backend_reg_t) { return 1; }
ggml_backend_dev_t reg_dev(ggml_backend_reg_t, size_t) { return device(); }

ggml_backend_reg_t registry() {
    static ggml_backend_reg r = [] {
        ggml_backend_reg x{};
        x.api_version = GGML_BACKEND_API_VERSION;
        x.iface.get_name = reg_name;
        x.iface.get_device_count = reg_count;
        x.iface.get_device = reg_dev;
        return x;
    }();
    return &r;
}

ggml_backend_dev_t device() {
    static ggml_backend_device d = [] {
        ggml_backend_device x{};
        x.iface.get_name = dev_name;
        x.iface.get_description = dev_desc;
        x.iface.get_memory = dev_memory;
        x.iface.get_type = dev_type;
        x.iface.get_props = dev_props;
        x.iface.init_backend = dev_init;
        x.iface.get_buffer_type = dev_buft;
        x.iface.supports_op = dev_supports_op;
        x.iface.supports_buft = dev_supports_buft;
        x.reg = registry();
        return x;
    }();
    return &d;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) ggml_backend_reg_t ggml_backend_init(void) { return registry(); }

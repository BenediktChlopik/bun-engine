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
// Second mode, for ordinary quants (UD-IQ3_XXS ...; kquant_experts.hpp): TRITFABRIC_LAYERS names layers whose IQ3 / Q4_K experts
// go to the boards' Q4_K engine. Those tensors are placed in this backend's buffer type (LLAMA_ARG_OVERRIDE_TENSOR=
// "<regex>=TRITFABRIC"); llama.cpp then hands us their data while it loads the model, and it goes straight to board memory.
//
// Third mode (TRITFABRIC_MISSES=1 with TRITFABRIC_LAYERS): the experts stay in host memory and the GPU keeps llama.cpp's expert cache;
// the boards hold a copy and compute the misses that the cache leaves to the "CPU" (--moe-cache-cpu-share). llama.cpp marks them with
// ids from a map that is -1 for every other expert. The copy of a layer is made at its first miss.
//
// Dense mode (TRITFABRIC_FFN_LAYERS; dense_ffn.hpp, docs/muse.md): whole feed-forward blocks of a dense model with Q4_K weights,
//     up = MUL_MAT(ffn_up, x)   gate = SILU(MUL_MAT(ffn_gate, x))   down = MUL_MAT(ffn_down, MUL(gate, up))
// placed like the experts of the second mode (buffer type TRITFABRIC) and again computed as one op at `down`.
//
// Environment:
//   TRITFABRIC_FFN_LAYERS  "20,21,..." selects the dense mode (only TRITFABRIC_FPGA and _THREADS apply besides)
//   TRITFABRIC_LAYERS    "0,1,2,..." selects the second mode (then TRITFABRIC_EXPERTS / _HOTNESS are not used)
//   TRITFABRIC_MISSES    1 = third mode
//   TRITFABRIC_CPU_ROWS  0 = the CPU may not compute any expert rows (default 1: it takes what the boards cannot hold)
//   TRITFABRIC_EXPERTS   the original AitherZeal GGUF (required)
//   TRITFABRIC_FPGA      options of tritfabric's --fpga family, e.g. "--fpga --fpga-cards 3 --fpga-images DIR"
//                        ("" = no board, experts on the host CPU)
//   TRITFABRIC_HOTNESS   expert ranking (needed with --fpga)
//   TRITFABRIC_THREADS   host threads of the expert path (default 4)
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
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
#include "tritfabric/dense_ffn.hpp"
#include "tritfabric/expert_server.hpp"
#include "tritfabric/kquant_experts.hpp"

namespace {

using tritfabric::ExpertServer;
using tritfabric::ExpertServerOptions;

constexpr int64_t kEmbd = tritfabric::moe::kE, kFf = tritfabric::moe::kFF, kNExp = tritfabric::moe::kNExp;

std::string env(const char* k, const char* dflt = "") {
    const char* v = std::getenv(k);
    return v && *v ? v : dflt;
}

bool is_view_op(ggml_op op) { return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE; }

std::vector<int> layer_list(const char* name) {
    std::vector<int> r;
    std::istringstream is(env(name));
    for (std::string w; std::getline(is, w, ',');)
        if (!w.empty()) r.push_back(std::atoi(w.c_str()));
    return r;
}
// layers of the dense mode
const std::vector<int>& ffn_layers() {
    static const std::vector<int> v = layer_list("TRITFABRIC_FFN_LAYERS");
    return v;
}
bool dense_mode() { return !ffn_layers().empty(); }
// layers of the second mode; empty = PTQ1_0 mode
const std::vector<int>& kq_layers() {
    static const std::vector<int> v = dense_mode() ? std::vector<int>{} : layer_list("TRITFABRIC_LAYERS");
    return v;
}
bool kq_mode() { return !kq_layers().empty(); }
bool miss_mode() {
    static const bool v = kq_mode() && env("TRITFABRIC_MISSES") == "1";
    return v;
}
static_assert(GGML_TYPE_Q4_K == tritfabric::kq::kTypeQ4K && GGML_TYPE_IQ3_XXS == tritfabric::kq::kTypeIq3Xxs && GGML_TYPE_IQ3_S == tritfabric::kq::kTypeIq3S);

// ---- which ops are ours ---------------------------------------------------------------------------

enum class Role { None, Up, Gate, Down };

// dense mode: a 2-D Q4_K tensor blk.N.ffn_{gate,up,down}.weight of a listed layer
Role ffn_role(const ggml_tensor* w, int* il) {
    if (!w || w->ne[2] != 1 || w->ne[3] != 1 || w->type != GGML_TYPE_Q4_K) return Role::None;
    int l = -1, n = 0;
    char kind[8] = {};
    if (std::sscanf(w->name, "blk.%d.ffn_%7[a-z].weight%n", &l, kind, &n) != 2 || n == 0 || w->name[n]) return Role::None;
    if (std::find(ffn_layers().begin(), ffn_layers().end(), l) == ffn_layers().end()) return Role::None;
    if (il) *il = l;
    const Role r = !std::strcmp(kind, "up") ? Role::Up : !std::strcmp(kind, "gate") ? Role::Gate : !std::strcmp(kind, "down") ? Role::Down : Role::None;
    const auto a = static_cast<int>(w->ne[0]), b = static_cast<int>(w->ne[1]);
    return tritfabric::dense::supported(r == Role::Down ? tritfabric::dense::Shape{b, a} : tritfabric::dense::Shape{a, b}) ? r : Role::None;
}

Role weight_role(const ggml_tensor* w, int* il) {
    if (dense_mode()) return ffn_role(w, il);
    if (!w || w->ne[2] != kNExp) return Role::None;
    if (kq_mode() ? !tritfabric::kq::convertible(w->type) : w->type != GGML_TYPE_Q1_0) return Role::None;  // (q1_0: the placeholders)
    int l = -1, n = 0;
    char kind[8] = {};
    if (std::sscanf(w->name, "blk.%d.ffn_%7[a-z]_exps.weight%n", &l, kind, &n) != 2 || n == 0 || l < 0 || l >= (kq_mode() ? 256 : tritfabric::cfg::N_LAYERS)) return Role::None;  // (256: room for the MTP draft layer, blk.40)
    if (kq_mode() && std::find(kq_layers().begin(), kq_layers().end(), l) == kq_layers().end()) return Role::None;
    if (il) *il = l;
    const bool in = w->ne[0] == kEmbd && w->ne[1] == kFf;
    if (in && !std::strcmp(kind, "up")) return Role::Up;
    if (in && !std::strcmp(kind, "gate")) return Role::Gate;
    if (w->ne[0] == kFf && w->ne[1] == kEmbd && !std::strcmp(kind, "down")) return Role::Down;
    return Role::None;
}

// ids looked up in the cache's map of misses; every other use of a host expert (prompts) belongs to the GPU
bool are_miss_ids(const ggml_tensor* t) {
    for (int i = 0; t && i < 8; ++i) {
        if (!std::strncmp(t->name, "moe_cache.cpu_map", 17)) return true;
        t = t->view_src ? t->view_src : t->src[0];
    }
    return false;
}

Role op_role(const ggml_tensor* op, int* il = nullptr) {
    if (dense_mode()) return op && op->op == GGML_OP_MUL_MAT ? ffn_role(op->src[0], il) : Role::None;
    if (!op || op->op != GGML_OP_MUL_MAT_ID || op->src[3] || op->src[4]) return Role::None;  // no per-expert scales
    if (miss_mode() && !are_miss_ids(op->src[2])) return Role::None;
    return weight_role(op->src[0], il);
}

bool is_expert_glu(const ggml_tensor* op) {
    if (op->op != GGML_OP_GLU || ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU || op->op_params[1] != 0) return false;
    int a = -1, b = -2;
    return op_role(op->src[0], &a) == Role::Gate && op_role(op->src[1], &b) == Role::Up && a == b;
}

// dense mode: the ops between gate / up and down; they are part of the fused FFN
bool is_ffn_silu(const ggml_tensor* op, int* il) { return op && op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_SILU && op_role(op->src[0], il) == Role::Gate; }
bool is_ffn_mul(const ggml_tensor* op, int* il) {
    if (!op || op->op != GGML_OP_MUL) return false;
    int a = -1, b = -2;
    const bool ok = (is_ffn_silu(op->src[0], &a) && op_role(op->src[1], &b) == Role::Up) || (is_ffn_silu(op->src[1], &a) && op_role(op->src[0], &b) == Role::Up);
    if (il) *il = a;
    return ok && a == b;
}
bool is_glue(const ggml_tensor* op) { return dense_mode() ? is_ffn_silu(op, nullptr) || is_ffn_mul(op, nullptr) : is_expert_glu(op); }

// ---- the experts (one instance per process, opened on the first MoE layer: llama-fit-params and --list-devices only
// ---- enumerate devices and must not touch a board)

struct Service {
    std::mutex mu;
    std::unique_ptr<ExpertServer> srv;
    std::unique_ptr<tritfabric::kq::KquantExperts> kq;
    std::unique_ptr<tritfabric::dense::DenseFfn> ffn;
    std::string error;

    static tritfabric::fpga::FpgaCliOptions board_options() {
        tritfabric::fpga::FpgaCliOptions f;
        std::vector<std::string> words{"tritfabric"};
        std::istringstream is(env("TRITFABRIC_FPGA"));
        for (std::string w; is >> w;) words.push_back(w);
        std::vector<char*> argv;
        for (std::string& w : words) argv.push_back(w.data());
        for (int i = 1; i < static_cast<int>(argv.size()); ++i)
            if (!tritfabric::fpga::parse_fpga_option(static_cast<int>(argv.size()), argv.data(), i, f))
                throw std::invalid_argument(std::string("TRITFABRIC_FPGA: unknown option ") + argv[static_cast<size_t>(i)]);
        return f;
    }

    static std::vector<std::unique_ptr<tritfabric::fpga::FpgaTransport>> open_boards(const tritfabric::fpga::FpgaCliOptions& f) {
        using namespace tritfabric;
        if (!f.active()) throw std::runtime_error("TRITFABRIC_LAYERS / _FFN_LAYERS need a board (TRITFABRIC_FPGA=\"--fpga --fpga-cards N\")");
        std::vector<std::unique_ptr<fpga::FpgaTransport>> t;
        for (int i = 0; i < f.cards; ++i) {
            if (f.mode == fpga::FpgaCliOptions::Mode::Mock) {
                fpga::MockOptions mo;
                mo.numerics = f.mock_dsp ? fpga::MockNumerics::kDsp : fpga::MockNumerics::kM3;
                mo.compute_threads = 2;
                mo.unpack_cache_bytes = 0;
                mo.strict_act_rows = dense_mode();  // KNOWN ISSUE of the expert path, see kquant()
                t.push_back(std::make_unique<fpga::MockFpgaTransport>(mo));
            } else {
                fpga::LinuxVfioOptions lo;
                lo.index = i;
                t.push_back(std::make_unique<fpga::LinuxVfioTransport>(lo));
            }
        }
        return t;
    }

    // Opened by the first FFN tensor llama.cpp loads
    tritfabric::dense::DenseFfn& dense(tritfabric::dense::Shape s) {
        if (!ffn) {
            const auto f = board_options();
            ffn = std::make_unique<tritfabric::dense::DenseFfn>(open_boards(f), ffn_layers(), s, std::atoi(env("TRITFABRIC_THREADS", "4").c_str()));
            std::fprintf(stderr, "[tritfabric] %zu feed-forward layers (%d x %d) go to %d FPGA board(s)\n", ffn_layers().size(), s.n_embd, s.n_ff, f.cards);
        }
        if (!(ffn->shape() == s)) throw std::runtime_error("feed-forward layers of different shapes");
        return *ffn;
    }

    // Opened by the first expert tensor llama.cpp loads. Failing here must stop the program: the weights have no other home.
    tritfabric::kq::KquantExperts& kquant() {
        using namespace tritfabric;
        if (kq) return *kq;
        const fpga::FpgaCliOptions f = board_options();
        auto t = open_boards(f);
        if (f.mode != fpga::FpgaCliOptions::Mode::Mock)
            std::fprintf(stderr, "[tritfabric] WARNING: the shipped bitstream should refuse the 512-column down matrices of these experts (error flags with bit 2 set); "
                                 "see \"Known issue\" in docs/muse.md\n");
        kq = std::make_unique<kq::KquantExperts>(std::move(t), kq_layers(), std::atoi(env("TRITFABRIC_THREADS", "4").c_str()), env("TRITFABRIC_CPU_ROWS", "1") != "0");
        std::fprintf(stderr, "[tritfabric] %zu expert layers go to %d FPGA board(s), %.0f %% of their rows to the CPU\n", kq_layers().size(), f.cards, 100.0 * kq->rows().cpu_share());
        return *kq;
    }

    bool has(int il) const { return kq && kq->ready(il); }
    // third mode: copy a layer from host memory to the boards
    void adopt(int il, const ggml_tensor* gate, const ggml_tensor* up, const ggml_tensor* down) {
        using tritfabric::kq::Part;
        const std::pair<Part, const ggml_tensor*> parts[] = {{Part::Gate, gate}, {Part::Up, up}, {Part::Down, down}};
        for (const auto& [part, w] : parts) {
            int l = -1;
            if (weight_role(w, &l) == Role::None || l != il || !w->data) throw std::runtime_error("the experts of this layer are not in host memory");
            kquant().load(il, part, w->type, static_cast<const uint8_t*>(w->data));
        }
    }

    ~Service() {
        if (ffn && ffn->stats().calls) {
            const auto& s = ffn->stats();
            std::fprintf(stderr, "[tritfabric] FFN: %llu layer calls on the FPGAs, %llu tokens x layers, %.3f ms per call, %.3f ms of it waiting for the boards\n",
                         static_cast<unsigned long long>(s.calls), static_cast<unsigned long long>(s.tokens), s.ms / static_cast<double>(s.calls), s.wait_ms / static_cast<double>(s.calls));
        }
        if (kq) {
            const auto& s = kq->stats();
            std::fprintf(stderr, "[tritfabric] experts: %llu MoE layer calls on the FPGAs, %llu expert runs, %.1f ms (%.3f ms per call, %.3f ms of it waiting for the boards)\n",
                         static_cast<unsigned long long>(s.calls), static_cast<unsigned long long>(s.runs), s.ms, s.calls ? s.ms / static_cast<double>(s.calls) : 0.0,
                         s.calls ? s.wait_ms / static_cast<double>(s.calls) : 0.0);
        }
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
            o.fpga = board_options();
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
    const ggml_tensor *gate = nullptr, *up = nullptr;  // third mode: the weights of the layer in flight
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

bool none_selected(const ggml_tensor* ids) {
    for (int64_t t = 0; t < ids->ne[1]; ++t)
        for (int64_t k = 0; k < ids->ne[0]; ++k)
            if (*reinterpret_cast<const int32_t*>(static_cast<const char*>(ids->data) + t * static_cast<int64_t>(ids->nb[1]) + k * static_cast<int64_t>(ids->nb[0])) >= 0) return false;
    return true;
}

ggml_status dense_compute(Context& c, ggml_cgraph* g) {
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        ggml_tensor* n = ggml_graph_node(g, i);
        if (n->op == GGML_OP_NONE || is_view_op(n->op) || ggml_is_empty(n) || is_glue(n)) continue;
        int il = -1;
        const Role r = op_role(n, &il);
        if (r == Role::Up || r == Role::Gate) {
            const ggml_tensor* x = n->src[1];  // [n_embd, T]
            if (c.il == il && c.n_tokens == x->ne[1]) continue;  // second of the pair, same x
            c.il = il;
            c.n_tokens = x->ne[1];
            c.x.resize(static_cast<size_t>(ggml_nelements(x)));
            for (int64_t t = 0; t < x->ne[1]; ++t)
                std::memcpy(c.x.data() + t * x->ne[0], static_cast<const char*>(x->data) + t * static_cast<int64_t>(x->nb[1]), static_cast<size_t>(x->ne[0]) * sizeof(float));
        } else if (r == Role::Down && c.il == il && c.n_tokens == n->ne[1]) {
            c.il = -1;  // consumed, also when the computation fails
            const int e = static_cast<int>(n->src[0]->ne[1]), ff = static_cast<int>(n->src[0]->ne[0]);
            std::lock_guard<std::mutex> lock(service().mu);
            try {
                service().dense({e, ff}).compute(il, static_cast<int>(c.n_tokens), c.x.data(), e, static_cast<float*>(n->data));
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[tritfabric] ERROR: layer %d: %s\n", il, ex.what());
                return GGML_STATUS_FAILED;
            }
        } else {
            std::fprintf(stderr, "[tritfabric] ERROR: unexpected op %s (%s)\n", ggml_op_name(n->op), n->name);
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status be_compute(ggml_backend_t b, ggml_cgraph* g) {
    if (dense_mode()) return dense_compute(*static_cast<Context*>(b->context), g);
    Context& c = *static_cast<Context*>(b->context);
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        ggml_tensor* n = ggml_graph_node(g, i);
        if (n->op == GGML_OP_NONE || is_view_op(n->op) || ggml_is_empty(n)) continue;
        int il = -1;
        const Role r = op_role(n, &il);
        if (r == Role::Up || r == Role::Gate) {
            const ggml_tensor* x = n->src[1];  // [2048, 1, T]
            (r == Role::Up ? c.up : c.gate) = n->src[0];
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
            ExpertServer* s = kq_mode() ? nullptr : service().get();
            if (!s && !kq_mode()) return GGML_STATUS_FAILED;
            try {
                if (miss_mode() && !service().has(il)) {
                    if (none_selected(ids)) {  // nothing to compute: do not load the layer for it
                        std::memset(n->data, 0, ggml_nbytes(n));
                        continue;
                    }
                    service().adopt(il, c.gate, c.up, n->src[0]);
                }
                if (kq_mode())
                    service().kquant().compute(il, static_cast<int>(c.n_tokens), c.x.data(), kEmbd, static_cast<const int32_t*>(ids->data),
                                               static_cast<int64_t>(ids->nb[1] / sizeof(int32_t)), static_cast<int>(ids->ne[0]), static_cast<float*>(n->data));
                else s->compute(il, static_cast<int>(c.n_tokens), c.x.data(), kEmbd, static_cast<const int32_t*>(ids->data),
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

// ---- buffer type of the second mode: anonymous memory for compute tensors; the data of an expert tensor never reaches it
// ---- (its pages stay untouched, so they cost address space only) but goes to the boards

struct Mem {
    void* p = nullptr;
    size_t n = 0;
};
void buf_free(ggml_backend_buffer_t b) {
    auto* m = static_cast<Mem*>(b->context);
    if (m->p) munmap(m->p, m->n);
    delete m;
}
void* buf_base(ggml_backend_buffer_t b) { return static_cast<Mem*>(b->context)->p; }
void buf_memset(ggml_backend_buffer_t, ggml_tensor* t, uint8_t v, size_t off, size_t n) { std::memset(static_cast<char*>(t->data) + off, v, n); }
void buf_set(ggml_backend_buffer_t, ggml_tensor* t, const void* data, size_t off, size_t n) {
    int il = -1;
    const Role r = weight_role(t, &il);
    if (r == Role::None) {
        std::memcpy(static_cast<char*>(t->data) + off, data, n);
        return;
    }
    if (off != 0 || n != ggml_nbytes(t)) GGML_ABORT("[tritfabric] %s: expert tensors must be loaded in one piece", t->name);
    using tritfabric::kq::Part;
    std::lock_guard<std::mutex> lock(service().mu);
    try {
        if (dense_mode()) {
            using P = tritfabric::dense::Part;
            const int a = static_cast<int>(t->ne[0]), d = static_cast<int>(t->ne[1]);
            service().dense(r == Role::Down ? tritfabric::dense::Shape{d, a} : tritfabric::dense::Shape{a, d})
                .load(il, r == Role::Gate ? P::Gate : r == Role::Up ? P::Up : P::Down, static_cast<const tritfabric::BlockQ4_K*>(data));
            return;
        }
        service().kquant().load(il, r == Role::Gate ? Part::Gate : r == Role::Up ? Part::Up : Part::Down, t->type, static_cast<const uint8_t*>(data));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tritfabric] ERROR: %s: %s\n", t->name, e.what());
        std::exit(1);  // no way to report it to llama.cpp, and running on would mean a model without these experts
    }
}
void buf_get(ggml_backend_buffer_t, const ggml_tensor* t, void* data, size_t off, size_t n) {
    if (weight_role(t, nullptr) != Role::None) GGML_ABORT("[tritfabric] %s lives on the FPGA boards and cannot be read back", t->name);
    std::memcpy(data, static_cast<const char*>(t->data) + off, n);
}
bool buf_cpy(ggml_backend_buffer_t, const ggml_tensor* src, ggml_tensor* dst) {  // router ids / expert inputs from the GPU, without a detour
    if (weight_role(dst, nullptr) != Role::None) return false;
    ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    return true;
}
void buf_clear(ggml_backend_buffer_t b, uint8_t v) {
    if (v) std::memset(static_cast<Mem*>(b->context)->p, v, b->size);  // fresh anonymous memory is zero
    else if (b->size) madvise(static_cast<Mem*>(b->context)->p, static_cast<Mem*>(b->context)->n, MADV_DONTNEED);
}
const char* buft_name(ggml_backend_buffer_type_t) { return "TRITFABRIC"; }
size_t buft_align(ggml_backend_buffer_type_t) { return 64; }
ggml_backend_buffer_t buft_alloc(ggml_backend_buffer_type_t bt, size_t size) {
    auto* m = new Mem;
    m->n = (std::max<size_t>(size, 1) + 4095) & ~size_t{4095};
    m->p = mmap(nullptr, m->n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m->p == MAP_FAILED) {
        delete m;
        return nullptr;
    }
    ggml_backend_buffer_i i{};
    i.free_buffer = buf_free;
    i.get_base = buf_base;
    i.memset_tensor = buf_memset;
    i.set_tensor = buf_set;
    i.get_tensor = buf_get;
    i.cpy_tensor = buf_cpy;
    i.clear = buf_clear;
    return ggml_backend_buffer_init(bt, i, m, size);
}
ggml_backend_dev_t device();
ggml_backend_buffer_type_t board_buft() {
    static ggml_backend_buffer_type t = [] {
        ggml_backend_buffer_type x{};
        x.iface.get_name = buft_name;
        x.iface.alloc_buffer = buft_alloc;
        x.iface.get_alignment = buft_align;
        x.device = device();
        return x;
    }();
    return &t;
}

// ---- device ---------------------------------------------------------------------------------------

const char* dev_name(ggml_backend_dev_t) { return "TRITFABRIC"; }
const char* dev_desc(ggml_backend_dev_t) { return "TritFabric experts / feed-forward layers (Microsoft FPGA 1768 / host PTQ1_0)"; }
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
bool weights_on_boards() { return dense_mode() || (kq_mode() && !miss_mode()); }
// PTQ1_0 mode: plain host memory, like the BLAS backend: no buffer type of our own, `-cmoe` finds the experts where it always puts them
ggml_backend_buffer_type_t dev_buft(ggml_backend_dev_t) { return weights_on_boards() ? board_buft() : ggml_backend_cpu_buffer_type(); }
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return ggml_backend_buft_is_host(b) || (weights_on_boards() && b == board_buft()); }
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) {
    if (op->op == GGML_OP_NONE || is_view_op(op->op)) return true;
    const Role r = op_role(op);
    if (dense_mode())
        return is_glue(op) || (r != Role::None && op->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1);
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

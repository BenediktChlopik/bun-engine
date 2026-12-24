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
// Files: plugin_ops (which ops are ours), plugin_service (boards and experts), this one (ggml's backend interface).
//
// Environment:
//   TRITFABRIC_FFN_LAYERS  "20,21,..." selects the dense mode (only TRITFABRIC_FPGA and _THREADS apply besides)
//   TRITFABRIC_LAYERS    "0,1,2,..." selects the second mode (then TRITFABRIC_EXPERTS / _HOTNESS are not used)
//   TRITFABRIC_MISSES    1 = third mode
//   TRITFABRIC_CPU_ROWS  0 = the CPU may not compute any expert rows (default 1: it takes what the boards cannot hold)
//   TRITFABRIC_CPU_BW    CPU speed on Q4_K rows in GB/s, or "auto" to measure it at the start (default 0 = off): the CPU then also takes
//                        down rows where that is faster and enough RAM is free
//   TRITFABRIC_SPIN_US   how long the expert threads spin after a job before they sleep (default 200)
//   TRITFABRIC_EXPERTS   the original AitherZeal GGUF (required)
//   TRITFABRIC_FPGA      options of tritfabric's --fpga family, e.g. "--fpga --fpga-cards 3 --fpga-images DIR"
//                        ("" = no board, experts on the host CPU)
//   TRITFABRIC_HOTNESS   expert ranking (needed with --fpga)
//   TRITFABRIC_THREADS   host threads of the expert path (default 4)
#include <sys/mman.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "plugin_ops.hpp"
#include "plugin_service.hpp"

namespace {

using namespace tritfabric;
using namespace tritfabric::plugin;

constexpr int64_t kEmbd = moe::kE;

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
            ExpertServer* s = kq_mode() ? nullptr : service().ptq1();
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
        } else if (!is_glue(n)) {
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
    using kq::Part;
    std::lock_guard<std::mutex> lock(service().mu);
    try {
        if (dense_mode()) {
            using P = dense::Part;
            const int a = static_cast<int>(t->ne[0]), d = static_cast<int>(t->ne[1]);
            service().dense(r == Role::Down ? dense::Shape{d, a} : dense::Shape{a, d})
                .load(il, r == Role::Gate ? P::Gate : r == Role::Up ? P::Up : P::Down, static_cast<const BlockQ4_K*>(data));
            return;
        }
        service().kquant().load(il, r == Role::Gate ? Part::Gate : r == Role::Up ? Part::Up : Part::Down, t->type, static_cast<const uint8_t*>(data));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tritfabric] ERROR: %s: %s\n", t->name, e.what());
        std::exit(1);  // no way to report it to llama.cpp, and running on would mean a model without these experts
    }
}
void buf_get(ggml_backend_buffer_t, const ggml_tensor* t, void* data, size_t off, size_t n) {
    if (weight_role(t) != Role::None) GGML_ABORT("[tritfabric] %s lives on the FPGA boards and cannot be read back", t->name);
    std::memcpy(data, static_cast<const char*>(t->data) + off, n);
}
bool buf_cpy(ggml_backend_buffer_t, const ggml_tensor* src, ggml_tensor* dst) {  // router ids / expert inputs from the GPU, without a detour
    if (weight_role(dst) != Role::None) return false;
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
    return is_glue(op);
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

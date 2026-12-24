#include "plugin_ops.hpp"

#include <array>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "tritfabric/dense_ffn.hpp"
#include "tritfabric/kquant_experts.hpp"
#include "tritfabric/moe_ptq1.hpp"

namespace tritfabric::plugin {

static_assert(GGML_TYPE_Q4_K == kq::kTypeQ4K && GGML_TYPE_IQ3_XXS == kq::kTypeIq3Xxs && GGML_TYPE_IQ3_S == kq::kTypeIq3S && GGML_TYPE_IQ4_XS == kq::kTypeIq4Xs);

std::string env(const char* k, const char* dflt) {
    const char* v = std::getenv(k);
    return v && *v ? v : dflt;
}

namespace {

constexpr int kMaxLayer = 1024;

std::vector<int> layer_list(const char* name) {
    std::vector<int> r;
    std::istringstream is(env(name));
    for (std::string w; std::getline(is, w, ',');)
        if (!w.empty()) r.push_back(std::atoi(w.c_str()));
    return r;
}

// The names are looked at for every op of every graph, so no scanf and no search in a list here.
using LayerSet = std::array<bool, kMaxLayer>;
LayerSet layer_set(const std::vector<int>& v) {
    LayerSet s{};
    for (int l : v)
        if (l >= 0 && l < kMaxLayer) s[static_cast<size_t>(l)] = true;
    return s;
}

// "blk.<layer>.ffn_<gate|up|down><suffix>"
Role parse_name(const char* p, const char* suffix, int* layer) {
    if (std::strncmp(p, "blk.", 4)) return Role::None;
    p += 4;
    int l = 0;
    const char* digits = p;
    for (; *p >= '0' && *p <= '9' && l < kMaxLayer; ++p) l = 10 * l + (*p - '0');
    if (p == digits || l >= kMaxLayer || std::strncmp(p, ".ffn_", 5)) return Role::None;
    p += 5;
    Role r = Role::None;
    if (!std::strncmp(p, "up", 2)) r = Role::Up, p += 2;
    else if (!std::strncmp(p, "gate", 4)) r = Role::Gate, p += 4;
    else if (!std::strncmp(p, "down", 4)) r = Role::Down, p += 4;
    if (r == Role::None || std::strcmp(p, suffix)) return Role::None;
    *layer = l;
    return r;
}

// dense mode: a 2-D Q4_K tensor blk.N.ffn_{gate,up,down}.weight of a listed layer
Role ffn_role(const ggml_tensor* w, int* il) {
    static const LayerSet ours = layer_set(ffn_layers());
    if (!w || w->ne[2] != 1 || w->ne[3] != 1 || w->type != GGML_TYPE_Q4_K) return Role::None;
    int l = -1;
    const Role r = parse_name(w->name, ".weight", &l);
    if (r == Role::None || !ours[static_cast<size_t>(l)]) return Role::None;
    if (il) *il = l;
    const auto a = static_cast<int>(w->ne[0]), b = static_cast<int>(w->ne[1]);
    return dense::supported(r == Role::Down ? dense::Shape{b, a} : dense::Shape{a, b}) ? r : Role::None;
}

// ids looked up in the cache's map of misses; every other use of a host expert (prompts) belongs to the GPU
bool are_miss_ids(const ggml_tensor* t) {
    for (int i = 0; t && i < 8; ++i) {
        if (!std::strncmp(t->name, "moe_cache.cpu_map", 17)) return true;
        t = t->view_src ? t->view_src : t->src[0];
    }
    return false;
}

bool is_expert_glu(const ggml_tensor* op) {
    if (op->op != GGML_OP_GLU || ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU || op->op_params[1] != 0) return false;
    int a = -1, b = -2;
    return op_role(op->src[0], &a) == Role::Gate && op_role(op->src[1], &b) == Role::Up && a == b;
}

bool is_ffn_silu(const ggml_tensor* op, int* il) { return op && op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_SILU && op_role(op->src[0], il) == Role::Gate; }
bool is_ffn_mul(const ggml_tensor* op) {
    if (!op || op->op != GGML_OP_MUL) return false;
    int a = -1, b = -2;
    const bool ok = (is_ffn_silu(op->src[0], &a) && op_role(op->src[1], &b) == Role::Up) || (is_ffn_silu(op->src[1], &a) && op_role(op->src[0], &b) == Role::Up);
    return ok && a == b;
}

}  // namespace

const std::vector<int>& ffn_layers() {
    static const std::vector<int> v = layer_list("TRITFABRIC_FFN_LAYERS");
    return v;
}
bool dense_mode() { return !ffn_layers().empty(); }
const std::vector<int>& kq_layers() {
    static const std::vector<int> v = dense_mode() ? std::vector<int>{} : layer_list("TRITFABRIC_LAYERS");
    return v;
}
bool kq_mode() { return !kq_layers().empty(); }
bool miss_mode() {
    static const bool v = kq_mode() && env("TRITFABRIC_MISSES") == "1";
    return v;
}
bool weights_on_boards() { return dense_mode() || (kq_mode() && !miss_mode()); }

bool is_view_op(ggml_op op) { return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE; }

Role weight_role(const ggml_tensor* w, int* il) {
    if (dense_mode()) return ffn_role(w, il);
    static const LayerSet ours = layer_set(kq_layers());
    if (!w || w->ne[2] != moe::kNExp) return Role::None;
    if (kq_mode() ? !kq::convertible(w->type) : w->type != GGML_TYPE_Q1_0) return Role::None;  // (q1_0: the placeholders)
    int l = -1;
    const Role r = parse_name(w->name, "_exps.weight", &l);
    if (r == Role::None || (kq_mode() ? l >= 256 || !ours[static_cast<size_t>(l)] : l >= cfg::N_LAYERS)) return Role::None;  // (256: room for the MTP draft layer, blk.40)
    if (il) *il = l;
    const int64_t in = r == Role::Down ? moe::kFF : moe::kE, out = r == Role::Down ? moe::kE : moe::kFF;
    return w->ne[0] == in && w->ne[1] == out ? r : Role::None;
}

Role op_role(const ggml_tensor* op, int* il) {
    if (dense_mode()) return op && op->op == GGML_OP_MUL_MAT ? ffn_role(op->src[0], il) : Role::None;
    if (!op || op->op != GGML_OP_MUL_MAT_ID || op->src[3] || op->src[4]) return Role::None;  // no per-expert scales
    if (miss_mode() && !are_miss_ids(op->src[2])) return Role::None;
    return weight_role(op->src[0], il);
}

bool is_glue(const ggml_tensor* op) { return dense_mode() ? is_ffn_silu(op, nullptr) || is_ffn_mul(op) : is_expert_glu(op); }

}  // namespace tritfabric::plugin

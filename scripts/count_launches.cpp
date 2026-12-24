// Counts the CUDA kernel launches of one decode token without a GPU. Built and run by count_launches.py.
// The graph comes from libllama (metadata-only load). The fusion matcher is llama.cpp's own fusion.cu, compiled with stubbed CUDA types;
// every kernel call is a mock that counts. OLD: engines before common.cuh was split up (Bantam's commit).
// Each launch group is one line: index, nodes, launches, device copies, kernels, ops, first name, weights.
#include "llama.h"
#include "llama-ext.h"
#include "ggml-cpu.h"
#ifndef OLD
#include "common-arch.cuh"
#endif
#include "fusion.cuh"
#include "graph.cuh"
#include "dsv4-hc.cuh"
#include "gated_delta_net.cuh"
#ifndef OLD
#include "mm.cuh"
#endif
bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts);
bool ggml_cuda_should_use_mmq_few(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const int);
struct ggml_cuda_internal_async {};
#include <unistd.h>
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"
#include "binbcast.cuh"
#include "snake.cuh"
#ifndef OLD
#include "inkling2.cuh"
#endif
#include <map>
#include <set>
#include <string>
static int g_n; static std::string g_name;
static void L(const char * n, int k) { g_n += k; g_name += (g_name.empty() ? "" : "+") + std::string(n); }
typedef ggml_backend_cuda_context C; typedef const ggml_tensor CT; typedef ggml_tensor T;
static ggml_cuda_device_info info = [] { ggml_cuda_device_info i; i.device_count = 1; auto & d = i.devices[0]; d.cc = 750; d.nsm = 30; d.smpb = 49152; d.smpbo = 65536; d.warp_size = 32; return i; }();
const ggml_cuda_device_info & ggml_cuda_info() { return info; }
void ggml_cuda_set_device(int) {}
int ggml_cuda_get_device() { return 0; }
bool ggml_cuda_pool_debug_enabled() { return false; }
void ggml_cuda_error(const char *, const char *, const char *, int, const char *) { abort(); }
C::ggml_backend_cuda_context(int d) : device(d) { concurrent_stream_context = std::make_unique<ggml_cuda_stream_context>(); }
C::~ggml_backend_cuda_context() {}
// kernel choice for one column on Turing, read from mmvq.cu / mmvf.cu / mmq-few.cu (never few-row MMQ for one column)
bool ggml_cuda_should_use_mmvq(enum ggml_type t, int, int64_t n) { return ggml_is_quantized(t) && n <= 8; }
bool ggml_cuda_should_use_mmq(enum ggml_type t, int, int64_t, int64_t) { return ggml_is_quantized(t); }
bool ggml_cuda_should_use_mmq_few(CT *, CT *, CT *, CT *, const int) { return false; }
bool ggml_cuda_mmq_fusion_is_efficient(ggml_type, ggml_prec, int64_t, int64_t, int64_t, int) { return false; }
int get_mmvq_mmid_max_batch(ggml_type, int) { return 8; }
static bool mmvf(ggml_type t, CT * s, int64_t n, bool id) { return !id && (t == GGML_TYPE_F32 || t == GGML_TYPE_BF16 || t == GGML_TYPE_F16) && s->ne[0] % 2 == 0 && n <= 3; }
#ifdef OLD
static bool converted(CT *) { return false; }
#else
// the q8_1 rows of src1 already written by the norm in front of it, see ggml_cuda_convert_lookup
static bool converted(CT * s) {
    CT * p = (s->op == GGML_OP_VIEW || s->op == GGML_OP_RESHAPE) && s->view_src && s->view_offs == 0 ? s->view_src : s;
    return ggml_cuda_convert_scratch(p) && p->ne[0] == s->ne[0];
}
#endif
void ggml_cuda_mul_mat_vec_q(C &, CT *, CT * src1, CT * ids, T *, const ggml_cuda_mm_fusion_args_host *) { if (!converted(src1)) L("quantize", 1); L(ids ? "mmvq_id" : "mmvq", 1); }
void ggml_cuda_mul_mat_vec_f(C &, CT *, CT *, CT *, T *, const ggml_cuda_mm_fusion_args_host *) { L("mmvf", 1); }
void ggml_cuda_mul_mat_q(C &, CT *, CT *, CT *, T *, const ggml_cuda_mm_fusion_args_host *) { L("mmq", 2); }
void ggml_cuda_op_norm(C &, T *, T *, T *) { L("norm", 1); }
void ggml_cuda_op_softcap(C &, T *, T *) { L("softcap", 1); }
void ggml_cuda_op_relu_sqr(C &, T *, T *) { L("relu_sqr", 1); }
void ggml_cuda_op_ssm_conv(C &, T *, T *, T *) { L("ssm_conv_silu", 1); }
void ggml_cuda_op_topk_moe(C &, CT *, T *, T *, CT *, CT *, CT *, const ggml_cuda_topk_moe_args &) { L("topk_moe", 1); }
void ggml_cuda_op_fused_add(C &, T *, int) { L("multi_add", 1); }
void ggml_cuda_op_fused_mul(C &, T *, int) { L("multi_mul", 1); }
void ggml_cuda_op_unary_mul(C &, T *, T *) { L("unary_mul", 1); }
void ggml_cuda_op_rope_fused(C &, T *, T *) { L("rope_store", 1); }
void ggml_cuda_op_snake_fused(C &, CT *, CT *, CT *, T *) { L("snake", 1); }
void ggml_cuda_op_rms_norm_fused(C &, T *, T *) { L("rms_norm_mul", 1); }
void ggml_cuda_op_rms_norm_fused_add(C &, T *, T *, T *) { L("rms_norm_mul_add", 1); }
void ggml_cuda_op_rms_norm_scale_fused(C &, T *, T *) { L("rms_norm_scale", 1); }
void ggml_cuda_op_rms_norm_mul_rope_fused(C &, T *, T *, T *, T * s) { L(s ? "rms_norm_mul_rope_store" : "rms_norm_mul_rope", 1); }
void ggml_cuda_op_ssm_scan_fused_cache(C &, T *, ggml_cuda_ssm_scan_fused_cache) { L("ssm_scan", 1); }
void ggml_cuda_op_moe_weighted_reduction(C &, CT *, CT *, CT *, T *) { L("moe_weighted_reduction", 1); }
void ggml_cuda_op_gated_delta_net_fused_cache(C &, T *, ggml_cuda_gated_delta_net_fused_cache) { L("gated_delta_net_store", 1); }
void ggml_cuda_op_dsv4_hc_post(C &, T *, CT *, CT *) { L("hc_post_weights", 1); }
#ifdef OLD
bool ggml_cuda_should_use_mmvf(CT * s, ggml_type, int, int, int64_t n, bool id) { return mmvf(s->type, s, n, id); }
#else
bool ggml_cuda_should_use_mmvf(CT * s, ggml_type, ggml_type, int, int, int64_t n, bool id, int64_t) { return mmvf(s->type, s, n, id); }
void ggml_cuda_op_dsv4_hc_pre(C &, T *, CT *) { L("hc_pre", 1); }
void ggml_cuda_op_dsv4_hc_weights(C &, CT *, CT *, CT *, T *) { L("hc_weights", 1); }
int ggml_cuda_try_fuse_inkling2(C *, ggml_cgraph *, int) { return 0; }
int ggml_cuda_match_depth_mix(const ggml_cgraph *, int, ggml_cuda_depth_mix_match &) { return 0; }
void ggml_cuda_op_gated_delta_net_prologue(C &, T *, ggml_cuda_gated_delta_net_fused_cache, ggml_cuda_gated_delta_net_prologue) { L("gdn_prologue_store", 1); }
bool ggml_cuda_gated_delta_net_prologue_supported(int, CT *, const ggml_cuda_gated_delta_net_fused_cache &) { return true; }
bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type t) { return ggml_is_quantized(t); }
void ggml_cuda_mul_mat_vec_q_group(C &, T * const * d, int n) { std::set<int> s; for (int i = 0; i < n; i++) s.insert(d[i]->src[0]->type); if (!converted(d[0]->src[1])) L("quantize", 1); L("mmvq_group", s.size()); }
template <typename X> void ggml_cuda_op_ssm_conv_state(C &, const ggml_cuda_ssm_conv_state<X> &, CT *, T *) { L("ssm_conv_state", 1); }
template void ggml_cuda_op_ssm_conv_state<float>(C &, const ggml_cuda_ssm_conv_state<float> &, CT *, T *);
template void ggml_cuda_op_ssm_conv_state<nv_bfloat16>(C &, const ggml_cuda_ssm_conv_state<nv_bfloat16> &, CT *, T *);
#endif
bool ggml_cuda_should_use_topk_moe(CT * g, CT *, CT *, CT * ids) { const int n = ids->nb[1] / ids->nb[0]; return (n & (n - 1)) == 0 && n <= 512 && !g->src[1]; }

static ggml_tensor * root(const ggml_tensor * t) { while (t->view_src) t = t->view_src; return (ggml_tensor *) t; }
static bool state_row(const ggml_tensor * t) { auto * r = root(t); return !strncmp(r->name, "cache_r_l", 9) || !strncmp(r->name, "cache_ple_r_l", 13) || !strncmp(r->name, "cache_s_l", 9); }
int main(int argc, char ** argv) {
    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    auto mp = llama_model_default_params(); mp.no_alloc = true; mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.use_extra_bufts = false; mp.n_gpu_layers = 0;
    auto * m = llama_model_load_from_file(argv[1], mp); if (!m) return 1;
    auto cp = llama_context_default_params(); cp.n_ctx = 16384; cp.n_batch = cp.n_ubatch = 512; cp.n_seq_max = 1; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * c = llama_init_from_model(m, cp); if (!c) return 2;
    auto * gf = llama_graph_reserve(c, 1, 1, 1);
    // unique fake addresses: the overlap checks of the matcher never fail here, on a GPU memory reuse can prevent a fusion
    auto * bw = ggml_backend_cpu_buffer_from_ptr(aligned_alloc(4096, 4096), 4096); ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * bc = ggml_backend_cpu_buffer_from_ptr(aligned_alloc(4096, 4096), 4096); ggml_backend_buffer_set_usage(bc, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    size_t addr = (size_t) 1 << 40; std::set<ggml_tensor *> seen;
    auto place = [&](ggml_tensor * t) {
        auto * r = root(t);
        if (seen.insert(r).second) { r->data = (void *) addr; addr += (ggml_nbytes(r) + 4096) / 256 * 256; r->buffer = (r->op == GGML_OP_NONE && strstr(r->name, ".weight")) ? bw : bc; r->extra = nullptr; }
        if (t != r) { t->data = (char *) r->data + t->view_offs; t->buffer = r->buffer; t->extra = nullptr; }
    };
    for (int i = 0; i < gf->n_nodes; i++) {
        auto * t = gf->nodes[i];
        place(t); for (auto * s : t->src) if (s) place(s);
        // decoding one sequence: the recurrent state is already in its cell, so clear / gather / move have no rows (llama-graph.cpp build_rs)
        if (t->op == GGML_OP_FILL && state_row(t)) t->ne[0] = 0;
        if (t->op == GGML_OP_GET_ROWS && state_row(t->src[0]) ) t->ne[1] = 0;
        if (t->op == GGML_OP_CPY && state_row(t) && t->src[0]->view_src && t->src[0]->view_src->op == GGML_OP_GET_ROWS && state_row(t->src[0]->view_src->src[0])) t->ne[1] = 0;
    }
    C ctx(0);
#ifndef OLD
    struct P {
        static void dep(void *, ggml_tensor *, ggml_tensor *) {}
        static ggml_tensor * scratch(void *, size_t, ggml_tensor *, ggml_tensor *) { auto * t = new ggml_tensor(); t->type = GGML_TYPE_I8; return t; }
    };
    ggml_backend_graph_optimize_params prm = {}; prm.add_alloc_dep = P::dep; prm.add_scratch = P::scratch;
    ggml_cuda_fusion_reorder_mul_mat_vec_q(&ctx, gf);
    ggml_cuda_fusion_add_alloc_deps(&ctx, gf, &prm);
    ggml_cuda_convert_add_scratch(gf, &prm);
#endif
    int total = 0, copies = 0, nodes = 0;
    for (int i = 0; i < gf->n_nodes; i++) {
        auto * t = gf->nodes[i];
        if (ggml_cuda_is_view_or_noop(t)) continue;
        g_n = 0; g_name.clear(); nodes++;
        int skip = ggml_cuda_try_fuse(&ctx, gf, i);
        int copy = 0;
        if (g_name.empty()) {
            const auto op = t->op; CT * s = t->src[0];
            if (op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID) {
                if (ggml_is_quantized(s->type)) ggml_cuda_mul_mat_vec_q(ctx, s, t->src[1], t->src[2], t, nullptr); else L("mmvf", 1);
            } else if ((op == GGML_OP_CPY || op == GGML_OP_CONT || op == GGML_OP_DUP) && t->type == s->type && ggml_is_contiguous(s) && ggml_is_contiguous(t)) { copy = 1; L("memcpy", 0); }
            else if (op == GGML_OP_TOP_K) L("TOP_K", 8);  // several passes, their number is assumed
            else if (op == GGML_OP_FLASH_ATTN_EXT) L("FLASH_ATTN", 2);  // attention + combine, assumed
            else L(ggml_op_desc(t), 1);
        }
        std::string ops, w;
        for (int j = i; j <= i + skip; j++) {
            if (ggml_cuda_is_view_or_noop(gf->nodes[j])) continue;
            ops += (ops.empty() ? "" : "+") + std::string(ggml_op_desc(gf->nodes[j]));
            for (auto * q : gf->nodes[j]->src) if (q && strstr(q->name, ".weight")) w += std::string(q->name) + " ";
        }
        printf("%d\t%d\t%d\t%d\t%s\t%s\t%s\t%s\n", i, skip + 1, g_n, copy, g_name.c_str(), ops.c_str(), t->name, w.c_str());
        total += g_n; copies += copy; i += skip;
    }
    fprintf(stderr, "launches %d, device copies %d, non-view nodes %d of %d\n", total, copies, nodes, gf->n_nodes);
    fflush(stdout);
    _exit(0);
}

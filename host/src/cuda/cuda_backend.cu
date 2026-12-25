#include "bun_engine/cuda_backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

#include "bun_engine/gpu_kernels.hpp"

namespace bun_engine::accel {
namespace {

#define TF_CUDA(call)                                                                                              \
    do {                                                                                                           \
        const cudaError_t e_ = (call);                                                                             \
        if (e_ != cudaSuccess)                                                                                     \
            throw std::runtime_error(std::string("CudaBackend: ") + #call + " failed: " + cudaGetErrorString(e_)); \
    } while (0)

constexpr int kTokChunk = 8;  // tokens per warp pass (accumulators in registers)

// One warp = one row x kTokChunk tokens. Order of operations == gpu::matmul_twin (lane-strided fma, xor butterfly).
__global__ void k_matmul(GgmlType type, const uint8_t* __restrict__ W, int64_t rb, int64_t k, int64_t rows, const float* __restrict__ act, int n,
                         float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t r = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (r >= rows) return;
    const int t0 = blockIdx.y * kTokChunk;
    const int nt = min(kTokChunk, n - t0);
    const uint8_t* row = W + r * rb;
    float acc[kTokChunk];
#pragma unroll
    for (int i = 0; i < kTokChunk; ++i) acc[i] = 0.0f;
    for (int64_t e = lane; e < k; e += 32) {
        const float w = gpu::weight_at(type, row, e);
#pragma unroll
        for (int i = 0; i < kTokChunk; ++i)
            if (i < nt) acc[i] = fmaf(w, act[static_cast<int64_t>(t0 + i) * k + e], acc[i]);
    }
#pragma unroll
    for (int i = 0; i < kTokChunk; ++i) {
        float v = acc[i];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0 && i < nt) out[static_cast<int64_t>(t0 + i) * rows + r] = v;
    }
}

}  // namespace

struct CudaBackend::Impl {
    struct Mat {
        GgmlType type = GgmlType::F32;
        int64_t k = 0, rb = 0, row_begin = 0, row_end = 0;
        uint8_t* dev = nullptr;
    };
    struct Job {  // one submitted descriptor whose output is still on the device / in the staging buffer
        float* out = nullptr;
        int64_t ld_out = 0, row_begin = 0, rows = 0, n = 0;
        const float* staged = nullptr;  // pinned [n][rows]
    };
    struct Batch {
        uint64_t ticket = 0;
        cudaEvent_t ev = nullptr;
        std::vector<Job> jobs;
    };

    CudaOptions o;
    std::string name = "cuda";
    std::string dev_name;
    cudaStream_t stream = nullptr;
    std::vector<Mat> mats;
    int64_t planned = 0, budget = 0, uploaded = 0;
    // per-submit arena (pinned host staging in/out + device act/out), reset when nothing is in flight
    size_t cap = 0, used_act = 0, used_out = 0;
    float *h_act = nullptr, *h_out = nullptr, *d_act = nullptr, *d_out = nullptr;
    std::vector<Job> pending;
    std::deque<Batch> inflight;
    uint64_t next_ticket = 1;
    double wait_ms = 0;  // host time blocked on the GPU (the balance indicator: large = the GPU side is the slower one)
    uint64_t waits = 0, submits = 0;
    static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    void grow_arena(size_t need_act, size_t need_out) {
        if (need_act <= cap && need_out <= cap) return;
        drain_all();
        free_arena();
        cap = std::max<size_t>({cap * 2, need_act, need_out, size_t{1} << 20});  // floats
        TF_CUDA(cudaMallocHost(&h_act, cap * 4));
        TF_CUDA(cudaMallocHost(&h_out, cap * 4));
        TF_CUDA(cudaMalloc(&d_act, cap * 4));
        TF_CUDA(cudaMalloc(&d_out, cap * 4));
    }
    void free_arena() {
        if (h_act) cudaFreeHost(h_act);
        if (h_out) cudaFreeHost(h_out);
        if (d_act) cudaFree(d_act);
        if (d_out) cudaFree(d_out);
        h_act = h_out = d_act = d_out = nullptr;
    }
    static void scatter(const std::vector<Job>& jobs) {
        for (const Job& j : jobs)
            for (int64_t t = 0; t < j.n; ++t) std::memcpy(j.out + t * j.ld_out + j.row_begin, j.staged + t * j.rows, static_cast<size_t>(j.rows) * 4);
    }
    void finish_batch(Batch& b) {
        TF_CUDA(cudaEventSynchronize(b.ev));
        scatter(b.jobs);
        cudaEventDestroy(b.ev);
    }
    void drain_all() {
        TF_CUDA(cudaStreamSynchronize(stream));
        scatter(pending);
        pending.clear();
        for (Batch& b : inflight) {
            scatter(b.jobs);
            cudaEventDestroy(b.ev);
        }
        inflight.clear();
        used_act = used_out = 0;
    }
};

CudaBackend::CudaBackend(const CudaOptions& o) : p_(new Impl) {
    p_->o = o;
    TF_CUDA(cudaSetDevice(o.device));
    cudaDeviceProp prop{};
    TF_CUDA(cudaGetDeviceProperties(&prop, o.device));
    p_->dev_name = prop.name;
    p_->name = std::string("cuda:") + prop.name;
    size_t free_b = 0, total_b = 0;
    TF_CUDA(cudaMemGetInfo(&free_b, &total_b));
    p_->budget = o.vram_budget_mb > 0 ? o.vram_budget_mb * 1048576 : static_cast<int64_t>(static_cast<double>(free_b) * 0.85);
    TF_CUDA(cudaStreamCreateWithFlags(&p_->stream, cudaStreamNonBlocking));
}

CudaBackend::~CudaBackend() {
    if (!p_) return;
    if (!p_->o.quiet) std::printf("[gpu] %s: %llu submits, host blocked %.1f ms over %llu waits, %.0f MiB of weights uploaded\n", p_->dev_name.c_str(),
                static_cast<unsigned long long>(p_->submits), p_->wait_ms, static_cast<unsigned long long>(p_->waits), static_cast<double>(p_->uploaded) / 1048576.0);
    try {
        p_->drain_all();
    } catch (...) {
    }
    for (auto& m : p_->mats)
        if (m.dev) cudaFree(m.dev);
    p_->free_arena();
    if (p_->stream) cudaStreamDestroy(p_->stream);
}

const char* CudaBackend::name() const noexcept { return p_->name.c_str(); }
std::string CudaBackend::device_name() const { return p_->dev_name; }
int64_t CudaBackend::planned_bytes() const { return p_->planned; }
int64_t CudaBackend::budget_bytes() const { return p_->budget; }

RowSplit CudaBackend::plan_rows(const char* nm, int32_t id, GgmlType type, int64_t n_rows, int64_t n_in) {
    if (!gpu::supported(type)) throw std::invalid_argument(std::string("CudaBackend: unsupported weight type for ") + nm);
    const bool lm = std::strcmp(nm, "output.weight") == 0;
    const fpga::ShardSplit s = fpga::shard_row_split(nm, type, n_rows, lm, p_->o.plan);
    if (id < 0) throw std::invalid_argument("CudaBackend::plan_rows: bad matrix id");
    if (p_->mats.size() <= static_cast<size_t>(id)) p_->mats.resize(static_cast<size_t>(id) + 1);
    Impl::Mat& m = p_->mats[static_cast<size_t>(id)];
    m.type = type;
    m.k = n_in;
    m.rb = gpu::row_bytes(type, n_in);
    m.row_begin = s.dev_begin;
    m.row_end = s.dev_end;
    p_->planned += (s.dev_end - s.dev_begin) * m.rb;
    if (p_->planned > p_->budget)
        throw std::runtime_error("CudaBackend: planned weight slices (" + std::to_string(p_->planned >> 20) + " MiB) exceed the VRAM budget (" +
                                 std::to_string(p_->budget >> 20) + " MiB); lower --gpu-weight or raise --gpu-vram-mb");
    return RowSplit{0, s.host_end, s.dev_begin, s.dev_end};
}

void CudaBackend::submit(const MatmulDescriptor* d, int n) {
    Impl& P = *p_;
    TF_CUDA(cudaSetDevice(P.o.device));
    P.submits += static_cast<uint64_t>(n);
    for (int i = 0; i < n; ++i) {
        const MatmulDescriptor& x = d[i];
        if (x.matrix_id < 0 || static_cast<size_t>(x.matrix_id) >= P.mats.size()) throw std::logic_error("CudaBackend::submit: unknown matrix");
        Impl::Mat& m = P.mats[static_cast<size_t>(x.matrix_id)];
        if (x.row_begin != m.row_begin || x.row_end != m.row_end) throw std::logic_error("CudaBackend::submit: rows differ from the plan");
        const int64_t rows = m.row_end - m.row_begin;
        if (rows <= 0) continue;
        if (!m.dev) {  // first use: upload this GPU's slice in its GGUF encoding
            if (!x.weight_host) throw std::logic_error("CudaBackend::submit: descriptor carries no host weights");
            TF_CUDA(cudaMalloc(&m.dev, static_cast<size_t>(rows * m.rb)));
            TF_CUDA(cudaMemcpy(m.dev, static_cast<const uint8_t*>(x.weight_host) + m.row_begin * m.rb, static_cast<size_t>(rows * m.rb),
                               cudaMemcpyHostToDevice));
            P.uploaded += rows * m.rb;
        }
        const size_t na = static_cast<size_t>(x.n * m.k), no = static_cast<size_t>(x.n * rows);
        if (P.used_act + na > P.cap || P.used_out + no > P.cap) {
            if (na > P.cap || no > P.cap) P.grow_arena(na, no);
            else P.drain_all();
        }
        if (P.cap == 0) P.grow_arena(na, no);
        float* ha = P.h_act + P.used_act;
        float* da = P.d_act + P.used_act;
        float* ho = P.h_out + P.used_out;
        float* dout = P.d_out + P.used_out;
        for (int64_t t = 0; t < x.n; ++t) std::memcpy(ha + t * m.k, x.act + t * x.ld_act, static_cast<size_t>(m.k) * 4);
        TF_CUDA(cudaMemcpyAsync(da, ha, na * 4, cudaMemcpyHostToDevice, P.stream));
        const dim3 block(128), grid(static_cast<unsigned>((rows + 3) / 4), static_cast<unsigned>((x.n + kTokChunk - 1) / kTokChunk));
        k_matmul<<<grid, block, 0, P.stream>>>(m.type, m.dev, m.rb, m.k, rows, da, static_cast<int>(x.n), dout);
        TF_CUDA(cudaGetLastError());
        TF_CUDA(cudaMemcpyAsync(ho, dout, no * 4, cudaMemcpyDeviceToHost, P.stream));
        P.used_act += na;
        P.used_out += no;
        P.pending.push_back(Impl::Job{x.out, x.ld_out, m.row_begin, rows, x.n, ho});
    }
}

void CudaBackend::wait() {
    const double t = Impl::now_ms();
    p_->drain_all();
    p_->wait_ms += Impl::now_ms() - t;
    ++p_->waits;
}

uint64_t CudaBackend::take_ticket() {
    Impl& P = *p_;
    if (P.pending.empty()) return 0;
    Impl::Batch b;
    b.ticket = P.next_ticket++;
    TF_CUDA(cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming));
    TF_CUDA(cudaEventRecord(b.ev, P.stream));
    b.jobs = std::move(P.pending);
    P.pending.clear();
    P.inflight.push_back(std::move(b));
    return P.inflight.back().ticket;
}

void CudaBackend::wait_ticket(uint64_t t) {
    Impl& P = *p_;
    if (t == 0) return;
    const double t0 = Impl::now_ms();
    while (!P.inflight.empty() && P.inflight.front().ticket <= t) {
        P.finish_batch(P.inflight.front());
        P.inflight.pop_front();
    }
    P.wait_ms += Impl::now_ms() - t0;
    ++P.waits;
    if (P.inflight.empty() && P.pending.empty()) P.used_act = P.used_out = 0;
}

GpuRates probe_gpu_rates(int device, const uint8_t* w, int64_t rows, int64_t k, int reps) {
    CudaOptions co;
    co.device = device;
    co.quiet = true;
    co.plan.split = fpga::default_split_for_gpu_only(1.0);
    co.plan.shard_index = 0;
    co.plan.shard_count = 1;
    co.plan.gpu_shard = 0;
    CudaBackend b(co);
    const int64_t small_rows = 64;
    const RowSplit big = b.plan_rows("blk.3.attn_q.weight", 0, GgmlType::Q4_K, rows, k);
    const RowSplit sml = b.plan_rows("blk.3.attn_k.weight", 1, GgmlType::Q4_K, small_rows, k);
    std::vector<float> act(static_cast<size_t>(k), 0.25f), out(static_cast<size_t>(rows));
    auto run = [&](const RowSplit& rs, int id, int64_t n_out, int n_calls) {
        MatmulDescriptor d;
        d.batch = 1;
        d.m = rs.dev_end - rs.dev_begin;
        d.n = 1;
        d.k = k;
        d.row_begin = rs.dev_begin;
        d.row_end = rs.dev_end;
        d.n_total = 1;
        d.matrix_id = id;
        d.act = act.data();
        d.ld_act = k;
        d.out = out.data();
        d.ld_out = n_out;
        d.type = GgmlType::Q4_K;
        d.weight_host = w;
        d.n_out_full = n_out;
        for (int i = 0; i < n_calls; ++i) {
            b.submit(&d, 1);
            b.wait();
        }
    };
    auto timed = [&](const RowSplit& rs, int id, int64_t n_out, int n_calls) {
        run(rs, id, n_out, 2);  // warm-up: lazy weight upload, arena allocation
        const auto t0 = std::chrono::steady_clock::now();
        run(rs, id, n_out, n_calls);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / n_calls;
    };
    GpuRates r;
    const double t_big = timed(big, 0, rows, reps);
    r.rows_per_s = static_cast<double>(big.dev_end - big.dev_begin) / t_big;
    r.latency_s = timed(sml, 1, small_rows, reps * 10);
    return r;
}

}  // namespace bun_engine::accel

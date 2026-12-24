// What the HOST side of the expert / feed-forward services costs per token: boards that answer at once take their time out of the
// measurement, what is left is quantizing, copying, thread wake-ups and the CPU's share of the rows. Needs no model and no board.
//   bench_board_host [threads] [gap in us between two layers, as the GPU would work there; default 400]
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "tritfabric/dense_ffn.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/kquant_experts.hpp"

using namespace tritfabric;
using Clock = std::chrono::steady_clock;

namespace {

// Bus address = pointer. Uploads are echoed for the read-back, matmuls return zeros.
class InstantBoard final : public fpga::FpgaTransport {
public:
    const char* name() const noexcept override { return "instant"; }
    void open() override { open_ = true; }
    void close() noexcept override { open_ = false; }
    bool is_open() const noexcept override { return open_; }
    uint32_t read32(uint32_t off) override {
        using namespace fpga;
        switch (off) {
            case reg::kId: return kPcieId;
            case reg::kShellId: return kShellId;
            case reg::kCaps: return kCaps;
            case reg::kVersion: return kAbiVersion;
            case reg::kDdrStatus: return kDdrEccOff | kDdrCh0CalPass | kDdrCh1CalPass;
            case reg::kChunkShift: return kChunkShiftBits;
            case reg::kChunkCount: return kChunkCountMax;
            case reg::kDdrWordsCh: return kDdrWordsPerCh;
            case reg::kDdrWordBytes: return kDdrWordBytes;
            default: return 0;
        }
    }
    void write32(uint32_t off, uint32_t v) override {
        using namespace fpga;
        if (off == reg::kRingBaseLo) lo_ = v;
        if (off == reg::kRingBaseHi) ring_ = reinterpret_cast<const TfFpgaDesc*>((uint64_t{v} << 32) | lo_);
        if (off == reg::kRingSizeLog2) mask_ = (1u << v) - 1;
        if (off != reg::kDoorbell) return;
        if (v == doorbell_value(kDbReset, 0)) {
            head_ = 0;
            return;
        }
        for (const uint32_t tail = v & 0xFFFFu; head_ != tail; head_ = (head_ + 1) & mask_) {
            const TfFpgaDesc& d = ring_[head_];
            auto* out = reinterpret_cast<void*>(d.host_out_bus_addr);
            const size_t words = size_t{d.ch0_word_count} + d.ch1_word_count;
            if (d.op == kOpDmaH2dDdr) up_ = reinterpret_cast<const void*>(d.host_act_bus_addr);
            else if (d.op == kOpDmaD2hDdr) std::memcpy(out, up_, words * kDdrWordBytes);
            else std::memset(out, 0, size_t{2} * d.rows_per_ch * d.batch_B * sizeof(float));
            auto* s = reinterpret_cast<TfFpgaStatus*>(d.host_status_bus_addr);
            s->err_flags = 0;
            std::atomic_ref<uint32_t>(s->seq_id).store(d.seq_id, std::memory_order_release);
        }
    }
    std::span<const fpga::DmaChunk> dma_alloc(uint32_t n) override {
        bytes_ = size_t{n} << fpga::kChunkShiftBits;
        mem_ = static_cast<uint8_t*>(mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0));
        chunks_.clear();
        for (uint32_t i = 0; i < n; ++i) {
            fpga::DmaChunk c{};
            c.va = mem_ + (size_t{i} << fpga::kChunkShiftBits);
            c.bus = reinterpret_cast<uint64_t>(c.va);
            chunks_.push_back(c);
        }
        return chunks_;
    }
    void dma_free() noexcept override {
        if (mem_) munmap(mem_, bytes_);
        mem_ = nullptr;
    }
    std::span<const fpga::DmaChunk> dma_chunks() const noexcept override { return chunks_; }

private:
    bool open_ = false;
    uint32_t lo_ = 0, mask_ = 0, head_ = 0;
    const fpga::TfFpgaDesc* ring_ = nullptr;
    const void* up_ = nullptr;
    uint8_t* mem_ = nullptr;
    size_t bytes_ = 0;
    std::vector<fpga::DmaChunk> chunks_;
};

std::vector<std::unique_ptr<fpga::FpgaTransport>> boards(int n) {
    std::vector<std::unique_ptr<fpga::FpgaTransport>> v;
    for (int i = 0; i < n; ++i) v.push_back(std::make_unique<InstantBoard>());
    return v;
}

std::vector<BlockQ4_K> weights(size_t blocks) {
    std::vector<BlockQ4_K> w(blocks);
    std::mt19937_64 g(1);
    for (BlockQ4_K& b : w) {
        for (size_t i = 0; i + 8 <= sizeof(b); i += 8) {
            const uint64_t r = g();
            std::memcpy(reinterpret_cast<uint8_t*>(&b) + i, &r, 8);
        }
        b.d = kern::fp32_to_fp16(1e-3f);
        b.dmin = kern::fp32_to_fp16(1e-2f);
    }
    return w;
}

// median time of one call in us, with an idle gap before each
template <class F>
double median_us(int calls, int gap_us, F&& f) {
    std::vector<double> t;
    for (int i = 0; i < calls; ++i) {
        for (const auto a = Clock::now(); Clock::now() - a < std::chrono::microseconds(gap_us);) {
        }
        const auto a = Clock::now();
        f(i);
        t.push_back(std::chrono::duration<double, std::micro>(Clock::now() - a).count());
    }
    std::nth_element(t.begin(), t.begin() + static_cast<long>(t.size() / 2), t.end());
    return t[t.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    const int threads = argc > 1 ? std::atoi(argv[1]) : 2, gap = argc > 2 ? std::atoi(argv[2]) : 400;
    std::mt19937 g(2);
    std::normal_distribution<float> nd;
    std::printf("%d threads, %d us between two layers, boards answer at once\n", threads, gap);
    {
        constexpr int kLoaded = 3;
        const auto w = weights(size_t{kq::kE} * kq::kFF / 256 * kq::kNExp);
        std::vector<float> x(size_t{kq::kE} * 4), out(size_t{kq::kE} * 8 * 4);
        for (float& v : x) v = nd(g);
        for (int n : {1, 2, 3, 4}) {
            std::vector<int> layers(40);
            for (int i = 0; i < 40; ++i) layers[static_cast<size_t>(i)] = i;
            kq::KquantExperts ex(boards(n), layers, threads);
            for (int l = 0; l < kLoaded; ++l)
                for (kq::Part p : {kq::Part::Gate, kq::Part::Up, kq::Part::Down}) ex.load(l, p, kq::kTypeQ4K, reinterpret_cast<const uint8_t*>(w.data()));
            for (int T : {1, 4}) {
                std::vector<int32_t> sel(static_cast<size_t>(8 * T));
                const double us = median_us(600, gap, [&](int i) {
                    for (int32_t& e : sel) e = static_cast<int32_t>(g() % 256);
                    ex.compute(i % kLoaded, T, x.data(), kq::kE, sel.data(), 8, 8, out.data());
                });
                std::printf("UD-IQ3 experts, 40 layers on %d board(s), %2.0f %% of the rows on the CPU, %d token(s): %7.1f us per layer, %6.2f ms per step\n", n,
                            100 * ex.rows().cpu_share(), T, us, us * 40 / 1e3);
            }
        }
    }
    {
        const dense::Shape s{6656, 19968};
        const auto w = weights(size_t{6656} * 19968 / 256);
        std::vector<float> x(size_t{6656} * 4), out(size_t{6656} * 4);
        for (float& v : x) v = nd(g);
        for (double share : {0.0, 0.26, 0.41}) {
            dense::DenseFfn f(boards(2), {0, 1, 2}, s, threads, share);
            for (int l = 0; l < 3; ++l)
                for (dense::Part p : {dense::Part::Gate, dense::Part::Up, dense::Part::Down}) f.load(l, p, w.data());
            for (int T : {1, 4}) {
                const double us = median_us(100, gap, [&](int i) { f.compute(i % 3, T, x.data(), s.n_embd, out.data()); });
                std::printf("Muse, 24 layers on 2 board(s), %2.0f %% of the rows on the CPU, %d token(s): %7.1f us per layer, %6.2f ms per step\n", 100 * share, T, us, us * 24 / 1e3);
            }
        }
    }
    return 0;
}

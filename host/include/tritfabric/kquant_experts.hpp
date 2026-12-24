// TritFabric - routed experts of ordinary K- / I-quant models (UD-IQ3_XXS, ...) on the boards' Q4_K engine (docs/bantam.md).
//
// The core has no 3-bit engine, but IQ3_S and IQ3_XXS blocks fit into Q4_K blocks: within 32 weights their 16 signed levels
// are d (2s + 1) * {-15, -13, ..., 13, 15}, evenly spaced like Q4_K's 16 levels. IQ3_S converts without loss (up to the fp16
// rounding of one offset); IQ3_XXS stores 15.5 instead of 15 as its outermost magnitude, which becomes 15 (-3.2 % there).
// The price is size: 4.5 instead of 3.06 / 3.44 bits per weight in board memory.
//
// Slot of one expert (words per channel, both channels):
//   [0, 8192)       Ch0 gate rows 0..511, Ch1 up rows 0..511   -> ONE Q4_K matmul returns [gate | up]
//   [8192, 12288)   down rows 0..1023 / 1024..2047
// Expert e of every layer lives on board e % N, so all boards work on every layer. An expert FFN takes two round trips
// (gate + up, SwiGLU on the host, down).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "tritfabric/fpga_transport.hpp"
#include "tritfabric/tensor_types.hpp"
#include "tritfabric/thread_pool.hpp"

namespace tritfabric::kq {

inline constexpr int kE = 2048, kFF = 512, kNExp = 256;
inline constexpr uint32_t kGuWords = 8192, kDnWords = 4096, kSlotWords = kGuWords + kDnWords;
inline constexpr uint32_t kBaseWord = 8;

inline constexpr int kTypeQ4K = 12, kTypeIq3Xxs = 18, kTypeIq3S = 21;  // ggml type ids
constexpr bool convertible(int ggml_type) { return ggml_type == kTypeQ4K || ggml_type == kTypeIq3Xxs || ggml_type == kTypeIq3S; }
size_t block_bytes(int ggml_type);  // per 256 weights
// n_blocks blocks of 256 weights -> Q4_K (a copy for Q4_K itself)
void to_q4k(int ggml_type, const uint8_t* src, BlockQ4_K* dst, int64_t n_blocks);

// Whole layers `n_boards` boards can hold: 10, 21, 31, 40 for 1..4.
constexpr int layer_capacity(int n_boards) {
    const uint32_t per_layer = static_cast<uint32_t>((kNExp + n_boards - 1) / n_boards);
    return static_cast<int>((fpga::kDdrWordsPerCh - kBaseWord) / kSlotWords / per_layer);
}

enum class Part { Gate, Up, Down };

struct Stats {
    uint64_t calls = 0, runs = 0;
    double ms = 0, wait_ms = 0;
};

class KquantExperts {
public:
    // Opened transports are not expected; the object opens and closes them.
    KquantExperts(std::vector<std::unique_ptr<fpga::FpgaTransport>> boards, std::vector<int> layers, int threads);
    ~KquantExperts();

    // Uploads one whole expert tensor [n_in, n_out, 256] (gate and up of a layer are sent together).
    void load(int layer, Part part, int ggml_type, const uint8_t* data);
    bool ready(int layer) const;

    // Unweighted expert outputs, as ExpertServer::compute: out[(t * n_used + k) * 2048 ...].
    void compute(int layer, int T, const float* x, int64_t ldx, const int32_t* sel, int64_t ld_sel, int n_used, float* out);

    int boards() const { return static_cast<int>(b_.size()); }
    const Stats& stats() const { return st_; }

private:
    struct Board {
        std::unique_ptr<fpga::FpgaTransport> t;
        fpga::FpgaRing ring;
    };
    struct Layer {
        int slot = -1;
        std::vector<BlockQ4_K> gate, up;  // waiting for the other one
        bool gu = false, down = false;
    };
    uint32_t slot_addr(const Layer& l, int e) const;
    void upload(const Layer& l, uint32_t offset, uint32_t words, const uint8_t* ch0, const uint8_t* ch1, size_t stride);
    void phase(const Layer& l, bool down, int n_slots, const uint8_t* acts, const int32_t* act_of_slot, const int32_t* expert, float* out);

    std::vector<std::unique_ptr<Board>> b_;
    std::vector<Layer> layers_;
    ThreadPool pool_;
    std::vector<uint8_t> xq_, hq_;
    std::vector<float> gu_, h_;
    std::vector<int32_t> expert_, token_, ident_;
    Stats st_;
};

}  // namespace tritfabric::kq

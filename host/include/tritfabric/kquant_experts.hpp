// TritFabric - routed experts of ordinary K- / I-quant models (UD-IQ3_XXS, ...) on the boards' Q4_K engine (docs/bantam.md).
//
// The core has no 3-bit engine, but IQ3_S and IQ3_XXS blocks fit into Q4_K blocks: within 32 weights their 16 signed levels
// are d (2s + 1) * {-15, -13, ..., 13, 15}, evenly spaced like Q4_K's 16 levels. IQ3_S converts without loss (up to the fp16
// rounding of one offset); IQ3_XXS stores 15.5 instead of 15 as its outermost magnitude, which becomes 15 (-3.2 % there).
// The price is size: 4.5 instead of 3.06 / 3.44 bits per weight in board memory.
//
// Every expert is cut by ROWS over all boards, so 8 experts load N boards equally (whole experts per board would leave the
// boards waiting for the unluckiest one). When the boards cannot hold all layers, the host CPU keeps a fixed tail of the rows
// of every expert and computes it while the boards work: with ~20 % on the CPU, 3 boards serve all 40 layers.
//
// Slot of one expert on board c, which owns r rows per channel (words per channel; 24 r in total):
//   [0, 16 r)      Ch0 gate rows [a, a + r), Ch1 up rows [a, a + r)         -> ONE Q4_K matmul returns [gate | up]
//   [16 r, 24 r)   down rows [2a, 2a + 2r) on Ch0, 1024 + the same on Ch1
// An expert FFN takes two trips (gate + up, SwiGLU on the host, down). They overlap: the down job of an expert is queued as
// soon as its own gate + up is back, while the boards still work on the next experts.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "tritfabric/fpga_transport.hpp"
#include "tritfabric/tensor_types.hpp"
#include "tritfabric/thread_pool.hpp"

namespace tritfabric::kq {

inline constexpr int kE = 2048, kFF = 512, kNExp = 256;
inline constexpr uint32_t kBaseWord = 8, kWordsPerRow = 24;  // one gate / up row per channel + two down rows per channel
inline constexpr int kRowUnit = 4;                           // the core writes 32-byte lines: 2 r floats, r a multiple of 4

inline constexpr int kTypeQ4K = 12, kTypeIq3Xxs = 18, kTypeIq3S = 21;  // ggml type ids
constexpr bool convertible(int ggml_type) { return ggml_type == kTypeQ4K || ggml_type == kTypeIq3Xxs || ggml_type == kTypeIq3S; }
size_t block_bytes(int ggml_type);  // per 256 weights
// n_blocks blocks of 256 weights -> Q4_K (a copy for Q4_K itself)
void to_q4k(int ggml_type, const uint8_t* src, BlockQ4_K* dst, int64_t n_blocks);

// Row split of every expert: board c owns gate / up rows [begin[c], begin[c + 1]) (down rows: twice that per channel), the CPU
// the rest [begin[n], 512).
struct RowPlan {
    std::vector<int> begin;  // n_boards + 1 entries, multiples of kRowUnit
    int board_rows() const { return begin.back(); }
    int cpu_rows() const { return kFF - begin.back(); }
    double cpu_share() const { return static_cast<double>(cpu_rows()) / kFF; }
};
// The largest board share that fits; throws when it leaves rows to the CPU and allow_cpu is false.
RowPlan plan_rows(int n_layers, int n_boards, bool allow_cpu);
// Layers the boards hold without the CPU's help: 10, 21, 31, 40 for 1..4 boards.
int layer_capacity(int n_boards);

enum class Part { Gate, Up, Down };

struct Stats {
    uint64_t calls = 0, runs = 0;
    double ms = 0, wait_ms = 0;
};

class KquantExperts {
public:
    // Opened transports are not expected; the object opens and closes them.
    KquantExperts(std::vector<std::unique_ptr<fpga::FpgaTransport>> boards, std::vector<int> layers, int threads, bool allow_cpu = true);
    ~KquantExperts();

    // Uploads one whole expert tensor [n_in, n_out, 256] (gate and up of a layer are sent together).
    void load(int layer, Part part, int ggml_type, const uint8_t* data);
    bool ready(int layer) const;

    // Unweighted expert outputs, as ExpertServer::compute: out[(t * n_used + k) * 2048 ...]. sel = -1: that slot is zero.
    void compute(int layer, int T, const float* x, int64_t ldx, const int32_t* sel, int64_t ld_sel, int n_used, float* out);

    int boards() const { return static_cast<int>(b_.size()); }
    const RowPlan& rows() const { return plan_; }
    const Stats& stats() const { return st_; }

private:
    struct Board {
        std::unique_ptr<fpga::FpgaTransport> t;
        fpga::FpgaRing ring;
    };
    struct Layer {
        int slot = -1;
        std::vector<BlockQ4_K> gate, up;           // waiting for the other one
        std::vector<BlockQ4_K> cpu_gu, cpu_dn;     // the CPU's rows: per expert [gate tail | up tail] and [down tail Ch0 | Ch1]
        bool gu = false, down = false;
    };
    struct Job {  // one expert applied to up to 32 slots
        int e, first, n;
    };
    int rows(int c) const { return plan_.begin[static_cast<size_t>(c) + 1] - plan_.begin[static_cast<size_t>(c)]; }
    uint32_t slot_addr(const Layer& l, int c, int e) const;
    void upload(const Layer& l, bool down, const BlockQ4_K* ch0, const BlockQ4_K* ch1, size_t stride);
    void cpu_rows(const Layer& l, bool down, const uint8_t* acts, float* out);

    std::vector<std::unique_ptr<Board>> b_;
    std::vector<Layer> layers_;
    ThreadPool pool_;
    RowPlan plan_;
    std::vector<Job> jobs_;
    std::vector<uint8_t> xq_, xs_, hq_;  // Q8_K activations: per token, per slot (grouped by expert), of h
    std::vector<float> gu_, h_, dn_;
    std::vector<int32_t> expert_, token_, order_;
    Stats st_;
};

}  // namespace tritfabric::kq

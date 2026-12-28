// bun-engine - routed experts of ordinary K- / I-quant models (UD-IQ3_XXS, ...) on the boards' Q4_K engine (docs/bun-engine.md).
//
// The core has no 3-bit engine, but IQ3_S and IQ3_XXS blocks fit into Q4_K blocks: within 32 weights their 16 signed levels
// are d (2s + 1) * {-15, -13, ..., 13, 15}, evenly spaced like Q4_K's 16 levels. IQ3_S converts without loss (up to the fp16
// rounding of one offset); IQ3_XXS stores 15.5 instead of 15 as its outermost magnitude, which becomes 15 (-3.2 % there).
// The price is size: 4.5 instead of 3.06 / 3.44 bits per weight in board memory.
//
// IQ4_XS (layers 24-39 of Unsloth's UD-IQ3_XXS file use it) has 16 levels that are NOT evenly spaced, so this conversion is a second
// quantization: the best evenly spaced levels for the range that each group of 32 weights uses. On bell-shaped weights the error grows from
// 7.7 % to 10.1 % RMS in these layers (Q4_K 7.1 %, IQ3_S 16.6 %, IQ3_XXS 21.3 %). The new core (fpga/rtl/nc) needs no conversion.
//
// Every expert is cut by ROWS over all boards, so 8 experts load N boards equally (whole experts per board would leave the
// boards waiting for the unluckiest one). What the boards cannot hold stays in host memory; the CPU computes it while they work.
//
// The core accepts activation rows in whole 32-byte beats only (tf_matrix_core.sv, S_DEC4), i.e. columns in steps of 2,048, but the
// down matrices have 512. So the down matrices of four consecutive experts lie side by side as ONE 2,048-column matrix, and an
// activation row carries h of one expert in its quarter and zeros elsewhere. That costs no memory, but a down job streams 4 x the
// words that it needs. Up to 4 rows take the same time, so selected experts of one group share a job. Because board time is that
// expensive for down, the rows that do not fit the boards are down rows first, gate / up rows only after that.
//
// Slot of one GROUP of 4 experts on board c, which owns g gate / up rows and 2 d down rows per channel of each of them
// (words per channel; 4 (16 g + 8 d) in total):
//   16 g i .. + 16 g   expert 4k + i: Ch0 gate rows [a, a + g), Ch1 up rows [a, a + g)      -> ONE Q4_K matmul returns [gate | up]
//   64 g   .. + 32 d   down rows of experts 4k .. 4k + 3 side by side (4 x 4 words): Ch0 rows [2b, 2b + 2d), Ch1 1024 + the same
// An expert FFN takes two trips (gate + up, SwiGLU on the host, down). They overlap: the down job of a group is queued as soon as
// the gate + up of its selected experts is back, while the boards still work on the next experts.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "bun_engine/board_host.hpp"
#include "bun_engine/tensor_types.hpp"
#include "bun_engine/thread_pool.hpp"

namespace bun_engine::kq {

inline constexpr int kE = 2048, kFF = 512, kNExp = 256;
inline constexpr int kGroup = 4;                          // experts whose down matrices lie side by side
inline constexpr uint32_t kBaseWord = 8;
inline constexpr uint32_t kGuWords = 16, kDnWords = 8;    // per expert and channel: one gate / up row, one PAIR of down rows
inline constexpr uint32_t kWordsPerRow = kGuWords + kDnWords;
inline constexpr size_t kLayerBytes = size_t{3} * kE * kFF * kNExp / 256 * sizeof(BlockQ4_K);  // one layer as Q4_K: 432 MiB
inline constexpr size_t kReservedRam = size_t{20} << 30;  // stays free: the n-gram table in the page cache (13 GiB), the rest of the model, the system
inline constexpr int kRowUnit = 4;                        // the core writes 32-byte lines

inline constexpr int kTypeQ4K = 12, kTypeIq3Xxs = 18, kTypeIq3S = 21, kTypeIq4Xs = 23;  // ggml type ids
constexpr bool convertible(int ggml_type) { return ggml_type == kTypeQ4K || ggml_type == kTypeIq3Xxs || ggml_type == kTypeIq3S || ggml_type == kTypeIq4Xs; }
size_t block_bytes(int ggml_type);  // per 256 weights
// n_blocks blocks of 256 weights -> Q4_K (a copy for Q4_K itself)
void to_q4k(int ggml_type, const uint8_t* src, BlockQ4_K* dst, int64_t n_blocks);

// Row split of every expert, each half counted from 0 to 512: board c owns gate / up rows [gu[c], gu[c + 1]) and the down row pairs
// [dn[c], dn[c + 1]) of each channel; the CPU has the rest, [gu[n], 512) and [dn[n], 512).
struct RowPlan {
    std::vector<int> gu, dn;  // n_boards + 1 entries each, multiples of kRowUnit
    double cpu_speed = 0;     // the one it was made for
    bool moved = false;       // the CPU has more rows than the boards leave over
    int cpu_gu() const { return kFF - gu.back(); }
    int cpu_dn() const { return kFF - dn.back(); }
    double cpu_share() const {  // of the weights
        return static_cast<double>(static_cast<int>(kGuWords) * cpu_gu() + static_cast<int>(kDnWords) * cpu_dn()) / (static_cast<int>(kWordsPerRow) * kFF);
    }
    size_t cpu_bytes(int n_layers) const { return static_cast<size_t>(cpu_share() * n_layers * static_cast<double>(kLayerBytes) + 0.5); }
};
struct CpuOptions {
    static constexpr double kMeasure = -1;
    bool allow = true;           // the CPU may compute rows at all
    double speed = 0;            // bytes/s on Q4_K rows, kMeasure, or 0: it takes only what the boards cannot hold
    size_t extra_ram = SIZE_MAX;  // for the rows that it takes on top of those
};
// Fills the boards: gate / up rows first, then down rows. Throws when that leaves rows to the CPU and it may not take them. With a known CPU
// speed, down rows also move to the CPU while that shortens a layer: boards and CPU work side by side, so the slower one counts (the same
// model as in scripts/estimate_tps.py).
RowPlan plan_rows(int n_layers, int n_boards, const CpuOptions& cpu = {});
// Layers (at most max_layers) that n boards serve while the CPU computes at most cpu_share of the weights: 10, 21, 31, 40 for
// 1..4 boards without the CPU. scripts/bun_engine_layers.py has the same formula.
int layer_capacity(int n_boards, double cpu_share = 0, int max_layers = 40);

enum class Part { Gate, Up, Down };

struct Stats {
    uint64_t calls = 0, runs = 0;
    double ms = 0, wait_ms = 0;
};

class KquantExperts {
public:
    // Opened transports are not expected; the object opens and closes them.
    KquantExperts(std::vector<std::unique_ptr<fpga::FpgaTransport>> boards, std::vector<int> layers, int threads, CpuOptions cpu = {});

    // Which experts share a down matrix (scripts/expert_groups.py): groups of kGroup experts, every one of the layer's kNExp once.
    // Before the layer's weights are loaded; without it experts 0-3, 4-7, ... share one.
    void order(int layer, const std::vector<std::vector<int>>& groups);
    // order() for every planned layer that the file of scripts/expert_groups.py lists ({"layers": {"3": [[e, e, e, e], ...]}});
    // returns how many layers those were.
    int order_from(const std::filesystem::path& file);
    // Uploads one whole expert tensor [n_in, n_out, 256] (gate and up of a layer are sent together).
    void load(int layer, Part part, int ggml_type, const uint8_t* data);
    bool ready(int layer) const;

    // Unweighted expert outputs, as ExpertServer::compute: out[(t * n_used + k) * 2048 ...]. sel = -1: that slot is zero.
    void compute(int layer, int T, const float* x, int64_t ldx, const int32_t* sel, int64_t ld_sel, int n_used, float* out);

    int boards() const { return static_cast<int>(b_.size()); }
    const RowPlan& rows() const { return plan_; }
    const Stats& stats() const { return st_; }

private:
    struct Layer {
        int slot = -1;
        std::vector<BlockQ4_K> gate, up;           // waiting for the other one
        std::vector<BlockQ4_K> cpu_gu, cpu_dn;     // the CPU's rows: per expert [gate tail | up tail] and [down tail Ch0 | Ch1]
        std::vector<int32_t> place;                // of each expert among the layer's, order(); empty: its own number
        bool gu = false, down = false;
    };
    struct Job {  // up to 32 positions: gate / up of expert `id`, or down of group `id`
        int id, first, n;
    };
    struct Piece {  // positions of one expert within a job
        int e, first, n, job_n, job_off;
    };
    const std::vector<int>& cuts(bool down) const { return down ? plan_.dn : plan_.gu; }
    int rows(int c, bool down) const { return cuts(down)[static_cast<size_t>(c) + 1] - cuts(down)[static_cast<size_t>(c)]; }
    uint32_t gu_addr(const Layer& l, int c, int e) const;
    uint32_t dn_addr(const Layer& l, int c, int group) const;
    void upload(const Layer& l, bool down, const BlockQ4_K* ch0, const BlockQ4_K* ch1, size_t stride);
    void cpu_rows(const Layer& l, bool down, int p0, int p1, const uint8_t* acts, float* out);

    std::vector<std::unique_ptr<host::Board>> b_;
    std::vector<Layer> layers_;
    ThreadPool pool_;
    RowPlan plan_;
    std::vector<Job> jobs_, dn_jobs_;  // both in the order of positions
    std::vector<Piece> pieces_;
    std::vector<uint8_t> xq_, xs_, hq_;  // Q8_K activations: per token, per position (slots grouped by expert), of h
    std::vector<float> gu_, h_, dn_;
    std::vector<int32_t> expert_, token_, order_;
    Stats st_;
};

}  // namespace bun_engine::kq

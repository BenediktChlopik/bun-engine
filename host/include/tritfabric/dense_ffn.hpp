// TritFabric - feed-forward layers of DENSE models (Muse Glimmer 1.5 30B, ...) on the boards' Q4_K engine (docs/muse.md).
//
// A dense model reads every weight for every token, so what counts is memory with its own bandwidth: layers that do not fit the
// GPUs would otherwise wait for the CPU's RAM. The boards hold whole SwiGLU blocks: down( silu(gate x) * (up x) ).
//
// The core accepts at most 4,096 columns for Q4_K (tf_matrix_core.sv, S_DEC4). Wider matrices are cut into column segments; every
// segment is a matmul of its own and the host adds the partial sums. Activation rows must fill whole 32-byte beats, which means columns in
// steps of 2,048: the last segment is padded with zero blocks (n_embd 6,656 -> 8,192: 16 % more words per Muse layer). Q8_K activations are independent per 256 columns, so
// quantizing once and slicing gives each segment exactly the bytes the whole row would have used.
//
// Every matrix is also cut by ROWS over all boards, so N boards work on one layer together. Layer slot of a board that owns gate /
// up rows [a, b) and down rows [p, q) of each half (words per channel):
//   for every segment of n_embd:  Ch0 gate rows [a, b), Ch1 up rows [a, b)
//   for every segment of n_ff:    Ch0 down rows [p, q), Ch1 down rows n_embd / 2 + [p, q)
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "tritfabric/fpga_transport.hpp"
#include "tritfabric/tensor_types.hpp"
#include "tritfabric/thread_pool.hpp"

namespace tritfabric::dense {

inline constexpr int kMaxCols = 4096;  // per Q4_K descriptor
inline constexpr int kColUnit = 2048;  // 292 * K / 256 bytes per activation row, a multiple of 32
inline constexpr int kMaxRows = 8192;  // per channel and descriptor: 4 tokens fit the core's 32,768 result words
inline constexpr int kTile = 4;        // tokens per descriptor: 1 .. 4 take the same time, more would take proportionally longer
inline constexpr uint32_t kBaseWord = 8;

struct Shape {
    int n_embd = 0, n_ff = 0;
    bool operator==(const Shape&) const = default;
};
bool supported(const Shape& s);  // columns in whole Q4_K blocks, rows that can be cut into units of 4
// Layers that n boards hold together (0 = not supported). scripts/muse.py has the same formula.
int layer_capacity(const Shape& s, int n_boards);

enum class Part { Gate, Up, Down };

struct Stats {
    uint64_t calls = 0, tokens = 0;
    double ms = 0, wait_ms = 0;
};

class DenseFfn {
public:
    // Opened transports are not expected; the object opens and closes them.
    DenseFfn(std::vector<std::unique_ptr<fpga::FpgaTransport>> boards, std::vector<int> layers, Shape shape, int threads);
    ~DenseFfn();

    void load(int layer, Part part, const BlockQ4_K* data);  // one whole Q4_K tensor
    bool ready(int layer) const;
    // out[t * n_embd ...] = down( silu(gate x_t) * (up x_t) )
    void compute(int layer, int T, const float* x, int64_t ldx, float* out);

    const Shape& shape() const { return s_; }
    int boards() const { return static_cast<int>(b_.size()); }
    const Stats& stats() const { return st_; }

private:
    struct Board {
        std::unique_ptr<fpga::FpgaTransport> t;
        fpga::FpgaRing ring;
        int gu0 = 0, gu1 = 0, dn0 = 0, dn1 = 0;  // rows (per channel)
    };
    struct Op {  // one descriptor of a tile
        int board, seg, row0, rows;
        const float* out;
    };
    struct Layer {
        int slot = -1;
        unsigned have = 0;  // bit per Part
    };
    uint32_t words(const Board& b) const;  // per layer and channel
    uint32_t addr(const Board& b, int slot, bool down, int seg, int row) const;
    void upload(const Layer& l, int ch, bool down, int first_row, const BlockQ4_K* data);
    void submit(const Layer& l, bool down, const uint8_t* acts, size_t act_row, int n_tok, std::vector<Op>& ops, std::vector<fpga::RingTicket>& tk);
    void collect(bool down, int n_tok, const std::vector<Op>& ops, const std::vector<fpga::RingTicket>& tk, float* sum);

    Shape s_;
    std::vector<std::unique_ptr<Board>> b_;
    std::vector<Layer> layers_;
    ThreadPool pool_;
    Stats st_;
};

}  // namespace tritfabric::dense

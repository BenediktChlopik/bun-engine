// bun-engine - what the two Q4_K services (kquant_experts.hpp, dense_ffn.hpp) share on the host: opening the boards, uploads with a
// read-back, and the CPU's own share of the rows on the fast (JIT) kernels.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "bun_engine/fpga_transport.hpp"
#include "bun_engine/tensor_types.hpp"
#include "bun_engine/thread_pool.hpp"

namespace bun_engine::host {

// Threads next to llama.cpp's own ones: not pinned. BUN_ENGINE_SPIN_US (default 200): how long they keep spinning after a job. A longer
// time saves waking them in every layer, but takes the cores from llama.cpp's threads; scripts/tune.py tries it.
ThreadPoolOptions pool_options(int threads);

struct Board {
    std::unique_ptr<fpga::FpgaTransport> t;
    fpga::FpgaRing ring;
    ~Board();
};
// Opens a transport and its ring and checks that the shell is the one we know. index: only for the error text.
std::unique_ptr<Board> open_board(std::unique_ptr<fpga::FpgaTransport> t, int index);

// fn(c) for every board on the pool; the first failure is thrown again as "<who>: board c: <reason>".
void for_each_board(ThreadPool& pool, int n, const char* who, const std::function<void(int)>& fn);

// Writes to one board's DDR4 and reads everything back once: a flipped bit would stay for the whole session.
class Upload {
public:
    explicit Upload(fpga::FpgaRing& r) : r_(r) { r_.arena_reset(); }
    // Room for `bytes` that go to `addr` of the channels in the mask (1 = Ch0, 2 = Ch1, 3 = first half Ch0, second half Ch1). Fill it
    // before the next call. what: for the error text.
    uint8_t* add(size_t bytes, uint32_t addr, unsigned channels, int what);
    void finish();  // waits and compares; needed after the last add()

private:
    void send();
    struct Piece {
        fpga::FpgaRing::Buf data, back;
        uint32_t addr;
        unsigned channels;
        int what;
    };
    fpga::FpgaRing& r_;
    std::vector<Piece> pieces_;
};

inline constexpr size_t kActBlk = 292;  // Q8_K block of 256 columns
constexpr size_t act_bytes(int cols) { return static_cast<size_t>(cols) / 256 * kActBlk; }
// f32 rows -> Q8_K rows of act_bytes(cols), with exactly the bytes of kern::quantize_acts
void quantize(const float* x, int64_t ldx, int cols, int n_tok, uint8_t* dst, ThreadPool* pool = nullptr);

// y[t * ldy + r] = rows[r] . acts[t] for `n_rows` contiguous Q4_K rows; bit-identical to kern::matmul_rows. The acts are tokens
// [t_off, t_off + n_tok) of a batch of n_total: Q4_K rounds the first n_total - n_total % 4 of a batch differently from the rest.
// next: what the caller reads afterwards (prefetch), or nullptr.
void q4k_matmul(const BlockQ4_K* rows, int cols, int64_t n_rows, const uint8_t* acts, int n_tok, int n_total, int t_off, float* y, int64_t ldy,
                const void* next = nullptr);

// How fast this machine works through Q4_K rows that are not in a cache, in bytes/s, with the pool's threads and n_tok tokens at a time (more
// tokens: fewer bytes/s). Takes ~0.2 s and 256 MiB of RAM.
double measure_q4k_speed(ThreadPool& pool, int n_tok = 1);

}  // namespace bun_engine::host

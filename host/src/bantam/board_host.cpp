#include "tritfabric/board_host.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>

#include "tritfabric/kernels.hpp"
#include "tritfabric/xbyak_trunk.hpp"

namespace tritfabric::host {

using namespace fpga;

ThreadPoolOptions pool_options(int threads) {
    ThreadPoolOptions o;
    o.n_threads = std::max(1, threads);
    o.pin_threads = false;
    const char* v = std::getenv("TRITFABRIC_SPIN_US");
    o.spin_us = v && *v ? std::clamp(std::atoi(v), 0, 100000) : 200;
    return o;
}

Board::~Board() {
    ring.close();
    if (t) t->close();
}

std::unique_ptr<Board> open_board(std::unique_ptr<FpgaTransport> t, int index) {
    auto b = std::make_unique<Board>();
    b->t = std::move(t);
    b->t->open();
    const Bar0Check c = check_bar0_contract(*b->t);
    if (!c.ok) throw std::runtime_error("board " + std::to_string(index) + ": BAR0 contract: " + c.error);
    RingConfig rc;
    if (b->t->is_mock()) rc.timeout_s = 3600.0;
    b->ring.open(*b->t, rc);
    // another program's image check must not mistake this content for its own map
    b->t->write32(reg::kMapHashLo, 0);
    b->t->write32(reg::kMapHashHi, 0);
    return b;
}

void for_each_board(ThreadPool& pool, int n, const char* who, const std::function<void(int)>& fn) {
    std::vector<std::string> err(static_cast<size_t>(n));
    pool.parallel_for(n, [&](int64_t b, int64_t e, int) {
        for (int64_t c = b; c < e; ++c) try {  // (an exception must not leave a pool thread)
            fn(static_cast<int>(c));
        } catch (const std::exception& x) {
            err[static_cast<size_t>(c)] = x.what();
        }
    });
    for (size_t c = 0; c < err.size(); ++c)
        if (!err[c].empty()) throw std::runtime_error(std::string(who) + ": board " + std::to_string(c) + ": " + err[c]);
}

uint8_t* Upload::add(size_t bytes, uint32_t addr, unsigned channels, int what) {
    Piece p{r_.arena_alloc(bytes), r_.arena_alloc(bytes), addr, channels, what};
    if (!p.data || !p.back || r_.free_entries() < 2 * (pieces_.size() + 1)) {
        finish();
        p.data = r_.arena_alloc(bytes), p.back = r_.arena_alloc(bytes);
        if (!p.data || !p.back) throw std::runtime_error("pinned arena too small");
    }
    pieces_.push_back(p);
    return p.data.va;
}

void Upload::send() {
    for (const Piece& p : pieces_) {
        const auto words = static_cast<uint32_t>(p.data.bytes / kDdrWordBytes / (p.channels == 3 ? 2 : 1));
        TfFpgaDesc d{};
        if (p.channels & 1) d.ch0_word_addr = p.addr, d.ch0_word_count = words;
        if (p.channels & 2) d.ch1_word_addr = p.addr, d.ch1_word_count = words;
        d.op = kOpDmaH2dDdr;
        d.host_act_bus_addr = p.data.bus;
        r_.enqueue(d);
        d.op = kOpDmaD2hDdr;
        d.flags = kFlFence;
        d.host_act_bus_addr = 0;
        d.host_out_bus_addr = p.back.bus;
        r_.enqueue(d);
    }
}

void Upload::finish() {
    if (!pieces_.empty()) {
        send();
        const RingResult res = r_.wait(r_.doorbell());
        if (res.err_flags) throw std::runtime_error("upload failed, error flags " + std::to_string(res.err_flags));
        for (const Piece& p : pieces_)
            if (std::memcmp(p.data.va, p.back.va, p.data.bytes)) throw std::runtime_error("DDR4 read-back of matrix " + std::to_string(p.what) + " differs");
        pieces_.clear();
    }
    r_.arena_reset();
}

void quantize(const float* x, int64_t ldx, int cols, int n_tok, uint8_t* dst, ThreadPool* pool) {
    const size_t row = act_bytes(cols);
    const auto part = [&](int64_t b, int64_t e, int) {
        for (int64_t t = b; t < e; ++t) xjit::trunk::quantize_q8_K(x + t * ldx, cols, reinterpret_cast<kern::BlockQ8_K*>(dst + static_cast<size_t>(t) * row));
    };
    if (pool && n_tok >= 8) pool->parallel_for(n_tok, part);
    else part(0, n_tok, 0);
}

void q4k_matmul(const BlockQ4_K* rows, int cols, int64_t n_rows, const uint8_t* acts, int n_tok, int n_total, int t_off, float* y, int64_t ldy, const void* next) {
    namespace jit = xjit::trunk;
    const bool batch_order = n_total > 3 && t_off < n_total - n_total % 4;
    if (n_tok == 1 && !batch_order) jit::gemv(GgmlType::Q4_K, rows, cols, n_rows, acts, y, next);
    else jit::gemm(GgmlType::Q4_K, rows, cols, n_rows, n_rows, acts, act_bytes(cols), n_tok, n_total, t_off, y, ldy, nullptr);
}

double measure_q4k_speed(ThreadPool& pool, int n_tok) {
    // pieces of the size of one expert's down rows, in random order, so that neither cache nor hardware prefetch helps more than in use
    constexpr int kCols = 512, kRows = 512;
    constexpr size_t kPiece = size_t{kRows} * kCols / 256, kPieces = (size_t{256} << 20) / (kPiece * sizeof(BlockQ4_K));
    std::vector<BlockQ4_K> w(kPiece * kPieces);
    std::mt19937 g(1);
    pool.parallel_for(static_cast<int64_t>(w.size()), [&](int64_t b, int64_t e, int) {
        for (int64_t i = b; i < e; ++i) std::memset(&w[static_cast<size_t>(i)], static_cast<int>(i % 97), sizeof(BlockQ4_K)), w[static_cast<size_t>(i)].d = w[static_cast<size_t>(i)].dmin = 0x1400;
    });
    std::vector<int> order(kPieces);
    for (size_t i = 0; i < kPieces; ++i) order[i] = static_cast<int>(i);
    std::shuffle(order.begin(), order.end(), g);
    const auto tok = static_cast<size_t>(std::clamp(n_tok, 1, 32));
    std::vector<float> x(tok * kCols, 0.5f), y(tok * kPieces * kRows);
    std::vector<uint8_t> a(tok * act_bytes(kCols));
    quantize(x.data(), kCols, kCols, static_cast<int>(tok), a.data());
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        pool.parallel_for(static_cast<int64_t>(kPieces), [&](int64_t b, int64_t e, int) {
            for (int64_t i = b; i < e; ++i)
                q4k_matmul(w.data() + static_cast<size_t>(order[static_cast<size_t>(i)]) * kPiece, kCols, kRows, a.data(), static_cast<int>(tok), static_cast<int>(tok), 0,
                           y.data() + i * kRows, static_cast<int64_t>(kPieces * kRows));
        });
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return static_cast<double>(w.size() * sizeof(BlockQ4_K)) / best;
}

}  // namespace tritfabric::host

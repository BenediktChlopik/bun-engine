#include "tritfabric/dense_ffn.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "tritfabric/kernels.hpp"

namespace tritfabric::dense {

using namespace fpga;

namespace {

constexpr int kUnit = 4;          // rows per channel: result lines of 32 bytes, DDR4 bursts of 8 words
constexpr int kTilesInFlight = 8;  // per arena lap
constexpr size_t kActBlk = 292;    // Q8_K block of 256 columns

size_t act_bytes(int cols) { return static_cast<size_t>(cols) / 256 * kActBlk; }
int segments(int cols) { return (cols + kMaxCols - 1) / kMaxCols; }
int seg_used(int cols, int seg) { return std::min(kMaxCols, cols - seg * kMaxCols); }                         // columns with weights
int seg_cols(int cols, int seg) { return (seg_used(cols, seg) + kColUnit - 1) / kColUnit * kColUnit; }  // as stored and streamed
int cut(int rows, int n, int c) { return static_cast<int>(int64_t{rows / kUnit} * c / n) * kUnit; }  // first row of board c
uint32_t row_words(int cols) { return static_cast<uint32_t>(cols) / 256 * 2; }
int stored(int cols) { return (cols + kColUnit - 1) / kColUnit * kColUnit; }

// Not strtod: llama.cpp's programs may set a locale with a decimal comma.
double share_from_env() {
    const char* v = std::getenv("TRITFABRIC_FFN_CPU_ROWS");
    if (!v || !*v) return 0;
    double f = 0;
    const char* end = v + std::strlen(v);
    const auto r = std::from_chars(v, end, f);
    if (r.ec != std::errc{} || r.ptr != end || !(f >= 0 && f <= kMaxCpuShare))
        throw std::invalid_argument("dense FFN: TRITFABRIC_FFN_CPU_ROWS=" + std::string(v) + " is not a share from 0 to 0.9");
    return f;
}

ThreadPoolOptions pool_options(int threads) {
    ThreadPoolOptions o;
    o.n_threads = std::max(1, threads);
    o.pin_threads = false;
    o.spin_us = 200;
    return o;
}

}  // namespace

bool supported(const Shape& s) {
    return s.n_embd >= 256 && s.n_ff >= 256 && s.n_embd % 256 == 0 && s.n_ff % 256 == 0;
}

int cpu_rows(int rows, double share) {
    const int units = rows / kUnit;
    return std::min(static_cast<int>(share * units + 0.5), units - 1) * kUnit;
}

int layer_capacity(const Shape& s, int n, double share) {
    if (!supported(s) || n < 1 || n > 8 || !(share >= 0 && share <= kMaxCpuShare)) return 0;
    const int gu = s.n_ff - cpu_rows(s.n_ff, share), dn = s.n_embd / 2 - cpu_rows(s.n_embd / 2, share);  // rows of the boards
    uint64_t worst = 0;
    for (int c = 0; c < n; ++c)
        worst = std::max(worst, uint64_t{static_cast<uint32_t>(cut(gu, n, c + 1) - cut(gu, n, c))} * row_words(stored(s.n_embd)) +
                                    uint64_t{static_cast<uint32_t>(cut(dn, n, c + 1) - cut(dn, n, c))} * row_words(stored(s.n_ff)));
    return static_cast<int>((kDdrWordsPerCh - kBaseWord) / worst);
}

DenseFfn::DenseFfn(std::vector<std::unique_ptr<FpgaTransport>> boards, std::vector<int> layers, Shape shape, int threads, double cpu_share) : s_(shape), pool_(pool_options(threads)) {
    const bool from_env = cpu_share == kShareFromEnv;
    if (from_env) cpu_share = share_from_env();
    const int n = static_cast<int>(boards.size()), cap = layer_capacity(shape, n, cpu_share);
    if (cap == 0) throw std::invalid_argument("dense FFN: this shape, board count or CPU share is not supported");
    gu_cpu_ = cpu_rows(s_.n_ff, cpu_share), dn_cpu_ = cpu_rows(s_.n_embd / 2, cpu_share);
    if (static_cast<int>(layers.size()) > cap)
        throw std::invalid_argument("dense FFN: " + std::to_string(layers.size()) + " layers do not fit, " + std::to_string(n) + " board(s) hold " + std::to_string(cap));
    for (size_t i = 0; i < layers.size(); ++i) {
        const int l = layers[i];
        if (l < 0 || l > 1023) throw std::invalid_argument("dense FFN: bad layer");
        if (static_cast<size_t>(l) >= layers_.size()) layers_.resize(static_cast<size_t>(l) + 1);
        if (layers_[static_cast<size_t>(l)].slot >= 0) throw std::invalid_argument("dense FFN: layer listed twice");
        layers_[static_cast<size_t>(l)].slot = static_cast<int>(i);
    }
    for (int c = 0; c < n; ++c) {
        auto b = std::make_unique<Board>();
        b->t = std::move(boards[static_cast<size_t>(c)]);
        b->gu0 = cut(s_.n_ff - gu_cpu_, n, c), b->gu1 = cut(s_.n_ff - gu_cpu_, n, c + 1);
        b->dn0 = cut(s_.n_embd / 2 - dn_cpu_, n, c), b->dn1 = cut(s_.n_embd / 2 - dn_cpu_, n, c + 1);
        b->t->open();
        const Bar0Check k = check_bar0_contract(*b->t);
        if (!k.ok) throw std::runtime_error("board " + std::to_string(c) + ": BAR0 contract: " + k.error);
        RingConfig rc;
        if (b->t->is_mock()) rc.timeout_s = 3600.0;
        b->ring.open(*b->t, rc);
        // another program's image check must not mistake this content for its own map
        b->t->write32(reg::kMapHashLo, 0);
        b->t->write32(reg::kMapHashHi, 0);
        b_.push_back(std::move(b));
    }
    if (from_env && gu_cpu_ > 0)
        std::fprintf(stderr, "[tritfabric] the CPU computes %.1f %% of the rows of these layers (%.2f GB of RAM)\n", 100.0 * gu_cpu_ / s_.n_ff, static_cast<double>(cpu_bytes()) / 1e9);
}

DenseFfn::~DenseFfn() {
    for (auto& b : b_) {
        b->ring.close();
        b->t->close();
    }
}

size_t DenseFfn::cpu_bytes() const {
    size_t n = 0;
    for (const Layer& l : layers_) n += l.slot >= 0;
    return n * 2 * (static_cast<size_t>(gu_cpu_) * static_cast<size_t>(s_.n_embd / 256) + static_cast<size_t>(dn_cpu_) * static_cast<size_t>(s_.n_ff / 256)) * sizeof(BlockQ4_K);
}

bool DenseFfn::ready(int l) const { return l >= 0 && static_cast<size_t>(l) < layers_.size() && layers_[static_cast<size_t>(l)].have == 7; }

uint32_t DenseFfn::words(const Board& b) const {
    return static_cast<uint32_t>(b.gu1 - b.gu0) * row_words(stored(s_.n_embd)) + static_cast<uint32_t>(b.dn1 - b.dn0) * row_words(stored(s_.n_ff));
}

// row: relative to the board's first one
uint32_t DenseFfn::addr(const Board& b, int slot, bool down, int seg, int row) const {
    const uint32_t gu = static_cast<uint32_t>(b.gu1 - b.gu0), rows = down ? static_cast<uint32_t>(b.dn1 - b.dn0) : gu;
    return kBaseWord + static_cast<uint32_t>(slot) * words(b) + (down ? gu * row_words(stored(s_.n_embd)) : 0) + rows * row_words(seg * kMaxCols) +
           static_cast<uint32_t>(row) * row_words(seg_cols(down ? s_.n_ff : s_.n_embd, seg));
}

// One channel of every board: rows first_row + [the board's rows] of a matrix, column segment by column segment.
void DenseFfn::upload(const Layer& l, int ch, bool down, int first_row, const BlockQ4_K* data) {
    const int cols = down ? s_.n_ff : s_.n_embd;
    std::vector<std::string> err(b_.size());
    pool_.parallel_for(static_cast<int64_t>(b_.size()), [&](int64_t c0, int64_t c1, int) {
        for (int64_t c = c0; c < c1; ++c) try {  // (an exception must not leave a pool thread)
            Board& b = *b_[static_cast<size_t>(c)];
            const int r0 = down ? b.dn0 : b.gu0, rows = (down ? b.dn1 : b.gu1) - r0;
            FpgaRing& r = b.ring;
            for (int seg = 0; seg < segments(cols); ++seg) {
                const size_t blk = static_cast<size_t>(seg_cols(cols, seg)) / 256, row_b = blk * sizeof(BlockQ4_K), used_b = static_cast<size_t>(seg_used(cols, seg)) / 256 * sizeof(BlockQ4_K);
                const int step = static_cast<int>(r.arena_max_alloc() / row_b) / kUnit * kUnit;
                for (int a = 0; a < rows; a += step) {
                    const int m = std::min(step, rows - a);
                    r.arena_reset();
                    const FpgaRing::Buf p = r.arena_alloc(row_b * static_cast<size_t>(m)), q = r.arena_alloc(row_b * static_cast<size_t>(m));
                    if (!p || !q) throw std::runtime_error("pinned arena too small");
                    for (int i = 0; i < m; ++i) {
                        std::memset(p.va + row_b * static_cast<size_t>(i) + used_b, 0, row_b - used_b);
                        std::memcpy(p.va + row_b * static_cast<size_t>(i),
                                    data + static_cast<size_t>(first_row + r0 + a + i) * static_cast<size_t>(cols / 256) + static_cast<size_t>(seg * (kMaxCols / 256)), used_b);
                    }
                    TfFpgaDesc d{};
                    (ch ? d.ch1_word_addr : d.ch0_word_addr) = addr(b, l.slot, down, seg, a);
                    (ch ? d.ch1_word_count : d.ch0_word_count) = static_cast<uint32_t>(m) * row_words(seg_cols(cols, seg));
                    d.op = kOpDmaH2dDdr;
                    d.host_act_bus_addr = p.bus;
                    r.enqueue(d);
                    d.op = kOpDmaD2hDdr;  // read everything back once: a flipped bit would stay for the whole session
                    d.flags = kFlFence;
                    d.host_act_bus_addr = 0;
                    d.host_out_bus_addr = q.bus;
                    r.enqueue(d);
                    const RingResult res = r.wait(r.doorbell());
                    if (res.err_flags) throw std::runtime_error("upload failed, error flags " + std::to_string(res.err_flags));
                    if (std::memcmp(p.va, q.va, row_b * static_cast<size_t>(m))) throw std::runtime_error("DDR4 read-back differs");
                }
            }
            r.arena_reset();
        } catch (const std::exception& e) {
            err[static_cast<size_t>(c)] = e.what();
        }
    });
    for (size_t c = 0; c < err.size(); ++c)
        if (!err[c].empty()) throw std::runtime_error("dense FFN: board " + std::to_string(c) + ": " + err[c]);
}

void DenseFfn::load(int il, Part part, const BlockQ4_K* data) {
    if (il < 0 || static_cast<size_t>(il) >= layers_.size() || layers_[static_cast<size_t>(il)].slot < 0) throw std::invalid_argument("dense FFN: layer not planned");
    Layer& l = layers_[static_cast<size_t>(il)];
    if (part == Part::Down) {
        upload(l, 0, true, 0, data);
        upload(l, 1, true, s_.n_embd / 2, data);
    } else {
        upload(l, part == Part::Up, false, 0, data);
    }
    // the caller's memory is gone after this call: keep a copy of the CPU's rows
    const bool down = part == Part::Down;
    const size_t blk = static_cast<size_t>(down ? s_.n_ff : s_.n_embd) / 256, R = static_cast<size_t>(down ? dn_cpu_ : gu_cpu_), half = static_cast<size_t>(down ? s_.n_embd / 2 : s_.n_ff);
    auto& keep = l.cpu[static_cast<int>(part)];
    keep.resize((down ? 2 : 1) * R * blk);
    for (size_t h = 0; h < (down ? 2u : 1u) && R; ++h) std::memcpy(keep.data() + h * R * blk, data + ((h + 1) * half - R) * blk, R * blk * sizeof(BlockQ4_K));
    l.have |= 1u << static_cast<int>(part);
}

// All descriptors of one matrix pair (gate | up) or of down, for up to kTile tokens; one doorbell per board.
void DenseFfn::submit(const Layer& l, bool down, const uint8_t* acts, size_t act_row, int n_tok, std::vector<Op>& ops, std::vector<RingTicket>& tk) {
    const int cols = down ? s_.n_ff : s_.n_embd;
    ops.clear();
    tk.assign(b_.size(), {});
    for (size_t c = 0; c < b_.size(); ++c) {
        Board& b = *b_[c];
        FpgaRing& r = b.ring;
        const int rows = down ? b.dn1 - b.dn0 : b.gu1 - b.gu0;
        if (rows == 0) continue;
        for (int seg = 0; seg < segments(cols); ++seg) {
            const int k = seg_cols(cols, seg);
            const size_t ab = act_bytes(k), used = act_bytes(seg_used(cols, seg));
            const FpgaRing::Buf a = r.arena_alloc(ab * static_cast<size_t>(n_tok));
            if (!a) throw std::runtime_error("dense FFN: pinned arena too small");
            for (int t = 0; t < n_tok; ++t) {
                std::memcpy(a.va + ab * static_cast<size_t>(t), acts + act_row * static_cast<size_t>(t) + act_bytes(seg * kMaxCols), used);
                std::memset(a.va + ab * static_cast<size_t>(t) + used, 0, ab - used);
            }
            for (int r0 = 0; r0 < rows; r0 += kMaxRows) {
                const int m = std::min(kMaxRows, rows - r0);
                const FpgaRing::Buf o = r.arena_alloc(size_t{2} * static_cast<size_t>(m) * sizeof(float) * static_cast<size_t>(n_tok));
                if (!o || r.free_entries() == 0) throw std::runtime_error("dense FFN: pinned arena or ring too small");
                TfFpgaDesc d{};
                d.op = kOpGemmQ4k;
                d.act_fmt = kActQ8_K;
                d.batch_B = static_cast<uint16_t>(n_tok);
                d.rows_per_ch = static_cast<uint32_t>(m);
                d.cols_K = static_cast<uint32_t>(k);
                d.ch0_word_addr = d.ch1_word_addr = addr(b, l.slot, down, seg, r0);
                d.ch0_word_count = d.ch1_word_count = static_cast<uint32_t>(m) * row_words(k);
                d.host_act_bus_addr = a.bus;
                d.host_out_bus_addr = o.bus;
                r.enqueue(d);
                ops.push_back({static_cast<int>(c), seg, (down ? b.dn0 : b.gu0) + r0, m, reinterpret_cast<const float*>(o.va)});
            }
        }
        tk[c] = r.doorbell();
    }
}

// The CPU's rows of one tile while the boards compute theirs. out: as sum of collect()
void DenseFfn::cpu_part(const Layer& l, bool down, const void* acts, int n_tok, float* out) {
    const int64_t R = down ? dn_cpu_ : gu_cpu_, half = down ? s_.n_embd / 2 : s_.n_ff, cols = down ? s_.n_ff : s_.n_embd;
    if (R == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int64_t kChunk = 32;
    const int64_t nc = (R + kChunk - 1) / kChunk;
    pool_.parallel_for(2 * nc, [&](int64_t i0, int64_t i1, int) {
        for (int64_t i = i0; i < i1; ++i) {
            const int64_t h = i / nc, r0 = i % nc * kChunk, r1 = std::min(R, r0 + kChunk);
            kern::WeightRef w;
            w.type = GgmlType::Q4_K;
            w.data = down ? l.cpu[2].data() + h * R * (cols / 256) : l.cpu[h].data();
            w.n_in = cols;
            w.n_out = R;
            w.row_bytes = static_cast<size_t>(cols / 256) * sizeof(BlockQ4_K);
            kern::matmul_rows(w, acts, n_tok, r0, r1, out + (h + 1) * half - R, 2 * half);
        }
    });
    st_.cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// sum: per token [Ch0 rows | Ch1 rows]
void DenseFfn::collect(bool down, int n_tok, const std::vector<Op>& ops, const std::vector<RingTicket>& tk, float* sum) {
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t c = 0; c < b_.size(); ++c) {
        if (tk[c].count == 0) continue;
        const RingResult res = b_[c]->ring.wait(tk[c]);
        if (res.err_flags) throw std::runtime_error("dense FFN: board " + std::to_string(c) + ": error flags " + std::to_string(res.err_flags));
    }
    st_.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const size_t half = static_cast<size_t>(down ? s_.n_embd / 2 : s_.n_ff);
    for (const Op& o : ops) {  // segment 0 comes first for every row, so it can overwrite
        const float* src = o.out;
        for (int t = 0; t < n_tok; ++t)
            for (size_t ch = 0; ch < 2; ++ch, src += o.rows) {
                float* dst = sum + (2 * static_cast<size_t>(t) + ch) * half + o.row0;
                if (o.seg == 0) std::memcpy(dst, src, static_cast<size_t>(o.rows) * sizeof(float));
                else for (int i = 0; i < o.rows; ++i) dst[i] += src[i];
            }
    }
}

void DenseFfn::compute(int il, int T, const float* x, int64_t ldx, float* out) {
    if (!ready(il)) throw std::logic_error("dense FFN: layer " + std::to_string(il) + " is not loaded");
    if (T < 1) throw std::invalid_argument("dense FFN: bad shape");
    const auto t_all = std::chrono::steady_clock::now();
    const Layer& l = layers_[static_cast<size_t>(il)];
    const size_t ax = act_bytes(s_.n_embd), ah = act_bytes(s_.n_ff), ff = static_cast<size_t>(s_.n_ff), e = static_cast<size_t>(s_.n_embd);
    struct Tile {
        std::vector<Op> gu, dn;
        std::vector<RingTicket> tg, td;
    };
    std::vector<Tile> tiles(kTilesInFlight);
    // the activations of all tiles in flight: the CPU needs them after the boards got their copy
    const size_t xs = ax * kTile + 64, hs = ah * kTile + 64, laps = static_cast<size_t>(std::min(kTilesInFlight, (T + kTile - 1) / kTile));
    std::vector<uint8_t> xq(xs * laps), hq(hs * laps);
    const void *xp[kTilesInFlight], *hp[kTilesInFlight];
    std::vector<float> gu(2 * ff * kTile), h(ff * kTile);
    for (int b = 0; b < T; b += kTile * kTilesInFlight) {
        const int nt = std::min(T - b, kTile * kTilesInFlight), n_tiles = (nt + kTile - 1) / kTile;
        const auto count = [&](int j) { return std::min(kTile, nt - j * kTile); };
        for (auto& bd : b_) bd->ring.arena_reset();
        for (int j = 0; j < n_tiles; ++j) {
            const void* q = xp[j] = kern::quantize_acts(GgmlType::Q4_K, x + (b + j * kTile) * ldx, ldx, s_.n_embd, count(j), xq.data() + xs * static_cast<size_t>(j), &pool_);
            Tile& t = tiles[static_cast<size_t>(j)];
            submit(l, false, static_cast<const uint8_t*>(q), ax, count(j), t.gu, t.tg);
        }
        // the down job of a tile is queued as soon as its gate + up is back, while the boards work on the next tiles
        for (int j = 0; j < n_tiles; ++j) {
            Tile& t = tiles[static_cast<size_t>(j)];
            cpu_part(l, false, xp[j], count(j), gu.data());
            collect(false, count(j), t.gu, t.tg, gu.data());
            for (int i = 0; i < count(j); ++i) kern::swiglu_vec(gu.data() + 2 * ff * static_cast<size_t>(i), gu.data() + 2 * ff * static_cast<size_t>(i) + ff, h.data() + ff * static_cast<size_t>(i), s_.n_ff);
            const void* q = hp[j] = kern::quantize_acts(GgmlType::Q4_K, h.data(), s_.n_ff, s_.n_ff, count(j), hq.data() + hs * static_cast<size_t>(j), &pool_);
            submit(l, true, static_cast<const uint8_t*>(q), ah, count(j), t.dn, t.td);
        }
        for (int j = 0; j < n_tiles; ++j) {
            const Tile& t = tiles[static_cast<size_t>(j)];
            float* dst = out + static_cast<size_t>(b + j * kTile) * e;
            cpu_part(l, true, hp[j], count(j), dst);
            collect(true, count(j), t.dn, t.td, dst);
        }
    }
    ++st_.calls;
    st_.tokens += static_cast<uint64_t>(T);
    st_.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all).count();
}

}  // namespace tritfabric::dense

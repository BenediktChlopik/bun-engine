#include "tritfabric/kquant_experts.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

#include "tritfabric/iq3_tables.hpp"
#include "tritfabric/iq3s_table.hpp"
#include "tritfabric/kernels.hpp"

namespace tritfabric::kq {

using namespace fpga;

namespace {

constexpr size_t kActX = kE / 256 * 292, kActH = kFF / 256 * 292;  // Q8_K wire rows
constexpr int kMaxB = 32;
static_assert(core_max_batch(kOpGemmQ4k, 0, 512, kE) >= kMaxB && core_max_batch(kOpGemmQ4k, 0, 1024, kFF) >= kMaxB);
constexpr size_t kGuBlk = kE / 256, kDnBlk = kFF / 256;  // Q4_K blocks per row
constexpr int kMaxSlots = 1024;  // (token, expert) pairs per device batch
static_assert(kRowUnit * kWordsPerRow % kDdrBurstWords == 0 && kBaseWord % kDdrBurstWords == 0);

// w = d (2s + 1) * m with odd m in [-15, 15]  ==  D * ls * q - M * lm,  D = 2 d, M = 15 d, ls = lm = 2s + 1, q = (m + 15) / 2
void put_block(float d, const uint8_t ls[8], const uint8_t q[256], BlockQ4_K* o) {
    o->d = kern::fp32_to_fp16(2.0f * d);
    o->dmin = kern::fp32_to_fp16(15.0f * d);
    uint8_t* s = o->scales;
    for (int j = 0; j < 4; ++j) s[j] = s[j + 4] = ls[j];
    for (int j = 4; j < 8; ++j) {
        s[j + 4] = static_cast<uint8_t>((ls[j] & 15) | ((ls[j] & 15) << 4));
        s[j - 4] |= static_cast<uint8_t>((ls[j] >> 4) << 6);
        s[j] |= static_cast<uint8_t>((ls[j] >> 4) << 6);
    }
    for (int j = 0; j < 256; j += 64)
        for (int l = 0; l < 32; ++l) o->qs[j / 2 + l] = static_cast<uint8_t>(q[j + l] | (q[j + 32 + l] << 4));
}

struct BlockIq3S {
    uint16_t d;
    uint8_t qs[64], qh[8], signs[32], scales[4];
};
static_assert(sizeof(BlockIq3S) == 110);

inline void put8(uint32_t g1, uint32_t g2, uint8_t sign, bool xxs, uint8_t* q) {
    for (int j = 0; j < 8; ++j) {
        int m = static_cast<int>(((j < 4 ? g1 : g2) >> (8 * (j & 3))) & 0xFF);
        if (xxs) m = std::min(m / 4, 15);  // 4, 12, ..., 52, 62 -> 1, 3, ..., 13, 15 (62 / 4 = 15.5)
        q[j] = static_cast<uint8_t>(((sign >> j & 1 ? -m : m) + 15) / 2);
    }
}

}  // namespace

size_t block_bytes(int t) {
    switch (t) {
        case kTypeQ4K: return sizeof(BlockQ4_K);
        case kTypeIq3Xxs: return sizeof(BlockIQ3_XXS);
        case kTypeIq3S: return sizeof(BlockIq3S);
        default: throw std::invalid_argument("kquant experts: ggml type " + std::to_string(t) + " does not fit the boards' Q4_K engine");
    }
}

void to_q4k(int type, const uint8_t* src, BlockQ4_K* dst, int64_t n) {
    const size_t bb = block_bytes(type);
    if (type == kTypeQ4K) {
        std::memcpy(dst, src, bb * static_cast<size_t>(n));
        return;
    }
    uint8_t q[256], ls[8];
    for (int64_t i = 0; i < n; ++i, src += bb) {
        uint16_t dh;
        std::memcpy(&dh, src, 2);
        const float d = kern::fp16_to_fp32(dh);
        const uint8_t* qs = src + 2;
        if (type == kTypeIq3Xxs) {
            // w = d / 4 (2s + 1) * grid, grid / 4 = odd magnitude
            for (int b = 0; b < 8; ++b) {
                uint32_t a;
                std::memcpy(&a, qs + 64 + 4 * b, 4);
                ls[b] = static_cast<uint8_t>(2 * (a >> 28) + 1);
                for (int l = 0; l < 4; ++l)
                    put8(iq3::kGrid[qs[8 * b + 2 * l]], iq3::kGrid[qs[8 * b + 2 * l + 1]], iq3::kSigns[(a >> (7 * l)) & 127], true, q + 32 * b + 8 * l);
            }
        } else {
            const uint8_t *qh = qs + 64, *sg = qh + 8, *sc = sg + 32;
            for (int b = 0; b < 8; ++b) {
                ls[b] = static_cast<uint8_t>(2 * ((sc[b / 2] >> (4 * (b & 1))) & 15) + 1);
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i1 = qs[8 * b + 2 * l] | ((uint32_t{qh[b]} << (8 - 2 * l)) & 256u);
                    const uint32_t i2 = qs[8 * b + 2 * l + 1] | ((uint32_t{qh[b]} << (7 - 2 * l)) & 256u);
                    put8(iq3::kIq3sGrid[i1], iq3::kIq3sGrid[i2], sg[4 * b + l], false, q + 32 * b + 8 * l);
                }
            }
        }
        put_block(d, ls, q, dst + i);
    }
}

// ---------------------------------------------------------------------------------------------------

RowPlan plan_rows(int n_layers, int n_boards, bool allow_cpu) {
    if (n_layers < 1 || n_boards < 1 || n_boards > 8) throw std::invalid_argument("kquant experts: bad layer / board count");
    const uint32_t per_expert = (kDdrWordsPerCh - kBaseWord) / (static_cast<uint32_t>(n_layers) * kNExp);  // words per channel and board
    const int fit = static_cast<int>(per_expert / kWordsPerRow) / kRowUnit;                                // row units per board
    constexpr int kUnits = kFF / kRowUnit;
    RowPlan p;
    p.begin.push_back(0);
    const bool all = fit >= (kUnits + n_boards - 1) / n_boards;
    if (!all && !allow_cpu)
        throw std::invalid_argument("kquant experts: " + std::to_string(n_layers) + " layers do not fit, " + std::to_string(n_boards) + " board(s) hold " +
                                    std::to_string(layer_capacity(n_boards)));
    if (fit < 1) throw std::invalid_argument("kquant experts: too many layers");
    for (int c = 0; c < n_boards; ++c) p.begin.push_back(p.begin.back() + kRowUnit * (all ? kUnits / n_boards + (c < kUnits % n_boards) : fit));
    return p;
}

int layer_capacity(int n_boards) {
    const uint32_t r = static_cast<uint32_t>((kFF / kRowUnit + n_boards - 1) / n_boards * kRowUnit);
    return static_cast<int>(std::min<uint32_t>(40, (kDdrWordsPerCh - kBaseWord) / (r * kWordsPerRow) / kNExp));
}

namespace {
ThreadPoolOptions pool_options(int threads) {
    ThreadPoolOptions o;
    o.n_threads = std::max(1, threads);
    o.pin_threads = false;
    o.spin_us = 200;
    return o;
}
}  // namespace

KquantExperts::KquantExperts(std::vector<std::unique_ptr<FpgaTransport>> boards, std::vector<int> layers, int threads, bool allow_cpu)
    : pool_(pool_options(threads)) {
    if (boards.empty()) throw std::invalid_argument("kquant experts: no board");
    plan_ = plan_rows(static_cast<int>(layers.size()), static_cast<int>(boards.size()), allow_cpu);
    for (size_t i = 0; i < layers.size(); ++i) {
        const int l = layers[i];
        if (l < 0 || l > 255) throw std::invalid_argument("kquant experts: bad layer");
        if (static_cast<size_t>(l) >= layers_.size()) layers_.resize(static_cast<size_t>(l) + 1);
        if (layers_[static_cast<size_t>(l)].slot >= 0) throw std::invalid_argument("kquant experts: layer listed twice");
        layers_[static_cast<size_t>(l)].slot = static_cast<int>(i);
    }
    for (auto& t : boards) {
        auto b = std::make_unique<Board>();
        b->t = std::move(t);
        b->t->open();
        const Bar0Check c = check_bar0_contract(*b->t);
        if (!c.ok) throw std::runtime_error("board " + std::to_string(b_.size()) + ": BAR0 contract: " + c.error);
        RingConfig rc;
        if (b->t->is_mock()) rc.timeout_s = 3600.0;
        b->ring.open(*b->t, rc);
        // another program's image check must not mistake this content for its own map
        b->t->write32(reg::kMapHashLo, 0);
        b->t->write32(reg::kMapHashHi, 0);
        b_.push_back(std::move(b));
    }
    gu_.resize(size_t{kMaxSlots} * 2 * kFF);
    h_.resize(size_t{kMaxSlots} * kFF);
    dn_.resize(size_t{kMaxSlots} * kE);
    xs_.resize(size_t{kMaxSlots} * kActX + 64);
    hq_.resize(size_t{kMaxSlots} * kActH + 64);
    expert_.resize(kMaxSlots);
    token_.resize(kMaxSlots);
    order_.resize(kMaxSlots);
}

KquantExperts::~KquantExperts() {
    for (auto& b : b_) {
        b->ring.close();
        b->t->close();
    }
}

bool KquantExperts::ready(int l) const {
    return l >= 0 && static_cast<size_t>(l) < layers_.size() && layers_[static_cast<size_t>(l)].gu && layers_[static_cast<size_t>(l)].down;
}

uint32_t KquantExperts::slot_addr(const Layer& l, int c, int e) const {
    return kBaseWord + static_cast<uint32_t>(l.slot * kNExp + e) * static_cast<uint32_t>(rows(c)) * kWordsPerRow;
}

// Row 0 of expert e: ch0 / ch1 + e * stride (blocks). Every board takes its own rows.
void KquantExperts::upload(const Layer& l, bool down, const BlockQ4_K* ch0, const BlockQ4_K* ch1, size_t stride) {
    const int n = boards();
    std::vector<std::string> err(static_cast<size_t>(n));
    pool_.parallel_for(n, [&](int64_t b0, int64_t b1, int) {
        for (int64_t cc = b0; cc < b1; ++cc) try {  // (an exception must not leave a pool thread)
            const int c = static_cast<int>(cc);
            const size_t blk = down ? 2 * kDnBlk : kGuBlk;  // blocks per channel of one gate / up row or its two down rows
            const size_t off = static_cast<size_t>(plan_.begin[static_cast<size_t>(c)]) * blk, bytes = static_cast<size_t>(rows(c)) * blk * sizeof(BlockQ4_K);
            const uint32_t words = static_cast<uint32_t>(bytes / kDdrWordBytes), base = down ? static_cast<uint32_t>(rows(c)) * 16 : 0;
            FpgaRing& r = b_[static_cast<size_t>(c)]->ring;
            const auto flush = [&] {
                if (r.pending()) {
                    const RingResult res = r.wait(r.doorbell());
                    if (res.err_flags) throw std::runtime_error("board " + std::to_string(c) + ": expert upload failed, error flags " + std::to_string(res.err_flags));
                }
                r.arena_reset();
            };
            const auto dma = [&](uint8_t op, int e, uint64_t bus) {
                TfFpgaDesc d{};
                d.op = op;
                d.ch0_word_addr = d.ch1_word_addr = slot_addr(l, c, e) + base;
                d.ch0_word_count = d.ch1_word_count = words;
                (op == kOpDmaH2dDdr ? d.host_act_bus_addr : d.host_out_bus_addr) = bus;
                r.enqueue(d);
            };
            r.arena_reset();
            for (int e = 0; e < kNExp; ++e) {
                FpgaRing::Buf p = r.arena_alloc(2 * bytes);
                if (!p) {
                    flush();
                    p = r.arena_alloc(2 * bytes);
                    if (!p) throw std::runtime_error("pinned arena too small");
                }
                std::memcpy(p.va, ch0 + static_cast<size_t>(e) * stride + off, bytes);
                std::memcpy(p.va + bytes, ch1 + static_cast<size_t>(e) * stride + off, bytes);
                dma(kOpDmaH2dDdr, e, p.bus);
            }
            flush();
            for (int e : {0, kNExp - 1}) {  // read back the first and the last expert
                const FpgaRing::Buf p = r.arena_alloc(2 * bytes);
                dma(kOpDmaD2hDdr, e, p.bus);
                const RingResult res = r.wait(r.doorbell());
                if (res.err_flags || std::memcmp(p.va, ch0 + static_cast<size_t>(e) * stride + off, bytes) ||
                    std::memcmp(p.va + bytes, ch1 + static_cast<size_t>(e) * stride + off, bytes))
                    throw std::runtime_error("board " + std::to_string(c) + ": DDR4 read-back of expert " + std::to_string(e) + " differs");
            }
            r.arena_reset();
        } catch (const std::exception& e) {
            err[static_cast<size_t>(cc)] = e.what();
        }
    });
    for (const std::string& m : err)
        if (!m.empty()) throw std::runtime_error("kquant experts: " + m);
}

void KquantExperts::load(int il, Part part, int type, const uint8_t* data) {
    if (il < 0 || static_cast<size_t>(il) >= layers_.size() || layers_[static_cast<size_t>(il)].slot < 0) throw std::invalid_argument("kquant experts: layer not planned");
    Layer& l = layers_[static_cast<size_t>(il)];
    const int64_t per_expert = int64_t{kE} * kFF / 256;
    const size_t bb = block_bytes(type), stride = static_cast<size_t>(per_expert);
    std::vector<BlockQ4_K> q(static_cast<size_t>(per_expert * kNExp));
    pool_.parallel_for(kNExp, [&](int64_t e0, int64_t e1, int) {
        to_q4k(type, data + static_cast<size_t>(e0 * per_expert) * bb, q.data() + e0 * per_expert, (e1 - e0) * per_expert);
    });
    // the CPU's tail rows of both halves, per expert
    const auto keep = [&](std::vector<BlockQ4_K>& dst, const BlockQ4_K* h0, const BlockQ4_K* h1, size_t blk) {
        const size_t off = static_cast<size_t>(plan_.board_rows()) * blk, n = static_cast<size_t>(plan_.cpu_rows()) * blk;
        dst.resize(2 * n * kNExp);
        for (size_t e = 0; e < kNExp && n; ++e) {
            std::memcpy(&dst[2 * n * e], h0 + e * stride + off, n * sizeof(BlockQ4_K));
            std::memcpy(&dst[2 * n * e + n], h1 + e * stride + off, n * sizeof(BlockQ4_K));
        }
    };
    if (part == Part::Down) {
        const BlockQ4_K *h0 = q.data(), *h1 = h0 + stride / 2;  // rows 0..1023 | 1024..2047
        upload(l, true, h0, h1, stride);
        keep(l.cpu_dn, h0, h1, 2 * kDnBlk);
        l.down = true;
        return;
    }
    (part == Part::Gate ? l.gate : l.up) = std::move(q);
    if (l.gate.empty() || l.up.empty()) return;
    upload(l, false, l.gate.data(), l.up.data(), stride);
    keep(l.cpu_gu, l.gate.data(), l.up.data(), kGuBlk);
    l.gu = true;
    std::vector<BlockQ4_K>().swap(l.gate);
    std::vector<BlockQ4_K>().swap(l.up);
}

// The CPU's rows of every job; acts and out are indexed by slot position (grouped by expert).
void KquantExperts::cpu_rows(const Layer& l, bool down, const uint8_t* acts, float* out) {
    const int64_t R = int64_t{plan_.cpu_rows()} * (down ? 2 : 1), first = int64_t{plan_.board_rows()} * (down ? 2 : 1);
    if (R == 0) return;
    const int64_t half = down ? kE / 2 : kFF, out_n = 2 * half, blk = static_cast<int64_t>(down ? kDnBlk : kGuBlk);
    constexpr int64_t kChunk = 32;
    const int64_t nc = (R + kChunk - 1) / kChunk, items = static_cast<int64_t>(jobs_.size()) * 2 * nc;
    pool_.parallel_for(items, [&](int64_t i0, int64_t i1, int) {
        for (int64_t i = i0; i < i1; ++i) {
            const Job& j = jobs_[static_cast<size_t>(i / (2 * nc))];
            const int64_t h = i / nc % 2, r0 = i % nc * kChunk, r1 = std::min(R, r0 + kChunk);
            kern::WeightRef w;
            w.type = GgmlType::Q4_K;
            w.data = (down ? l.cpu_dn : l.cpu_gu).data() + (2 * j.e + h) * R * blk;
            w.n_in = down ? kFF : kE;
            w.n_out = R;
            w.row_bytes = static_cast<size_t>(blk) * sizeof(BlockQ4_K);
            kern::matmul_rows(w, acts + static_cast<size_t>(j.first) * (down ? kActH : kActX), j.n, r0, r1, out + j.first * out_n + h * half + first, out_n);
        }
    });
}

void KquantExperts::compute(int il, int T, const float* x, int64_t ldx, const int32_t* sel, int64_t ld_sel, int n_used, float* out) {
    if (!ready(il)) throw std::logic_error("kquant experts: layer " + std::to_string(il) + " is not loaded");
    if (T < 1 || n_used < 1 || n_used > kMaxSlots) throw std::invalid_argument("kquant experts: bad shape");
    using clock = std::chrono::steady_clock;
    const auto ms = [](clock::time_point a) { return std::chrono::duration<double, std::milli>(clock::now() - a).count(); };
    const auto t_all = clock::now();
    const Layer& l = layers_[static_cast<size_t>(il)];
    const int step = kMaxSlots / n_used, n = boards();
    xq_.resize(static_cast<size_t>(std::min(step, T)) * kActX + 64);

    struct Bufs {
        const uint8_t *gu, *dn;
        RingTicket tg, td;
    };
    std::vector<Bufs> bufs;
    for (int b = 0; b < T; b += step) {
        const int nt = std::min(step, T - b), slots = nt * n_used;
        // ---- slots grouped by expert, cut into jobs of at most 32
        int32_t start[kNExp + 1] = {};
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < n_used; ++k) {
                const int32_t e = sel[(b + t) * ld_sel + k];
                expert_[static_cast<size_t>(t * n_used + k)] = e;
                if (e == -1) continue;  // not ours (a cache hit on the GPU): its output is zero
                if (e < 0 || e >= kNExp) throw std::out_of_range("kquant experts: expert id out of range");
                ++start[e + 1];
            }
        for (int e = 0; e < kNExp; ++e) start[e + 1] += start[e];
        const int S = start[kNExp];
        float* dst = out + static_cast<size_t>(b) * static_cast<size_t>(n_used) * kE;
        if (S < slots) std::memset(dst, 0, static_cast<size_t>(slots) * kE * sizeof(float));
        if (S == 0) continue;
        jobs_.clear();
        for (int e = 0; e < kNExp; ++e)
            for (int j = start[e]; j < start[e + 1]; j += kMaxB) jobs_.push_back(Job{e, j, std::min(kMaxB, start[e + 1] - j)});
        for (int s = 0; s < slots; ++s)
            if (expert_[static_cast<size_t>(s)] >= 0) order_[static_cast<size_t>(start[expert_[static_cast<size_t>(s)]]++)] = s;  // position -> slot
        const auto* xq = static_cast<const uint8_t*>(kern::quantize_acts(GgmlType::Q4_K, x + b * ldx, ldx, kE, nt, xq_.data(), &pool_));
        for (int p = 0; p < S; ++p) std::memcpy(xs_.data() + static_cast<size_t>(p) * kActX, xq + static_cast<size_t>(order_[static_cast<size_t>(p)] / n_used) * kActX, kActX);

        // ---- board jobs
        const size_t J = jobs_.size();
        bufs.assign(J * static_cast<size_t>(n), Bufs{});
        const auto submit = [&](int c, size_t j, bool down, const uint8_t* acts) {
            FpgaRing& r = b_[static_cast<size_t>(c)]->ring;
            const Job& jb = jobs_[j];
            const size_t act_row = down ? kActH : kActX, nb = static_cast<size_t>(jb.n);
            const uint32_t R = static_cast<uint32_t>(rows(c)) * (down ? 2 : 1);
            const FpgaRing::Buf a = r.arena_alloc(act_row * nb), o = r.arena_alloc(size_t{2} * R * sizeof(float) * nb);
            if (!a || !o || r.free_entries() == 0) throw std::runtime_error("kquant experts: pinned arena or ring too small");
            std::memcpy(a.va, acts + act_row * static_cast<size_t>(jb.first), act_row * nb);
            TfFpgaDesc d{};
            d.op = kOpGemmQ4k;
            d.act_fmt = kActQ8_K;
            d.batch_B = static_cast<uint16_t>(jb.n);
            d.rows_per_ch = R;
            d.cols_K = down ? kFF : kE;
            d.ch0_word_addr = d.ch1_word_addr = slot_addr(l, c, jb.e) + (down ? static_cast<uint32_t>(rows(c)) * 16 : 0);
            d.ch0_word_count = d.ch1_word_count = static_cast<uint32_t>(rows(c)) * (down ? 8 : 16);
            d.host_act_bus_addr = a.bus;
            d.host_out_bus_addr = o.bus;
            r.enqueue(d);
            Bufs& bf = bufs[j * static_cast<size_t>(n) + static_cast<size_t>(c)];
            (down ? bf.dn : bf.gu) = o.va;
        };
        const auto collect = [&](size_t j, bool down) {  // job j of every board -> gu_ / dn_ (by position)
            const Job& jb = jobs_[j];
            const size_t half = down ? kE / 2 : kFF, mul = down ? 2 : 1;
            float* dst = (down ? dn_.data() : gu_.data()) + static_cast<size_t>(jb.first) * 2 * half;
            for (int c = 0; c < n; ++c) {
                const Bufs& bf = bufs[j * static_cast<size_t>(n) + static_cast<size_t>(c)];
                const auto t0 = clock::now();
                const RingResult res = b_[static_cast<size_t>(c)]->ring.wait(down ? bf.td : bf.tg);
                st_.wait_ms += ms(t0);
                if (res.err_flags) throw std::runtime_error("kquant experts: board " + std::to_string(c) + ": error flags " + std::to_string(res.err_flags));
                const size_t R = static_cast<size_t>(rows(c)) * mul, a = static_cast<size_t>(plan_.begin[static_cast<size_t>(c)]) * mul;
                const float* src = reinterpret_cast<const float*>(down ? bf.dn : bf.gu);
                for (int t = 0; t < jb.n; ++t, src += 2 * R) {
                    float* o = dst + static_cast<size_t>(t) * 2 * half;
                    std::memcpy(o + a, src, R * sizeof(float));
                    std::memcpy(o + half + a, src + R, R * sizeof(float));
                }
            }
        };
        const auto activate = [&](int p0, int p1) {  // positions: h = SwiGLU(gate, up), then the Q8_K wire format
            for (int p = p0; p < p1; ++p) kern::swiglu_vec(gu_.data() + size_t{2} * kFF * static_cast<size_t>(p), gu_.data() + size_t{2} * kFF * static_cast<size_t>(p) + kFF, h_.data() + size_t{kFF} * static_cast<size_t>(p), kFF);
            kern::quantize_acts(GgmlType::Q4_K, h_.data() + size_t{kFF} * static_cast<size_t>(p0), kFF, kFF, p1 - p0, hq_.data() + kActH * static_cast<size_t>(p0), nullptr);
        };

        for (int c = 0; c < n; ++c) {
            FpgaRing& r = b_[static_cast<size_t>(c)]->ring;
            r.arena_reset();
            for (size_t j = 0; j < J; ++j) {
                submit(c, j, false, xs_.data());
                bufs[j * static_cast<size_t>(n) + static_cast<size_t>(c)].tg = r.doorbell();  // the board starts while the rest is staged
            }
        }
        cpu_rows(l, false, xs_.data(), gu_.data());  // while the boards compute theirs
        if (S < 64) {  // decode: the down job of an expert follows its own gate + up at once
            for (size_t j = 0; j < J; ++j) {
                collect(j, false);
                activate(jobs_[j].first, jobs_[j].first + jobs_[j].n);
                for (int c = 0; c < n; ++c) {
                    submit(c, j, true, hq_.data());
                    bufs[j * static_cast<size_t>(n) + static_cast<size_t>(c)].td = b_[static_cast<size_t>(c)]->ring.doorbell();
                }
            }
        } else {
            for (size_t j = 0; j < J; ++j) collect(j, false);
            pool_.parallel_for(S, [&](int64_t p0, int64_t p1, int) { if (p1 > p0) activate(static_cast<int>(p0), static_cast<int>(p1)); });
            for (int c = 0; c < n; ++c)
                for (size_t j = 0; j < J; ++j) {
                    submit(c, j, true, hq_.data());
                    bufs[j * static_cast<size_t>(n) + static_cast<size_t>(c)].td = b_[static_cast<size_t>(c)]->ring.doorbell();
                }
        }
        cpu_rows(l, true, hq_.data(), dn_.data());
        for (size_t j = 0; j < J; ++j) collect(j, true);
        for (int p = 0; p < S; ++p) std::memcpy(dst + static_cast<size_t>(order_[static_cast<size_t>(p)]) * kE, dn_.data() + static_cast<size_t>(p) * kE, kE * sizeof(float));
        st_.runs += static_cast<uint64_t>(S);
    }
    ++st_.calls;
    st_.ms += ms(t_all);
}

}  // namespace tritfabric::kq

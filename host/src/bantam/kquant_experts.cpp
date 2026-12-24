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
constexpr uint32_t kBatchGu = core_max_batch(kOpGemmQ4k, 0, 512, kE), kBatchDn = core_max_batch(kOpGemmQ4k, 0, 1024, kFF);
static_assert(kBatchGu == 64 && kBatchDn == 32);
constexpr int kMaxSlots = 1024;  // (token, expert) pairs per device batch
static_assert(kSlotWords % kDdrBurstWords == 0 && kBaseWord % kDdrBurstWords == 0);
static_assert(layer_capacity(1) == 10 && layer_capacity(2) == 21 && layer_capacity(3) == 31 && layer_capacity(4) >= 40);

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

namespace {
ThreadPoolOptions pool_options(int threads) {
    ThreadPoolOptions o;
    o.n_threads = std::max(1, threads);
    o.pin_threads = false;
    o.spin_us = 200;
    return o;
}
}  // namespace

KquantExperts::KquantExperts(std::vector<std::unique_ptr<FpgaTransport>> boards, std::vector<int> layers, int threads) : pool_(pool_options(threads)) {
    if (boards.empty()) throw std::invalid_argument("kquant experts: no board");
    const int cap = layer_capacity(static_cast<int>(boards.size()));
    if (static_cast<int>(layers.size()) > cap)
        throw std::invalid_argument("kquant experts: " + std::to_string(layers.size()) + " layers do not fit, " + std::to_string(boards.size()) + " board(s) hold " +
                                    std::to_string(cap));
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
    hq_.resize(size_t{kMaxSlots} * kActH + 64);
    expert_.resize(kMaxSlots);
    token_.resize(kMaxSlots);
    ident_.resize(kMaxSlots);
    for (int i = 0; i < kMaxSlots; ++i) ident_[static_cast<size_t>(i)] = i;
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

uint32_t KquantExperts::slot_addr(const Layer& l, int e) const {
    const int n = boards(), per = (kNExp + n - 1) / n;
    return kBaseWord + static_cast<uint32_t>(l.slot * per + e / n) * kSlotWords;
}

// Expert e's words: `words` per channel from ch0 / ch1 + e * stride.
void KquantExperts::upload(const Layer& l, uint32_t offset, uint32_t words, const uint8_t* ch0, const uint8_t* ch1, size_t stride) {
    const size_t bytes = size_t{words} * kDdrWordBytes;
    const int n = boards();
    // the boards' DMA runs in parallel; each board flushes when its pinned arena is full
    std::vector<std::string> err(static_cast<size_t>(n));
    pool_.parallel_for(n, [&](int64_t b0, int64_t b1, int) {
        for (int64_t c = b0; c < b1; ++c) try {  // (an exception must not leave a pool thread)
            FpgaRing& r = b_[static_cast<size_t>(c)]->ring;
            const auto flush = [&] {
                if (r.pending()) {
                    const RingResult res = r.wait(r.doorbell());
                    if (res.err_flags) throw std::runtime_error("board " + std::to_string(c) + ": expert upload failed, error flags " + std::to_string(res.err_flags));
                }
                r.arena_reset();
            };
            r.arena_reset();
            for (int e = static_cast<int>(c); e < kNExp; e += n) {
                FpgaRing::Buf p = r.arena_alloc(2 * bytes);
                if (!p) {
                    flush();
                    p = r.arena_alloc(2 * bytes);
                    if (!p) throw std::runtime_error("kquant experts: pinned arena too small");
                }
                std::memcpy(p.va, ch0 + static_cast<size_t>(e) * stride, bytes);
                std::memcpy(p.va + bytes, ch1 + static_cast<size_t>(e) * stride, bytes);
                TfFpgaDesc d{};
                d.op = kOpDmaH2dDdr;
                d.ch0_word_addr = d.ch1_word_addr = slot_addr(l, e) + offset;
                d.ch0_word_count = d.ch1_word_count = words;
                d.host_act_bus_addr = p.bus;
                r.enqueue(d);
            }
            flush();
            for (int e : {static_cast<int>(c), static_cast<int>(c) + (kNExp - 1 - static_cast<int>(c)) / n * n}) {  // read back the first and last expert
                const FpgaRing::Buf p = r.arena_alloc(2 * bytes);
                TfFpgaDesc d{};
                d.op = kOpDmaD2hDdr;
                d.ch0_word_addr = d.ch1_word_addr = slot_addr(l, e) + offset;
                d.ch0_word_count = d.ch1_word_count = words;
                d.host_out_bus_addr = p.bus;
                r.enqueue(d);
                const RingResult res = r.wait(r.doorbell());
                if (res.err_flags || std::memcmp(p.va, ch0 + static_cast<size_t>(e) * stride, bytes) || std::memcmp(p.va + bytes, ch1 + static_cast<size_t>(e) * stride, bytes))
                    throw std::runtime_error("board " + std::to_string(c) + ": DDR4 read-back of expert " + std::to_string(e) + " differs");
            }
            r.arena_reset();
        } catch (const std::exception& e) {
            err[static_cast<size_t>(c)] = e.what();
        }
    });
    for (const std::string& m : err)
        if (!m.empty()) throw std::runtime_error("kquant experts: " + m);
}

void KquantExperts::load(int il, Part part, int type, const uint8_t* data) {
    if (il < 0 || static_cast<size_t>(il) >= layers_.size() || layers_[static_cast<size_t>(il)].slot < 0) throw std::invalid_argument("kquant experts: layer not planned");
    Layer& l = layers_[static_cast<size_t>(il)];
    const int64_t per_expert = int64_t{kE} * kFF / 256;
    const size_t bb = block_bytes(type);
    std::vector<BlockQ4_K> q(static_cast<size_t>(per_expert * kNExp));
    pool_.parallel_for(kNExp, [&](int64_t e0, int64_t e1, int) {
        to_q4k(type, data + static_cast<size_t>(e0 * per_expert) * bb, q.data() + e0 * per_expert, (e1 - e0) * per_expert);
    });
    const size_t stride = static_cast<size_t>(per_expert) * sizeof(BlockQ4_K);
    if (part == Part::Down) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(q.data());
        upload(l, kGuWords, kDnWords, p, p + stride / 2, stride);  // rows 0..1023 | 1024..2047
        l.down = true;
        return;
    }
    (part == Part::Gate ? l.gate : l.up) = std::move(q);
    if (l.gate.empty() || l.up.empty()) return;
    upload(l, 0, kGuWords, reinterpret_cast<const uint8_t*>(l.gate.data()), reinterpret_cast<const uint8_t*>(l.up.data()), stride);
    l.gu = true;
    std::vector<BlockQ4_K>().swap(l.gate);
    std::vector<BlockQ4_K>().swap(l.up);
}

// One matmul (gate | up, or down) for n slots: slot s = expert[s] applied to activation row act_of_slot[s]; output row s of out.
void KquantExperts::phase(const Layer& l, bool down, int n_slots, const uint8_t* acts, const int32_t* act_of_slot, const int32_t* expert, float* out) {
    const int n = boards();
    const size_t act_row = down ? kActH : kActX, out_n = down ? kE : 2 * kFF, out_row = out_n * sizeof(float);
    const int max_b = static_cast<int>(down ? kBatchDn : kBatchGu);
    int32_t start[kNExp + 1] = {}, order[kMaxSlots];
    for (int s = 0; s < n_slots; ++s) ++start[expert[s] + 1];
    for (int e = 0; e < kNExp; ++e) start[e + 1] += start[e];
    {
        int32_t fill[kNExp];
        std::memcpy(fill, start, sizeof(fill));
        for (int s = 0; s < n_slots; ++s) order[fill[expert[s]]++] = s;
    }
    struct Out {
        const uint8_t* va;
        int first, n;
    };
    RingTicket tk[8];
    std::vector<Out> outs[8];
    if (n > 8) throw std::logic_error("kquant experts: more than 8 boards");
    for (int c = 0; c < n; ++c) {
        FpgaRing& r = b_[static_cast<size_t>(c)]->ring;
        r.arena_reset();
        for (int e = c; e < kNExp; e += n)
            for (int j = start[e]; j < start[e + 1]; j += max_b) {
                const int nt = std::min(max_b, start[e + 1] - j);
                const FpgaRing::Buf a = r.arena_alloc(act_row * static_cast<size_t>(nt)), o = r.arena_alloc(out_row * static_cast<size_t>(nt));
                if (!a || !o || r.free_entries() == 0) throw std::runtime_error("kquant experts: pinned arena or ring too small");
                for (int t = 0; t < nt; ++t) std::memcpy(a.va + act_row * static_cast<size_t>(t), acts + act_row * static_cast<size_t>(act_of_slot[order[j + t]]), act_row);
                TfFpgaDesc d{};
                d.op = kOpGemmQ4k;
                d.act_fmt = kActQ8_K;
                d.batch_B = static_cast<uint16_t>(nt);
                d.rows_per_ch = static_cast<uint32_t>(out_n / 2);
                d.cols_K = down ? kFF : kE;
                d.ch0_word_addr = d.ch1_word_addr = slot_addr(l, e) + (down ? kGuWords : 0);
                d.ch0_word_count = d.ch1_word_count = down ? kDnWords : kGuWords;
                d.host_act_bus_addr = a.bus;
                d.host_out_bus_addr = o.bus;
                r.enqueue(d);
                outs[c].push_back(Out{o.va, j, nt});
            }
        if (r.pending()) tk[c] = r.doorbell();  // this board computes while the next one's work is staged
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    for (int c = 0; c < n; ++c) {
        if (outs[c].empty()) continue;
        const RingResult res = b_[static_cast<size_t>(c)]->ring.wait(tk[c]);
        if (res.err_flags) err = "board " + std::to_string(c) + ": error flags " + std::to_string(res.err_flags);
    }
    if (!err.empty()) throw std::runtime_error("kquant experts: " + err);
    st_.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (int c = 0; c < n; ++c)
        for (const Out& o : outs[c])
            for (int t = 0; t < o.n; ++t) std::memcpy(out + static_cast<size_t>(order[o.first + t]) * out_n, o.va + out_row * static_cast<size_t>(t), out_row);
}

void KquantExperts::compute(int il, int T, const float* x, int64_t ldx, const int32_t* sel, int64_t ld_sel, int n_used, float* out) {
    if (!ready(il)) throw std::logic_error("kquant experts: layer " + std::to_string(il) + " is not loaded");
    if (T < 1 || n_used < 1 || n_used > kMaxSlots) throw std::invalid_argument("kquant experts: bad shape");
    const auto t0 = std::chrono::steady_clock::now();
    const Layer& l = layers_[static_cast<size_t>(il)];
    const int step = kMaxSlots / n_used;
    xq_.resize(static_cast<size_t>(std::min(step, T)) * kActX + 64);
    for (int b = 0; b < T; b += step) {
        const int nt = std::min(step, T - b), S = nt * n_used;
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < n_used; ++k) {
                const int32_t e = sel[(b + t) * ld_sel + k];
                if (e < 0 || e >= kNExp) throw std::out_of_range("kquant experts: expert id out of range");
                expert_[static_cast<size_t>(t * n_used + k)] = e;
                token_[static_cast<size_t>(t * n_used + k)] = t;
            }
        const auto* xq = static_cast<const uint8_t*>(kern::quantize_acts(GgmlType::Q4_K, x + b * ldx, ldx, kE, nt, xq_.data(), &pool_));
        phase(l, false, S, xq, token_.data(), expert_.data(), gu_.data());
        const auto act = [&](int64_t s0, int64_t s1) {
            for (int64_t s = s0; s < s1; ++s) kern::swiglu_vec(gu_.data() + s * 2 * kFF, gu_.data() + s * 2 * kFF + kFF, h_.data() + s * kFF, kFF);
        };
        if (S >= 64) pool_.parallel_for(S, [&](int64_t s0, int64_t s1, int) { act(s0, s1); });
        else act(0, S);
        const auto* hq = static_cast<const uint8_t*>(kern::quantize_acts(GgmlType::Q4_K, h_.data(), kFF, kFF, S, hq_.data(), S >= 64 ? &pool_ : nullptr));
        phase(l, true, S, hq, ident_.data(), expert_.data(), out + static_cast<size_t>(b) * static_cast<size_t>(n_used) * kE);
        st_.runs += static_cast<uint64_t>(S);
    }
    ++st_.calls;
    st_.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace tritfabric::kq

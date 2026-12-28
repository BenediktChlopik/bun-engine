#include "bun_engine/kquant_experts.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "bun_engine/iq3_tables.hpp"
#include "bun_engine/iq3s_table.hpp"
#include "bun_engine/json_lite.hpp"
#include "bun_engine/kernels.hpp"

namespace bun_engine::kq {

using namespace fpga;

namespace {

constexpr size_t kActX = host::act_bytes(kE), kActH = host::act_bytes(kFF);  // Q8_K rows of x and h; every job on the boards has rows of kActX bytes
static_assert(kActX % 32 == 0 && kActH * kGroup == kActX && kFF * kGroup == kE);
constexpr int kMaxB = 32;
static_assert(core_max_batch(kOpGemmQ4k, 0, 512, kE) >= kMaxB && core_max_batch(kOpGemmQ4k, 0, 1024, kE) >= kMaxB);
constexpr size_t kGuBlk = kE / 256, kDnBlk = kFF / 256;  // Q4_K blocks per row
constexpr int kMaxSlots = 1024;  // (token, expert) pairs per device batch
static_assert(kRowUnit * kGuWords % kDdrBurstWords == 0 && kRowUnit * kDnWords % kDdrBurstWords == 0 && kBaseWord % kDdrBurstWords == 0);
static_assert(kNExp % kGroup == 0);

// ggml's packing of the 6-bit scales and of the 4-bit levels
void put_scales(const uint8_t ls[8], const uint8_t lm[8], uint8_t* s) {
    for (int j = 0; j < 4; ++j) {
        s[j] = static_cast<uint8_t>(ls[j] | (ls[j + 4] >> 4) << 6);
        s[j + 4] = static_cast<uint8_t>(lm[j] | (lm[j + 4] >> 4) << 6);
        s[j + 8] = static_cast<uint8_t>((ls[j + 4] & 15) | (lm[j + 4] & 15) << 4);
    }
}
void put_levels(const uint8_t q[256], uint8_t* qs) {
    for (int j = 0; j < 256; j += 64)
        for (int l = 0; l < 32; ++l) qs[j / 2 + l] = static_cast<uint8_t>(q[j + l] | (q[j + 32 + l] << 4));
}

// w = d (2s + 1) * m with odd m in [-15, 15]  ==  D * ls * q - M * lm,  D = 2 d, M = 15 d, ls = lm = 2s + 1, q = (m + 15) / 2
void put_block(float d, const uint8_t ls[8], const uint8_t q[256], BlockQ4_K* o) {
    o->d = kern::fp32_to_fp16(2.0f * d);
    o->dmin = kern::fp32_to_fp16(15.0f * d);
    put_scales(ls, ls, o->scales);
    put_levels(q, o->qs);
}

struct BlockIq3S {
    uint16_t d;
    uint8_t qs[64], qh[8], signs[32], scales[4];
};
static_assert(sizeof(BlockIq3S) == 110);
struct BlockIq4Xs {
    uint16_t d, scales_h;
    uint8_t scales_l[4], qs[128];
};
static_assert(sizeof(BlockIq4Xs) == 136);

// ggml's kvalues_iq4nl, and for every range a..b of them the 16 evenly spaced levels lo + st q with the smallest error. A level counts by how
// often it occurs in bell-shaped weights.
constexpr int kNl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
struct EvenLevels {
    float lo[16][16], st[16][16];
    EvenLevels() {
        double w[16];
        for (int i = 0; i < 16; ++i) w[i] = std::exp(-0.5 * kNl[i] * kNl[i] / 2500.0) * (i == 0 ? 23 : i == 15 ? 24 : (kNl[i + 1] - kNl[i - 1]) / 2.0);
        for (int a = 0; a < 16; ++a)
            for (int b = a; b < 16; ++b) {
                double best = 1e300;
                lo[a][b] = static_cast<float>(kNl[a]), st[a][b] = 1;
                for (double s = 1; b > a && s <= 17; s += 0.125)
                    for (double l = kNl[a] - s; l <= kNl[a] + s; l += s / 8) {
                        double e = 0;
                        for (int i = a; i <= b; ++i) {
                            const double x = l + s * std::clamp(std::round((kNl[i] - l) / s), 0.0, 15.0) - kNl[i];
                            e += w[i] * x * x;
                        }
                        if (e < best) best = e, lo[a][b] = static_cast<float>(l), st[a][b] = static_cast<float>(s);
                    }
            }
    }
};

void iq4xs_block(const uint8_t* src, BlockQ4_K* o) {
    static const EvenLevels ev;
    BlockIq4Xs x;
    std::memcpy(&x, src, sizeof x);
    float d = kern::fp16_to_fp32(x.d);
    const bool flip = d < 0;
    d = std::fabs(d);
    float scale[8], lo[8], st[8];
    uint8_t n[256];
    float mst = 0, mlo = 0;
    for (int b = 0; b < 8; ++b) {
        int s = static_cast<int>(((x.scales_l[b / 2] >> (4 * (b & 1))) & 15) | (((x.scales_h >> (2 * b)) & 3) << 4)) - 32;
        if (flip) s = -s;
        int mn = 15, mx = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t v = x.qs[16 * b + j];
            n[32 * b + j] = v & 15, n[32 * b + 16 + j] = v >> 4;
            mn = std::min({mn, v & 15, v >> 4}), mx = std::max({mx, v & 15, v >> 4});
        }
        scale[b] = static_cast<float>(s);
        const float u = std::fabs(scale[b]);
        st[b] = u * ev.st[mn][mx];
        lo[b] = s < 0 ? u * (ev.lo[mn][mx] + 15 * ev.st[mn][mx]) : -u * ev.lo[mn][mx];  // -(lowest level), Q4_K can only subtract
        lo[b] = std::max(lo[b], 0.0f);
        mst = std::max(mst, st[b]), mlo = std::max(mlo, lo[b]);
    }
    o->d = kern::fp32_to_fp16(mst / 63 * d), o->dmin = kern::fp32_to_fp16(mlo / 63 * d);
    uint8_t ls[8], lm[8], q[256];
    for (int b = 0; b < 8; ++b) {
        ls[b] = static_cast<uint8_t>(mst > 0 ? std::lround(63 * st[b] / mst) : 0), lm[b] = static_cast<uint8_t>(mlo > 0 ? std::lround(63 * lo[b] / mlo) : 0);
        const float step = mst / 63 * ls[b], off = mlo / 63 * lm[b];
        uint8_t map[16];
        for (int i = 0; i < 16; ++i) map[i] = static_cast<uint8_t>(step > 0 ? std::clamp(std::lround((scale[b] * static_cast<float>(kNl[i]) + off) / step), 0L, 15L) : 0);
        for (int j = 32 * b; j < 32 * b + 32; ++j) q[j] = map[n[j]];
    }
    put_scales(ls, lm, o->scales);
    put_levels(q, o->qs);
}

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
        case kTypeIq4Xs: return sizeof(BlockIq4Xs);
        default: throw std::invalid_argument("kquant experts: ggml type " + std::to_string(t) + " does not fit the boards' Q4_K engine");
    }
}

void to_q4k(int type, const uint8_t* src, BlockQ4_K* dst, int64_t n) {
    const size_t bb = block_bytes(type);
    if (type == kTypeQ4K) {
        std::memcpy(dst, src, bb * static_cast<size_t>(n));
        return;
    }
    if (type == kTypeIq4Xs) {
        for (int64_t i = 0; i < n; ++i, src += bb) iq4xs_block(src, dst + i);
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
// One decode token, one layer, 8 experts: 175 MHz, 400 cycles per job, 2.7 us per trip, 7.7 down jobs (groups of 4).
double layer_seconds(const RowPlan& p, double cpu_bw) {
    double cycles = 0;
    for (size_t c = 0; c + 1 < p.gu.size(); ++c) {
        const int g = p.gu[c + 1] - p.gu[c], d = p.dn[c + 1] - p.dn[c];
        cycles = std::max(cycles, 8.0 * (16 * g + 400) + (d ? 7.7 * (32 * d + 400) : 0.0));
    }
    return std::max(cycles / 175e6 + 2 * 2.7e-6, 8.0 * (2304.0 * p.cpu_gu() + 1152.0 * p.cpu_dn()) / cpu_bw);
}
}  // namespace

RowPlan plan_rows(int n_layers, int n_boards, const CpuOptions& cpu) {
    if (n_layers < 1 || n_boards < 1 || n_boards > 8) throw std::invalid_argument("kquant experts: bad layer / board count");
    const int words = static_cast<int>((kDdrWordsPerCh - kBaseWord) / (static_cast<uint32_t>(n_layers) * kNExp));  // per expert, channel and board
    constexpr int kUnits = kFF / kRowUnit, kGu = static_cast<int>(kGuWords) * kRowUnit, kDn = static_cast<int>(kDnWords) * kRowUnit;
    RowPlan p;
    p.gu.push_back(0);
    p.dn.push_back(0);
    const int most = (kUnits + n_boards - 1) / n_boards;
    const bool all = words >= most * (kGu + kDn);
    if (!all && !cpu.allow)
        throw std::invalid_argument("kquant experts: " + std::to_string(n_layers) + " layers do not fit, " + std::to_string(n_boards) + " board(s) hold " +
                                    std::to_string(layer_capacity(n_boards)));
    if (words < kGu) throw std::invalid_argument("kquant experts: too many layers");
    for (int c = 0; c < n_boards; ++c) {
        const int even = kUnits / n_boards + (c < kUnits % n_boards), g = std::min(even, words / kGu);
        const int d = all ? even : std::min((words - g * kGu) / kDn, kUnits - p.dn.back() / kRowUnit);
        p.gu.push_back(p.gu.back() + kRowUnit * g);
        p.dn.push_back(p.dn.back() + kRowUnit * d);
    }
    p.cpu_speed = std::max(0.0, cpu.speed);
    if (p.cpu_speed > 0 && cpu.allow) {  // try every cap on the down rows of a board
        const RowPlan base = p;
        double best = layer_seconds(base, p.cpu_speed);
        for (int cap = most - 1; cap >= 0; --cap) {
            RowPlan q = base;
            q.moved = true;
            for (size_t i = 0; i + 1 < base.dn.size(); ++i) q.dn[i + 1] = q.dn[i] + std::min(base.dn[i + 1] - base.dn[i], cap * kRowUnit);
            if (q.cpu_bytes(n_layers) - base.cpu_bytes(n_layers) > cpu.extra_ram) break;
            const double t = layer_seconds(q, p.cpu_speed);
            if (t < best) best = t, p = q;
        }
    }
    return p;
}

int layer_capacity(int n_boards, double cpu_share, int max_layers) {
    for (int l = max_layers; l > 0; --l) {
        // all rows on the boards, or a plan with few enough of them on the CPU
        const int most = (kFF / kRowUnit + n_boards - 1) / n_boards * kRowUnit;
        if ((kDdrWordsPerCh - kBaseWord) / static_cast<uint32_t>(l * kNExp) >= static_cast<uint32_t>(most) * kWordsPerRow) return l;
        if (cpu_share > 0 && plan_rows(l, n_boards).cpu_share() <= cpu_share) return l;
    }
    return 0;
}

KquantExperts::KquantExperts(std::vector<std::unique_ptr<FpgaTransport>> boards, std::vector<int> layers, int threads, CpuOptions cpu)
    : pool_(host::pool_options(threads)) {
    if (boards.empty()) throw std::invalid_argument("kquant experts: no board");
    if (cpu.speed == CpuOptions::kMeasure) cpu.speed = cpu.allow ? host::measure_q4k_speed(pool_) : 0;
    plan_ = plan_rows(static_cast<int>(layers.size()), static_cast<int>(boards.size()), cpu);
    for (size_t i = 0; i < layers.size(); ++i) {
        const int l = layers[i];
        if (l < 0 || l > 255) throw std::invalid_argument("kquant experts: bad layer");
        if (static_cast<size_t>(l) >= layers_.size()) layers_.resize(static_cast<size_t>(l) + 1);
        if (layers_[static_cast<size_t>(l)].slot >= 0) throw std::invalid_argument("kquant experts: layer listed twice");
        layers_[static_cast<size_t>(l)].slot = static_cast<int>(i);
    }
    for (auto& t : boards) b_.push_back(host::open_board(std::move(t), static_cast<int>(b_.size())));
    gu_.resize(size_t{kMaxSlots} * 2 * kFF);
    h_.resize(size_t{kMaxSlots} * kFF);
    dn_.resize(size_t{kMaxSlots} * kE);
    xs_.resize(size_t{kMaxSlots} * kActX + 64);
    hq_.resize(size_t{kMaxSlots} * kActH + 64);
    expert_.resize(kMaxSlots);
    token_.resize(kMaxSlots);
    order_.resize(kMaxSlots);
}

bool KquantExperts::ready(int l) const {
    return l >= 0 && static_cast<size_t>(l) < layers_.size() && layers_[static_cast<size_t>(l)].gu && layers_[static_cast<size_t>(l)].down;
}

uint32_t KquantExperts::gu_addr(const Layer& l, int c, int e) const {
    const uint32_t g = static_cast<uint32_t>(rows(c, false)) * kGuWords, d = static_cast<uint32_t>(rows(c, true)) * kDnWords;
    return kBaseWord + static_cast<uint32_t>((l.slot * kNExp + e) / kGroup * kGroup) * (g + d) + static_cast<uint32_t>(e % kGroup) * g;
}
uint32_t KquantExperts::dn_addr(const Layer& l, int c, int group) const { return gu_addr(l, c, group * kGroup) + static_cast<uint32_t>(kGroup * rows(c, false)) * kGuWords; }

// Row 0 of expert e: ch0 / ch1 + e * stride (blocks). Every board takes its own rows.
void KquantExperts::upload(const Layer& l, bool down, const BlockQ4_K* ch0, const BlockQ4_K* ch1, size_t stride) {
    host::for_each_board(pool_, boards(), "kquant experts", [&](int c) {
        if (rows(c, down) == 0) return;
        const int wide = down ? kGroup : 1;  // experts per matrix
        const size_t mul = down ? 2 : 1, m = static_cast<size_t>(rows(c, down)) * mul, row0 = static_cast<size_t>(cuts(down)[static_cast<size_t>(c)]) * mul;
        const size_t blk = down ? kDnBlk : kGuBlk, bytes = m * blk * static_cast<size_t>(wide) * sizeof(BlockQ4_K);  // per matrix and channel
        host::Upload up(b_[static_cast<size_t>(c)]->ring);
        for (int e = 0; e < kNExp; e += wide) {
            uint8_t* to = up.add(2 * bytes, down ? dn_addr(l, c, e / kGroup) : gu_addr(l, c, e), 3, e);
            for (size_t ch = 0; ch < 2; ++ch, to += bytes) {
                const BlockQ4_K* src = (ch ? ch1 : ch0) + static_cast<size_t>(e) * stride + row0 * blk;
                if (!down) std::memcpy(to, src, bytes);
                else
                    for (size_t i = 0; i < m * kGroup; ++i)  // row i / 4 of expert e + i % 4
                        std::memcpy(to + i * blk * sizeof(BlockQ4_K), src + i % kGroup * stride + i / kGroup * blk, blk * sizeof(BlockQ4_K));
            }
        }
        up.finish();
    });
}

void KquantExperts::order(int il, const std::vector<std::vector<int>>& groups) {
    if (il < 0 || static_cast<size_t>(il) >= layers_.size() || layers_[static_cast<size_t>(il)].slot < 0) throw std::invalid_argument("kquant experts: layer not planned");
    Layer& l = layers_[static_cast<size_t>(il)];
    if (l.gu || l.down || !l.gate.empty() || !l.up.empty()) throw std::logic_error("kquant experts: order() comes before the weights");
    std::vector<int32_t> place(kNExp, -1);
    int at = 0;
    for (const std::vector<int>& g : groups) {
        if (g.size() != static_cast<size_t>(kGroup)) throw std::invalid_argument("kquant experts: a group of layer " + std::to_string(il) + " does not have 4 experts");
        for (const int e : g) {
            if (e < 0 || e >= kNExp || place[static_cast<size_t>(e)] >= 0) throw std::invalid_argument("kquant experts: layer " + std::to_string(il) + ": expert missing or twice");
            place[static_cast<size_t>(e)] = at++;
        }
    }
    if (at != kNExp) throw std::invalid_argument("kquant experts: layer " + std::to_string(il) + ": the groups do not hold every expert");
    l.place = std::move(place);
}

int KquantExperts::order_from(const std::filesystem::path& file) {
    const json::Value j = json::parse_file(file);
    const json::Value* layers = j.get("layers");
    if (!layers) throw std::invalid_argument("kquant experts: no \"layers\" in " + file.string());
    int n = 0;
    for (size_t il = 0; il < layers_.size(); ++il)
        if (layers_[il].slot >= 0)
            if (const json::Value* groups = layers->get(std::to_string(il))) {
                std::vector<std::vector<int>> g;
                for (const json::Value& x : groups->arr()) {
                    const std::vector<int32_t> ids = x.ints();
                    g.emplace_back(ids.begin(), ids.end());
                }
                order(static_cast<int>(il), g);
                ++n;
            }
    return n;
}

void KquantExperts::load(int il, Part part, int type, const uint8_t* data) {
    if (il < 0 || static_cast<size_t>(il) >= layers_.size() || layers_[static_cast<size_t>(il)].slot < 0) throw std::invalid_argument("kquant experts: layer not planned");
    Layer& l = layers_[static_cast<size_t>(il)];
    const int64_t per_expert = int64_t{kE} * kFF / 256;
    const size_t bb = block_bytes(type), stride = static_cast<size_t>(per_expert);
    std::vector<BlockQ4_K> q(static_cast<size_t>(per_expert * kNExp));
    pool_.parallel_for(kNExp, [&](int64_t e0, int64_t e1, int) {
        for (int64_t e = e0; e < e1; ++e) {  // expert e at its place: from here on the place is its number
            const int64_t p = l.place.empty() ? e : l.place[static_cast<size_t>(e)];
            to_q4k(type, data + static_cast<size_t>(e * per_expert) * bb, q.data() + p * per_expert, per_expert);
        }
    });
    // the CPU's tail rows of both halves, per expert
    const auto keep = [&](std::vector<BlockQ4_K>& dst, const BlockQ4_K* h0, const BlockQ4_K* h1, size_t blk) {
        const bool dn = part == Part::Down;
        const size_t off = static_cast<size_t>(cuts(dn).back()) * blk, n = static_cast<size_t>(dn ? plan_.cpu_dn() : plan_.cpu_gu()) * blk;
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

// The CPU's rows for positions [p0, p1), which start and end with a gate / up job; acts and out are indexed by position.
void KquantExperts::cpu_rows(const Layer& l, bool down, int p0, int p1, const uint8_t* acts, float* out) {
    const int64_t mul = down ? 2 : 1, R = (down ? plan_.cpu_dn() : plan_.cpu_gu()) * mul, first = cuts(down).back() * mul;
    if (R == 0 || p0 == p1) return;
    // the host kernel rounds by the place of a row in its batch: use the place it has in the board's job
    pieces_.clear();
    for (const Job& j : down ? dn_jobs_ : jobs_)
        for (int p = std::max(p0, j.first), end = std::min(p1, j.first + j.n), q; p < end; p = q) {
            const int e = expert_[static_cast<size_t>(order_[static_cast<size_t>(p)])];
            for (q = p + 1; q < end && expert_[static_cast<size_t>(order_[static_cast<size_t>(q)])] == e;) ++q;
            pieces_.push_back({e, p, q - p, j.n, p - j.first});
        }
    const int64_t half = down ? kE / 2 : kFF, out_n = 2 * half, blk = static_cast<int64_t>(down ? kDnBlk : kGuBlk);
    const BlockQ4_K* const w = (down ? l.cpu_dn : l.cpu_gu).data();
    constexpr int64_t kChunk = 32;
    const int64_t nc = (R + kChunk - 1) / kChunk, items = static_cast<int64_t>(pieces_.size()) * 2 * nc;
    // item i: rows [r0, r0 + kChunk) of one half of one piece; the halves of an expert lie behind each other
    const auto rows_of = [&](int64_t i) { return w + ((2 * pieces_[static_cast<size_t>(i / (2 * nc))].e + i / nc % 2) * R + i % nc * kChunk) * blk; };
    pool_.parallel_for(items, [&](int64_t i0, int64_t i1, int) {
        for (int64_t i = i0; i < i1; ++i) {
            const Piece& j = pieces_[static_cast<size_t>(i / (2 * nc))];
            const int64_t h = i / nc % 2, r0 = i % nc * kChunk;
            host::q4k_matmul(rows_of(i), down ? kFF : kE, std::min(R - r0, kChunk), acts + static_cast<size_t>(j.first) * (down ? kActH : kActX), j.n, j.job_n, j.job_off,
                             out + j.first * out_n + h * half + first + r0, out_n, i + 1 < i1 ? rows_of(i + 1) : nullptr);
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

    struct Pending {  // one job on one board
        const uint8_t* out = nullptr;
        RingTicket t;
    };
    std::vector<Pending> gu_bufs, dn_bufs;
    for (int b = 0; b < T; b += step) {
        const int nt = std::min(step, T - b), slots = nt * n_used;
        // ---- slots grouped by expert, cut into jobs of at most 32
        int32_t start[kNExp + 1] = {};
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < n_used; ++k) {
                int32_t e = sel[(b + t) * ld_sel + k];
                if (e != -1) {
                    if (e < 0 || e >= kNExp) throw std::out_of_range("kquant experts: expert id out of range");
                    if (!l.place.empty()) e = l.place[static_cast<size_t>(e)];
                }
                expert_[static_cast<size_t>(t * n_used + k)] = e;
                if (e == -1) continue;  // not ours (a cache hit on the GPU): its output is zero
                ++start[e + 1];
            }
        for (int e = 0; e < kNExp; ++e) start[e + 1] += start[e];
        const int S = start[kNExp];
        float* dst = out + static_cast<size_t>(b) * static_cast<size_t>(n_used) * kE;
        if (S < slots) std::memset(dst, 0, static_cast<size_t>(slots) * kE * sizeof(float));
        if (S == 0) continue;
        const auto cut_jobs = [&](std::vector<Job>& v, int wide) {
            v.clear();
            for (int e = 0; e < kNExp; e += wide)
                for (int j = start[e]; j < start[e + wide]; j += kMaxB) v.push_back(Job{e / wide, j, std::min(kMaxB, start[e + wide] - j)});
        };
        cut_jobs(jobs_, 1);
        cut_jobs(dn_jobs_, kGroup);
        for (int s = 0; s < slots; ++s)
            if (expert_[static_cast<size_t>(s)] >= 0) order_[static_cast<size_t>(start[expert_[static_cast<size_t>(s)]]++)] = s;  // position -> slot
        host::quantize(x + b * ldx, ldx, kE, nt, xq_.data(), &pool_);
        for (int p = 0; p < S; ++p) std::memcpy(xs_.data() + static_cast<size_t>(p) * kActX, xq_.data() + static_cast<size_t>(order_[static_cast<size_t>(p)] / n_used) * kActX, kActX);

        // ---- board jobs
        const size_t J = jobs_.size(), D = dn_jobs_.size(), nn = static_cast<size_t>(n);
        gu_bufs.assign(J * nn, Pending{});
        dn_bufs.assign(D * nn, Pending{});
        const auto submit = [&](int c, size_t j, bool down) {
            FpgaRing& r = b_[static_cast<size_t>(c)]->ring;
            const Job& jb = (down ? dn_jobs_ : jobs_)[j];
            const size_t nb = static_cast<size_t>(jb.n);
            const uint32_t R = static_cast<uint32_t>(rows(c, down)) * (down ? 2 : 1);
            if (R == 0) return;
            const FpgaRing::Buf a = r.arena_alloc(kActX * nb), o = r.arena_alloc(size_t{2} * R * sizeof(float) * nb);
            if (!a || !o || r.free_entries() == 0) throw std::runtime_error("kquant experts: pinned arena or ring too small");
            if (!down) std::memcpy(a.va, xs_.data() + kActX * static_cast<size_t>(jb.first), kActX * nb);
            else {  // h in the quarter of its expert
                std::memset(a.va, 0, kActX * nb);
                for (size_t i = 0; i < nb; ++i) {
                    const size_t p = static_cast<size_t>(jb.first) + i;
                    std::memcpy(a.va + kActX * i + kActH * static_cast<size_t>(expert_[static_cast<size_t>(order_[p])] % kGroup), hq_.data() + kActH * p, kActH);
                }
            }
            TfFpgaDesc d{};
            d.op = kOpGemmQ4k;
            d.act_fmt = kActQ8_K;
            d.batch_B = static_cast<uint16_t>(jb.n);
            d.rows_per_ch = R;
            d.cols_K = kE;
            d.ch0_word_addr = d.ch1_word_addr = down ? dn_addr(l, c, jb.id) : gu_addr(l, c, jb.id);
            d.ch0_word_count = d.ch1_word_count = R * (kE / 128);
            d.host_act_bus_addr = a.bus;
            d.host_out_bus_addr = o.bus;
            r.enqueue(d);
            (down ? dn_bufs : gu_bufs)[j * nn + static_cast<size_t>(c)] = {o.va, r.doorbell()};  // the board starts while the rest is staged
        };
        const auto collect = [&](size_t j, bool down) {  // job j of every board -> gu_ / dn_ (by position)
            const Job& jb = (down ? dn_jobs_ : jobs_)[j];
            const size_t half = down ? kE / 2 : kFF, mul = down ? 2 : 1;
            float* to = (down ? dn_.data() : gu_.data()) + static_cast<size_t>(jb.first) * 2 * half;
            for (int c = 0; c < n; ++c) {
                const Pending& bf = (down ? dn_bufs : gu_bufs)[j * nn + static_cast<size_t>(c)];
                if (!bf.out) continue;  // this board has no such rows
                const auto t0 = clock::now();
                const RingResult res = b_[static_cast<size_t>(c)]->ring.wait(bf.t);
                st_.wait_ms += ms(t0);
                if (res.err_flags) throw std::runtime_error("kquant experts: board " + std::to_string(c) + ": error flags " + std::to_string(res.err_flags));
                const size_t R = static_cast<size_t>(rows(c, down)) * mul, a = static_cast<size_t>(cuts(down)[static_cast<size_t>(c)]) * mul;
                const float* src = reinterpret_cast<const float*>(bf.out);
                for (int t = 0; t < jb.n; ++t, src += 2 * R) {
                    float* o = to + static_cast<size_t>(t) * 2 * half;
                    std::memcpy(o + a, src, R * sizeof(float));
                    std::memcpy(o + half + a, src + R, R * sizeof(float));
                }
            }
        };
        const auto activate = [&](int p0, int p1) {  // positions: h = SwiGLU(gate, up), then the Q8_K wire format
            for (int p = p0; p < p1; ++p) kern::swiglu_vec(gu_.data() + size_t{2} * kFF * static_cast<size_t>(p), gu_.data() + size_t{2} * kFF * static_cast<size_t>(p) + kFF, h_.data() + size_t{kFF} * static_cast<size_t>(p), kFF);
            host::quantize(h_.data() + size_t{kFF} * static_cast<size_t>(p0), kFF, kFF, p1 - p0, hq_.data() + kActH * static_cast<size_t>(p0));
        };

        for (int c = 0; c < n; ++c) {
            b_[static_cast<size_t>(c)]->ring.arena_reset();
            for (size_t j = 0; j < J; ++j) submit(c, j, false);
        }
        cpu_rows(l, false, 0, S, xs_.data(), gu_.data());  // while the boards compute theirs
        if (S < 64) {  // decode: the down job of a group follows the last gate + up of its experts at once
            for (size_t j = 0, g = 0; j < J; ++j) {
                const int p0 = jobs_[j].first, p1 = p0 + jobs_[j].n;
                collect(j, false);
                activate(p0, p1);
                for (; g < D && dn_jobs_[g].first + dn_jobs_[g].n <= p1; ++g)
                    for (int c = 0; c < n; ++c) submit(c, g, true);
                cpu_rows(l, true, p0, p1, hq_.data(), dn_.data());  // while the boards compute the next experts
            }
        } else {
            for (size_t j = 0; j < J; ++j) collect(j, false);
            pool_.parallel_for(S, [&](int64_t p0, int64_t p1, int) { if (p1 > p0) activate(static_cast<int>(p0), static_cast<int>(p1)); });
            for (int c = 0; c < n; ++c)
                for (size_t j = 0; j < D; ++j) submit(c, j, true);
            cpu_rows(l, true, 0, S, hq_.data(), dn_.data());
        }
        for (size_t j = 0; j < D; ++j) collect(j, true);
        for (int p = 0; p < S; ++p) std::memcpy(dst + static_cast<size_t>(order_[static_cast<size_t>(p)]) * kE, dn_.data() + static_cast<size_t>(p) * kE, kE * sizeof(float));
        st_.runs += static_cast<uint64_t>(S);
    }
    ++st_.calls;
    st_.ms += ms(t_all);
}

}  // namespace bun_engine::kq

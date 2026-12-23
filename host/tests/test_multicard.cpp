// Multi-card tests that need no model and no board: shard arithmetic and MultiAcceleratorBackend against fake cards
// that compute real (float) matmuls, so the combined result can be compared bit-exactly with the one-device result.
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/multi_accelerator.hpp"

using namespace tritfabric;
using namespace tritfabric::accel;
using namespace tritfabric::fpga;

static int g_fail = 0;
#define CHECK(c, msg)                                          \
    do {                                                       \
        if (!(c)) {                                            \
            std::printf("[FAIL] %s  (%s:%d)\n", msg, __FILE__, __LINE__); \
            ++g_fail;                                          \
        }                                                      \
    } while (0)

// A card holding shard `idx` of `cnt` of the device rows D = device_frac * M of every matrix (like plan_ddr_map's shards).
class FakeCard final : public AcceleratorBackend {
public:
    FakeCard(int idx, int cnt, double frac, std::set<int> experts = {}) : idx_(idx), cnt_(cnt), frac_(frac), experts_(std::move(experts)) {}
    const char* name() const noexcept override { return "fake"; }
    RowSplit plan_rows(const char*, int32_t id, GgmlType, int64_t n, int64_t) override {
        const int64_t g = 2;
        int64_t D = static_cast<int64_t>(n * frac_) / g * g;
        const ShardRange sr = shard_rows(D, g, idx_, cnt_);
        if (sr.rows == 0) return RowSplit{0, n, n, n};
        if (static_cast<size_t>(id) >= rows_.size()) rows_.resize(static_cast<size_t>(id) + 1, {0, 0});
        rows_[static_cast<size_t>(id)] = {n - D + sr.offset, n - D + sr.offset + sr.rows};
        return RowSplit{0, n - D, n - D + sr.offset, n - D + sr.offset + sr.rows};
    }
    void submit(const MatmulDescriptor* d, int n) override {
        for (int i = 0; i < n; ++i) {
            const auto& r = rows_[static_cast<size_t>(d[i].matrix_id)];
            if (d[i].row_begin != r.first || d[i].row_end != r.second || d[i].m != r.second - r.first) throw std::logic_error("card got foreign rows");
            const float* w = static_cast<const float*>(d[i].weight_host);
            for (int64_t t = 0; t < d[i].n; ++t)
                for (int64_t row = d[i].row_begin; row < d[i].row_end; ++row) {
                    float acc = 0;
                    for (int64_t k = 0; k < d[i].k; ++k) acc += w[row * d[i].k + k] * d[i].act[t * d[i].ld_act + k];
                    d[i].out[t * d[i].ld_out + row] = acc;
                    ++rows_done;
                }
        }
    }
    void wait() override {}
    bool supports_moe_offload() const noexcept override { return true; }
    int submit_moe_hot_experts(int, int T, const float*, int64_t, const int32_t* sel, uint8_t* on_dev, float* slot_out) override {
        int c = 0;
        for (int s = 0; s < 8 * T; ++s) {
            on_dev[s] = experts_.count(sel[s]) ? 1 : 0;
            if (on_dev[s]) {
                slot_out[static_cast<size_t>(s) * 2048] = static_cast<float>(sel[s]);  // marker: which expert, from which card
                ++c;
            }
        }
        return c;
    }
    bool supports_tickets() const noexcept override { return true; }
    uint64_t take_ticket() override { return ++tickets_; }
    void wait_ticket(uint64_t t) override { waited_ = std::max(waited_, t); }
    std::vector<std::pair<int64_t, int64_t>> rows_;
    int64_t rows_done = 0;
    uint64_t tickets_ = 0, waited_ = 0;

private:
    int idx_, cnt_;
    double frac_;
    std::set<int> experts_;
};

int main() {
    // ---- shard arithmetic ----
    for (int64_t g : {2, 6})
        for (int cnt = 1; cnt <= 8; ++cnt)
            for (int64_t units : {0, 1, 5, 17, 256, 1000}) {
                const int64_t D = units * g;
                int64_t pos = 0, mn = D + 1, mx = -1;
                for (int i = 0; i < cnt; ++i) {
                    const ShardRange r = shard_rows(D, g, i, cnt);
                    CHECK(r.offset == pos && r.rows % g == 0, "shards are consecutive multiples of the granule");
                    pos += r.rows;
                    mn = std::min(mn, r.rows);
                    mx = std::max(mx, r.rows);
                }
                CHECK(pos == D && mx - mn <= g, "shards tile D and differ by at most one unit");
            }
    bool threw = false;
    try { shard_rows(7, 2, 0, 1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "shard_rows rejects D not a multiple of the granule");
    for (int n = 1; n <= 4; ++n) {
        const SplitConfig s = default_split_for_cards(n);
        CHECK((n == 1) == s.is_default(), "1 card = frozen split, more cards = rebalanced");
        if (n > 1) CHECK(s[SplitClass::Q4K] > 0.5 && s[SplitClass::Q4K] < 1.0, "device share above 50 % for n > 1");
    }

    // ---- matmul over N cards == one device == host reference, bit-exact ----
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    const int64_t K = 96;
    for (int N = 1; N <= 4; ++N)
        for (double frac : {0.5, 0.88, 1.0}) {
            std::vector<std::unique_ptr<FakeCard>> cards;
            std::vector<AcceleratorBackend*> ptrs;
            for (int i = 0; i < N; ++i) {
                cards.push_back(std::make_unique<FakeCard>(i, N, frac));
                ptrs.push_back(cards.back().get());
            }
            MultiAcceleratorBackend multi(ptrs);
            std::vector<int64_t> Ms = {64, 130, 1024, 6 * 37};
            for (size_t id = 0; id < Ms.size(); ++id) {
                const int64_t M = Ms[id];
                std::vector<float> W(static_cast<size_t>(M * K)), act(static_cast<size_t>(3 * K));
                for (float& v : W) v = U(rng);
                for (float& v : act) v = U(rng);
                const RowSplit sp = multi.plan_rows("w", static_cast<int32_t>(id), GgmlType::F32, M, K);
                CHECK(sp.host_begin == 0 && sp.host_end <= M && (!sp.device_owns_rows() || sp.dev_begin == sp.host_end), "host/device ranges adjoin");
                CHECK(sp.dev_end == M || !sp.device_owns_rows(), "device range reaches the last row");
                std::vector<float> ref(static_cast<size_t>(3 * M)), got(static_cast<size_t>(3 * M), -1.f);
                for (int64_t t = 0; t < 3; ++t)
                    for (int64_t r = 0; r < M; ++r) {
                        float a = 0;
                        for (int64_t k = 0; k < K; ++k) a += W[r * K + k] * act[t * K + k];
                        ref[t * M + r] = a;
                    }
                MatmulDescriptor d;  // what the engine builds: the union device range
                d.n = d.batch = 3, d.k = K, d.matrix_id = static_cast<int32_t>(id), d.act = act.data(), d.ld_act = K, d.out = got.data(), d.ld_out = M;
                d.weight_host = W.data(), d.type = GgmlType::F32, d.n_out_full = M, d.row_begin = sp.dev_begin, d.row_end = sp.dev_end, d.m = sp.dev_end - sp.dev_begin;
                if (sp.device_owns_rows()) {
                    multi.submit(&d, 1);
                    multi.kick();
                    multi.wait();
                }
                for (int64_t t = 0; t < 3; ++t)  // the host computes its rows [0, host_end)
                    for (int64_t r = 0; r < sp.host_end; ++r) {
                        float a = 0;
                        for (int64_t k = 0; k < K; ++k) a += W[r * K + k] * act[t * K + k];
                        got[t * M + r] = a;
                    }
                CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0, "N-card result is bit-identical to the reference");
            }
            int64_t total = 0;
            for (auto& c : cards) total += c->rows_done;
            int64_t want = 0;
            for (int64_t M : Ms) want += 3 * (static_cast<int64_t>(M * frac) / 2 * 2);
            CHECK(total == want, "every device row is computed exactly once");
        }

    // ---- inconsistent shards are rejected ----
    {
        FakeCard a(0, 2, 0.5), b(0, 2, 0.5);  // both claim shard 0: not consecutive
        MultiAcceleratorBackend bad({&a, &b});
        bool t2 = false;
        try { bad.plan_rows("w", 0, GgmlType::F32, 128, 8); } catch (const std::logic_error&) { t2 = true; }
        CHECK(t2, "duplicate shard is rejected at plan time");
    }

    // ---- MoE: disjoint residency merges, overlap is an error ----
    {
        FakeCard a(0, 3, 0.5, {0, 3, 6}), b(1, 3, 0.5, {1, 4, 7}), c(2, 3, 0.5, {2, 5});
        MultiAcceleratorBackend m({&a, &b, &c});
        const int T = 2;
        int32_t sel[16];
        for (int i = 0; i < 16; ++i) sel[i] = i % 10;  // experts 8, 9 are on no card -> host misses
        uint8_t on[16];
        std::vector<float> out(16 * 2048, -1.f);
        const int n = m.submit_moe_hot_experts(0, T, nullptr, 0, sel, on, out.data());
        int want = 0;
        for (int i = 0; i < 16; ++i) {
            const bool hit = sel[i] <= 7;
            want += hit;
            CHECK(on[i] == (hit ? 1 : 0), "on_dev is the union of the cards' hits");
            CHECK(!hit || out[static_cast<size_t>(i) * 2048] == static_cast<float>(sel[i]), "each slot output comes from the card that owns the expert");
        }
        CHECK(n == want, "device slot count is the sum over cards");
        FakeCard d(0, 1, 0.5, {0}), e(0, 1, 0.5, {0});
        MultiAcceleratorBackend ov({&d, &e});
        bool t3 = false;
        try { ov.submit_moe_hot_experts(0, 1, nullptr, 0, sel, on, out.data()); } catch (const std::logic_error&) { t3 = true; }
        CHECK(t3, "an expert resident on two cards is rejected");
        // tickets
        const uint64_t t1 = m.take_ticket(), t2b = m.take_ticket();
        m.wait_ticket(t2b);
        CHECK(a.waited_ == a.tickets_ && b.waited_ == b.tickets_ && c.waited_ == c.tickets_ && t1 < t2b, "wait_ticket waits on every card");
    }
    std::printf(g_fail ? "[FAIL] %d check(s) failed\n" : "[PASS] multicard\n", g_fail);
    return g_fail ? 1 : 0;
}

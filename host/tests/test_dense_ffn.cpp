// Feed-forward layers of a dense model on 1 .. 4 mock boards against (1) a float FFN from the decoded weights, (2) the host's Q4_K kernels
// step by step. The mock refuses the shapes that the silicon refuses, so the column segments are checked as well.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "tritfabric/dense_ffn.hpp"
#include "tritfabric/kernels.hpp"

using namespace tritfabric;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("[FAIL] " __VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static std::vector<BlockQ4_K> random_matrix(int64_t weights, std::mt19937& rng, float d) {
    std::vector<BlockQ4_K> v(static_cast<size_t>(weights / 256));
    std::uniform_real_distribution<float> u(0.7f, 1.3f);
    for (BlockQ4_K& b : v) {
        uint8_t raw[sizeof(BlockQ4_K)];
        for (uint8_t& x : raw) x = static_cast<uint8_t>(rng());
        std::memcpy(&b, raw, sizeof(b));
        b.d = kern::fp32_to_fp16(d * u(rng));
        b.dmin = kern::fp32_to_fp16(7.5f * d);
    }
    return v;
}

static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0, s = 0;
    for (size_t i = 0; i < a.size(); ++i) e += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]), s += static_cast<double>(b[i]) * b[i];
    return std::sqrt(e / s);
}

static void run(dense::Shape s, std::vector<int> board_counts, std::vector<double> shares, int T) {
    std::mt19937 rng(5);
    const int64_t e = s.n_embd, ff = s.n_ff;
    const auto gate = random_matrix(e * ff, rng, 0.0008f), up = random_matrix(e * ff, rng, 0.0008f), down = random_matrix(e * ff, rng, 0.0008f);
    std::vector<float> x(static_cast<size_t>(T * e)), ref(x.size());
    std::normal_distribution<float> nd;
    for (float& v : x) v = nd(rng);
    const auto mul = [&](const std::vector<BlockQ4_K>& w, int64_t in, int64_t out, const std::vector<float>& a) {
        ThreadPoolOptions po;
        po.n_threads = 2;
        po.pin_threads = false;
        ThreadPool pool(po);
        kern::WeightRef r;
        r.type = GgmlType::Q4_K, r.data = w.data(), r.n_in = in, r.n_out = out, r.row_bytes = static_cast<size_t>(in / 256) * sizeof(BlockQ4_K);
        std::vector<uint8_t> scratch(static_cast<size_t>(in / 256 * 292 * T) + 64);
        std::vector<float> y(static_cast<size_t>(out * T));
        const void* q = kern::quantize_acts(GgmlType::Q4_K, a.data(), in, in, T, scratch.data(), &pool);
        kern::matmul_preq(r, q, T, y.data(), out, &pool);
        return y;
    };
    const auto g = mul(gate, e, ff, x), u = mul(up, e, ff, x);
    std::vector<float> h(g.size());
    for (int t = 0; t < T; ++t) kern::swiglu_vec(g.data() + t * ff, u.data() + t * ff, h.data() + t * ff, s.n_ff);
    ref = mul(down, ff, e, h);
    for (const int n : board_counts) for (const double share : shares) {
        std::vector<std::unique_ptr<fpga::FpgaTransport>> bs;
        for (int i = 0; i < n; ++i) {
            fpga::MockOptions mo;
            mo.compute_threads = 2;
            mo.unpack_cache_bytes = 0;
            bs.push_back(std::make_unique<fpga::MockFpgaTransport>(mo));
        }
        // layer 9 sits in the last slot that fits: its addresses reach the end of the board
        std::vector<int> layers;
        const int cap = dense::layer_capacity(s, n, share);
        for (int l = 10; static_cast<int>(layers.size()) < cap - 1 && l < 1024; ++l) layers.push_back(l);  // (1,023 is the highest layer number)
        layers.push_back(9);
        dense::DenseFfn f(std::move(bs), layers, s, 2, share);
        f.load(9, dense::Part::Down, down.data());
        f.load(9, dense::Part::Gate, gate.data());
        CHECK(!f.ready(9), "a layer without up is not ready");
        f.load(9, dense::Part::Up, up.data());
        CHECK(f.ready(9) && !f.ready(10), "only layer 9 is ready");
        std::vector<float> out(x.size()), one(static_cast<size_t>(e));
        f.compute(9, T, x.data(), e, out.data());
        const double r = rel(out, ref);
        const int t1 = T - 1;
        f.compute(9, 1, x.data() + t1 * e, e, one.data());
        const double r1 = rel(one, std::vector<float>(ref.begin() + t1 * e, ref.end()));
        std::printf("%d x %d, %d board(s), CPU share %.2f, %d layers fit: %d tokens %.2g, 1 token %.2g relative difference to the host's Q4_K kernels\n", s.n_embd, s.n_ff, n, share, cap, T, r, r1);
        CHECK(r < 2e-3 && r1 < 2e-3, "outputs differ");
        CHECK((f.stats().cpu_ms > 0) == (share > 0) && (f.cpu_bytes() > 0) == (share > 0), "the CPU works only with a share");
    }
}

int main() {
    const dense::Shape muse{6656, 19968};
    for (int n = 1; n <= 4; ++n) std::printf("Muse Glimmer 1.5 30B: %d board(s) hold %d of 52 layers\n", n, dense::layer_capacity(muse, n));
    CHECK(!dense::supported({6600, 19968}) && dense::layer_capacity(muse, 0) == 0, "shapes that do not fit are refused");
    CHECK(dense::layer_capacity(muse, 1, -0.1) == 0 && dense::layer_capacity(muse, 1, 0.95) == 0, "shares outside 0 .. 0.9 are refused");
    // the values of capacity() in scripts/muse.py
    const struct { int boards; double share; int layers; } want[] = {{1, 0, 18}, {1, 0.2, 23}, {1, 0.24, 24}, {1, 0.5, 37}, {2, 0, 37}, {2, 0.33, 55}, {3, 0.2, 69}, {4, 0.17, 89}};
    for (const auto& w : want) CHECK(dense::layer_capacity(muse, w.boards, w.share) == w.layers, "%d board(s), CPU share %.2f: %d layers", w.boards, w.share, dense::layer_capacity(muse, w.boards, w.share));
    run({2560, 4608}, {1, 2, 3, 4}, {0, 0.2, 0.5}, 35);  // more than one arena lap, last tile not full
    run(muse, {1, 3}, {0, 0.21}, 5);
    std::printf("%s dense FFN\n", g_fail ? "[FAIL]" : "[PASS]");
    return g_fail != 0;
}

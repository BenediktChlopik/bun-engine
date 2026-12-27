// Behind the state unit: the gated norm of many heads against double precision. The rows come as nc_gdn sends them, 8 in a burst, one per
// 16 cycles on average, the next head at once.
#include "Vnc_gdn_post.h"
#include "verilated.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

constexpr int D = 128, B = 8;
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float real(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

int main() {
    auto* u = new Vnc_gdn_post;
    std::mt19937_64 rng(17);
    std::normal_distribution<double> nd;
    const float eps = 1e-6f;                                                   // the model's; the unit gets 128 times as much
    u->eps = bits(eps * 128); u->rst_n = 0; u->w_v = u->z_v = u->i_v = 0; u->clk = 0; u->eval();
    struct Head { double y[B][D], top[B]; };
    std::deque<Head> want;
    double worst = 0; long values = 0, bad = 0, seen = 0, heads = 0;
    auto edge = [&] {
        u->clk = 1; u->eval(); u->clk = 0; u->eval();
        if (!u->o_v) return;
        if (want.empty()) { bad++; return; }
        const Head& h = want.front();
        if (u->o_row != seen / B || u->o_tok != seen % B || u->o_bank != heads % 2) bad++;
        const double e = std::fabs(real(u->o_y) - h.y[u->o_tok][u->o_row]) / h.top[u->o_tok];
        values++; if (!(e <= worst)) worst = e;
        if (!(e < 4e-6) && bad++ < 5) std::printf("  head %ld row %d token %d: %.9g, expected %.9g\n", heads, u->o_row, u->o_tok, real(u->o_y), h.y[u->o_tok][u->o_row]);
        seen++;
        if (bool(u->o_end) != (seen == B * D)) bad++;
        if (seen == B * D) { seen = 0; heads++; want.pop_front(); }
    };
    for (int i = 0; i < 40; i++) edge();
    u->rst_n = 1;
    std::vector<float> w(D);
    for (int i = 0; i < D; i++) { w[i] = float(1 + 0.3 * nd(rng)); u->w_v = 1; u->w_row = i; u->w_d = bits(w[i]); edge(); }
    u->w_v = 0;
    const int total = 60;
    for (int h = 0; h < total; h++) {
        const double scale = h % 5 == 4 ? 1e-3 : h % 5 == 3 ? 50 : 1;           // also where eps counts
        std::vector<float> o(D * B), z(D * B);
        Head ref;
        for (auto& x : o) x = float(nd(rng) * scale);
        for (auto& x : z) x = float(nd(rng) * (h % 2 ? 2 : 12));
        for (int t = 0; t < B; t++) {
            double q = 0; ref.top[t] = 1e-30;
            const double k = 1 / std::sqrt(double(D));                            // the host's factor behind S^T q
            for (int i = 0; i < D; i++) q += k * o[i * B + t] * k * o[i * B + t];
            for (int i = 0; i < D; i++) {
                ref.y[t][i] = k * o[i * B + t] / std::sqrt(q / D + double(eps)) * w[i] / (1 + std::exp(-double(z[i * B + t])));
                ref.top[t] = std::max(ref.top[t], std::fabs(ref.y[t][i]));
            }
        }
        want.push_back(ref);
        for (int c = 0; c < 2048; c++) {                                        // gates in the first 128 cycles, results of the state from there on
            u->z_v = c < D; u->z_bank = h % 2; u->z_row = c % D;
            for (int t = 0; t < B; t++) u->z_d[t] = bits(z[(c % D) * B + t]);
            const int g = c / 128, r = c % 128 - 120;
            u->i_v = r >= 0; u->i_row = g * 8 + (r < 0 ? 0 : r);
            for (int t = 0; t < B; t++) u->i_d[t] = bits(o[u->i_row * B + t]);
            edge();
        }
    }
    u->i_v = u->z_v = 0;
    for (int i = 0; i < 3000 && !want.empty(); i++) edge();
    if (!want.empty() || heads != total) bad++;
    std::printf("%s gdnpost: %ld heads, %ld values; largest error %.1e of the token's largest value\n", bad ? "FAIL" : "PASS", heads, values, worst);
    return bad != 0;
}

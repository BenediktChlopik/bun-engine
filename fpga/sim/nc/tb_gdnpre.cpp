// Before the state unit: q, k, v of several heads over many steps with random acceptance, against the token-by-token convolution, SiLU and
// norm in double precision. Rows come with random pauses in some steps and without any in others (then: 512 cycles per vector).
#include "Vnc_gdn_pre.h"
#include "verilated.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

constexpr int D = 128, B = 8;
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float real(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
struct Vec { bool norm; double y[B][D]; };

int main(int argc, char** argv) {
    const int steps = argc > 1 ? std::atoi(argv[1]) : 60, vecs = 3 * 2;       // two heads
    auto* u = new Vnc_gdn_pre;
    std::mt19937_64 rng(11);
    std::normal_distribution<double> nd;
    const float eps = 1e-6f;
    u->eps = bits(eps); u->rst_n = 0; u->in_v = 0; u->hold = 0;
    auto edge = [&] { u->clk = 1; u->eval(); u->clk = 0; u->eval(); };
    u->clk = 0; u->eval();
    for (int i = 0; i < 40; i++) edge();
    u->rst_n = 1; u->eval();
    std::vector<float> w(vecs * D * 4);
    for (auto& x : w) x = float(nd(rng) * 0.4);
    std::vector<uint32_t> store(vecs * D * 11, 0);                             // what the core keeps per row
    std::vector<std::vector<double>> hist(vecs * D);                           // the reference: every accepted input
    for (auto& h : hist) h.assign(3, 0.0);
    std::vector<float> xs(vecs * D * B, 0.f);
    std::deque<Vec> want; std::deque<int> keeps;
    double worst = 0; long values = 0, bad = 0, cycles = 0, gapless = 0, gap_vecs = 0;
    int vv = 0, beat = 0, m = 0;
    static uint32_t got[B][D];
    auto watch = [&] {                                                          // after every edge
        if (u->keep_v) { const int at = keeps.front(); keeps.pop_front(); for (int i = 0; i < 11; i++) store[at * 11 + i] = u->keep[i]; }
        if (!u->o_v) return;
        if (u->o_tok != beat % 8 || u->o_chunk != beat / 8) bad++;
        for (int r = 0; r < 8; r++) got[u->o_tok][u->o_chunk * 8 + r] = u->o_d[r];
        beat++;
        if (bool(u->o_end) != (beat == 128)) bad++;
        if (beat < 128) return;
        beat = 0; vv++;
        const Vec v = want.front(); want.pop_front();
        for (int t = 0; t < B; t++) {
            double top = 1e-30;
            for (int i = 0; i < D; i++) top = std::max(top, std::fabs(v.y[t][i]));
            for (int i = 0; i < D; i++) {
                const double e = std::fabs(real(got[t][i]) - v.y[t][i]) / top;
                values++; if (!(e <= worst)) worst = e;
                if (!(e < 4e-6) && bad++ < 5) std::printf("  vector %d token %d row %d: %.9g, expected %.9g\n", vv - 1, t, i, real(got[t][i]), v.y[t][i]);
            }
        }
    };
    long sent = 0;
    for (int s = 0; s < steps; s++) {
        const bool pauses = s % 3 == 0;
        for (int v = 0; v < vecs; v++) for (int i = 0; i < D; i++) {             // the accepted inputs of the step before
            auto& h = hist[v * D + i];
            for (int t = 0; t < m; t++) h.push_back(xs[(v * D + i) * B + t]);
            h.erase(h.begin(), h.end() - 3);
        }
        const double scale = s % 7 == 6 ? 1e-3 : 1.0;                            // also where eps counts
        for (int v = 0; v < vecs; v++) {
            Vec ref; ref.norm = v % 3 != 2;
            for (int i = 0; i < D; i++) {
                auto h = hist[v * D + i];
                for (int t = 0; t < B; t++) { xs[(v * D + i) * B + t] = float(nd(rng) * scale * 2); h.push_back(xs[(v * D + i) * B + t]); }
                for (int t = 0; t < B; t++) {
                    double c = 0;
                    for (int j = 0; j < 4; j++) c += h[t + j] * double(w[(v * D + i) * 4 + j]);
                    ref.y[t][i] = c / (1 + std::exp(-c));
                }
            }
            if (ref.norm) for (int t = 0; t < B; t++) {
                double q = double(eps);
                for (int i = 0; i < D; i++) q += ref.y[t][i] * ref.y[t][i];
                for (int i = 0; i < D; i++) ref.y[t][i] /= std::sqrt(q);
            }
            want.push_back(ref);
            const long c0 = cycles;
            for (int i = 0; i < D; i++) {
                const int at = v * D + i;
                while (pauses && rng() % 4 == 0) { u->in_v = 0; u->hold = rng() % 2; u->eval(); edge(); cycles++; watch(); }
                u->hold = 0; u->in_v = 1; u->in_norm = ref.norm; u->in_m = m;
                for (int t = 0; t < B; t++) u->in_x[t] = bits(xs[at * B + t]);
                for (int j = 0; j < 4; j++) u->in_w[j] = bits(w[at * 4 + j]);
                for (int j = 0; j < 11; j++) u->in_last[j] = store[at * 11 + j];
                u->eval();
                for (int z = 0; !u->in_r; z++) {
                    if (z > 5000) { std::printf("FAIL gdnpre: takes no more rows (step %d, vector %d, row %d)\n", s, v, i); return 1; }
                    edge(); cycles++; watch();
                }
                keeps.push_back(at);
                edge(); cycles++; sent++; watch();
            }
            if (!pauses && v >= 2) { gapless += cycles - c0; gap_vecs++; }
        }
        u->in_v = 0; u->eval();
        for (int i = 0; i < 2000 && (!want.empty() || !keeps.empty()); i++) { edge(); cycles++; watch(); }
        if (!want.empty()) { std::printf("FAIL gdnpre: %zu vectors never came\n", want.size()); return 1; }
        m = rng() % 4 ? int(1 + rng() % B) : int(rng() % (B + 1));
    }
    const double per = double(gapless) / gap_vecs;
    if (per > 514) bad++;
    std::printf("%s gdnpre: %d steps, %ld values; largest error %.1e of the vector's largest value; %.0f cycles per vector\n", bad ? "FAIL" : "PASS", steps, values, worst, per);
    return bad != 0;
}

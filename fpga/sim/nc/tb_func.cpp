// Function lane against double precision: sweeps, random values, the ends of the tables.
#include "Vnc_func.h"
#include "verilated.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>

struct In { int f; float a, b; };
int main() {
    Vnc_func u;
    constexpr int LAT = 15;
    std::mt19937_64 rng(3);
    std::deque<In> q;
    double worst[4] = {}; long n[4] = {}; int bad = 0;
    const long total = 4000000;
    for (long i = 0; i < total + LAT; i++) {
        In x{int(rng() & 3), 0, 0};
        const double r = double(rng() >> 11) * 0x1p-53;
        x.b = float(r * 6 - 3);
        const int kind = int(rng() % 8);
        if (x.f == 3) x.a = kind ? std::ldexp(float(1 + r), int(rng() % 200) - 100) : std::ldexp(1.f, int(rng() % 200) - 100);
        else {
            x.a = float(r * 34 - 17);
            if (kind == 0) x.a = float(r * 400 - 200);
            if (kind == 1) x.a = float((r - .5) * std::ldexp(1.0, -int(rng() % 40)));
            if (kind == 2) x.a = float(int(rng() % 513) - 256) / 16;          // ends of the pieces, +-16, 0
            if (x.f == 2) x.a = -std::fabs(x.a);
        }
        if (x.f == 0 && kind == 3) x.b = x.a;                                  // SiLU
        q.push_back(x);
        u.f = x.f; std::memcpy(&u.a, &x.a, 4); std::memcpy(&u.b, &x.b, 4);
        u.clk = 0; u.eval(); u.clk = 1; u.eval();
        if (i < LAT - 1) continue;
        const In y = q.front(); q.pop_front();
        float got; const uint32_t w = u.r; std::memcpy(&got, &w, 4);
        const double a = y.a, f = y.f == 0 ? 1 / (1 + std::exp(-a)) : y.f == 1 ? (a > 30 ? a : std::log1p(std::exp(a))) : y.f == 2 ? std::exp(a) : 1 / std::sqrt(a);
        const double err = std::fabs(got - f * y.b) / std::fabs(double(y.b) * std::max(1.0, f)) * (y.f == 3 ? std::max(1.0, f) / f : 1);   // absolute; 1/sqrt relative
        n[y.f]++;
        if (!(err <= worst[y.f])) worst[y.f] = err;
        if (!(err < 2e-6) && bad++ < 5) std::printf("  f %d a %.9g b %.9g: %.9g, expected %.9g\n", y.f, a, y.b, got, f * y.b);
    }
    std::printf("%s func: %ld values; largest error: sigmoid %.1e, softplus %.1e, exp %.1e (absolute), 1/sqrt %.1e (relative)\n", bad ? "FAIL" : "PASS", total, worst[0],
                worst[1], worst[2], worst[3]);
    return bad != 0;
}

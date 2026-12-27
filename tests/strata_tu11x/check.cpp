// patches/strata/08 on the CPU: 32 threads are one warp, a barrier stands in for __shfl_sync. Each instruction is compared with
// the PTX fragment layout (lane = 4 g + t), the layout Strata's own kernels build their operands with.
#include <pthread.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#define __device__
#define __forceinline__ inline

static pthread_barrier_t bar;
static unsigned slot[32];
static thread_local int LANE;
static unsigned __shfl_sync(unsigned, unsigned value, int source) {
    slot[LANE] = value;
    pthread_barrier_wait(&bar);
    const unsigned got = slot[source & 31];
    pthread_barrier_wait(&bar);
    return got;
}
static float half_value(unsigned short h) {
    const int sign = h >> 15, exp = (h >> 10) & 31, frac = h & 1023;
    const float v = exp ? std::ldexp(1.0f + frac / 1024.0f, exp - 15) : std::ldexp(frac / 1024.0f, -14);
    return sign ? -v : v;
}
static unsigned short half_bits(int v) {  // a small integer, exact in fp16
    if (!v) return 0;
    const unsigned sign = v < 0 ? 0x8000u : 0u, m = v < 0 ? -v : v;
    int e = 0;
    while (m >> (e + 1)) e++;
    return (unsigned short) (sign | ((e + 15) << 10) | ((m << (10 - e)) & 1023));
}
static int __dp4a(int a, int b, int c) {
    for (int i = 0; i < 4; i++) c += (int) (signed char) (a >> (8 * i)) * (int) (signed char) (b >> (8 * i));
    return c;
}
struct float4 { float x, y, z, w; };
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
#define __noinline__  // after the system headers, which use the word themselves
#define STRATA_TU11X_LANE() ((unsigned) LANE)
#define STRATA_TU11X_H2F(bits) half_value((unsigned short) (bits))
#include "strata/core/tu11x_mma.cuh"

template <class F> static void warp(F f) {
    std::vector<std::thread> lanes;
    for (int l = 0; l < 32; l++) lanes.emplace_back([=] { LANE = l; f(l); });
    for (auto& t : lanes) t.join();
}

int main() {
    pthread_barrier_init(&bar, nullptr, 32);
    std::mt19937 rng(8);
    int bad_f16 = 0, bad_s8 = 0;
    for (int trial = 0; trial < 50; trial++) {
        // m16n8k8: A 16x8, B 8x8 (k x n), C 16x8
        int A[16][8], B[8][8];
        float C[16][8], out[16][8];
        for (auto& r : A) for (int& x : r) x = (int) (rng() % 33) - 16;
        for (auto& r : B) for (int& x : r) x = (int) (rng() % 33) - 16;
        for (auto& r : C) for (float& x : r) x = (float) ((int) (rng() % 101) - 50);
        warp([&](int l) {
            const int g = l >> 2, t = l & 3;
            auto two = [](int lo, int hi) { return (unsigned) half_bits(lo) | (unsigned) half_bits(hi) << 16; };
            float c[4] = {C[g][2 * t], C[g][2 * t + 1], C[g + 8][2 * t], C[g + 8][2 * t + 1]};
            tu11x_m16n8k8_f16(c, two(A[g][2 * t], A[g][2 * t + 1]), two(A[g + 8][2 * t], A[g + 8][2 * t + 1]),
                              two(B[2 * t][g], B[2 * t + 1][g]));
            out[g][2 * t] = c[0], out[g][2 * t + 1] = c[1], out[g + 8][2 * t] = c[2], out[g + 8][2 * t + 1] = c[3];
        });
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 8; j++) {
                float want = C[i][j];
                for (int k = 0; k < 8; k++) want += (float) (A[i][k] * B[k][j]);
                bad_f16 += out[i][j] != want;
            }
        // m8n8k16: A 8x16, B 16x8 (k x n), C and D 8x8
        int P[8][16], Q[16][8], R[8][8], S[8][8];
        for (auto& r : P) for (int& x : r) x = (int) (rng() % 256) - 128;
        for (auto& r : Q) for (int& x : r) x = (int) (rng() % 256) - 128;
        for (auto& r : R) for (int& x : r) x = (int) (rng() % 2000001) - 1000000;
        warp([&](int l) {
            const int g = l >> 2, t = l & 3;
            unsigned a = 0, b = 0;
            for (int i = 0; i < 4; i++) {
                a |= (unsigned) (unsigned char) P[g][4 * t + i] << (8 * i);
                b |= (unsigned) (unsigned char) Q[4 * t + i][g] << (8 * i);
            }
            int d0, d1;
            tu11x_m8n8k16_s8(d0, d1, a, b, R[g][2 * t], R[g][2 * t + 1]);
            S[g][2 * t] = d0, S[g][2 * t + 1] = d1;
        });
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++) {
                int want = R[i][j];
                for (int k = 0; k < 16; k++) want += P[i][k] * Q[k][j];
                bad_s8 += S[i][j] != want;
            }
    }
    std::printf("m16n8k8 f16: %d wrong of %d\nm8n8k16 s8 : %d wrong of %d\n", bad_f16, 50 * 128, bad_s8, 50 * 64);
    return bad_f16 || bad_s8;
}

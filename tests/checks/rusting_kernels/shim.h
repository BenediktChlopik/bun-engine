// CPU stand-in for the CUDA C++ that kernels.cu uses: every GPU thread is a fiber (ucontext), one block runs at a time. Lanes run one after
// the other up to the next warp or block barrier, so a lane that reads what another one writes without a barrier between them is noticed.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include <ucontext.h>
#include <immintrin.h>
using std::min; using std::max;
#define __device__
#define __host__
#define __global__
#define __constant__ static const
#define __shared__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
#define __restrict__
struct dim3 { unsigned x = 0, y = 0, z = 0; };
#define V2(T, N) struct N##2 { T x, y; }; inline N##2 make_##N##2(T a, T b) { return {a, b}; }
#define V4(T, N) struct alignas(4 * sizeof(T) > 16 ? 16 : 4 * sizeof(T)) N##4 { T x, y, z, w; }; inline N##4 make_##N##4(T a, T b, T c, T d) { return {a, b, c, d}; }
V2(float, float) V4(float, float) V2(int, int) V4(int, int) V2(unsigned, uint) V4(unsigned, uint) V4(signed char, char) V4(unsigned char, uchar) V2(short, short) V4(short, short) V4(unsigned short, ushort) V2(unsigned short, ushort)
struct Fiber { ucontext_t ctx; std::vector<char> stack; bool done = false; int wait = 0; };
inline thread_local dim3 threadIdx, blockIdx, blockDim, gridDim;
inline std::vector<Fiber> fibers;
inline ucontext_t sched;
inline int current;
inline void yield_(int kind) { fibers[current].wait = kind; int me = current; swapcontext(&fibers[me].ctx, &sched); }
inline void __syncthreads() { yield_(1); }
inline uint64_t wslot[64][32];  // a value a lane, per warp
// Exchange: every lane of the warp puts its value, waits for the others, reads.
template <class T> inline void put_(T v) { uint64_t u = 0; memcpy(&u, &v, sizeof v); wslot[threadIdx.x >> 5][threadIdx.x & 31] = u; yield_(2); }
template <class T> inline T got_(int lane) { T v; memcpy(&v, &wslot[threadIdx.x >> 5][lane & 31], sizeof v); return v; }
inline void __syncwarp() { put_(0); yield_(2); }
template <class T> inline T __shfl_sync(unsigned, T v, int l) { put_(v); T r = got_<T>(l); yield_(2); return r; }
template <class T> inline T __shfl_xor_sync(unsigned, T v, int o) { put_(v); T r = got_<T>((threadIdx.x & 31) ^ o); yield_(2); return r; }
template <class T> inline T __shfl_up_sync(unsigned, T v, int o) { put_(v); int l = threadIdx.x & 31; T r = l >= o ? got_<T>(l - o) : v; yield_(2); return r; }
template <class T> inline T __shfl_down_sync(unsigned, T v, int o) { put_(v); int l = threadIdx.x & 31; T r = l + o < 32 ? got_<T>(l + o) : v; yield_(2); return r; }
inline unsigned __ballot_sync(unsigned, bool p) { put_((int)p); unsigned m = 0; for (int i = 0; i < 32; i++) m |= (unsigned)(got_<int>(i) != 0) << i; yield_(2); return m; }
inline int __ffs(unsigned v) { return __builtin_ffs(v); }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
inline int __clz(unsigned v) { return v ? __builtin_clz(v) : 32; }
inline void __trap() { fprintf(stderr, "TRAP\n"); abort(); }
inline float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
inline float __int_as_float(int u) { float f; memcpy(&f, &u, 4); return f; }
inline int __float_as_int(float f) { int u; memcpy(&u, &f, 4); return u; }
inline int __float2int_rn(float f) { return (int)nearbyintf(f); }
inline void __threadfence_system() {} inline void __threadfence() {}
inline int __dp4a(int a, int b, int c) { for (int i = 0; i < 4; i++) c += (int)(signed char)(a >> 8 * i) * (int)(signed char)(b >> 8 * i); return c; }
template <class F> void launch(unsigned gx, unsigned gy, unsigned block, F body) {
    gridDim = {gx, gy, 1}; blockDim = {block, 1, 1};
    static std::function<void()> fn; fn = body;
    for (unsigned by = 0; by < gy; by++) for (unsigned bx = 0; bx < gx; bx++) {
        fibers.resize(block);
        for (unsigned t = 0; t < block; t++) {
            Fiber& f = fibers[t]; f.done = false; f.wait = 0;
            if (f.stack.empty()) f.stack.resize(256 << 10);
            getcontext(&f.ctx); f.ctx.uc_stack = {f.stack.data(), 0, f.stack.size()}; f.ctx.uc_link = &sched;
            makecontext(&f.ctx, (void (*)())+[] { fn(); fibers[current].done = true; }, 0);
        }
        // Runs each fiber to its next wait. Warp waits (2) release a warp at a time, block waits (1) all.
        for (bool live = true; live;) {
            live = false;
            for (unsigned w = 0; w < block; w += 32) for (bool again = true; again;) {
                bool warp = true, any = false;
                for (unsigned t = w; t < min(w + 32, block); t++) if (!fibers[t].done && fibers[t].wait != 1) {
                    current = t; threadIdx = {t, 0, 0}; blockIdx = {bx, by, 0};
                    swapcontext(&sched, &fibers[t].ctx); any = true;
                }
                for (unsigned t = w; t < min(w + 32, block); t++) if (!fibers[t].done && fibers[t].wait == 2) warp = false;
                again = any && !warp;
            }
            for (auto& f : fibers) { if (!f.done) live = true; f.wait = 0; }
        }
    }
}
template <class T, class S> inline T atomicAdd(T* p, S v) { T o = *p; *p += v; return o; }
template <class T, class S> inline T atomicOr(T* p, S v) { T o = *p; *p |= v; return o; }
template <class T> inline T __ldcg(const T* p) { return *p; }
inline float __fmul_rn(float a, float b) { return a * b; } inline float __fadd_rn(float a, float b) { return a + b; } inline float rsqrtf(float x) { return 1 / sqrtf(x); }
inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned s) { return (unsigned)((((uint64_t)hi << 32) | lo) >> (s & 31)); }
inline bool __any_sync(unsigned m, bool p) { return __ballot_sync(m, p) != 0; }
inline unsigned __activemask() { return ~0u; } inline void __nanosleep(unsigned) {}
inline unsigned __byte_perm(unsigned a, unsigned b, unsigned s) { uint64_t v = ((uint64_t)b << 32) | a; unsigned r = 0; for (int i = 0; i < 4; i++) r |= (unsigned)((v >> 8 * (s >> 4 * i & 7)) & 255) << 8 * i; return r; }
inline unsigned __vadd4(unsigned a, unsigned b) { unsigned r = 0; for (int i = 0; i < 4; i++) r |= (((a >> 8 * i) + (b >> 8 * i)) & 255) << 8 * i; return r; }
inline unsigned __vsub4(unsigned a, unsigned b) { unsigned r = 0; for (int i = 0; i < 4; i++) r |= (((a >> 8 * i) - (b >> 8 * i)) & 255) << 8 * i; return r; }
template <class T> inline unsigned __cvta_generic_to_shared(T*) { return 0; }
template <class T> inline T __shfl_xor_sync(unsigned m, T v, int o, int) { return __shfl_xor_sync(m, v, o); }

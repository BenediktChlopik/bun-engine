// CUDA C++ on the CPU, for tests without a card: every thread of a block is a fiber, blocks run one after another.
// Shows what a kernel computes, not how fast. Ours, no code of NVIDIA's.
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <utility>
#include <type_traits>
#include <algorithm>
#include <immintrin.h>
#include <sys/mman.h>
#include <time.h>
#define __device__
#define __host__
#define __constant__ static const
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
#define __global__ __attribute__((noinline)) FKKERNEL
#define __shared__ static
#define FKDYN(T, name) T* name = (T*)fk::dyn()

#define FKV2(T, N) struct alignas(2 * sizeof(T)) N##2 { T x, y; }; static inline N##2 make_##N##2(T x, T y) { return {x, y}; }
#define FKV3(T, N) struct N##3 { T x, y, z; }; static inline N##3 make_##N##3(T x, T y, T z) { return {x, y, z}; }
#define FKV4(T, N) struct alignas(4 * sizeof(T) > 16 ? 16 : 4 * sizeof(T)) N##4 { T x, y, z, w; }; static inline N##4 make_##N##4(T x, T y, T z, T w) { return {x, y, z, w}; }
FKV2(float, float) FKV3(float, float) FKV4(float, float)
FKV2(int, int) FKV3(int, int) FKV4(int, int)
FKV2(unsigned, uint) FKV3(unsigned, uint) FKV4(unsigned, uint)
FKV2(double, double) FKV2(long long, longlong) FKV2(unsigned long long, ulonglong)
FKV2(short, short) FKV2(unsigned short, ushort) FKV4(short, short) FKV4(unsigned short, ushort)
FKV2(signed char, char) FKV2(unsigned char, uchar) FKV4(signed char, char) FKV4(unsigned char, uchar)

namespace fk {
struct Dim { unsigned x, y, z; };
struct Warp { int alive = 0, count = 0; unsigned gen = 0; unsigned who[2] = {0, 0}; alignas(16) unsigned char v[2][32][16]; };
struct Part { unsigned gen, who[2]; alignas(16) unsigned char v[2][32][16]; };  // some lanes of a warp among themselves (a mask with zeros)
struct Fiber { void* sp; bool done; unsigned id; };
struct Block { int n = 0, alive = 0, count = 0; unsigned gen = 0; Fiber f[1024]; Warp w[32]; void (*body)(void**); void** args; void* main_sp; int cur; };
extern Block B; extern Dim grid, blk, bidx; extern char* stacks; alignas(64) extern char dynmem[1 << 18];
constexpr size_t STACK = 256 << 10;
extern "C" void fk_switch(void** from, void* to);
inline void* dyn() { return dynmem; }
inline void yield() {
    int c = B.cur, i = c;
    do { i = i + 1 == B.n ? 0 : i + 1; } while (B.f[i].done);
    if (i == c) return;
    B.cur = i;
    fk_switch(&B.f[c].sp, B.f[i].sp);
}
inline void sync_block() {
    unsigned g = B.gen;
    if (++B.count == B.alive) { B.count = 0; B.gen++; return; }
    while (*(volatile unsigned*)&B.gen == g) yield();
}
inline Warp& warp() { return B.w[B.cur / 32]; }
inline unsigned lane() { return B.cur % 32; }
inline unsigned sync_warp() {  // returns the parity whose slots hold this operation's values
    Warp& w = warp();
    unsigned g = w.gen, p = g & 1;
    w.who[p] |= 1u << lane();
    if (++w.count == w.alive) { w.count = 0; w.who[p ^ 1] = 0; w.gen++; return p; }
    while (*(volatile unsigned*)&w.gen == g) yield();
    return p;
}
inline Part parts[32];
template <class T> inline T shfl_part(unsigned mask, T v, unsigned src) {  // the lanes of the mask must all come, the others are not waited for
    Part& w = parts[B.cur / 32];
    unsigned g = w.gen, p = g & 1;
    memcpy(w.v[p][lane()], &v, sizeof(T));
    if ((w.who[p] |= 1u << lane()) == mask) { w.who[p ^ 1] = 0; w.gen++; }
    else while (*(volatile unsigned*)&w.gen == g) yield();
    if (!(mask >> src & 1)) return v;
    T r; memcpy(&r, w.v[p][src], sizeof(T)); return r;
}
template <class T> inline T shfl(T v, unsigned src, unsigned mask = ~0u) {
    Warp& w = warp();
    static_assert(sizeof(T) <= 16);
    if (mask != ~0u) return shfl_part(mask, v, src);
    memcpy(w.v[w.gen & 1][lane()], &v, sizeof(T));
    unsigned p = sync_warp();
    if (!(w.who[p] >> src & 1)) return v;
    T r; memcpy(&r, w.v[p][src], sizeof(T)); return r;
}
void run(void (*body)(void**), void** args, Dim g, Dim b);
struct Kernel { const char* name; int n; const int* sizes; void (*body)(void**); Kernel* next; };
extern Kernel* kernels;
template <class F> struct Sig;
template <class... A> struct Sig<void (*)(A...)> {
    static constexpr int n = sizeof...(A);
    static const int* sizes() { static const int s[] = {(int)sizeof(A)..., 0}; return s; }
    template <void (*F)(A...), size_t... I> static void go(void** p, std::index_sequence<I...>) { F(*(A*)p[I]...); }
    template <void (*F)(A...)> static void body(void** p) { go<F>(p, std::index_sequence_for<A...>()); }
};
template <class F> struct Reg { Kernel k; Reg(const char* name, void (*b)(void**)) { k = {name, Sig<F>::n, Sig<F>::sizes(), b, kernels}; kernels = &k; } };
}
#define FKREG(name) static fk::Reg<decltype(&name)> fkreg_##name(#name, fk::Sig<decltype(&name)>::body<&name>);

#define threadIdx (fk::Dim{(unsigned)fk::B.cur % fk::blk.x, (unsigned)fk::B.cur / fk::blk.x % fk::blk.y, (unsigned)fk::B.cur / fk::blk.x / fk::blk.y})
#define blockIdx (fk::bidx)
#define blockDim (fk::blk)
#define gridDim (fk::grid)
#define __syncthreads() fk::sync_block()
#define __syncwarp() ((void)fk::sync_warp())
template <class T> inline T __shfl_sync(unsigned m, T v, int src) { return fk::shfl(v, src & 31, m); }
template <class T> inline T __shfl_xor_sync(unsigned m, T v, int o) { return fk::shfl(v, (fk::lane() ^ o) & 31, m); }
template <class T> inline T __shfl_up_sync(unsigned m, T v, int o) { unsigned l = fk::lane(); return fk::shfl(v, l >= (unsigned)o ? l - o : l, m); }
template <class T> inline T __shfl_down_sync(unsigned m, T v, int o) { unsigned l = fk::lane(); return fk::shfl(v, l + o < 32 ? l + o : l, m); }
template <class T> inline T __shfl_sync(unsigned m, T v, int s, int w) { return __shfl_sync(m, v, (int)(fk::lane() & ~(w - 1)) | (s & (w - 1))); }
template <class T> inline T __shfl_xor_sync(unsigned m, T v, int o, int) { return __shfl_xor_sync(m, v, o); }
template <class T> inline T __reduce_max_sync(unsigned, T v) { for (int o = 16; o; o >>= 1) { T w = __shfl_xor_sync(~0u, v, o); if (w > v) v = w; } return v; }
template <class T> inline T __reduce_min_sync(unsigned, T v) { for (int o = 16; o; o >>= 1) { T w = __shfl_xor_sync(~0u, v, o); if (w < v) v = w; } return v; }
inline unsigned __ballot_sync(unsigned mask, int p) {
    fk::Warp& w = fk::warp(); int q = p != 0;
    memcpy(w.v[w.gen & 1][fk::lane()], &q, 4);
    unsigned par = fk::sync_warp(), m = 0;
    for (int i = 0; i < 32; i++) if (w.who[par] >> i & 1) { int x; memcpy(&x, w.v[par][i], 4); if (x) m |= 1u << i; }
    return m & mask;
}
inline int __all_sync(unsigned mask, int p) { return (__ballot_sync(mask, !p)) == 0; }
inline int __any_sync(unsigned mask, int p) { return (__ballot_sync(mask, p)) != 0; }
inline void __nanosleep(unsigned) { fk::yield(); }
inline long long clock64() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1500000000ll + t.tv_nsec * 3 / 2; }
template <class T, class U> inline T atomicAdd(T* p, U v) { T o = *p; *p = o + (T)v; return o; }
template <class T, class U> inline T atomicOr(T* p, U v) { T o = *p; *p = o | (T)v; return o; }
template <class T, class U> inline T atomicMax(T* p, U v) { T o = *p; *p = o > (T)v ? o : (T)v; return o; }
template <class T, class U> inline T atomicMin(T* p, U v) { T o = *p; *p = o < (T)v ? o : (T)v; return o; }
template <class T> inline T atomicCAS(T* p, T c, T v) { T o = *p; if (o == c) *p = v; return o; }
inline void __threadfence() {}
inline void __threadfence_block() {}
inline void __threadfence_system() {}
#ifndef assert
#define assert(x) ((void)0)
#endif

inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __clz(unsigned x) { return x ? __builtin_clz(x) : 32; }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __ffsll(long long x) { return __builtin_ffsll(x); }
inline int __dp4a(int a, int b, int c) { for (int i = 0; i < 4; i++) c += (int)(signed char)(a >> 8 * i) * (int)(signed char)(b >> 8 * i); return c; }
inline int __dp4a(char4 a, char4 b, int c) { return c + a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline unsigned __dp4a(unsigned a, unsigned b, unsigned c) { for (int i = 0; i < 4; i++) c += (a >> 8 * i & 255) * (b >> 8 * i & 255); return c; }
inline unsigned __vadd4(unsigned a, unsigned b) { return ((a & 0x7f7f7f7f) + (b & 0x7f7f7f7f)) ^ ((a ^ b) & 0x80808080); }
inline unsigned __vsub4(unsigned a, unsigned b) { unsigned r = 0; for (int i = 0; i < 32; i += 8) r |= (((a >> i & 255) - (b >> i & 255)) & 255) << i; return r; }
inline unsigned __byte_perm(unsigned a, unsigned b, unsigned s) { unsigned long long v = (unsigned long long)b << 32 | a; unsigned r = 0; for (int i = 0; i < 4; i++) r |= (unsigned)(v >> 8 * (s >> 4 * i & 7) & 255) << 8 * i; return r; }
inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned s) { return (unsigned)(((unsigned long long)hi << 32 | lo) >> (s & 31)); }
inline unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned s) { return (unsigned)(((unsigned long long)hi << 32 | lo) << (s & 31) >> 32); }
inline int __float_as_int(float f) { int i; memcpy(&i, &f, 4); return i; }
inline unsigned __float_as_uint(float f) { unsigned i; memcpy(&i, &f, 4); return i; }
inline float __int_as_float(int i) { float f; memcpy(&f, &i, 4); return f; }
inline float __uint_as_float(unsigned i) { float f; memcpy(&f, &i, 4); return f; }
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline float __saturatef(float x) { return x > 0 ? (x < 1 ? x : 1) : 0; }
inline void sincospif(float x, float* s, float* c) { *s = (float)sin(M_PI * (double)x); *c = (float)cos(M_PI * (double)x); }
inline float exp10f_(float x) { return powf(10, x); }
inline int __float2int_rn(float x) { return (int)lrintf(x); }
inline float __fadd_rn(float a, float b) { return a + b; }
[[noreturn]] inline void __trap() { fprintf(stderr, "fakecuda: a kernel stopped with __trap\n"); abort(); }
inline unsigned __activemask() { return 0xffffffffu; }
template <class T> inline T __ldcg(const T* p) { __asm__ volatile("" ::: "memory"); return *p; }
inline float __fdividef(float a, float b) { return a / b; }
inline float __frcp_rn(float a) { return 1.0f / a; }
inline float __fsqrt_rn(float a) { return sqrtf(a); }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
#define __expf expf
#define __logf logf
#define __sinf sinf
#define __cosf cosf
#define __powf powf
#define __log2f log2f
#define __sincosf sincosf
template <class A, class C> inline typename std::common_type<A, C>::type min(A a, C b) { typedef typename std::common_type<A, C>::type T; return (T)a < (T)b ? (T)a : (T)b; }
template <class A, class C> inline typename std::common_type<A, C>::type max(A a, C b) { typedef typename std::common_type<A, C>::type T; return (T)a > (T)b ? (T)a : (T)b; }

// The kernels' inline PTX, one function each (the generator replaces the asm statements by these).
inline float fk_h2f(unsigned short h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
inline unsigned short fk_f2h(float f) { return (unsigned short)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)); }
inline unsigned fk_h2(unsigned a, unsigned b, unsigned c, int op) {
    unsigned r = 0;
    for (int i = 0; i < 2; i++) {
        double x = fk_h2f(a >> 16 * i & 0xffff), y = fk_h2f(b >> 16 * i & 0xffff), z = fk_h2f(c >> 16 * i & 0xffff);
        double v = op == 0 ? x * y + z : op == 1 ? x - y : x * y;  // exact in double, so one rounding
        r |= (unsigned)fk_f2h((float)v) << 16 * i;
    }
    return r;
}
inline void fk_ldmatrix(unsigned* r, const void* p, bool trans) {  // m8n8.x4.b16: lane l gives row l % 8 of matrix l / 8
    struct P { unsigned long long lo, hi; } row; memcpy(&row, p, 16);
    unsigned l = fk::lane();
    unsigned short m[4][8][8];
    fk::Warp& w = fk::warp();
    memcpy(w.v[w.gen & 1][l], &row, 16);
    unsigned par = fk::sync_warp();
    for (int s = 0; s < 32; s++) memcpy(m[s / 8][s % 8], w.v[par][s], 16);
    for (int k = 0; k < 4; k++) {
        int y = l / 4, x = 2 * (l % 4);
        unsigned a = trans ? m[k][x][y] : m[k][y][x], b = trans ? m[k][x + 1][y] : m[k][y][x + 1];
        r[k] = a | b << 16;
    }
}
template <class T> inline void fk_all(T v, T* out) { fk::Warp& w = fk::warp(); memcpy(w.v[w.gen & 1][fk::lane()], &v, sizeof(T)); unsigned p = fk::sync_warp(); for (int i = 0; i < 32; i++) memcpy(&out[i], w.v[p][i], sizeof(T)); }
// mma.m16n8k8 f16: A 16x8 in a0 (rows 0..8) and a1 (rows 8..16), B 8x8 in one register, C 16x8 f32 in four.
inline void fk_mma16808(float* c, const unsigned* a, unsigned b) {
    struct R { unsigned a0, a1, b; } v{a[0], a[1], b}, r[32]; fk_all(v, r);
    float A[16][8], Bm[8][8];
    for (int t = 0; t < 32; t++) for (int h = 0; h < 2; h++) {
        A[t / 4][2 * (t % 4) + h] = fk_h2f(r[t].a0 >> 16 * h & 0xffff); A[8 + t / 4][2 * (t % 4) + h] = fk_h2f(r[t].a1 >> 16 * h & 0xffff);
        Bm[2 * (t % 4) + h][t / 4] = fk_h2f(r[t].b >> 16 * h & 0xffff);
    }
    int l = fk::lane(), y = l / 4, x = 2 * (l % 4);
    auto dot = [&](int i, int j) { double s = 0; for (int k = 0; k < 8; k++) s += (double)A[i][k] * Bm[k][j]; return s; };
    c[0] = (float)(c[0] + dot(y, x)); c[1] = (float)(c[1] + dot(y, x + 1)); c[2] = (float)(c[2] + dot(y + 8, x)); c[3] = (float)(c[3] + dot(y + 8, x + 1));
}
// mma.m16n8k16 f16: as above with k = 16: A in four registers, B in two.
inline void fk_mma16816(float* c, const unsigned* a, const unsigned* b) {
    struct R4 { unsigned a0, a1, a2, a3; } va{a[0], a[1], a[2], a[3]}, ra[32]; fk_all(va, ra);
    struct R2 { unsigned b0, b1; } vb{b[0], b[1]}, rb[32]; fk_all(vb, rb);
    float A[16][16], Bm[16][8];
    for (int t = 0; t < 32; t++) for (int h = 0; h < 2; h++) {
        int y = t / 4, x = 2 * (t % 4) + h;
        A[y][x] = fk_h2f(ra[t].a0 >> 16 * h & 0xffff); A[y + 8][x] = fk_h2f(ra[t].a1 >> 16 * h & 0xffff);
        A[y][x + 8] = fk_h2f(ra[t].a2 >> 16 * h & 0xffff); A[y + 8][x + 8] = fk_h2f(ra[t].a3 >> 16 * h & 0xffff);
        Bm[x][y] = fk_h2f(rb[t].b0 >> 16 * h & 0xffff); Bm[x + 8][y] = fk_h2f(rb[t].b1 >> 16 * h & 0xffff);
    }
    int l = fk::lane(), y = l / 4, x = 2 * (l % 4);
    auto dot = [&](int i, int j) { double s = 0; for (int k = 0; k < 16; k++) s += (double)A[i][k] * Bm[k][j]; return s; };
    c[0] = (float)(c[0] + dot(y, x)); c[1] = (float)(c[1] + dot(y, x + 1)); c[2] = (float)(c[2] + dot(y + 8, x)); c[3] = (float)(c[3] + dot(y + 8, x + 1));
}
// mma.m8n8k16 s8 (sm_75): A 8x16, four bytes a lane at row l / 4; B 16x8, four bytes at column l / 4; C 8x8 s32, two a lane.
inline void fk_mma8816i(int* c, unsigned a, unsigned b) {
    struct R { unsigned a, b; } v{a, b}, r[32]; fk_all(v, r);
    int A[8][16], Bm[16][8];
    for (int t = 0; t < 32; t++) for (int h = 0; h < 4; h++) { A[t / 4][4 * (t % 4) + h] = (signed char)(r[t].a >> 8 * h); Bm[4 * (t % 4) + h][t / 4] = (signed char)(r[t].b >> 8 * h); }
    int l = fk::lane(), y = l / 4, x = 2 * (l % 4);
    for (int j = 0; j < 2; j++) for (int k = 0; k < 16; k++) c[j] += A[y][k] * Bm[k][x + j];
}
// mma.m16n8k16 and k32 s8 (sm_80+): a register holds four K steps of one row (A) or one column (B); the second half of K
// of the k32 form is in the next registers. C is 16x8 s32, two a lane in the upper and two in the lower eight rows.
template <int K> inline void fk_mma_s8(int* c, const unsigned* a, const unsigned* b) {
    struct Ra { unsigned r[K / 8]; } va, ra[32]; struct Rb { unsigned r[K / 16]; } vb, rb[32];
    for (int i = 0; i < K / 8; i++) va.r[i] = a[i];
    for (int i = 0; i < K / 16; i++) vb.r[i] = b[i];
    fk_all(va, ra); fk_all(vb, rb);
    int A[16][K], Bm[K][8];
    for (int t = 0; t < 32; t++) for (int s = 0; s < K / 16; s++) for (int h = 0; h < 4; h++) {
        int g = t / 4, k = 16 * s + 4 * (t % 4) + h;
        A[g][k] = (signed char)(ra[t].r[2 * s] >> 8 * h); A[g + 8][k] = (signed char)(ra[t].r[2 * s + 1] >> 8 * h);
        Bm[k][g] = (signed char)(rb[t].r[s] >> 8 * h);
    }
    int l = fk::lane(), y = l / 4, x = 2 * (l % 4);
    auto dot = [&](int i, int j) { int s = 0; for (int k = 0; k < K; k++) s += A[i][k] * Bm[k][j]; return s; };
    c[0] += dot(y, x); c[1] += dot(y, x + 1); c[2] += dot(y + 8, x); c[3] += dot(y + 8, x + 1);
}
inline void fk_cp_async(void* d, const void* s, int n, int size) { memset(d, 0, n); memcpy(d, s, size); }
inline void fk_missing(const char* what) { fprintf(stderr, "fakecuda: kernel uses '%s', which has no stand-in\n", what); abort(); }

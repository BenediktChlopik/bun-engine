// host_cuda.hpp - the CUDA words qsa_prompt_attn_f16.cuh uses, on the CPU: a block is 128 threads, a warp 32 of them.
// __syncthreads is a barrier of the block, __syncwarp and __shfl_xor_sync one of the warp, so a kernel that waits in the
// wrong place hangs or gives wrong numbers here too.  fp16 is the compiler's _Float16, rounded once per fused multiply-add.
#pragma once

#include <barrier>
#include <cmath>
#include <cstdint>
#include <math.h>
#include <cstring>

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__
#define __align__(n)
#define __launch_bounds__(...)

struct __half { _Float16 v; };
struct alignas(4) __half2 { _Float16 x, y; };
struct float2 { float x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct Idx { int x, y, z; };

inline thread_local Idx blockIdx{}, threadIdx{};

struct Block {
    std::barrier<> all{128};
    std::barrier<> warp[4]{std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32}};
    float swap[4][32];
};
inline Block* block = nullptr;

inline void __syncthreads() { block->all.arrive_and_wait(); }
inline void __syncwarp() { block->warp[threadIdx.x >> 5].arrive_and_wait(); }
inline float __shfl_xor_sync(uint32_t, float v, int o) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    block->swap[w][lane] = v;
    __syncwarp();
    const float r = block->swap[w][lane ^ o];
    __syncwarp();
    return r;
}

template <class T> T __ldg(const T* p) { return *p; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline float2 make_float2(float x, float y) { return {x, y}; }
inline __half __float2half_rn(float f) { return {(_Float16) f}; }
inline __half2 __floats2half2_rn(float a, float b) { return {(_Float16) a, (_Float16) b}; }
inline __half2 __float2half2_rn(float f) { return {(_Float16) f, (_Float16) f}; }
inline __half2 __half2half2(__half h) { return {h.v, h.v}; }
inline float __half2float(__half h) { return (float) h.v; }
inline float2 __half22float2(__half2 h) { return {(float) h.x, (float) h.y}; }
inline __half __ushort_as_half(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return h; }
inline uint16_t __half_as_ushort(__half h) { uint16_t u; std::memcpy(&u, &h, 2); return u; }
inline __half2 __hsub2(__half2 a, __half2 b) { return {(_Float16) (a.x - b.x), (_Float16) (a.y - b.y)}; }
// a*b + c rounded once: the product of two fp16 and its sum with a third are exact in FP64
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
    return {(_Float16) ((double) a.x * (double) b.x + (double) c.x), (_Float16) ((double) a.y * (double) b.y + (double) c.y)};
}

// bun-engine - GPU row-dot math shared by the CUDA kernels (src/cuda/cuda_backend.cu) and their CPU twin (tests).
//
// One warp (32 lanes) computes one output row for a chunk of tokens: lane l walks the row's elements l, l+32, l+64, ...
// (ascending), accumulates w[e] * act[e] in float, then the warp butterfly-reduces (xor 16, 8, 4, 2, 1). The CPU twin
// reproduces exactly that order, so twin and kernel agree to the last bit when the device uses plain float FMA/mul-add
// in the same order (nvcc contracts a*b+c into fma by default; the twin uses std::fma to match).
//
// Weight formats are the engine's own (tensor_types.hpp): F32, BF16, Q4_K, Q6_K (llama.cpp layouts). The dequantised
// value of element e of a row is computed on the fly; the weights never leave their GGUF encoding.
//
// NOT bit-identical to the host kernels (they quantise the activations to Q8_K / use other summation orders). A row
// computed here differs from the host's by ~1e-3 relative (activation quantisation noise); see docs/gpu-pool.md.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "bun_engine/iq3_tables.hpp"
#include "bun_engine/tensor_types.hpp"

#if defined(__CUDACC__)
#define TF_GPU_HD __host__ __device__ __forceinline__
#else
#define TF_GPU_HD inline
#endif

#if defined(__CUDACC__)
// device copies of the IQ3_XXS tables in constant memory (the host path reads iq3::kGrid / kSigns directly)
__constant__ uint32_t kIq3GridDev[256] = {
#include "bun_engine/iq3_grid_dev.inc"
};
__constant__ uint8_t kIq3SignsDev[128] = {
#include "bun_engine/iq3_signs_dev.inc"
};
#endif

namespace bun_engine::gpu {

TF_GPU_HD float half_bits_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // subnormal half -> normal float
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    union {
        uint32_t u;
        float f;
    } c{bits};
    return c.f;
}

TF_GPU_HD void scale_min_k4(int j, const uint8_t* q, int* d, int* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Dequantised element e (0 <= e < k) of one weight row (row = first byte of the row).
TF_GPU_HD float weight_at(GgmlType type, const uint8_t* row, int64_t e) {
    switch (type) {
        case GgmlType::F32: {
            union {
                uint32_t u;
                float f;
            } c;
            const uint8_t* p = row + 4 * e;
            c.u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
                  (static_cast<uint32_t>(p[3]) << 24);
            return c.f;
        }
        case GgmlType::BF16: {
            const uint8_t* p = row + 2 * e;
            union {
                uint32_t u;
                float f;
            } c;
            c.u = (static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)) << 16;
            return c.f;
        }
        case GgmlType::Q4_K: {
            const uint8_t* b = row + (e / 256) * 144;
            const int r = static_cast<int>(e % 256);
            const int j = r / 64, half = (r % 64) / 32, l = r % 32;
            const float d = half_bits_to_float(static_cast<uint16_t>(b[0] | (b[1] << 8)));
            const float dmin = half_bits_to_float(static_cast<uint16_t>(b[2] | (b[3] << 8)));
            int sc, mn;
            scale_min_k4(2 * j + half, b + 4, &sc, &mn);
            const uint8_t q = b[16 + 32 * j + l];
            const int v = half ? (q >> 4) : (q & 0xF);
            return (d * static_cast<float>(sc)) * static_cast<float>(v) - dmin * static_cast<float>(mn);
        }
        case GgmlType::Q6_K: {
            const uint8_t* b = row + (e / 256) * 210;
            const int r = static_cast<int>(e % 256);
            const int n = r / 128, rr = r % 128, quarter = rr / 32, l = rr % 32, is = l / 16;
            const uint8_t* ql = b + 64 * n;
            const uint8_t* qh = b + 128 + 32 * n;
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
            const float d = half_bits_to_float(static_cast<uint16_t>(b[208] | (b[209] << 8)));
            const int lo = (quarter & 1) ? ql[l + 32] : ql[l];
            const int nib = quarter < 2 ? (lo & 0xF) : (lo >> 4);
            const int q = (nib | (((qh[l] >> (2 * quarter)) & 3) << 4)) - 32;
            return (d * static_cast<float>(sc[is + 2 * quarter])) * static_cast<float>(q);
        }
        case GgmlType::IQ3_XXS: {
            const uint8_t* b = row + (e / 256) * 98;
            const int r = static_cast<int>(e % 256);
            const int ib32 = r / 32, l = (r % 32) / 8, half = (r % 8) / 4, j = r % 4;
            const uint8_t* qs = b + 2;
            const uint8_t* sas = qs + 64 + 4 * ib32;
            const uint32_t aux = static_cast<uint32_t>(sas[0]) | (static_cast<uint32_t>(sas[1]) << 8) | (static_cast<uint32_t>(sas[2]) << 16) |
                                 (static_cast<uint32_t>(sas[3]) << 24);
            const float d = half_bits_to_float(static_cast<uint16_t>(b[0] | (b[1] << 8)));
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const int gi = qs[8 * ib32 + 2 * l + half];
            const int sg = (aux >> (7 * l)) & 127;
#if defined(__CUDA_ARCH__)
            const uint32_t g = kIq3GridDev[gi];
            const uint8_t signs = kIq3SignsDev[sg];
#else
            const uint32_t g = iq3::kGrid[gi];
            const uint8_t signs = iq3::kSigns[sg];
#endif
            const float mag = static_cast<float>((g >> (8 * j)) & 0xFF);
            const bool neg = (signs & (1u << (half * 4 + j))) != 0;
            return db * mag * (neg ? -1.0f : 1.0f);
        }
        default:
            return 0.0f;
    }
}

TF_GPU_HD int64_t row_bytes(GgmlType type, int64_t k) {
    switch (type) {
        case GgmlType::F32: return 4 * k;
        case GgmlType::BF16: return 2 * k;
        case GgmlType::Q4_K: return (k / 256) * 144;
        case GgmlType::Q6_K: return (k / 256) * 210;
        case GgmlType::IQ3_XXS: return (k / 256) * 98;
        default: return 0;
    }
}

TF_GPU_HD bool supported(GgmlType t) {
    return t == GgmlType::F32 || t == GgmlType::BF16 || t == GgmlType::Q4_K || t == GgmlType::Q6_K || t == GgmlType::IQ3_XXS;
}

// One lane's partial sum for token `act` (k floats): elements lane, lane+32, ...
TF_GPU_HD float lane_partial(GgmlType type, const uint8_t* row, const float* act, int64_t k, int lane) {
    float acc = 0.0f;
    for (int64_t e = lane; e < k; e += 32) {
#if defined(__CUDACC__)
        acc = fmaf(weight_at(type, row, e), act[e], acc);
#else
        acc = std::fma(weight_at(type, row, e), act[e], acc);
#endif
    }
    return acc;
}

// Warp butterfly reduction order (xor 16, 8, 4, 2, 1) on a 32-entry array: the twin of __shfl_xor_sync.
inline float warp_reduce_twin(float* v) {
    for (int off = 16; off > 0; off >>= 1) {
        float t[32];
        for (int i = 0; i < 32; ++i) t[i] = v[i] + v[i ^ off];
        for (int i = 0; i < 32; ++i) v[i] = t[i];
    }
    return v[0];
}

// CPU twin of the kernel for rows [row_begin, row_end): out[t * ld_out + r] = dot(row r, act[t]).
// `weights` points at row 0 of the FULL matrix (the engine's weight_host).
inline void matmul_twin(GgmlType type, const uint8_t* weights, int64_t k, int64_t row_begin, int64_t row_end, const float* act,
                        int64_t ld_act, int64_t n, float* out, int64_t ld_out) {
    const int64_t rb = row_bytes(type, k);
    for (int64_t r = row_begin; r < row_end; ++r)
        for (int64_t t = 0; t < n; ++t) {
            float part[32];
            for (int l = 0; l < 32; ++l) part[l] = lane_partial(type, weights + r * rb, act + t * ld_act, k, l);
            out[t * ld_out + r] = warp_reduce_twin(part);
        }
}

}  // namespace bun_engine::gpu

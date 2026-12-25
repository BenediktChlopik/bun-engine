// GPU-pool tests that need neither a GPU nor the model: the kernels' math (via its CPU twin) against the host's own
// dequantisation, and the weighted shard arithmetic the GPU and the boards must agree on.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "bun_engine/fpga_packer.hpp"
#include "bun_engine/gpu_kernels.hpp"
#include "bun_engine/iq3_tables.hpp"
#include "bun_engine/kernels.hpp"

using namespace bun_engine;

static int g_fail = 0;
#define CHECK(c, msg)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::printf("[FAIL] %s  (%s:%d)\n", msg, __FILE__, __LINE__);     \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

// Verbatim logic of ggml's dequantize_row_iq3_xxs (llama.cpp @ 7a7142b, MIT): the reference the GPU kernel must equal.
static void ref_dequantize_row_iq3_xxs(const uint8_t* xb, float* y, int64_t k) {
    const int64_t nb = k / 256;
    uint32_t aux32;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t* blk = xb + i * 98;
        const float d = gpu::half_bits_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
        const uint8_t* qs = blk + 2;
        const uint8_t* scales_and_signs = qs + 256 / 4;
        for (int ib32 = 0; ib32 < 256 / 32; ++ib32) {
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = iq3::kSigns[(aux32 >> 7 * l) & 127];
                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3::kGrid + qs[2 * l + 0]);
                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(iq3::kGrid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * grid1[j] * (signs & iq3::kMask[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * grid2[j] * (signs & iq3::kMask[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

static uint16_t f32_to_half_bits(float f) {  // round-to-nearest-even, finite inputs only
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((u >> 23) & 0xFF) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return static_cast<uint16_t>(sign);
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7BFF);
    uint32_t h = (static_cast<uint32_t>(e) << 10) | (m >> 13);
    if ((m & 0x1FFFu) > 0x1000u || ((m & 0x1FFFu) == 0x1000u && (h & 1))) ++h;
    return static_cast<uint16_t>(sign | h);
}

int main() {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::uniform_int_distribution<int> B(0, 255);
    const int64_t K = 768;  // 3 super-blocks
    const int64_t ROWS = 7;
    const int NT = 3;
    std::vector<float> act(static_cast<size_t>(NT * K));
    for (float& v : act) v = U(rng);

    // ---- every format: element-wise dequant equals the host's, and the twin's dot is close to a double reference ----
    for (GgmlType type : {GgmlType::F32, GgmlType::BF16, GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::IQ3_XXS}) {
        const int64_t rb = gpu::row_bytes(type, K);
        std::vector<uint8_t> W(static_cast<size_t>(ROWS * rb));
        for (uint8_t& b : W) b = static_cast<uint8_t>(B(rng));
        if (type == GgmlType::F32 || type == GgmlType::BF16)  // finite, moderate values
            for (int64_t i = 0; i < ROWS * K; ++i) {
                const float v = U(rng);
                if (type == GgmlType::F32) std::memcpy(&W[static_cast<size_t>(i * 4)], &v, 4);
                else {
                    uint32_t u;
                    std::memcpy(&u, &v, 4);
                    const uint16_t h = static_cast<uint16_t>(u >> 16);
                    std::memcpy(&W[static_cast<size_t>(i * 2)], &h, 2);
                }
            }
        for (int64_t r = 0; r < ROWS; ++r)  // sane half scales (random bytes would give inf / nan)
            for (int64_t b = 0; b < K / 256; ++b) {
                uint8_t* blk = &W[static_cast<size_t>(r * rb + b * (type == GgmlType::Q4_K ? 144 : type == GgmlType::Q6_K ? 210 : 98))];
                if (type == GgmlType::Q4_K) {
                    const uint16_t d = f32_to_half_bits(0.01f * (1 + B(rng) % 5)), m = f32_to_half_bits(0.02f * (1 + B(rng) % 5));
                    std::memcpy(blk, &d, 2);
                    std::memcpy(blk + 2, &m, 2);
                } else if (type == GgmlType::Q6_K) {
                    const uint16_t d = f32_to_half_bits(0.005f * (1 + B(rng) % 5));
                    std::memcpy(blk + 208, &d, 2);
                } else if (type == GgmlType::IQ3_XXS) {
                    const uint16_t d = f32_to_half_bits(0.003f * (1 + B(rng) % 5));
                    std::memcpy(blk, &d, 2);
                }
            }
        if (type == GgmlType::Q4_K || type == GgmlType::Q6_K || type == GgmlType::IQ3_XXS) {
            std::vector<float> ref(static_cast<size_t>(K));
            bool same = true;
            for (int64_t r = 0; r < ROWS && same; ++r) {
                if (type == GgmlType::Q4_K) kern::dequant_row_q4_K(reinterpret_cast<const BlockQ4_K*>(&W[static_cast<size_t>(r * rb)]), ref.data(), K);
                else if (type == GgmlType::Q6_K) kern::dequant_row_q6_K(reinterpret_cast<const BlockQ6_K*>(&W[static_cast<size_t>(r * rb)]), ref.data(), K);
                else ref_dequantize_row_iq3_xxs(&W[static_cast<size_t>(r * rb)], ref.data(), K);
                for (int64_t e = 0; e < K; ++e)
                    if (gpu::weight_at(type, &W[static_cast<size_t>(r * rb)], e) != ref[static_cast<size_t>(e)]) {
                        same = false;
                        std::printf("  %s row %lld elem %lld: gpu %.9g host %.9g\n", ggml_type_name(type), static_cast<long long>(r),
                                    static_cast<long long>(e), gpu::weight_at(type, &W[static_cast<size_t>(r * rb)], e), ref[static_cast<size_t>(e)]);
                        break;
                    }
            }
            CHECK(same, "GPU dequantisation equals the host's bit for bit");
        }
        std::vector<float> out(static_cast<size_t>(NT * ROWS), -1.f);
        gpu::matmul_twin(type, W.data(), K, 2, ROWS, act.data(), K, NT, out.data(), ROWS);  // rows [2, 7) only
        double worst = 0;
        for (int64_t r = 2; r < ROWS; ++r)
            for (int t = 0; t < NT; ++t) {
                double ref = 0, mag = 0;
                for (int64_t e = 0; e < K; ++e) {
                    const double w = gpu::weight_at(type, &W[static_cast<size_t>(r * rb)], e);
                    ref += w * act[static_cast<size_t>(t * K + e)];
                    mag += std::fabs(w * act[static_cast<size_t>(t * K + e)]);
                }
                worst = std::max(worst, std::fabs(out[static_cast<size_t>(t * ROWS + r)] - ref) / (mag + 1e-30));
            }
        std::printf("  %-5s twin dot vs double reference: worst error %.2e of sum|w*a|\n", ggml_type_name(type), worst);
        CHECK(worst < 1e-5, "twin dot is within float accumulation error");
        CHECK(out[0] == -1.f && out[1] == -1.f, "rows outside [row_begin, row_end) are not touched");
        CHECK(gpu::supported(type) && gpu::row_bytes(type, K) == rb, "supported / row_bytes");
    }
    CHECK(!gpu::supported(GgmlType::Q8_0) && !gpu::supported(GgmlType::PTQ1_0), "other types are not claimed");
    CHECK(sizeof(BlockIQ3_XXS) == 98 && gpu::row_bytes(GgmlType::IQ3_XXS, 256) == 98 && ggml_type_block_size(GgmlType::IQ3_XXS) == 256, "IQ3_XXS geometry");
    {   // IQ3_XXS is GPU-only: the GPU shard owns every row, boards and host none
        fpga::PlanOptions o;
        o.shard_count = 3;
        o.expert_shards = 2;
        o.shard_weights = {1, 1, 5};
        for (int i = 0; i < 3; ++i) {
            o.shard_index = i;
            const fpga::ShardSplit s = fpga::shard_row_split("blk.1.ffn_up_shexp.weight", GgmlType::IQ3_XXS, 1000, false, o);
            CHECK(i < 2 ? (s.host_end == 1000 && s.dev_begin == 1000 && s.dev_end == 1000) : (s.host_end == 0 && s.dev_begin == 0 && s.dev_end == 1000),
                  "IQ3_XXS rows all on the GPU shard");
        }
        o.expert_shards = 0;
        bool threw = false;
        try { fpga::shard_row_split("x.weight", GgmlType::IQ3_XXS, 1000, false, o); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw, "IQ3_XXS without a GPU in the pool is rejected");
    }

    // ---- weighted shards ----
    for (int64_t g : {2, 12}) {
        for (std::vector<double> w : {std::vector<double>{1, 1, 1, 5}, {1, 5}, {1, 1, 1}, {1, 1, 1, 1, 1, 7.5}}) {
            for (int64_t units : {0, 1, 7, 100, 4096}) {
                const int64_t D = units * g;
                int64_t pos = 0;
                bool ok = true;
                for (int i = 0; i < static_cast<int>(w.size()); ++i) {
                    const fpga::ShardRange r = fpga::shard_rows_weighted(D, g, i, w);
                    ok = ok && r.offset == pos && r.rows >= 0 && r.rows % g == 0;
                    pos += r.rows;
                }
                CHECK(ok && pos == D, "weighted shards tile [0, D) in granules");
            }
            const int64_t D = 4096 * g;
            double tot = 0;
            for (double x : w) tot += x;
            const fpga::ShardRange last = fpga::shard_rows_weighted(D, g, static_cast<int>(w.size()) - 1, w);
            const double want = w.back() / tot;
            CHECK(std::fabs(static_cast<double>(last.rows) / static_cast<double>(D) - want) < 0.002, "last shard gets its weight share");
        }
    }
    // shard_row_split: the boards' and the GPU's view of one matrix tile [host_end, M) with no gap
    for (const char* nm : {"blk.3.attn_q.weight", "blk.5.ssm_out.weight"})
        for (GgmlType ty : {GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::BF16, GgmlType::F32}) {
            fpga::PlanOptions o;
            o.split = fpga::default_split_for_cards(6);
            o.shard_count = 3;
            o.shard_weights = {1, 1, 5};
            o.expert_shards = 2;
            int64_t pos = -1, he = -1;
            bool ok = true;
            for (int i = 0; i < 3; ++i) {
                o.shard_index = i;
                const fpga::ShardSplit s = fpga::shard_row_split(nm, ty, 4096 + 12, false, o);
                if (s.dev_end == s.dev_begin) continue;
                if (pos < 0) {
                    he = s.host_end;
                    ok = ok && s.dev_begin == he;
                } else {
                    ok = ok && s.host_end == he && s.dev_begin == pos;
                }
                pos = s.dev_end;
            }
            CHECK(ok && (pos < 0 || pos == 4096 + 12), "shard splits of the pool are consecutive and end at M");
        }
    {   // GPU alone: one shard that is the GPU; it takes `share` of the rows of the big classes, none of the tiny ones
        fpga::PlanOptions o;
        o.split = fpga::default_split_for_gpu_only(0.8);
        o.shard_count = 1;
        o.gpu_shard = 0;
        const fpga::ShardSplit big = fpga::shard_row_split("blk.3.attn_q.weight", GgmlType::Q4_K, 8192, false, o);
        CHECK(big.host_end + (big.dev_end - big.dev_begin) == 8192 && big.dev_begin == big.host_end && std::fabs((8192.0 - big.host_end) / 8192.0 - 0.8) < 0.01,
              "GPU-only: the GPU takes ~80 % of a big matrix");
        const fpga::ShardSplit tiny = fpga::shard_row_split("blk.3.ffn_gate_inp.weight", GgmlType::F32, 256, false, o);
        CHECK(tiny.dev_end == tiny.dev_begin, "GPU-only: tiny F32 matrices stay on the host");
        const fpga::ShardSplit iq = fpga::shard_row_split("blk.3.x.weight", GgmlType::IQ3_XXS, 1000, false, o);
        CHECK(iq.host_end == 0 && iq.dev_end == 1000, "GPU-only: IQ3_XXS rows are all on the GPU");
    }
    {
        const fpga::SplitConfig sp = fpga::default_split_for_gpu_pool(3, 5.0);
        CHECK(sp[fpga::SplitClass::Q4K] > 0.96 && sp[fpga::SplitClass::LmHead] > 0.96 && sp[fpga::SplitClass::F32] == 0.5,
              "GPU-pool split leaves the host a sliver of the big classes and keeps the small ones");
    }
    std::printf(g_fail ? "[FAIL] %d check(s) failed\n" : "[PASS] gpu pool\n", g_fail);
    return g_fail ? 1 : 0;
}

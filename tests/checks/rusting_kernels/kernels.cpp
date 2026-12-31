// The kernels of our RustingStrata patches on the CPU (shim.h stands in for CUDA): 06 int8 for an RTX 20, 07 and 08 choosing and combining
// experts, 09 the cache for a window in RAM, 54 gate, up and SwiGLU of an expert at once,
// 56 rows read together, 57 and 58 fewer starts for the streams. all.h is kernels.cu, prepared by ../rusting_kernels_check.py. Built twice: as an RTX 20
// (m8n8k16 tensor cores, emulated below from NVIDIA's description of "mma") and, with -DDP4A, as a GTX 16 (__dp4a). A third build, with
// -DSTRATA_ROUTE_TOP=2, is the one of STRATA_ROUTE_NEAR=F,2.
#include "shim.h"
#include <algorithm>
#include <random>
#include <set>
#include <string>
#define __CUDA_ARCH__ 750
#define STRATA_HIP 0
#ifdef DP4A
#define MMA_FMA 1
#else
#define STRATA_TURING_I8 1
#endif
#define KV_MODE 0
#define K_MODE 0
#define V_MODE 0
#define TQ_KBITS 4
#define TQ_VBITS 4
#define GEMM_TC 0
#define GEMM_BM 128
#define GEMM_BK 64
#define GEMM_MIN_BLOCKS 1
#define GEMV_LOADW 0
#define LLAMA_Q8 0
#define FA_BQ 64
#define FA_BK 32
#define STRATA_COMBINE_SCALE 1
#define STRATA_ROUTE_NEAR 1
#ifndef STRATA_ROUTE_TOP
#define STRATA_ROUTE_TOP 0  // -DSTRATA_ROUTE_TOP=2: the build of STRATA_ROUTE_NEAR=F,2
#endif
#define STRATA_KV_BLOCK_CACHE 1
#define STRATA_MOE_SWIGLU 1
inline void emu_no_asm() {}
// mma.sync.m8n8k16 s8: lane l gives A row l / 4, B column l / 4, depth 4 (l % 4) .. + 3, and gets D[l / 4][2 (l % 4) .. + 1] (PTX ISA, "mma").
inline void emu_mma8816(int* d, unsigned a, unsigned b, int s0, int s1) {
    int l = threadIdx.x & 31; put_(((uint64_t)a << 32) | b);
    unsigned A[32], B[32]; for (int i = 0; i < 32; i++) { uint64_t v = got_<uint64_t>(i); A[i] = v >> 32; B[i] = (unsigned)v; }
    int r[2] = {s0, s1};
    for (int e = 0; e < 2; e++) for (int k = 0; k < 4; k++) r[e] = __dp4a(A[l / 4 * 4 + k], B[(2 * (l % 4) + e) * 4 + k], r[e]);
    d[0] = r[0]; d[1] = r[1]; yield_(2);
}
inline float my_expf(float x) { return expf(x); }
#define __expf my_expf
#include "all.h"

int bad = 0;
#define CHECK(c, ...) do { if (!(c)) { bad++; printf("FAIL %s:%d %s ", __FILE__, __LINE__, #c); printf(__VA_ARGS__); puts(""); if (bad > 10) exit(1); } } while (0)
std::mt19937 rng(7);
float U() { return rng() / 4294967296.0f; }

void routes() {
    const int n = 256, k = 8, T = 3, nh = 64, h_off = 32 + 3 * k * 17, words = h_off + 2 * 17 * nh + 17;
    int runs = 0;
    for (int round = 0; round < 40; round++) for (int sig = 0; sig < 2; sig++) {
        std::vector<float> p(n * T), h(nh * T); for (auto& v : p) v = 6 * U() - 3; for (auto& v : h) v = U();
        if (round % 5 == 0) for (int i = 0; i < n * T; i += 3) p[i] = 1.0f;  // ties
        std::vector<int> table(n); float part = round % 4 == 3 ? 0.015f : round % 4 == 2 ? 1.0f : 0.25f;
        int next = 0; for (auto& s : table) s = U() < part ? next++ : -1;
        int step[2] = {5, 42};
        struct Out { std::vector<int> ids, slots, hid, pid; std::vector<float> w, wh; std::vector<unsigned> mb; };
        auto run = [&](float near, bool mail) {
            Out o; o.ids.assign(k * T, -7); o.slots = o.hid = o.ids; o.pid.assign(k, -7); o.w.assign(k * T, -7); o.wh = o.w; o.mb.assign(words, 0);
            unsigned* mb = mail ? o.mb.data() : nullptr;
            launch(1, 1, 256, [&] {
                if (near == 0) moe_route(p.data(), n, k, 0.5f, table.data(), o.ids.data(), o.w.data(), o.slots.data(), o.wh.data(), h.data(), mb, nh, h_off, step, T, o.pid.data(), sig, o.hid.data(), mail ? 2 : 0);
                else moe_route_near(near, p.data(), n, k, 0.5f, table.data(), o.ids.data(), o.w.data(), o.slots.data(), o.wh.data(), h.data(), mb, nh, h_off, step, T, o.pid.data(), sig, o.hid.data(), mail ? 2 : 0);
            });
            return o;
        };
        for (bool mail : {false, true}) {
            Out a = run(0, mail), b = run(1.0f, mail);
            CHECK(a.ids == b.ids && a.slots == b.slots && a.hid == b.hid && a.pid == b.pid && a.mb == b.mb && !memcmp(a.w.data(), b.w.data(), 4 * k * T) && !memcmp(a.wh.data(), b.wh.data(), 4 * k * T),
                  "near 1 is moe_route, round %d sig %d mail %d", round, sig, mail);
        }
        for (float near : {2.0f, 1e2f, -1.0f}) {
            Out o = run(near, near > 0);
            for (int t = 0; t < T; t++) {
                std::vector<double> pr(n); double s = 0, m = -1e9;
                for (int i = 0; i < n; i++) m = max(m, (double)p[t * n + i]);
                for (int i = 0; i < n; i++) { pr[i] = sig ? 1 / (1 + exp(-(double)p[t * n + i])) : exp(p[t * n + i] - m); s += pr[i]; }
                std::vector<int> want; for (int i = 0; i < n; i++) if (near > 0 || table[i] >= 0) want.push_back(i);
                // STRATA_ROUTE_TOP: the strongest experts count as on the card where the card is preferred
                std::vector<int> strong(n); for (int i = 0; i < n; i++) strong[i] = i;
                std::stable_sort(strong.begin(), strong.end(), [&](int a, int b) { return pr[a] > pr[b] * (1 + 1e-6); });
                std::vector<char> top(n); for (int j = 0; j < STRATA_ROUTE_TOP; j++) top[strong[j]] = near > 0;
                auto score = [&](int i) { return pr[i] * (near > 0 && (table[i] >= 0 || top[i]) ? near : 1); };
                std::stable_sort(want.begin(), want.end(), [&](int a, int b) { return score(a) > score(b) * (1 + 1e-6); });
                if ((int)want.size() > k) want.resize(k);
                double sum = 0; for (int i : want) sum += pr[i];
                sum = max(sum, 6.103515625e-5 * (sig ? 1 : s));  // the kernels divide by no less, moe_route as well
                for (int j = 0; j < k; j++) {
                    int at = t * k + j; bool there = j < (int)want.size();
                    CHECK(o.slots[at] == (there ? table[want[j]] : -1), "slot near %g t %d j %d: %d", near, t, j, o.slots[at]);
                    if (round % 5) CHECK(o.ids[at] == (there ? want[j] : 0), "id near %g: %d", near, o.ids[at]);
                    CHECK(fabs(o.w[at] - (there ? 0.5 * pr[want[j]] / sum : 0)) < 1e-4, "weight near %g: %g", near, o.w[at]);
                    CHECK(o.wh[at] == (o.slots[at] >= 0 || o.hid[at] >= 0 ? o.w[at] : 0), "wh");
                    if (near < 0) CHECK(o.slots[at] >= 0 || o.w[at] == 0, "a draft without the card");
                    runs++;
                }
                if (near > 0 && round % 5) for (int j = 0; j < STRATA_ROUTE_TOP; j++)
                    CHECK(std::count(o.ids.begin() + t * k, o.ids.begin() + (t + 1) * k, strong[j]) == 1, "near %g: the model's choice %d is left out", near, j);
            }
        }
    }
    printf("routes: %d places checked\n", runs);
}

void combine() {
    const int n = 512, k = 8, T = 3, y_off = 100;
    for (int round = 0; round < 20; round++) {
        std::vector<float> x(n * T), ye(n * T * k), w(k * T), old; for (auto& v : x) v = U(); for (auto& v : ye) v = U() - .5f; for (auto& v : w) v = U();
        std::vector<unsigned> mb(y_off + 17 * n + 17); std::vector<int> slots(k * T, 1); int step[2] = {0, 9}; mb[16] = 9;
        for (int i = 0; i < 17 * n; i++) mb[y_off + i] = __float_as_uint(U());
        float fix[3] = {1.25f, 0.0f, 1.5f}; for (int t = 0; t < T; t++) mb[y_off + 17 * n + t] = __float_as_uint(fix[t]);
        slots[3] = -1; w[3] = 0; slots[k + 1] = -1; w[k + 1] = 0;  // tokens 0 and 1 have a miss, token 2 has none
        old = x;
        launch(n / 256, T, 256, [&] { moe_combine(x.data(), ye.data(), w.data(), k, nullptr, nullptr, mb.data(), y_off, step, slots.data(), n); });
        for (int t = 0; t < T; t++) for (int i = 0; i < n; i++) {
            float y = 0; for (int j = 0; j < k; j++) if (w[t * k + j] != 0) y += w[t * k + j] * ye[((size_t)t * k + j) * n + i];
            if (t < 2) y += __uint_as_float(mb[y_off + t * n + i]);
            if (t == 0) y *= 1.25f;
            CHECK(fabsf(x[t * n + i] - (old[t * n + i] + y)) < 1e-6f, "combine t %d i %d", t, i);
        }
    }
    puts("combine: scale only where a token has one");
}

void cache(int kw, int vw, int top, int each, int rows, int steps) {
    const int ctx = 4 * 3000, nl = 2, bypass = rows * (top + 2), sst = 1 + 4 * top + 4;
    std::vector<u16> kc(ctx * kw + 8), vc(ctx * vw + 8), k((size_t)(nl * each + bypass) * 4 * kw + 8, 0xdead), v((size_t)(nl * each + bypass) * 4 * vw + 8, 0xdead);
    auto al = [](std::vector<u16>& b) { return (u16*)(((size_t)b.data() + 15) & ~(size_t)15); };
    u16 *K = al(kc), *V = al(vc), *k2 = al(k), *v2 = al(v);
    auto write = [&](int pos) { for (int i = 0; i < kw; i++) K[(size_t)pos * kw + i] = rng(); for (int i = 0; i < vw; i++) V[(size_t)pos * vw + i] = rng(); };
    int pos = 4 * (top + 1) + 3; for (int i = 0; i < pos; i++) write(i);
    std::vector<int> tag(nl * each), used(nl * each), hand(nl * each / 32), meta(nl * 4), sel(rows * sst), out(rows * sst), mb(bypass), ms(bypass); std::vector<unsigned> pin(nl * each);
    auto reset = [&] { for (int l = 0; l < nl; l++) launch((each + 255) / 256, 1, 256, [&] { hk_reset(&tag[l * each], &pin[l * each], &used[l * each], &hand[l * each / 32], &meta[l * 4], each, each / 32); }); };
    reset();
    std::vector<std::vector<int>> hot(nl); long asked = 0, copied = 0, most = 0; int seen = 0;
    for (int s = 0; s < steps && pos + rows < ctx; s++) {
        int nt = 1 + rng() % rows, start = pos;
        if (s % 97 == 96) { start = pos = 4 * (top + 1) + 3 + rng() % (pos - 4 * (top + 1) - 3 + 1); }  // another chat from here on
        if (pos < seen) { reset(); for (int i = pos; i < pos + 40 && i < ctx; i++) write(i); }
        seen = pos;
        for (int t = 0; t < nt; t++) write(pos + t);
        int step[2] = {start, 1};
        for (int l = 0; l < nl; l++) {
            for (int t = 0; t < nt; t++) {  // neighbours pick mostly the same blocks
                int nb = (start + t + 1) / 4; std::set<int> pick; auto& hs = hot[l];
                for (int b : hs) if (b < nb && (int)pick.size() < top && U() < 0.85f) pick.insert(b);
                while ((int)pick.size() < top) pick.insert(rng() % nb);
                hs.assign(pick.begin(), pick.end()); std::shuffle(hs.begin(), hs.end(), rng);
                int* o = &sel[t * sst]; int c = 0; for (int b : pick) for (int m = 0; m < 4; m++) o[1 + c++] = 4 * b + m;
                for (int p = 4 * nb; p <= start + t; p++) o[1 + c++] = p;
                o[0] = c;
            }
            launch(1, 1, 32, [&] { hk_probe(sel.data(), out.data(), &tag[l * each], &pin[l * each], &used[l * each], &hand[l * each / 32], &meta[l * 4], mb.data(), ms.data(), step, nt, sst, each, each / 32, l * each, nl * each, bypass); });
            launch(4, 1, 256, [&] { hk_fill(K, V, k2, v2, mb.data(), ms.data(), &meta[l * 4], step, nt, kw, vw); });
            std::set<int> blocks;
            { std::set<int> w; for (int m = 0; m < meta[l * 4 + 1]; m++) if (!w.insert(ms[m]).second) { printf("step %d layer %d: slot %d written twice, block %d\n", s, l, ms[m], mb[m]);
                for (int q = 0; q < meta[l * 4 + 1]; q++) if (ms[q] == ms[m]) printf("  miss %d block %d\n", q, mb[q]); } }
            for (int t = 0; t < nt; t++) {
                CHECK(out[t * sst] == sel[t * sst], "count");
                for (int i = 1; i <= sel[t * sst]; i++) {
                    int c = sel[t * sst + i], at = out[t * sst + i]; blocks.insert(c / 4);
                    CHECK(!memcmp(K + (size_t)c * kw, k2 + (size_t)at * kw, 2 * kw) && !memcmp(V + (size_t)c * vw, v2 + (size_t)at * vw, 2 * vw), "step %d layer %d row %d cell %d at %d", s, l, t, c, at);
                }
            }
            asked += blocks.size(); copied += meta[l * 4 + 1]; most = max(most, (long)meta[l * 4 + 2]);
        }
        pos = start + 1 + rng() % nt;  // the rest was rejected
    }
    printf("window cache (%d + %d words, %d picked, %d slots a layer): every cell right; %.0f %% of the blocks were there, bypass at most %ld of %d\n", kw, vw, top, each, 100.0 * (asked - copied) / asked, most, bypass);
}


// The prompt's matrix products of five weight types, written to a file: both builds must give the same bits.
void products(const char* path) {
    rng.seed(3); auto U = [&] { return rng() / 4294967296.0f; };
    FILE* out = fopen(path, "wb");
    const int cols = 512, rows = 128;
    auto one = [&](const char* name, int sbb, auto kernel, auto small, int nd) {
        size_t rb = ROWB(cols, sbb);
        std::vector<u8> w(rb * rows + 64); u8* W = (u8*)(((size_t)w.data() + 15) & ~(size_t)15);
        for (size_t i = 0; i < rb * rows; i++) W[i] = rng();
        // a half-float scale of usual size at the head of each super-block
        for (size_t b = 0; b < rb * rows; b += sbb) { u16 d = _cvtss_sh(0.01f + 0.02f * U(), 0); memcpy(W + b, &d, 2); }
        std::vector<float> x(nd * cols), y(nd * rows, 0.0f), y2 = y; for (auto& v : x) v = 2 * U() - 1;
        std::vector<u8> q((size_t)nd * Q8_ROW(cols) + 64); u8* Q = (u8*)(((size_t)q.data() + 15) & ~(size_t)15);
        launch(nd, 1, 128, [&] { quant_q8(x.data(), cols, Q, cols); });
        launch((rows + 63) / 64, (nd + 127) / 128, 256, [&] { kernel(nullptr, W, nd, Q, nullptr, y.data(), rows, rows, cols / 64, 0, 1.0f); });
        launch((rows + 63) / 64, (nd + 31) / 32, 256, [&] { small(nullptr, W, nd, Q, nullptr, y2.data(), rows, rows, cols / 64, 0, 1.0f); });
        CHECK(!memcmp(y.data(), y2.data(), 4 * y.size()), "%s, %d positions: wide and small tiles differ", name, nd);
        fwrite(y.data(), 4, y.size(), out); fwrite(y2.data(), 4, y2.size(), out);
    };
    for (int nd : {5, 32, 129}) {
        one("IQ3_XXS", 98, gemmi_iq3_xxs, gemmis_iq3_xxs, nd);
        one("IQ3_S", 110, gemmi_iq3_s, gemmis_iq3_s, nd);
        one("IQ2_XS", 74, gemmi_iq2_xs, gemmis_iq2_xs, nd);
        one("Q4_K", 144, gemmi_q4_k, gemmis_q4_k, nd);
        one("Q8_0", 272, gemmi_q8_0, gemmis_q8_0, nd);
    }
    fclose(out);
}

// 54: moe_guq_* against moe_gemv_* of gate and of up, then swiglu_q: the same bytes for every slot that has an expert, the others untouched
void expert_swiglu() {
    const int rows = 64, cols = 512, k = 4, nt = 2, kt = k * nt, experts = 5;
    auto one = [&](const char* name, int sbb, auto gemv, auto fused) {
        const size_t mat = (size_t)rows * (cols / 256) * sbb, stride = 2 * mat;  // an expert: gate, then up
        std::vector<u8> w(stride * experts);
        for (auto& b : w) b = rng();
        for (size_t i = 0; i < w.size(); i += sbb) { u16 d = _cvtss_sh(0.001f + 0.01f * U(), 0); memcpy(&w[i], &d, 2); }
        std::vector<signed char> xq(nt * cols + nt * cols / 8);
        for (int i = 0; i < nt * cols; i++) xq[i] = (int)(rng() % 255) - 127;
        for (int i = 0; i < nt * cols / 32; i++) ((float*)(xq.data() + nt * cols))[i] = i % 7 ? 0.02f * U() : 0.0f;
        int ids[kt] = {3, -1, 0, 4, 1, 1, -1, 2};
        std::vector<float> g(kt * rows, 0.0f), u(kt * rows, 0.0f);
        std::vector<signed char> a(kt * rows * 9 / 8, 77), b(a);
        for (unsigned block : {128u, 256u, 512u}) {
            const unsigned nw = block / 32, blocks = (rows + 2 * nw - 1) / (2 * nw);
            launch(blocks, kt, block, [&] { gemv(w.data(), ids, stride, nullptr, 0, k, g.data(), rows, cols, 2, 0, 0, xq.data()); });
            launch(blocks, kt, block, [&] { gemv(w.data() + mat, ids, stride, nullptr, 0, k, u.data(), rows, cols, 2, 0, 0, xq.data()); });
            launch((rows + 255) / 256, kt, 32, [&] { swiglu_q(g.data(), u.data(), rows, a.data()); });
            launch(rows / 32, kt, block, [&] { fused(w.data(), ids, stride, k, rows, cols, mat, xq.data(), b.data()); });
            const float *da = (const float*)(a.data() + kt * rows), *db = (const float*)(b.data() + kt * rows);
            int used = 0;
            for (int s = 0; s < kt; s++) {
                if (ids[s] < 0) { for (int i = 0; i < rows; i++) CHECK(b[s * rows + i] == 77, "%s slot %d without an expert was written", name, s); continue; }
                CHECK(!memcmp(&a[s * rows], &b[s * rows], rows) && !memcmp(da + s * rows / 32, db + s * rows / 32, rows / 8), "%s slot %d, blocks of %u", name, s, block);
                for (int i = 0; i < rows; i++) used += b[s * rows + i] != 0;
            }
            CHECK(used > rows, "%s: only zeros were compared", name);
        }
    };
    one("IQ2_XXS", 66, moe_gemv_iq2_xxs, moe_guq_iq2_xxs); one("IQ2_XS", 74, moe_gemv_iq2_xs, moe_guq_iq2_xs); one("IQ2_S", 82, moe_gemv_iq2_s, moe_guq_iq2_s);
    one("IQ3_XXS", 98, moe_gemv_iq3_xxs, moe_guq_iq3_xxs); one("IQ3_S", 110, moe_gemv_iq3_s, moe_guq_iq3_s); one("IQ4_XS", 136, moe_gemv_iq4_xs, moe_guq_iq4_xs);
}

#ifdef STRATA_HC_FUSE
#define ACT0 , 0.0f
#else
#define ACT0
#endif
// 56: gemv_* and gemvn_* of the types outside the experts, written to a file: every STRATA_ROWS_DENSE must give the same bits
void dense_rows(const char* path) {
    rng.seed(5);
    FILE* out = fopen(path, "wb");
    const int cols = 512, rows = 64;
    auto one = [&](int sbb, int per, auto gemv, auto gemvn) {  // per: values a block of sbb bytes holds
        size_t rb = (size_t)cols / per * sbb; const size_t RB = ROWB(cols, (256 / per * sbb));
        CHECK(rb == RB, "row bytes %zu %zu", rb, RB);
        std::vector<u8> w(rb * rows + 64); u8* W = (u8*)(((size_t)w.data() + 15) & ~(size_t)15);
        for (size_t i = 0; i < rb * rows; i++) W[i] = rng();
        for (size_t b = 0; b < rb * rows; b += 2) { u16 h; memcpy(&h, W + b, 2); h &= 0xBBFF; memcpy(W + b, &h, 2); }  // whatever is read as a half: finite
        std::vector<float> x(4 * cols), y(4 * rows * 2, 0.0f); for (auto& v : x) v = 2 * U() - 1;
        for (unsigned block : {128u, 256u}) for (int rpw : {1, 2, 4}) {
            unsigned grid = (rows + block / 32 * rpw - 1) / (block / 32 * rpw);
            launch(grid, 1, block, [&] { gemv(W, x.data(), y.data(), rows, cols, rpw, nullptr, 0, 0, 0, 1.0f, 1.0f ACT0); });
            fwrite(y.data(), 4, rows, out);
            for (int nt = 1; nt <= 4; nt++) {
                launch(grid, 1, block, [&] { gemvn(W, x.data(), cols, y.data(), rows, rows, cols, rpw, nt, nullptr, 0, 0, 0, 1.0f, 1.0f, 0 ACT0); });
                fwrite(y.data(), 4, nt * rows, out);
            }
        }
        float most = 0; for (int i = 0; i < 4 * rows; i++) most = max(most, fabsf(y[i]));
        CHECK(most > 0 && most == most, "nothing was computed");
    };
    one(272, 256, gemv_q8_0, gemvn_q8_0); one(144, 256, gemv_q4_k, gemvn_q4_k); one(210, 256, gemv_q6_k, gemvn_q6_k);
    one(74, 256, gemv_iq2_xs, gemvn_iq2_xs); one(66, 256, gemv_iq2_xxs, gemvn_iq2_xxs); one(136, 256, gemv_iq4_xs, gemvn_iq4_xs);
    fclose(out);
}

#if STRATA_PF_HC
// 57: hc_write_norm_q8 against hc_write, rms_norm_streams and quant_q8 one after the other
void prompt_streams() {
    const int n = 512, hc = 4, nt = 3, cols = hc * n;
    std::vector<float> r(nt * cols), out(nt * n), inj(nt * hc), w(cols);
    for (auto& v : r) v = 4 * U() - 2; for (auto& v : out) v = 2 * U() - 1; for (auto& v : inj) v = 8 * U() - 4; for (auto& v : w) v = U();
    for (int i = 0; i < 32; i++) r[n + 64 + i] = 0, out[64 + i] = 0;
    for (int clear = 0; clear < 2; clear++) for (int write = 0; write < 2; write++) {
        std::vector<float> r1 = r, r2 = r, o1 = out, o2 = out, x1(nt * cols), x2(nt * cols);
        std::vector<u8> q((size_t)2 * nt * Q8_ROW(cols) + 32, 0); u8 *q1 = (u8*)(((size_t)q.data() + 15) & ~(size_t)15), *q2 = q1 + nt * Q8_ROW(cols);
        unsigned cnt[nt] = {};
        if (write) launch((n + 255) / 256, nt, 256, [&] { hc_write(r1.data(), o1.data(), inj.data(), n, hc, clear); });
        launch(nt * hc, 1, 512, [&] { rms_norm(r1.data(), n, w.data(), x1.data(), n, n, 1e-6f, nullptr, nullptr, hc); });
        launch(nt, 1, 256, [&] { quant_q8(x1.data(), cols, q1, cols); });
        launch(hc, nt, 512, [&] { hc_write_norm_q8(r2.data(), write ? o2.data() : nullptr, inj.data(), w.data(), x2.data(), n, hc, clear, 1e-6f, cnt, q2); });
        CHECK(r1 == r2 && o1 == o2, "streams or output, clear %d write %d", clear, write);
        CHECK(!memcmp(x1.data(), x2.data(), 4 * x1.size()), "norm, write %d", write);
        CHECK(!memcmp(q1, q2, nt * Q8_ROW(cols)), "int8 rows, write %d", write);
        for (unsigned c : cnt) CHECK(c == 0, "a ticket stayed");
    }
}
#endif

#if STRATA_HC_BF16
// 58: hc_up_mix_bf16 against gemvn_bf16 and hc_mix_q, and the silu in the store of gemvn_bf16 against hc_silu
void streams_bf16() {
    const int n = 256, hc = 4, rank = 256, nt = 3;
    auto weights = [&](size_t count) { std::vector<u16> w(count); for (auto& v : w) { float f = 0.4f * U() - 0.2f; unsigned u = __float_as_uint(f); v = u >> 16; } return w; };
    std::vector<u16> up = weights((size_t)hc * n * rank), down = weights((size_t)hc * n * (rank + hc));
    std::vector<float> lo(nt * rank), xn(nt * hc * n), g(nt * hc * n), h1(nt * n), h2(nt * n);
    for (auto& v : lo) v = 2 * U() - 1; for (auto& v : xn) v = 2 * U() - 1;
    std::vector<signed char> q1(nt * n * 9 / 8), q2(q1);
    launch(hc * n / 8, 1, 256, [&] { gemvn_bf16((u8*)up.data(), lo.data(), rank, g.data(), hc * n, hc * n, rank, 1, nt, nullptr, 0, 0, 0, 1.0f, 1.0f, 0, 0.0f); });
    launch((n + 255) / 256, nt, 32, [&] { hc_mix_q(xn.data(), g.data(), h1.data(), n, hc, q1.data(), nt); });
    for (unsigned block : {128u, 256u}) {
        launch(n / 32, nt, block, [&] { hc_up_mix_bf16((u8*)up.data(), lo.data(), rank, 1.0f, xn.data(), h2.data(), n, hc, q2.data(), nt); });
        CHECK(h1 == h2 && q1 == q2, "up and mix, blocks of %u", block);
    }
    for (int t = 1; t <= nt; t++) {  // down (rank rows), then inject (hc rows), as Gpu::gemvq2_silu launches them
        std::vector<float> a(nt * rank), b(nt * hc), a2(a), b2(b);
        auto run = [&](float* y, float* z, float hsc) {
            launch((rank + 7) / 8, 1, 256, [&] { blockIdx.z = 0; gemvn_bf16((u8*)down.data(), xn.data(), hc * n, y, rank, rank, hc * n, 1, t, nullptr, 0, 0, 0, 1.0f, 1.0f, 0, hsc); });
            launch((rank + 7) / 8, 1, 256, [&] { blockIdx.z = 1; gemvn_bf16((u8*)down.data(), xn.data(), hc * n, y, rank, rank, hc * n, 1, t, nullptr, (long long)rank * hc * n * 2, (char*)z - (char*)y, hc, 1.0f, 1.0f, 0, hsc); });
        };
        run(a.data(), b.data(), 0.0f);
        launch((t * rank + 255) / 256, 1, 256, [&] { hc_silu(a.data(), 0.25f, t * rank); });
        run(a2.data(), b2.data(), 0.25f);
        CHECK(a == a2 && b == b2, "silu in the store, %d tokens", t);
    }
}
#endif

#if STRATA_QSA_INDEX_FUSE
// 61: qsa_prep against qsa_pool, rms_norm and rope_neox one after the other
void window_prep() {
    const int heads = QSA_H, d = QSA_D, n_rot = 64;
    std::vector<float> w(d), qw(d); for (auto& v : w) v = 2 * U() - 1; for (auto& v : qw) v = 2 * U() - 1;
    for (int t : {1, 2, 3, 4, 5, 8}) for (int p0 : {0, 1, 2, 3, 31, 250}) for (int off : {0, 128}) {
        std::vector<float> ik(t * d), q(t * heads * d), ring(32 * d), pool(((p0 + t) / 4 + 2) * d, 0.0f), out(q.size(), 0.0f);
        for (auto* v : {&ik, &q, &ring}) for (auto& x : *v) x = 4 * U() - 2;
        std::vector<float> ring2 = ring, pool2 = pool, out2 = out, q1 = q;
        int step[2] = {p0, 0}, rope[2] = {p0 + off, 0};
        launch(t / 4 + 1, 1, 128, [&] { qsa_pool(ik.data(), ring.data(), pool.data(), w.data(), step, t, n_rot, 10000.0f, 1e-6f, off); });
        launch(t * heads, 1, 512, [&] { rms_norm(q1.data(), d, qw.data(), out.data(), d, d, 1e-6f, nullptr, nullptr, 1); });
        launch(t, 1, n_rot / 2, [&] { rope_neox(out.data(), d, heads, n_rot, rope, 10000.0f, 0, n_rot / 2, 0, 0, 0, 0, 0); });
        launch(t / 4 + 1 + t, 1, 128, [&] { qsa_prep(ik.data(), ring2.data(), pool2.data(), w.data(), step, t, n_rot, 10000.0f, 1e-6f, off, q.data(), qw.data(), out2.data(), rope); });
        CHECK(ring == ring2 && !memcmp(pool.data(), pool2.data(), 4 * pool.size()), "pooled keys, t %d p0 %d off %d", t, p0, off);
        CHECK(!memcmp(out.data(), out2.data(), 4 * out.size()), "queries, t %d p0 %d off %d", t, p0, off);
    }
}
#endif

int main(int argc, char** argv) {
    dense_rows((std::string(argv[1]) + ".rows").c_str());
#if STRATA_PF_HC
    prompt_streams();
#endif
#if STRATA_HC_BF16
    streams_bf16();
#endif
#if STRATA_QSA_INDEX_FUSE
    window_prep();
#endif
#if STRATA_ROWS_DENSE
    printf(bad ? "%d FAILED\n" : "all right\n", bad);
    return bad != 0;
#endif
    products(argv[1]);
    expert_swiglu();
#ifndef DP4A
    routes(); combine();
    cache(4 * 136 / 2, 4 * 136 / 2, 64, 256, 3, 900);   // q8, 4 heads of 128
    cache(4 * 36, 4 * 36, 64, 96, 5, 500);              // q4, less room than a token picks
    cache(4 * 36, 4 * 68, 32, 32, 4, 700);              // q4 K, q8 V, one set
    cache(3 * 11, 3 * 11, 48, 128, 2, 500);             // rows of an odd length
    cache(512, 512, 64, 256, 1, 300);                   // f16
#endif
    printf(bad ? "%d FAILED\n" : "all right\n", bad);
    return bad != 0;
}

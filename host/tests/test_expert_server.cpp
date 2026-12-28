// ExpertServer (docs/bun-engine.md): experts on N mock boards are bit-identical to the host's, for decode, prefill batches,
// strided router ids and llama.cpp's warm-up shape (all 256 experts per token).
// usage: test_expert_server MODEL.gguf HOTNESS.json CARDS [IMAGES_DIR]   (needs ~3.3 GiB of RAM per half of the experts)
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "bun_engine/expert_server.hpp"

using namespace bun_engine;

int main(int argc, char** argv) {
    if (argc < 4) return std::fprintf(stderr, "usage: test_expert_server MODEL.gguf HOTNESS.json CARDS [IMAGES_DIR]\n"), 2;
    ExpertServerOptions h;
    h.model = argv[1];
    h.threads = 2;
    ExpertServerOptions d = h;
    d.hotness = argv[2];
    d.fpga.mode = fpga::FpgaCliOptions::Mode::Mock;
    d.fpga.cards = std::stoi(argv[3]);
    d.fpga.chunks = 4;
    if (argc > 4) d.fpga.images = argv[4], d.fpga.images_strict = true;
    ExpertServer host(h), dev(d);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    int bad = 0, n = 0;
    const auto check = [&](int il, int T, int used, int ld_sel) {
        const size_t E = moe::kE;
        std::vector<float> x(static_cast<size_t>(T) * E), a(static_cast<size_t>(T * used) * E, -1.f), b(a.size(), -2.f);
        for (float& v : x) v = nd(rng);
        std::vector<int32_t> sel(static_cast<size_t>(T * ld_sel), -7);  // -7: a stride mix-up would throw
        for (int t = 0; t < T; ++t)
            for (int k = 0, e = static_cast<int>(rng() % 256); k < used; ++k, e = (e + 37) % 256) sel[static_cast<size_t>(t * ld_sel + k)] = e;
        host.compute(il, T, x.data(), moe::kE, sel.data(), ld_sel, used, a.data());
        dev.compute(il, T, x.data(), moe::kE, sel.data(), ld_sel, used, b.data());
        const bool same = !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
        if (!same) std::printf("[FAIL] layer %d, T = %d, %d experts per token: board and host outputs differ\n", il, T, used);
        bad += !same;
        ++n;
    };
    for (int il : {0, 1, 19, 39}) {
        check(il, 1, 8, 8);
        check(il, 5, 8, 256);
        check(il, 130, 8, 256);  // more than one device batch
    }
    check(3, 1, 256, 256);
    check(3, 2, 256, 256);
    std::printf("%d boards: %d of 10240 experts resident, %.1f %% of the expert runs on the boards, %d cases\n", d.fpga.cards, dev.resident_experts(),
                100.0 * static_cast<double>(dev.stats().device_slots) / static_cast<double>(dev.stats().slots), n);
    std::printf("%s expert server\n", bad ? "[FAIL]" : "[PASS]");
    return bad != 0;
}

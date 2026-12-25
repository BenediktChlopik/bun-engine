// memory_hints.hpp and expert_counts.hpp on small files. No model, no board.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

#include "tritfabric/expert_counts.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/memory_hints.hpp"

#ifndef _WIN32
#include <fcntl.h>
#endif

using namespace tritfabric;

static int fails = 0;
#define CHECK(c, what) ((c) ? (void)std::printf("[PASS] %s\n", what) : (void)(++fails, std::printf("[FAIL] %s (%s:%d)\n", what, __FILE__, __LINE__)))

#ifndef _WIN32
static size_t cached(const void* p, size_t n) {
    std::vector<unsigned char> v((n + 4095) / 4096);
    mincore(const_cast<void*>(p), n, v.data());
    size_t c = 0;
    for (unsigned char x : v) c += x & 1;
    return c * 4096;
}

static void memory(const std::filesystem::path& dir) {
    const size_t n = (size_t{70} << 20) + 12345;
    std::vector<uint32_t> data(n / 4 + 1);
    uint32_t x = 1;
    for (uint32_t& d : data) d = x = x * 1664525u + 1013904223u;
    const auto path = dir / "weights.bin";
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    bool ok = fd >= 0;
    for (size_t at = 0; ok && at < n;) {
        const ssize_t w = write(fd, reinterpret_cast<const char*>(data.data()) + at, n - at);
        ok = w > 0;
        at += static_cast<size_t>(w > 0 ? w : 0);
    }
    fsync(fd);
    CHECK(ok, "test file written");
    const auto* p = static_cast<const uint8_t*>(mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0));
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    const size_t before = cached(p, n);
    CHECK(mem::read_ahead(p, n), "read_ahead accepted");
    for (int i = 0; i < 200 && cached(p, n) + 4096 < n; ++i) usleep(50'000);
    std::printf("       in the file cache: %zu of %zu MB, %zu before\n", cached(p, n) >> 20, n >> 20, before >> 20);
    CHECK(cached(p, n) + 4096 >= n, "read_ahead brings in the whole range, not only its start");
    mem::random_rows(p + 100, 5000);
    const size_t moved = mem::to_huge(p + 1000, n - 1000);
    CHECK(moved >= (size_t{64} << 20) && moved % mem::kHugePage == 0, "to_huge moves the whole 2 MB blocks");
    CHECK(std::memcmp(p, data.data(), n) == 0, "same bytes at the same addresses");
    CHECK(mem::to_huge(p + 5, 1000) == 0 && mem::to_huge(p, 0) == 0, "areas without a whole block stay as they are");
    munmap(const_cast<uint8_t*>(p), n);
    close(fd);
}
#endif

static void counts(const std::filesystem::path& dir) {
    ExpertCounts c;
    c.prompt_tokens = 1000, c.answer_tokens = 10;
    for (size_t l = 0; l < cfg::N_LAYERS; ++l)
        for (size_t e = 0; e < cfg::N_EXPERTS; ++e) {
            if (l + 1 < cfg::N_LAYERS) c.prompt[l][e] = e < 128 ? 50 : 0;  // the last layer computes one token of a prompt
            c.answer[l][e] = e % 2;
        }
    const auto path = dir / "sub" / "counts.json";
    c.save(path);
    ExpertCounts d;
    CHECK(!d.load(dir / "missing.json") && d.load(path) && d.load(path), "counts saved and added up from the file");
    CHECK(d.prompt[3][5] == 100 && d.answer[39][7] == 2 && d.prompt_tokens == 2000 && d.answer_tokens == 20, "plain counts are kept");
    const fpga::HotnessData h = fpga::load_hotness(path);  // throws if total != prefill + decode
    uint64_t first = 0, last = 0;
    for (size_t e = 0; e < cfg::N_EXPERTS; ++e) first += h.total[0][e], last += h.total[39][e];
    CHECK(first + 1000 > last && last + 1000 > first, "every layer counts the same in the ranking");
    CHECK(h.total[0][1] > h.total[0][0] && h.total[0][0] > h.total[0][200] && h.total[39][1] > 0 && h.total[39][0] == 0, "the ranking follows prompts and answers");
    bool threw = false;
    try {
        std::FILE* f = std::fopen((dir / "other.json").string().c_str(), "wb");
        std::fputs("{\"counts\":{}}", f);
        std::fclose(f);
        d.load(dir / "other.json");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "a file without counts is refused, not overwritten");
}

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "tf_weights_memory_test";
    std::filesystem::create_directories(dir);
#ifndef _WIN32
    memory(dir);
#endif
    counts(dir);
    std::filesystem::remove_all(dir);
    std::printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails != 0;
}

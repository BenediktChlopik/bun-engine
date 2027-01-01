// run.py warm: loaded into the engine with LD_PRELOAD. To its warm-up thread (patch 51, "strata-warm") nothing is in the page cache, so that it asks for
// every expert it has chosen, and each one it asks for is noted in FK_WARM_LOG: "thread address bytes". Every other thread sees the system as it is.
// run.py prompt sets FK_COLD: to every thread, ranges that begin in an odd stretch of 64 KB are not in the page cache, so that some experts of a
// layer count as in RAM and others as on the drive (STRATA_COPY_READY, patch 84).
#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool warming() {
    char name[16] = {};
    return !pthread_getname_np(pthread_self(), name, sizeof name) && !std::strcmp(name, "strata-warm");
}

extern "C" int mincore(void *addr, size_t length, unsigned char *vec) noexcept {
    if (std::getenv("FK_COLD") && (reinterpret_cast<size_t>(addr) >> 16 & 1)) {
        std::memset(vec, 0, (length + 4095) / 4096);
        return 0;
    }
    if (!warming()) return (int)syscall(SYS_mincore, addr, length, vec);
    std::memset(vec, 0, (length + 4095) / 4096);
    return 0;
}

extern "C" int madvise(void *addr, size_t length, int advice) noexcept {
    const char *path = std::getenv("FK_WARM_LOG");
    if (path && advice == 22 && warming()) {  // MADV_POPULATE_READ: the engine's weights::read_in, one call for each expert
        if (FILE *f = std::fopen(path, "a")) {
            std::fprintf(f, "%ld %zu %zu\n", (long)syscall(SYS_gettid), (size_t)addr, length);
            std::fclose(f);
        }
    }
    return (int)syscall(SYS_madvise, addr, length, advice);
}

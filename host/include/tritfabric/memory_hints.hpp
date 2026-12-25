// TritFabric - large pages and disk reads for the weights that the CPU reads for every token (Linux; no-ops on Windows).
#pragma once

#include <cstddef>
#include <cstdint>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>

#include <cstring>
#endif

namespace tritfabric::mem {

inline constexpr size_t kHugePage = size_t{2} << 20;

// Starts reading this part of a mapped file and does not wait: several parts are then read at the same time instead of one page
// fault after the other. Small steps, because the kernel cuts a request to the size that the disk takes at once (measured: 4 of 64 MB).
inline bool read_ahead(const void* p, size_t n) {
#ifndef _WIN32
    static const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    constexpr uintptr_t kStep = uintptr_t{128} << 10;
    const uintptr_t end = reinterpret_cast<uintptr_t>(p) + n;
    for (uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(page - 1); a < end; a += kStep)
        if (madvise(reinterpret_cast<void*>(a), end - a < kStep ? end - a : kStep, MADV_WILLNEED) != 0) return false;
    return true;
#else
    (void)p, (void)n;
    return false;
#endif
}

// A mapped table of which only single rows are read: a page fault then reads that page, not its neighbours too.
inline void random_rows(const void* p, size_t n) {
#ifndef _WIN32
    static const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(page - 1);
    madvise(reinterpret_cast<void*>(a), reinterpret_cast<uintptr_t>(p) + n - a, MADV_RANDOM);
#else
    (void)p, (void)n;
#endif
}

// Replaces whole 2 MB blocks of a read-only file mapping by private copies in 2 MB pages at the SAME addresses, so every pointer
// into them stays valid. No other thread may read the area meanwhile. Returns the bytes replaced (0: nothing done, still usable).
inline size_t to_huge(const void* p, size_t n) {
#ifndef _WIN32
    const uintptr_t first = (reinterpret_cast<uintptr_t>(p) + kHugePage - 1) & ~(kHugePage - 1), end = (reinterpret_cast<uintptr_t>(p) + n) & ~(kHugePage - 1);
    size_t moved = 0;
    for (uintptr_t at = first; at < end;) {
        const size_t len = end - at < (size_t{64} << 20) ? end - at : size_t{64} << 20;
        void* raw = mmap(nullptr, len + kHugePage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) break;
        const uintptr_t r = reinterpret_cast<uintptr_t>(raw), a = (r + kHugePage - 1) & ~(kHugePage - 1);
        void* copy = reinterpret_cast<void*>(a);
        madvise(copy, len, MADV_HUGEPAGE);
        read_ahead(reinterpret_cast<const void*>(at), len);
        std::memcpy(copy, reinterpret_cast<const void*>(at), len);
        mprotect(copy, len, PROT_READ);
        const bool ok = mremap(copy, len, len, MREMAP_MAYMOVE | MREMAP_FIXED, reinterpret_cast<void*>(at)) != MAP_FAILED;
        if (a > r) munmap(raw, a - r);
        if (r + kHugePage > a) munmap(reinterpret_cast<void*>(a + len), r + kHugePage - a);
        if (!ok) {
            munmap(copy, len);
            break;
        }
        moved += len, at += len;
    }
    return moved;
#else
    (void)p, (void)n;
    return 0;
#endif
}

}  // namespace tritfabric::mem

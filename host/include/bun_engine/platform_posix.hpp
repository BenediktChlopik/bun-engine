// bun-engine — small POSIX helpers used by the Linux build (the Windows build uses Win32 directly).
#pragma once
#ifndef _WIN32

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>

#include <linux/futex.h>
#include <sys/syscall.h>

namespace bun_engine::posix {

inline std::string errno_text(const char* what) {
    return std::string(what) + " failed (errno=" + std::to_string(errno) + ": " + std::strerror(errno) + ")";
}

// Read-only file descriptor with positioned reads. read_at never throws.
class Fd {
public:
    Fd() = default;
    explicit Fd(const std::filesystem::path& p, bool sequential = false) : fd_(::open(p.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ >= 0 && sequential) posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    ~Fd() { close(); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    Fd(Fd&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }
    bool ok() const { return fd_ >= 0; }
    int fd() const { return fd_; }
    void close() noexcept {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    int64_t size() const {
        struct stat st;
        return fstat(fd_, &st) == 0 ? static_cast<int64_t>(st.st_size) : -1;
    }
    bool read_at(void* dst, size_t n, uint64_t off) const noexcept {
        auto* d = static_cast<uint8_t*>(dst);
        while (n) {
            const ssize_t got = ::pread(fd_, d, n < (size_t{1} << 30) ? n : (size_t{1} << 30), static_cast<off_t>(off));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            d += got;
            n -= static_cast<size_t>(got);
            off += static_cast<uint64_t>(got);
        }
        return true;
    }

private:
    int fd_ = -1;
};

// futex on the low 32 bits of a 64-bit atomic (little-endian x86: same address).
inline void futex_wait_lo32(std::atomic<uint64_t>* a, uint32_t expected_lo) noexcept {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(a), FUTEX_WAIT_PRIVATE, expected_lo, nullptr, nullptr, 0);
}
inline void futex_wake_all(std::atomic<uint64_t>* a) noexcept {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(a), FUTEX_WAKE_PRIVATE, 0x7fffffff, nullptr, nullptr, 0);
}

}  // namespace bun_engine::posix

#endif

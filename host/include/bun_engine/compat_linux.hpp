// bun-engine — MSVC CRT shims for the Linux build (force-included by CMake; see CMakeLists.txt).
#pragma once
#ifndef _WIN32
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>

inline void* _aligned_malloc(std::size_t size, std::size_t align) {
    return std::aligned_alloc(align, (size + align - 1) / align * align);
}
inline void _aligned_free(void* p) { std::free(p); }

// wide-path file API of the Windows CRT: on Linux fs::path::c_str() is already a narrow char*
inline std::FILE* _wfopen(const char* path, const wchar_t* mode) {
    char m[8] = {};
    for (int i = 0; i < 7 && mode[i]; ++i) m[i] = static_cast<char>(mode[i]);
    return std::fopen(path, m);
}
inline int _fseeki64(std::FILE* f, int64_t off, int whence) { return fseeko(f, static_cast<off_t>(off), whence); }
inline int gmtime_s(std::tm* out, const std::time_t* t) { return gmtime_r(t, out) ? 0 : 1; }
inline int localtime_s(std::tm* out, const std::time_t* t) { return localtime_r(t, out) ? 0 : 1; }

// ---- psapi / process-priority emulation (tests and benches print RSS figures) ---------------------------
#include <sys/resource.h>
#include <fstream>
#include <string>
using SIZE_T = std::size_t;
struct PROCESS_MEMORY_COUNTERS {
    SIZE_T WorkingSetSize = 0, PeakWorkingSetSize = 0, PagefileUsage = 0, PeakPagefileUsage = 0;
};
struct PROCESS_MEMORY_COUNTERS_EX : PROCESS_MEMORY_COUNTERS {
    SIZE_T PrivateUsage = 0;
};
inline int GetCurrentProcess() { return 0; }
inline int GetProcessMemoryInfo(int, PROCESS_MEMORY_COUNTERS* out, unsigned long) {
    // /proc/self/status: VmRSS/VmHWM (resident, peak), VmData (private commit), VmPeak (peak virtual)
    std::ifstream f("/proc/self/status");
    std::string line;
    auto kb = [](const std::string& l) { return static_cast<SIZE_T>(std::strtoull(l.c_str() + l.find(':') + 1, nullptr, 10)) * 1024; };
    SIZE_T data = 0;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) out->WorkingSetSize = kb(line);
        else if (line.rfind("VmHWM:", 0) == 0) out->PeakWorkingSetSize = kb(line);
        else if (line.rfind("VmPeak:", 0) == 0) out->PeakPagefileUsage = kb(line);
        else if (line.rfind("VmData:", 0) == 0) data = kb(line);
    }
    out->PagefileUsage = data;
    static_cast<PROCESS_MEMORY_COUNTERS_EX*>(out)->PrivateUsage = data;
    return 1;
}
inline constexpr int HIGH_PRIORITY_CLASS = -10;
inline int SetPriorityClass(int, int nice) { return setpriority(PRIO_PROCESS, 0, nice) == 0; }
#endif

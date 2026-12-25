// bun-engine — spin-barrier thread pool. See thread_pool.hpp.
#include "bun_engine/thread_pool.hpp"

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#else
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <x86intrin.h>

#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

#include "bun_engine/platform_posix.hpp"
#endif
#include <immintrin.h>

#include <algorithm>
#include <cstdio>

namespace bun_engine {

static_assert(std::atomic<uint64_t>::is_always_lock_free && sizeof(std::atomic<uint64_t>) == 8,
              "WaitOnAddress/futex needs a plain 64-bit word");

#ifdef _WIN32
double tsc_ticks_per_us() {
    static const double ticks = [] {
        LARGE_INTEGER f, q0, q1;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&q0);
        const uint64_t t0 = __rdtsc();
        const LONGLONG target = q0.QuadPart + f.QuadPart / 50;  // ~20 ms
        do {
            QueryPerformanceCounter(&q1);
        } while (q1.QuadPart < target);
        const uint64_t t1 = __rdtsc();
        const double us = static_cast<double>(q1.QuadPart - q0.QuadPart) * 1e6 / static_cast<double>(f.QuadPart);
        return static_cast<double>(t1 - t0) / us;
    }();
    return ticks;
}

#else
double tsc_ticks_per_us() {
    static const double ticks = [] {
        auto now_ns = [] {
            timespec ts;
            clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
            return static_cast<int64_t>(ts.tv_sec) * 1000000000ll + ts.tv_nsec;
        };
        const int64_t q0 = now_ns();
        const uint64_t t0 = __rdtsc();
        int64_t q1;
        do {
            q1 = now_ns();
        } while (q1 < q0 + 20000000);  // ~20 ms
        const uint64_t t1 = __rdtsc();
        return static_cast<double>(t1 - t0) / (static_cast<double>(q1 - q0) / 1e3);
    }();
    return ticks;
}
#endif

namespace {

#ifdef _WIN32
struct CoreMask {
    WORD group;
    KAFFINITY mask;
};

std::vector<CoreMask> enumerate_physical_cores() {
    std::vector<CoreMask> cores;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return cores;
    std::vector<uint8_t> buf(len);
    auto* base = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, base, &len)) return cores;
    for (DWORD off = 0; off < len;) {
        auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount >= 1)
            cores.push_back({info->Processor.GroupMask[0].Group, info->Processor.GroupMask[0].Mask});
        off += info->Size;
    }
    return cores;
}

int nth_set_bit(KAFFINITY m, int n) {
    for (int b = 0; b < 64; ++b)
        if ((m >> b) & 1) {
            if (n-- == 0) return b;
        }
    return -1;
}

void pin_current_thread(uint64_t packed, GROUP_AFFINITY* prev) {
    GROUP_AFFINITY ga{};
    ga.Group = static_cast<WORD>(packed >> 8);
    ga.Mask = KAFFINITY{1} << (packed & 0xff);
    SetThreadGroupAffinity(GetCurrentThread(), &ga, prev);
}

#else
// Linux: a "core" is the set of allowed logical CPUs sharing one physical core (sysfs thread_siblings_list).
struct CoreMask {
    std::vector<int> cpus;
};

std::vector<int> parse_cpu_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const size_t dash = tok.find('-');
        const int lo = std::atoi(tok.c_str());
        const int hi = dash == std::string::npos ? lo : std::atoi(tok.c_str() + dash + 1);
        for (int c = lo; c <= hi; ++c) out.push_back(c);
    }
    return out;
}

std::vector<CoreMask> enumerate_physical_cores() {
    std::vector<CoreMask> cores;
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return cores;
    std::vector<bool> seen(CPU_SETSIZE, false);
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed) || seen[static_cast<size_t>(c)]) continue;
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
        std::string line;
        std::vector<int> sib;
        if (f && std::getline(f, line)) sib = parse_cpu_list(line);
        if (sib.empty()) sib = {c};
        CoreMask cm;
        for (int s2 : sib)
            if (s2 >= 0 && s2 < CPU_SETSIZE && CPU_ISSET(s2, &allowed) && !seen[static_cast<size_t>(s2)]) {
                seen[static_cast<size_t>(s2)] = true;
                cm.cpus.push_back(s2);
            }
        if (!cm.cpus.empty()) cores.push_back(std::move(cm));
    }
    return cores;
}

// Linux packed affinity = plain CPU number.
void pin_current_thread(uint64_t cpu, cpu_set_t* prev) {
    if (prev) pthread_getaffinity_np(pthread_self(), sizeof(*prev), prev);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(static_cast<int>(cpu), &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}
#endif

}  // namespace

ThreadPool::ThreadPool(const ThreadPoolOptions& opt) {
    n_threads_ = std::max(1, opt.n_threads);
    n_active_ = n_threads_;
    set_spin_us(opt.spin_us);

    const std::vector<CoreMask> cores = enumerate_physical_cores();
    n_cores_ = cores.empty() ? 1 : static_cast<int>(cores.size());

#ifdef _WIN32
    if (opt.pin_threads && !cores.empty()) {
        affinity_.resize(static_cast<size_t>(n_threads_));
        for (int t = 0; t < n_threads_; ++t) {
            // Primaries first (one per physical core), then HT siblings.
            const CoreMask& cm = cores[static_cast<size_t>(t % n_cores_)];
            const int n_smt = std::max(1, static_cast<int>(__popcnt64(cm.mask)));
            const int bit = nth_set_bit(cm.mask, (t / n_cores_) % n_smt);
            affinity_[static_cast<size_t>(t)] = (static_cast<uint64_t>(cm.group) << 8) | static_cast<uint64_t>(bit);
        }
        GROUP_AFFINITY prev{};
        pin_current_thread(affinity_[0], &prev);
        caller_pinned_ = true;
        caller_prev_mask_ = prev.Mask;
        caller_prev_group_ = prev.Group;
    }

#else
    if (opt.pin_threads && !cores.empty()) {
        affinity_.resize(static_cast<size_t>(n_threads_));
        for (int t = 0; t < n_threads_; ++t) {
            // Primaries first (one per physical core), then HT siblings.
            const CoreMask& cm = cores[static_cast<size_t>(t % n_cores_)];
            const size_t n_smt = std::max<size_t>(1, cm.cpus.size());
            affinity_[static_cast<size_t>(t)] = static_cast<uint64_t>(cm.cpus[static_cast<size_t>((t / n_cores_)) % n_smt]);
        }
        cpu_set_t prev;
        CPU_ZERO(&prev);
        pin_current_thread(affinity_[0], &prev);
        caller_pinned_ = true;
        caller_prev_cpus_.assign(sizeof(prev) / 8, 0);
        std::memcpy(caller_prev_cpus_.data(), &prev, sizeof(prev));
    }
#endif

    done_ = std::vector<DoneSlot>(static_cast<size_t>(n_threads_));
    threads_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) threads_.emplace_back([this, t] { worker_main(t); });
}

ThreadPool::~ThreadPool() {
    // low word 0xFFFFFFFF is never a published generation (see dispatch), so the futex value check cannot miss it
    ctrl_.store(kStopBit | 0xFFFFFFFFull, std::memory_order_seq_cst);
#ifdef _WIN32
    WakeByAddressAll(&ctrl_);
#else
    posix::futex_wake_all(&ctrl_);
#endif
    for (auto& th : threads_) th.join();
    if (caller_pinned_) {
#ifdef _WIN32
        GROUP_AFFINITY ga{};
        ga.Group = caller_prev_group_;
        ga.Mask = static_cast<KAFFINITY>(caller_prev_mask_);
        SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#else
        cpu_set_t prev;
        std::memcpy(&prev, caller_prev_cpus_.data(), sizeof(prev));
        pthread_setaffinity_np(pthread_self(), sizeof(prev), &prev);
#endif
    }
}

void ThreadPool::set_spin_us(int us) {
    spin_ticks_.store(static_cast<uint64_t>(std::max(0, us) * tsc_ticks_per_us()), std::memory_order_relaxed);
}

void ThreadPool::run_slice(int tid, int active) {
    const int64_t n = job_n_;
    const int64_t q = n / active;
    const int64_t r = n % active;
    const int64_t begin = tid * q + std::min<int64_t>(tid, r);
    const int64_t end = begin + q + (tid < r ? 1 : 0);
    job_call_(job_ctx_, begin, end, tid);
}

void ThreadPool::dispatch(int64_t n_items, int active, void* ctx, Trampoline call) {
    active = clamp_active(active);
    if (n_items < 0) n_items = 0;
    job_ctx_ = ctx;
    job_call_ = call;
    job_n_ = n_items;
    if (active == 1) {
        call(ctx, 0, n_items, 0);
        return;
    }

    if (++gen_ == 0 || gen_ == 0xFFFFFFFFu) gen_ = 1;  // done slots start at 0; 0xFFFFFFFF is the stop word
    const uint64_t c = static_cast<uint64_t>(gen_) | (static_cast<uint64_t>(active) << 32);
    // seq_cst store + seq_cst load of sleepers_ form a Dekker pair with the
    // worker's sleepers_ increment + ctrl_ re-check: no lost wake-ups.
    ctrl_.store(c, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
#ifdef _WIN32
        WakeByAddressAll(&ctrl_);
#else
        posix::futex_wake_all(&ctrl_);
#endif
        ++wakes_;
    }

    run_slice(0, active);

    for (int t = 1; t < active; ++t)
        while (done_[static_cast<size_t>(t)].gen.load(std::memory_order_acquire) != gen_) _mm_pause();
}

uint64_t ThreadPool::wait_for_change(uint64_t seen) {
    const uint64_t budget = spin_ticks_.load(std::memory_order_relaxed);
    const uint64_t t0 = __rdtsc();
    for (;;) {
        for (int i = 0; i < 64; ++i) {
            const uint64_t c = ctrl_.load(std::memory_order_acquire);
            if (c != seen) return c;
            _mm_pause();
        }
        if (__rdtsc() - t0 > budget) break;
    }

    sleepers_.fetch_add(1, std::memory_order_seq_cst);
    uint64_t c;
    for (;;) {
        c = ctrl_.load(std::memory_order_seq_cst);
        if (c != seen) break;
#ifdef _WIN32
        WaitOnAddress(&ctrl_, &seen, sizeof(seen), INFINITE);
#else
        posix::futex_wait_lo32(&ctrl_, static_cast<uint32_t>(seen));
#endif
    }
    sleepers_.fetch_sub(1, std::memory_order_seq_cst);
    return c;
}

void ThreadPool::worker_main(int tid) {
    if (!affinity_.empty()) pin_current_thread(affinity_[static_cast<size_t>(tid)], nullptr);
    uint64_t seen = 0;
    for (;;) {
        const uint64_t c = wait_for_change(seen);
        seen = c;
        if (c & kStopBit) return;
        const int active = static_cast<int>((c >> 32) & 0xffff);
        if (tid < active) {
            run_slice(tid, active);
            done_[static_cast<size_t>(tid)].gen.store(static_cast<uint32_t>(c), std::memory_order_release);
        }
    }
}

}  // namespace bun_engine

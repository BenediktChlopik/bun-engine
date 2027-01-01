// A libcuda.so.1 without a card: device memory is host memory (counted against a limit), streams run at once, kernels come
// from cc.sh. For functional tests of bun-engine's engine patches. Settings: FK_NAME (the card, or several: "A;B"), FK_CC (75),
// FK_MEM (MB, of each card or "A;B"), FK_USED (MB that others use, the same way), FK_LOG=1 (allocations, time per kernel), FK_SEEN=1 (name every kernel at its first launch), FK_DRY=1 (compute and copy nothing: only the memory plan), FK_SLOW_US (every kernel takes so much longer, asleep).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <functional>
#include <chrono>
#include <dlfcn.h>
#include <sys/mman.h>
#include <sched.h>
#include <unistd.h>
#define API extern "C" __attribute__((visibility("default"))) int
typedef unsigned long long ptr;
enum { OK = 0, INVALID = 1, OOM = 2, NOT_FOUND = 500, ALREADY = 712, NOTREG = 713 };
struct Kernel { const char* name; int n; const int* sizes; void (*body)(void**); Kernel* next; };
struct Module { void* so; const Kernel* (*find)(const char*); void (*launch)(const Kernel*, void**, const unsigned*, const unsigned*); };
struct Func { Module* m; const Kernel* k; };
struct Graph { std::vector<std::function<void()>> nodes; };
struct Stream { Graph* cap = nullptr; int card = -1; };
struct Event { Graph* cap = nullptr; double t = 0; };
static std::recursive_mutex mu;
static std::map<ptr, size_t> dev, reg, host;
static std::map<ptr, int> owner;  // which card a device allocation is on
static std::vector<Stream*> streams;
static Stream dflt;
constexpr int MOST = 8;
static size_t used[MOST], peak[MOST];
static thread_local int cur = 0;  // the card of the current context
static size_t envn(const char* k, size_t d) { const char* v = getenv(k); return v ? strtoull(v, nullptr, 10) : d; }
// entry i of a list "a;b"; the last one counts for every card after it
static std::string entry(const char* k, const char* d, int i) {
    const char* v = getenv(k); std::string s = v ? v : d;
    for (; i > 0; i--) { size_t c = s.find(';'); if (c == std::string::npos) break; s = s.substr(c + 1); }
    return s.substr(0, s.find(';'));
}
static size_t total(int c) { return strtoull(entry("FK_MEM", "6144", c).c_str(), nullptr, 10) << 20; }
static size_t others(int c) { return strtoull(entry("FK_USED", "150", c).c_str(), nullptr, 10) << 20; }
static int cards() { const char* v = getenv("FK_NAME"); int n = 1; for (; v && *v; v++) n += *v == ';'; return n < MOST ? n : MOST; }
static int cc() { static int c = (int)envn("FK_CC", 75); return c; }
static bool logging() { static bool l = envn("FK_LOG", 0); return l; }
static bool dry() { static bool l = envn("FK_DRY", 0); return l; }
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static Stream* st(void* s) { return s ? (Stream*)s : &dflt; }
// Whether [p, p + n) lies in one allocation or one registration, as the driver's copies require; plain host memory is fine.
static bool whole(ptr p, size_t n, const char* what) {
    for (auto* m : {&dev, &reg, &host}) {
        auto it = m->upper_bound(p);
        if (it != m->begin()) { auto q = std::prev(it); if (p < q->first + q->second) {
            if (p + n <= q->first + q->second) return true;
            fprintf(stderr, "fakecuda: %s of %zu bytes at %#llx crosses the end of its allocation or registration\n", what, n, p); return false; } }
        if (it != m->end() && p + n > it->first) { fprintf(stderr, "fakecuda: %s of %zu bytes at %#llx runs into the next registration\n", what, n, p); return false; }
    }
    return true;
}
static bool on_device(ptr p, size_t n, const char* what) {
    for (auto* m : {&dev, &reg, &host}) { auto it = m->upper_bound(p); if (it != m->begin()) { auto q = std::prev(it); if (p < q->first + q->second) return whole(p, n, what); } }
    fprintf(stderr, "fakecuda: %s at %#llx (%zu bytes): not device memory\n", what, p, n); return false;
}
// Work of one card must not touch the memory of another: the engine takes such data through the host.
static bool own(void* s, ptr p, const char* what) {
    int c = s && ((Stream*)s)->card >= 0 ? ((Stream*)s)->card : cur;
    auto it = owner.upper_bound(p); if (it == owner.begin()) return true;
    auto q = std::prev(it); auto d = dev.find(q->first);
    if (d == dev.end() || p >= d->first + d->second || q->second == c) return true;
    fprintf(stderr, "fakecuda: %s on card %d touches memory of card %d (%#llx)\n", what, c, q->second, p); return false;
}
static int go(void* s, std::function<void()> f) { std::lock_guard<std::recursive_mutex> l(mu); Stream* q = st(s); if (q->cap) q->cap->nodes.push_back(std::move(f)); else f(); return OK; }

API cuInit(unsigned) { return OK; }
API cuDriverGetVersion(int* v) { *v = 12080; return OK; }
API cuDeviceGetCount(int* n) { *n = cards(); return OK; }
API cuDeviceGet(int* d, int i) { if (i < 0 || i >= cards()) return 101; *d = i; return OK; }
API cuDeviceGetName(char* s, int n, int d) { snprintf(s, n, "%s", entry("FK_NAME", "NVIDIA GeForce GTX 1660 SUPER", d).c_str()); return OK; }
API cuDeviceTotalMem_v2(size_t* n, int d) { *n = total(d); return OK; }
API cuDeviceGetUuid_v2(char* u, int d) { for (int i = 0; i < 16; i++) u[i] = (char)(i + 1 + 16 * d); return OK; }
API cuDeviceGetUuid(char* u, int d) { return cuDeviceGetUuid_v2(u, d); }
API cuDeviceGetAttribute(int* v, int a, int) {
    switch (a) {
        case 1: *v = 1024; break; case 8: *v = 48 << 10; break; case 13: *v = 1785000; break; case 16: *v = 22; break; case 18: *v = 0; break; case 41: *v = 1; break;
        case 75: *v = cc() / 10; break; case 76: *v = cc() % 10; break; case 97: *v = 64 << 10; break; case 99: *v = 1; break; case 119: *v = 1; break;
        default: *v = 0; if (logging()) fprintf(stderr, "fakecuda: device attribute %d -> 0\n", a);
    }
    return OK;
}
static int ctx_token[MOST];
API cuDevicePrimaryCtxRetain(void** c, int d) { *c = &ctx_token[d]; return OK; }
API cuDevicePrimaryCtxRelease_v2(int) { return OK; }
API cuCtxGetCurrent(void** c) { *c = &ctx_token[cur]; return OK; }
API cuCtxSetCurrent(void* c) { if (c) cur = (int)((int*)c - ctx_token); return OK; }
API cuCtxSetFlags(unsigned) { return OK; }
API cuCtxSynchronize() { return OK; }
API cuCtxDestroy_v2(void*) { return OK; }
API cuGetErrorName(int e, const char** s) { *s = e == OOM ? "CUDA_ERROR_OUT_OF_MEMORY" : e == INVALID ? "CUDA_ERROR_INVALID_VALUE" : "CUDA_ERROR"; return OK; }
API cuGetErrorString(int e, const char** s) { *s = e == OOM ? "out of memory" : e == INVALID ? "invalid argument" : "error of the stand-in driver"; return OK; }

static int alloc(ptr* p, size_t n) {
    std::lock_guard<std::recursive_mutex> l(mu);
    size_t r = n >= (1 << 20) ? (n + (2 << 20) - 1) & ~(size_t)((2 << 20) - 1) : (n + 511) & ~(size_t)511;
    if (n == 0) return INVALID;
    if (others(cur) + used[cur] + r > total(cur)) { if (logging()) fprintf(stderr, "fakecuda: card %d: no room for %zu MB (%zu MB used)\n", cur, n >> 20, used[cur] >> 20); return OOM; }
    void* q = mmap(nullptr, r + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (q == MAP_FAILED) return OOM;
    if (!dry() && n < (64 << 20)) memset(q, 0xA5, n);  // fresh device memory holds anything
    dev[(ptr)q] = r; owner[(ptr)q] = cur; used[cur] += r; if (used[cur] > peak[cur]) peak[cur] = used[cur];
    if (logging() && n >= (8 << 20)) fprintf(stderr, "fakecuda: card %d: alloc %zu MB, %zu MB used\n", cur, n >> 20, used[cur] >> 20);
    *p = (ptr)q; return OK;
}
static int release(ptr p) {
    std::lock_guard<std::recursive_mutex> l(mu);
    auto it = dev.find(p); if (it == dev.end()) { fprintf(stderr, "fakecuda: free of %#llx, which was not allocated\n", p); return INVALID; }
    used[owner[p]] -= it->second; owner.erase(p); munmap((void*)p, it->second + 4096); dev.erase(it); return OK;
}
API cuMemAlloc_v2(ptr* p, size_t n) { return alloc(p, n); }
API cuMemAllocAsync(ptr* p, size_t n, void*) { return alloc(p, n); }
API cuMemAllocFromPoolAsync(ptr* p, size_t n, void*, void*) { return alloc(p, n); }
API cuMemFree_v2(ptr p) { return release(p); }
API cuMemFreeAsync(ptr p, void* s) { if (st(s)->cap) return OK; return release(p); }
API cuMemGetInfo_v2(size_t* f, size_t* t) { std::lock_guard<std::recursive_mutex> l(mu); *t = total(cur); *f = total(cur) - others(cur) - used[cur]; return OK; }
API cuDeviceGetDefaultMemPool(void** p, int) { *p = &ctx_token[0]; return OK; }
API cuDeviceGetMemPool(void** p, int) { *p = &ctx_token[0]; return OK; }
API cuMemPoolSetAttribute(void*, int, void*) { return OK; }
API cuMemPoolGetAttribute(void*, int, void* v) { *(unsigned long long*)v = 0; return OK; }
API cuMemPoolTrimTo(void*, size_t) { return OK; }

API cuMemHostAlloc(void** p, size_t n, unsigned) { std::lock_guard<std::recursive_mutex> l(mu); if (posix_memalign(p, 4096, n ? n : 1)) return OOM; host[(ptr)*p] = n; return OK; }
API cuMemFreeHost(void* p) { std::lock_guard<std::recursive_mutex> l(mu); host.erase((ptr)p); free(p); return OK; }
API cuMemHostRegister_v2(void* p, size_t n, unsigned) {
    std::lock_guard<std::recursive_mutex> l(mu); ptr a = (ptr)p;
    auto it = reg.upper_bound(a); if (it != reg.end() && a + n > it->first) return ALREADY;
    if (it != reg.begin()) { auto q = std::prev(it); if (a < q->first + q->second) return ALREADY; }
    reg[a] = n; if (logging()) fprintf(stderr, "fakecuda: register %zu KB at %p\n", n >> 10, p); return OK;
}
API cuMemHostUnregister(void* p) { std::lock_guard<std::recursive_mutex> l(mu); if (logging()) fprintf(stderr, "fakecuda: unregister %p\n", p); return reg.erase((ptr)p) ? OK : NOTREG; }
API cuMemHostGetDevicePointer_v2(ptr* d, void* p, unsigned) { std::lock_guard<std::recursive_mutex> l(mu); if (!on_device((ptr)p, 1, "device pointer")) return INVALID; *d = (ptr)p; return OK; }

API cuStreamCreate(void** s, unsigned) { std::lock_guard<std::recursive_mutex> l(mu); Stream* q = new Stream; q->card = cur; streams.push_back(q); *s = q; return OK; }
API cuStreamCreateWithPriority(void** s, unsigned f, int) { return cuStreamCreate(s, f); }
API cuStreamDestroy_v2(void*) { return OK; }
API cuStreamSynchronize(void* s) { return st(s)->cap ? 901 : OK; }
API cuStreamQuery(void*) { return OK; }
API cuStreamIsCapturing(void* s, int* v) { *v = st(s)->cap ? 1 : 0; return OK; }
API cuStreamBeginCapture_v2(void* s, int) { std::lock_guard<std::recursive_mutex> l(mu); if (st(s)->cap) return INVALID; st(s)->cap = new Graph; return OK; }
API cuStreamEndCapture(void* s, void** g) { std::lock_guard<std::recursive_mutex> l(mu); Graph* c = st(s)->cap; if (!c) return INVALID; for (Stream* q : streams) if (q->cap == c) q->cap = nullptr; st(s)->cap = nullptr; *g = c; return OK; }
API cuStreamWaitEvent(void* s, void* e, unsigned) { std::lock_guard<std::recursive_mutex> l(mu); if (((Event*)e)->cap && !st(s)->cap) for (Stream* q : streams) if (q->cap == ((Event*)e)->cap) { st(s)->cap = q->cap; break; } return OK; }
API cuEventCreate(void** e, unsigned) { *e = new Event; return OK; }
API cuEventDestroy_v2(void* e) { delete (Event*)e; return OK; }
API cuEventRecord(void* e, void* s) { std::lock_guard<std::recursive_mutex> l(mu); ((Event*)e)->cap = st(s)->cap; ((Event*)e)->t = now(); return OK; }
API cuEventQuery(void*) { return OK; }
API cuEventSynchronize(void*) { return OK; }
API cuEventElapsedTime_v2(float* ms, void* a, void* b) { *ms = (float)(((Event*)b)->t - ((Event*)a)->t); return OK; }
API cuEventElapsedTime(float* ms, void* a, void* b) { return cuEventElapsedTime_v2(ms, a, b); }
API cuGraphInstantiateWithFlags(void** x, void* g, unsigned long long) { *x = new Graph(*(Graph*)g); return OK; }
API cuGraphInstantiate_v2(void** x, void* g, unsigned long long) { *x = new Graph(*(Graph*)g); return OK; }
API cuGraphInstantiate(void** x, void* g, unsigned long long) { *x = new Graph(*(Graph*)g); return OK; }
API cuGraphUpload(void*, void*) { return OK; }
API cuGraphDestroy(void* g) { delete (Graph*)g; return OK; }
API cuGraphExecDestroy(void* g) { delete (Graph*)g; return OK; }
API cuGraphLaunch(void* x, void*) { std::lock_guard<std::recursive_mutex> l(mu); for (auto& f : ((Graph*)x)->nodes) f(); return OK; }

API cuModuleLoadData(void** m, const void* image) {
    void* so = dlopen((const char*)image, RTLD_NOW | RTLD_LOCAL);
    if (!so) { fprintf(stderr, "fakecuda: %s\n", dlerror()); return INVALID; }
    Module* q = new Module{so, (const Kernel* (*)(const char*))dlsym(so, "fk_find"), (void (*)(const Kernel*, void**, const unsigned*, const unsigned*))dlsym(so, "fk_launch")};
    *m = q; return OK;
}
API cuModuleLoadDataEx(void** m, const void* image, unsigned, void*, void*) { return cuModuleLoadData(m, image); }
API cuModuleUnload(void*) { return OK; }
API cuModuleGetFunction(void** f, void* m, const char* name) {
    const Kernel* k = ((Module*)m)->find(name); if (!k) { fprintf(stderr, "fakecuda: no kernel %s\n", name); return NOT_FOUND; }
    *f = new Func{(Module*)m, k}; return OK;
}
API cuModuleGetGlobal_v2(ptr*, size_t*, void*, const char*) { return NOT_FOUND; }
API cuFuncGetAttribute(int* v, int a, void*) { *v = a == 0 ? 1024 : 0; return OK; }
API cuFuncSetAttribute(void*, int, int) { return OK; }
API cuFuncSetCacheConfig(void*, int) { return OK; }
struct Cost { long n = 0; double ms = 0; };
static std::map<std::string, Cost> calls;
API cuLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned smem, void* s, void** params, void**) {
    Func* q = (Func*)f; const Kernel* k = q->k;
    std::vector<std::vector<char>> a(k->n);
    for (int i = 0; i < k->n; i++) a[i].assign((char*)params[i], (char*)params[i] + k->sizes[i]);
    if (smem > (64u << 10)) { fprintf(stderr, "fakecuda: %s asks for %u bytes of shared memory\n", k->name, smem); return INVALID; }
    if (getenv("FK_SEEN")) { static std::map<std::string, int> seen; std::lock_guard<std::recursive_mutex> l(mu); if (!seen[k->name]++) fprintf(stderr, "fakecuda: first %s\n", k->name); }
    if (!gx || !gy || !gz || !bx) { fprintf(stderr, "fakecuda: %s launched with grid %ux%ux%u, block %u\n", k->name, gx, gy, gz, bx); return INVALID; }
    for (int i = 0; i < k->n; i++) if (k->sizes[i] == 8) { ptr v; memcpy(&v, params[i], 8); std::lock_guard<std::recursive_mutex> l(mu); if (!own(s, v, k->name)) return INVALID; }
    return go(s, [=]() mutable {
        static const useconds_t slow = envn("FK_SLOW_US", 0);
        if (slow) usleep(slow);
        if (dry()) { if (logging()) calls[k->name].n++; return; }
        double t0 = now();
        std::vector<void*> p(k->n + 1); for (int i = 0; i < k->n; i++) p[i] = a[i].data();
        unsigned g[3] = {gx, gy, gz}, b[3] = {bx, by, bz};
        q->m->launch(k, p.data(), g, b);
        if (logging()) { auto& c = calls[k->name]; c.n++; c.ms += now() - t0; }
    });
}
API cuLaunchHostFunc(void* s, void (*fn)(void*), void* d) { return go(s, [=] { if (!dry()) fn(d); }); }
static int copy(ptr d, ptr a, size_t n, void* s, const char* what, bool dd, bool sd) {
    { std::lock_guard<std::recursive_mutex> l(mu); if (n && ((dd ? !on_device(d, n, what) : !whole(d, n, what)) || (sd ? !on_device(a, n, what) : !whole(a, n, what)) || !own(s, d, what) || !own(s, a, what))) return INVALID; }
    return go(s, [=] { if (!dry()) memmove((void*)d, (const void*)a, n); });
}
API cuMemcpyHtoDAsync_v2(ptr d, const void* a, size_t n, void* s) { return copy(d, (ptr)a, n, s, "upload", true, false); }
API cuMemcpyHtoD_v2(ptr d, const void* a, size_t n) { return copy(d, (ptr)a, n, nullptr, "upload", true, false); }
API cuMemcpyDtoHAsync_v2(void* d, ptr a, size_t n, void* s) { return copy((ptr)d, a, n, s, "download", false, true); }
API cuMemcpyDtoH_v2(void* d, ptr a, size_t n) { return copy((ptr)d, a, n, nullptr, "download", false, true); }
API cuMemcpyDtoDAsync_v2(ptr d, ptr a, size_t n, void* s) { return copy(d, a, n, s, "copy", true, true); }
API cuMemcpyDtoD_v2(ptr d, ptr a, size_t n) { return copy(d, a, n, nullptr, "copy", true, true); }
API cuMemsetD8Async(ptr d, unsigned char c, size_t n, void* s) { if (n && !on_device(d, n, "memset")) return INVALID; return go(s, [=] { if (!dry()) memset((void*)d, c, n); }); }
API cuMemsetD8_v2(ptr d, unsigned char c, size_t n) { return cuMemsetD8Async(d, c, n, nullptr); }
struct Bye { ~Bye() { if (logging()) { for (int c = 0; c < cards(); c++) fprintf(stderr, "fakecuda: card %d: peak %zu MB\n", c, peak[c] >> 20); for (auto& c : calls) fprintf(stderr, "fakecuda: %7ld x %9.1f ms %s\n", c.second.n, c.second.ms, c.first.c_str()); } } } bye;

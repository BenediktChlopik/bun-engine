// A libnvrtc.so whose "cubin" is the path of a CPU library made by cc.sh.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <functional>
#include <unistd.h>
#include <sys/stat.h>
#include <dlfcn.h>
#define API extern "C" __attribute__((visibility("default"))) int
struct Prog { std::string src, out, log; };
API nvrtcVersion(int* a, int* b) { *a = 12; *b = 8; return 0; }
API nvrtcCreateProgram(Prog** p, const char* src, const char*, int, const char* const*, const char* const*) { *p = new Prog{src, "", ""}; return 0; }
API nvrtcCompileProgram(Prog* p, int n, const char* const* o) {
    std::string arch = "sm_75";
    for (int i = 0; i < n; i++) if (const char* e = strstr(o[i], "architecture=")) arch = e + 13;
    Dl_info di; dladdr((void*)nvrtcVersion, &di);
    std::string dir(di.dli_fname); dir = dir.substr(0, dir.rfind('/'));
    char id[64]; snprintf(id, sizeof id, "%016zx", std::hash<std::string>()(p->src + arch));
    const char* keep = getenv("FK_CACHE"); std::string cache = keep ? keep : dir + "/cache"; mkdir(cache.c_str(), 0755);
    std::string cu = cache + "/" + id + ".cu"; p->out = cache + "/" + id + ".so";
    if (access(p->out.c_str(), R_OK) == 0) return 0;
    FILE* f = fopen(cu.c_str(), "w"); fwrite(p->src.data(), 1, p->src.size(), f); fclose(f);
    if (system((std::string(getenv("FK_SRC") ? getenv("FK_SRC") : dir) + "/cc.sh " + cu + " " + arch + " " + p->out + " 1>&2").c_str())) { p->log = "cc.sh failed"; return 6; }
    return 0;
}
API nvrtcGetProgramLogSize(Prog* p, size_t* n) { *n = p->log.size() + 1; return 0; }
API nvrtcGetProgramLog(Prog* p, char* s) { strcpy(s, p->log.c_str()); return 0; }
API nvrtcGetCUBINSize(Prog* p, size_t* n) { *n = p->out.size() + 1; return 0; }
API nvrtcGetCUBIN(Prog* p, char* s) { memcpy(s, p->out.c_str(), p->out.size() + 1); return 0; }
API nvrtcDestroyProgram(Prog** p) { delete *p; *p = nullptr; return 0; }

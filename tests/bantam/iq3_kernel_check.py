#!/usr/bin/env python3
"""The kernels of patches/fast-engine/03 against vecdotq.cuh, without a GPU: the functions are cut out of the patched llama.cpp and
compiled for the CPU with stand-ins for the CUDA intrinsics. Random blocks must give the same bits.

  iq3_kernel_check.py [--llama DIR]   DIR: llama.cpp with the patches of build-fast (default: runs/bantam/llama.cpp-fast)
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# (file below ggml/src/ggml-cuda, function), in the order in which the harness needs them
CUT = [("quantize-unpack.cuh", "get_int_b2"), ("quantize-unpack.cuh", "get_int_b4"), ("quantize-unpack.cuh", "unpack_ksigns"),
       ("vecdotq.cuh", "vec_dot_iq3_xxs_q8_1"), ("vecdotq.cuh", "vec_dot_iq3_s_q8_1"),
       ("mmvq.cu", "mmvq_expand_sign_nibble"), ("mmvq.cu", "mmvq_apply_signs_nibble"),
       ("mmvq.cu", "vec_dot_iq3_xxs_q8_1_lut"), ("mmvq.cu", "vec_dot_iq3_s_q8_1_lut")]

SHIMS = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#define __device__
#define __forceinline__ inline
struct int2 { int x, y; };
static int2 make_int2(int x, int y) { return {x, y}; }
static uint32_t __popc(uint32_t v) { return __builtin_popcount(v); }
static uint32_t __vsub4(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (int i = 0; i < 32; i += 8) r |= (((a >> i) - (b >> i)) & 0xffu) << i;
    return r;
}
static uint32_t __vcmpne4(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (int i = 0; i < 32; i += 8) if (((a >> i) & 0xff) != ((b >> i) & 0xff)) r |= 0xffu << i;
    return r;
}
static int ggml_cuda_dp4a(int a, int b, int c) {
    for (int i = 0; i < 32; i += 8) c += int(int8_t(a >> i)) * int(int8_t(b >> i));
    return c;
}
static float __half2float(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    if (exp == 0) return (h & 0x8000 ? -1.0f : 1.0f) * man / 16777216.0f;
    const uint32_t bits = sign | (exp == 31 ? 0x7f800000u : (exp + 112) << 23) | (man << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static float __low2float(uint32_t h) { return __half2float(uint16_t(h)); }
"""

MAIN = r"""
static uint64_t state = 88172645463325252ull;
static void fill(void * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        ((uint8_t *) p)[i] = uint8_t(state >> 32);
    }
}

static int failed = 0;
static void check(const char * name, bool ok) {
    failed += !ok;
    printf("%s  %s\n", ok ? "ok  " : "FAIL", name);
}

int main() {
    // the add in mmvq_apply_signs_nibble carries into the next byte if a grid byte is 0
    bool nonzero = true, negates = true;
    const auto grid_check = [&](const uint32_t * grid, int n) {
        for (int i = 0; i < n; ++i) {
            for (int b = 0; b < 32; b += 8) nonzero &= ((grid[i] >> b) & 0xff) != 0;
            for (uint32_t nib = 0; nib < 16; ++nib) {
                const uint32_t mask = __vcmpne4((nib & 1) | ((nib & 2) << 7) | ((nib & 4) << 14) | ((nib & 8) << 21), 0);
                negates &= (uint32_t) mmvq_apply_signs_nibble(grid[i], mmvq_expand_sign_nibble(nib)) == __vsub4(grid[i] ^ mask, mask);
            }
        }
    };
    grid_check(iq3xxs_grid, 256);
    grid_check(iq3s_grid, 512);
    check("no byte of the two grids is 0", nonzero);
    check("negation by nibble equals __vsub4 for every grid entry and every sign pattern", negates);

    long xxs = 0, s = 0, bad_xxs = 0, bad_s = 0;
    for (int t = 0; t < 200000; ++t) {
        block_iq3_xxs a;
        block_iq3_s b;
        block_q8_1 q[8];
        fill(&a, sizeof(a));
        fill(&b, sizeof(b));
        fill(q, sizeof(q));
        for (int iqs = 0; iqs < 16; iqs += 2) {  // every iqs that the kernel passes (vdr 2)
            const float x0 = vec_dot_iq3_xxs_q8_1(&a, q, 0, iqs);
            const float x1 = vec_dot_iq3_xxs_q8_1_lut(&a, q, 0, iqs, iq3xxs_grid, ksigns_iq2xs);
            const float s0 = vec_dot_iq3_s_q8_1(&b, q, 0, iqs);
            const float s1 = vec_dot_iq3_s_q8_1_lut(&b, q, 0, iqs, iq3s_grid);
            bad_xxs += memcmp(&x0, &x1, 4) != 0;
            bad_s += memcmp(&s0, &s1, 4) != 0;
            ++xxs, ++s;
        }
    }
    char name[96];
    snprintf(name, sizeof(name), "IQ3_XXS: %ld of %ld dot products differ", bad_xxs, xxs);
    check(name, !bad_xxs);
    snprintf(name, sizeof(name), "IQ3_S:   %ld of %ld dot products differ", bad_s, s);
    check(name, !bad_s);
    return failed != 0;
}
"""


def cut(text, name, path):
    """the text of a static function"""
    m = re.search(r"^static [^\n;]*\b%s\(" % name, text, re.M)
    if not m:
        raise SystemExit("%s has no %s: is llama.cpp patched? (scripts/bantam.sh build-fast)" % (path, name))
    depth = 0
    for i in range(text.index("{", m.end()), len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[m.start():i + 1]
    raise SystemExit("unbalanced braces in " + path)


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--llama", default=ROOT + "/runs/bantam/llama.cpp-fast")
    a = ap.parse_args()
    src = a.llama + "/ggml/src"
    if not os.path.isfile(src + "/ggml-cuda/mmvq.cu"):
        raise SystemExit("no llama.cpp in %s (scripts/bantam.sh build-fast, or --llama DIR)" % a.llama)
    parts = []
    for file, name in CUT:
        path = src + "/ggml-cuda/" + file
        with open(path) as f:
            parts.append(cut(f.read(), name, path))
    with tempfile.TemporaryDirectory() as tmp:
        with open(tmp + "/check.cpp", "w") as f:
            f.write(SHIMS + "\n\n".join(parts) + MAIN)
        subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-std=c++17", "-I", src, tmp + "/check.cpp", "-o", tmp + "/check"], check=True)
        sys.exit(subprocess.run([tmp + "/check"]).returncode)


if __name__ == "__main__":
    main()

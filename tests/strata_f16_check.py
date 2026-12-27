#!/usr/bin/env python3
"""patches/strata/07 (prompt attention in fp16 on the CUDA cores, STRATA_PA_F16=1) on the CPU: the kernel itself, run by 128
threads a block with stand-ins for the CUDA words (strata_f16/host_cuda.hpp), against the attention in FP64.
Needs a C++20 compiler with _Float16 (GCC 12 on x86, or newer); no GPU, no model, no network. It says nothing about speed."""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNEL = "engine/src/kernels/cuda/qsa_prompt_attn_f16.cuh"


def main():
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        print("[SKIP] strata_f16: no C++ compiler")
        return 0
    with tempfile.TemporaryDirectory() as d:
        header = os.path.join(ROOT, "third_party/strata", KERNEL)  # the copy that may be edited, if it is there
        if not os.path.exists(header):
            subprocess.run(["git", "init", "-q", d], check=True)
            subprocess.run(["git", "-C", d, "apply", "--include=" + KERNEL,
                            os.path.join(ROOT, "patches/strata/07-gtx16-prompt-attention.patch")], check=True)
            header = os.path.join(d, KERNEL)
        program = os.path.join(d, "check")
        subprocess.run([cxx, "-std=c++20", "-O2", "-fno-strict-aliasing", "-pthread", "-I", os.path.join(ROOT, "tests/strata_f16"),
                        "-I", os.path.dirname(header), os.path.join(ROOT, "tests/strata_f16/check.cpp"), "-o", program], check=True)
        ok = subprocess.run([program], timeout=600).returncode == 0
    print("[%s] strata_f16" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

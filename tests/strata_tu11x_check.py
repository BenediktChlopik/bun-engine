#!/usr/bin/env python3
"""patches/strata/08 (the two Turing tensor-core instructions on the CUDA cores, for the GTX 16) on the CPU: the header of the
patch, run by 32 threads as one warp (strata_tu11x/check.cpp), against plain matrix products. Needs a C++ compiler with
pthread barriers (Linux); no GPU, no model, no network. It says nothing about speed."""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADER = "engine/include/strata/core/tu11x_mma.cuh"


def main():
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx or not sys.platform.startswith("linux"):
        print("[SKIP] strata_tu11x: needs a C++ compiler on Linux")
        return 0
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["git", "init", "-q", d], check=True)
        subprocess.run(["git", "-C", d, "apply", "--include=" + HEADER,
                        os.path.join(ROOT, "patches/strata/08-gtx16-mma-on-cuda-cores.patch")], check=True)
        program = os.path.join(d, "check")
        subprocess.run([cxx, "-std=c++17", "-O2", "-pthread", "-I", os.path.join(d, "engine/include"),
                        os.path.join(ROOT, "tests/strata_tu11x/check.cpp"), "-o", program], check=True)
        ok = subprocess.run([program], timeout=600).returncode == 0
    print("[%s] strata_tu11x" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

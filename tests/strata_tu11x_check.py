#!/usr/bin/env python3
"""patches/strata/08 (the two Turing tensor-core instructions on the CUDA cores, for the GTX 16) on the CPU: the header of the
patch, run by 32 threads as one warp (strata_tu11x/check.cpp), against plain matrix products. Needs a C++ compiler with
pthread barriers (Linux); no GPU, no model, no network. It says nothing about speed.
The header must also link when several files use it (issue 28): two files with it make one program."""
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
        source = open(os.path.join(ROOT, "tests/strata_tu11x/check.cpp")).read()
        twice = []
        for i in (1, 2):  # the stand-ins for CUDA out of check.cpp and the header, without its tests
            twice.append(os.path.join(d, "unit%d.cpp" % i))
            with open(twice[-1], "w") as f:
                f.write(source.replace("int main(", "[[maybe_unused]] static int unused_main(") + ("\nint main() { return 0; }\n" if i == 1 else ""))
        r = subprocess.run([cxx, "-std=c++17", "-O0", "-pthread", "-I", os.path.join(d, "engine/include"), "-I", os.path.join(ROOT, "tests/strata_tu11x"), *twice, "-o", program],
                           capture_output=True, text=True)
        multiple = [x for x in r.stderr.splitlines() if "multiple definition" in x and "tu11x_" in x]
        print("[%s] the header links from two files" % ("FAIL" if multiple else "PASS") + "".join("\n" + x for x in multiple))
        ok = ok and not multiple
    print("[%s] strata_tu11x" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

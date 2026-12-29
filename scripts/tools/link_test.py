#!/usr/bin/env python3
"""Can llama.cpp and Strata, both with CUDA, live in one program? (docs/plan.md, section 2, step 4)

usage: scripts/tools/link_test.py --strata BUILD --llama BUILD [--out FILE] [--lib FOLDER]

BUILD are finished Ninja build folders: Strata's (target strata, "bin/bun-engine strata build") and a llama.cpp built for this with
-DBUILD_SHARED_LIBS=OFF (target llama-server). Nothing is compiled again but a small main(). Each engine is joined into one object file, every
name in it but its own main is hidden, and both are linked into FILE: "FILE strata ..." and "FILE llama-server ..." are the two programs.
--lib: a folder with further libraries, for example libcuda.so where there is no NVIDIA driver.
"""
import argparse
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN = """#include <cstdio>
#include <cstring>
extern "C" int strata_main(int, char**);
extern "C" int llama_server_main(int, char**);
int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "strata")) return strata_main(argc - 1, argv + 1);
    if (argc > 1 && !std::strcmp(argv[1], "llama-server")) return llama_server_main(argc - 1, argv + 1);
    std::fprintf(stderr, "usage: %s strata|llama-server ...\\n", argv[0]);
    return 2;
}
"""


def run(cmd, **more):
    r = subprocess.run(cmd, capture_output=True, text=True, **more)
    if r.returncode:
        sys.exit("link_test: %s failed:\n%s" % (shlex.join(cmd)[:200], (r.stderr or r.stdout)[-3000:]))
    return r.stdout


def link_line(build, target):
    """(objects, own archives, everything else the program is linked with) of a target, from Ninja's last command for it"""
    line = run(["ninja", "-C", build, "-t", "commands", target]).strip().splitlines()[-1]
    words, objects, archives, others = shlex.split(line), [], [], []
    skip = False
    for i, w in enumerate(words):
        if skip or w in (":", "&&") or i < 3:
            skip = False
        elif w == "-o":
            skip = True
        elif w.endswith(".o"):
            objects.append(w)
        elif w.endswith(".a") and not os.path.isabs(w):
            archives += [w] if w not in archives else []
        elif w.startswith(("-l", "-L", "-Wl,-rpath")) or ".so" in w or w.endswith(".a"):
            others += [w] if w not in others else []
    return objects, archives, others


def names(file, defined=True):
    """the global symbols a file defines, without the ones that may be there several times (weak, unique)"""
    out = run(["nm", "-g", "--defined-only" if defined else "-u", file])
    return {x.split()[-1] for x in out.splitlines() if len(x.split()) == 3 and x.split()[1] in "TDBRSC"}


def part(build, target, main, folder):
    objects, archives, others = link_line(build, target)
    joined, hidden = folder + "/%s.o" % main, folder + "/%s.hidden.o" % main
    run(["ld", "-r", "--force-group-allocation", "-o", joined, *objects, "--start-group", *archives, "--end-group"], cwd=build)
    mine = names(joined)
    run(["objcopy", "--redefine-sym", "main=" + main, "--keep-global-symbol", main, joined, hidden])
    left = names(hidden)
    if left != {main}:
        sys.exit("link_test: still visible in %s: %s" % (target, sorted(left)[:5]))
    os.remove(joined)
    return hidden, mine, others


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strata", required=True)
    ap.add_argument("--llama", required=True)
    ap.add_argument("--out", default=ROOT + "/runs/linktest/engines")
    ap.add_argument("--lib")
    a = ap.parse_args()
    folder = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(folder, exist_ok=True)
    strata, s_names, s_libs = part(os.path.abspath(a.strata), "strata", "strata_main", folder)
    llama, l_names, l_libs = part(os.path.abspath(a.llama), "llama-server", "llama_server_main", folder)
    twice = sorted((s_names & l_names) - {"main"})
    print("names    : strata %d, llama.cpp %d, in both %d%s" % (len(s_names), len(l_names), len(twice), " (%s ...)" % ", ".join(twice[:4]) if twice else ""))
    with open(folder + "/main.cpp", "w") as f:
        f.write(MAIN)
    libs = list(dict.fromkeys(s_libs + l_libs))
    if any("libcudart.so" in x for x in libs):  # one CUDA runtime for both
        libs = [x for x in libs if "cudart_static" not in x]
    # an archive outside the build folders is given twice, since it may need one that stands before it
    run([os.environ.get("CXX", "c++"), "-O1", folder + "/main.cpp", strata, llama, *(["-L" + a.lib] if a.lib else []), "-Wl,--start-group", *libs, "-Wl,--end-group",
         *(["-Wl,-rpath," + os.path.abspath(a.lib)] if a.lib else []), "-fopenmp", "-lpthread", "-ldl", "-lrt", "-o", a.out], cwd=os.path.abspath(a.llama))
    for f in (strata, llama):
        os.remove(f)
    print("linked   : %s, %.0f MB" % (a.out, os.path.getsize(a.out) / 1e6))
    apart = cuda_files(a.strata + "/strata") + cuda_files(a.llama + "/bin/llama-server")
    print("CUDA     : %d compiled CUDA files register their kernels, %d in the two programs apart" % (cuda_files(a.out), apart))
    if cuda_files(a.out) != apart:
        sys.exit("link_test: CUDA code was lost")


def cuda_files(file):
    """how many compiled .cu files a program registers with the CUDA runtime"""
    return sum("__sti____cudaRegisterAll" in x for x in run(["nm", file]).splitlines())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The kernels of patches/rustingstrata (06 to 09, 54, 56 to 58, 61) without a card: compiled with g++ and run thread by thread on a stand-in for CUDA.
It finds wrong results and data races between the lanes of a warp; it says nothing about speed. Needs g++ and an x86 CPU with AVX2."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__)) + "/rusting_kernels"
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import engines  # noqa: E402

TABLES = (("unsigned long long", "iq2xs_grid"), ("unsigned long long", "iq2xxs_grid"), ("unsigned long long", "iq2s_grid"), ("unsigned long long", "iq1s_grid"),
          ("unsigned int", "iq3xxs_grid"), ("unsigned int", "iq3s_grid"), ("unsigned char", "ksigns_iq2xs"), ("signed char", "kvalues_iq4nl"))


def read(path, how="r"):
    with open(path, how) as f:
        return f.read()


def prepare(folder):
    """kernels.cu as C++: the tables that the engine puts in front, shared memory of a launch as arrays, and of the assembler only the one
    tensor-core instruction that is emulated; any other asm does nothing, and nothing that is run here uses one"""
    src = read(folder + "/src/cuda/kernels.cu")
    rust = read(folder + "/src/quant/tables.rs") + read(folder + "/src/quant/mod.rs")
    out = []
    for kind, name in TABLES:
        values = re.search(r"(?:static|const) %s: \[[^\]]*\] = \[(.*?)\];" % name.upper(), rust, re.S)[1]
        values = re.sub(r"(u64|u32|u8|i8)\b", "", re.sub(r"(?<=[0-9a-fA-F])_(?=[0-9a-fA-F])", "", values))
        out.append("static const %s %s[] = {%s};\n" % (kind, name, values))
    out.append("static const float tq_lut[4096] = {};\n")
    src = re.sub(r"extern __shared__\s+([^;]*?)(\w+)\[\];", r"__shared__ \1\2[1 << 15];", src)
    src = re.sub(r"(float h2f\(u16 h\) \{) float f; asm.*?return f; \}", r"\1 return _cvtsh_ss(h); }", src)
    src = re.sub(r"(u16 f2h\(float f\) \{) u16 h; asm.*?return h; \}", r"\1 return _cvtss_sh(f, 0); }", src)
    at, word = 0, re.compile(r"\basm(?:\s+volatile)?\s*\(")
    while m := word.search(src, at):
        end, depth, text = m.end(), 1, False
        while depth:
            c = src[end]
            if text:
                end += c == "\\"
                text = c != '"'
            elif c == '"':
                text = True
            else:
                depth += (c == "(") - (c == ")")
            end += 1
        out += [src[at:m.start()], "emu_mma8816(d, a, b, s0, s1)" if "m8n8k16.row.col.s32" in src[m.start():end] else "emu_no_asm()"]
        at = end
    return "".join(out) + src[at:]


def main():
    cxx = shutil.which("g++")
    if not cxx or "avx2" not in read("/proc/cpuinfo"):
        print("skipped: needs g++ and AVX2")
        return 0
    engines.ready("rustingstrata")
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/all.h", "w") as f:
            f.write(prepare(ROOT + "/third_party/rustingstrata"))
        builds = [subprocess.Popen([cxx, "-std=c++20", "-O1", "-march=native", "-w", "-fpermissive", "-I" + d, "-I" + HERE, HERE + "/kernels.cpp", "-o", d + "/" + name, *flags])
                  for name, flags in (("rtx20", []), ("gtx16", ["-DDP4A"]), ("top2", ["-DDP4A", "-DSTRATA_ROUTE_TOP=2", "-DSTRATA_ROWS_IQ3=1"]),
                                    # 56 to 58: rows read together, as an RTX 20 and as a GTX 16; the first one with the fused stream kernels
                                    ("rows1", ["-DSTRATA_ROWS_DENSE=1", "-DSTRATA_HC_FUSE=1", "-DSTRATA_HC_BF16=1", "-DSTRATA_PF_HC=1",
                                               "-DSTRATA_QSA_INDEX_FUSE=1"]),
                                    ("rows2", ["-DDP4A", "-DSTRATA_ROWS_DENSE=2"]), ("rows4", ["-DSTRATA_ROWS_DENSE=4", "-DSTRATA_HC_FUSE=1"]))]
        failed = any([b.wait() for b in builds])
        print("%s compiled with g++" % ("FAIL" if failed else "ok  "))
        if failed:
            return 1
        for name in ("rtx20", "gtx16", "top2", "rows1", "rows2", "rows4"):  # top2: STRATA_ROUTE_NEAR=F,2, the two strongest experts stay the model's choice; and STRATA_ROWS_IQ3=1
            r = subprocess.run([d + "/" + name, d + "/%s.bin" % name], capture_output=True, text=True)
            print("%s %s:\n%s" % ("FAIL" if r.returncode else "ok  ", name, "".join("       %s\n" % x for x in r.stdout.splitlines())), end="")
            failed |= r.returncode != 0
        with open(d + "/rtx20.bin", "rb") as a, open(d + "/gtx16.bin", "rb") as b:
            same = a.read() == b.read()
        print("%s prompts: int8 tensor cores (RTX 20) and dp4a (GTX 16) give the same bits" % ("ok  " if same else "FAIL"))
        rows = {read(d + "/%s.bin.rows" % name, "rb") for name in ("rtx20", "gtx16", "rows1", "rows2", "rows4")}
        print("%s STRATA_ROWS_DENSE=1, 2 and 4 give the bits of row by row" % ("ok  " if len(rows) == 1 else "FAIL"))
    return int(failed or not same or len(rows) != 1)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Count the CUDA kernel launches of one decode token of Qwen4-35B-A3B, without a GPU, a model or a CUDA toolkit.

usage: count_launches.py LLAMA_DIR [--arch 610,800] [--types ud|bf16|same] [--layers 0,3] [--work DIR]
LLAMA_DIR is a llama.cpp source tree with a shared-library build in build/bin (CPU is enough). It is only read.
The model is a header without weights (a sparse file), loaded with no_alloc. The graph is the one libllama builds for one token. The fusions
are decided by llama.cpp's own fusion.cu (count_launches.cpp compiles it with stubs). See docs/gpu-launches.md for what that leaves out.
--arch:  the compiled CUDA architectures; 610,800 is what bun-engine llama build uses, 610,750,800 adds Turing
--types: ud = the types that explain Bantam's profile (hyper-connections Q8_0, router quantized; a deduction, see the doc);
         bf16 = the trunk types of AitherZeal. The routed experts are IQ3 in both;
         same = ud with the experts in the shared expert's type (Q4_K), which lets the routed + shared expert fusion match
"""
import argparse
import collections
import glob
import os
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
Q8_0, Q4_K, Q6_K = 8, 12, 14


def write_model(path, types):
    sys.path.insert(0, os.path.join(HERE, "..", "tests", "bantam"))
    argv, sys.argv = sys.argv, ["x", path, "1", "iq3"]
    try:
        import make_synthetic_model as m
        m.BLK[Q8_0] = (32, 34)
        m.fill = lambda *a: b""  # shapes only: the file stays a hole
        real = m.tensors

        def ud():
            out = []
            for n, ty, ne in real():
                if types == "same" and re.search(r"_exps\.|(gate|up)_shexp\.", n):
                    ty = Q4_K
                elif re.search(r"hc_\w+_(up|down_inject)|ssm_beta_alpha", n):
                    ty = Q8_0
                elif re.search(r"ffn_gate_inp\.|attn_[qkv]\.", n):
                    ty = Q6_K
                out.append((n, ty, ne))
            return out
        if types != "bf16":
            m.tensors = ud
        m.main()
    finally:
        sys.argv = argv


def build(llama, work, arch):
    src, inc = os.path.join(llama, "ggml/src/ggml-cuda"), os.path.join(work, "cuda")
    os.makedirs(os.path.join(inc, "vendors"), exist_ok=True)
    for f in glob.glob(src + "/*.cuh") + glob.glob(src + "/vendors/cuda.h") + [src + "/fusion.cu"]:
        text = re.sub(r"<<<.*?>>>", "", open(f).read(), flags=re.S)  # kernel launches in headers: never called here
        open(os.path.join(inc, os.path.relpath(f, src)), "w").write(text)
    for f in ("cuda_runtime.h", "cuda.h", "cublas_v2.h", "cublasLt.h", "cuda_bf16.h", "cuda_fp16.h", "cuda_fp8.h", "cuda_fp4.h"):
        open(os.path.join(inc, f), "w").write('#pragma once\n#include "%s"\n' % os.path.join(HERE, "count_launches.stubs.h"))
    old = [] if os.path.exists(src + "/common-arch.cuh") else ["-DOLD"]
    exe, lib = os.path.join(work, "count"), os.path.join(llama, "build/bin")
    cmd = ["g++", "-std=c++17", "-O0", "-w", "-fpermissive", "-DGGML_CUDA_NO_VMM", "-D__CUDA_ARCH_LIST__=" + arch] + old
    cmd += ["-I" + p for p in (inc, *(os.path.join(llama, d) for d in ("ggml/include", "ggml/src", "include", "src")))]
    cmd += ["-x", "c++", os.path.join(inc, "fusion.cu"), os.path.join(HERE, "count_launches.cpp"), "-x", "none", "-L" + lib, "-lllama", "-lggml",
            "-lggml-cpu", "-lggml-base", "-Wl,-rpath," + lib, "-Wl,--unresolved-symbols=ignore-in-object-files", "-o", exe]
    subprocess.run(cmd, check=True)
    return exe


def groups(rows):
    """layer and part of every launch group, from the order of the graph"""
    layer, part, out = -1, "input", []
    for r in rows:
        ops, name, w = r[5].split("+"), r[6], r[7]
        m = re.search(r"blk\.(\d+)\.(\w+)", w)
        if m and m[2].startswith("ple_"):
            part, layer = "n-gram embedding (layer 1)", 1
        if m and m[2] in ("hc_attn_norm", "hc_ffn_norm"):
            layer, part = int(m[1]), "hyper-connections"
            after = ("full attention" if layer % 4 == 3 else "delta-net") if "attn" in m[2] else "router"
        if "output_hc_norm" in w:
            layer, part = 40, "output"
        here = part
        if "cache_ple" in name:
            here = "n-gram embedding (layer 1)"
        elif "DSV4_HC_POST" in ops or (ops[0] in ("SIGMOID", "SCALE") and part in ("delta-net", "full attention", "shared expert") and prev_end(rows, r)):
            here = "hyper-connections"
        elif ops[0] == "MUL_MAT_ID" or "ffn_moe_weighted" in name:
            here = "expert FFN"
        elif m and "shexp" in m[2]:  # layer 0's come after the first matmuls of the n-gram embedding
            layer, here = int(m[1]), "shared expert"
            part = here
        out.append((layer, here))
        if "DSV4_HC_PRE" in ops and layer < 40:
            part = after
    return out


def prev_end(rows, r):  # an unfused SIGMOID / SCALE right in front of HC_POST belongs to it
    i = rows.index(r)
    return any(x[5] == "DSV4_HC_POST" for x in rows[i + 1:i + 3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("llama")
    ap.add_argument("--arch", default="610,800")
    ap.add_argument("--types", choices=("ud", "bf16", "same"), default="ud")
    ap.add_argument("--layers", default="", help="also list every launch of these layers")
    ap.add_argument("--work", help="keep the build here")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = a.work or tmp
        os.makedirs(work, exist_ok=True)
        model = os.path.join(work, "header.gguf")
        write_model(model, a.types)
        run = subprocess.run([build(os.path.abspath(a.llama), work, a.arch), model], capture_output=True, text=True)
        os.unlink(model)
        if run.returncode:
            raise SystemExit(run.stderr[-2000:] or "count failed")
    rows = [x.split("\t") for x in run.stdout.splitlines() if x.count("\t") == 7]
    where = groups(rows)
    parts, kinds, layers = collections.OrderedDict(), collections.Counter(), collections.defaultdict(set)
    for r, (layer, part) in zip(rows, where):
        parts[part] = parts.get(part, 0) + int(r[2])
        layers[part].add(layer)
        for k in filter(None, r[4].split("+")):
            kinds[k] += {"TOP_K": 8, "FLASH_ATTN": 2}.get(k, 0 if k == "memcpy" else 1)
    print("%-28s %8s %7s %9s" % ("part", "launches", "layers", "per layer"))
    for p, n in parts.items():
        print("%-28s %8d %7d %9.1f" % (p, n, len(layers[p]), n / len(layers[p])))
    print("%-28s %8d" % ("total", sum(parts.values())))
    print("\nby kernel: " + ", ".join("%s %d" % x for x in kinds.most_common()))
    for want in filter(None, a.layers.split(",")):
        print("\nlayer %s: launches, kernels, ops that they cover" % want)
        for r, (layer, part) in zip(rows, where):
            if layer == int(want):
                print("  %-18s %2s  %-26s %s" % (part, r[2], r[4], r[5]))
    print(run.stderr.strip().splitlines()[-1], file=sys.stderr)


if __name__ == "__main__":
    main()

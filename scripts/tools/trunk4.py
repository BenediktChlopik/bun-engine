#!/usr/bin/env python3
"""A copy of the model with the big matrices outside the experts at 4 bits (Q4_K) instead of 6 and 8. Started by: bin/bun-engine trunk4

  bin/bun-engine trunk4 [--in FIRST.gguf] [--out FILE.gguf] [--bin LLAMA_BIN] [--dry-run]

docs/plan.md, new FPGA core, step 8: the new FPGA core would read less per step, but the answers get weaker by an unknown amount. This makes the file to measure that
with, on the GPUs, before anything is built on it. Experts, router, norms, embeddings, hyper-connections, n-gram layer and draft layer keep their
bytes. The default input is UD-IQ3_XXS from "bin/bun-engine download"; llama-quantize of "bin/bun-engine llama build" is built if it is missing.
"""
import argparse
import glob
import os
import shutil
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import launchlib as lib  # noqa: E402
from launchlib import say  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LLAMA = ROOT + "/runs/llama.cpp/build"
QUANT = os.environ.get("QUANT_NAME", "UD-IQ3_XXS")
# ggml's type numbers and the names llama-quantize knows them by
NAMES = {0: "f32", 1: "f16", 2: "q4_0", 6: "q5_0", 8: "q8_0", 12: "q4_K", 14: "q6_K", 18: "iq3_xxs", 21: "iq3_s", 23: "iq4_xs", 30: "bf16"}
WIDE = (0, 1, 8, 14, 30)  # more than 4 bits: what is worth converting


def to_4bit(name, shape, kind, draft_from):
    """does the new core read this matrix in every step at 6 bits or more, outside the experts?"""
    if kind not in WIDE or len(shape) < 2 or any(x in name for x in ("_exps", "hc_", "gate_inp", "embd", "ple_", "nextn", "indexer.")):
        return False
    if name.startswith("blk.") and draft_from and int(name.split(".")[1]) >= draft_from:
        return False
    n = 1
    for d in shape:
        n *= d
    return n > 200000


def model_files(first):
    """all files of a split model"""
    return sorted(glob.glob(first.replace("-00001-of-", "-*-of-"))) if "-00001-of-" in first else [first]


def plan(path):
    """(lines for --tensor-type-file, [(name, old type)] of what changes)"""
    kv, _ = lib.read_gguf(path)
    draft = lib.field(kv, "nextn_predict_layers", 0)
    draft_from = lib.field(kv, "block_count", 0) - draft if draft else 0
    lines, changed = [], []
    for p in model_files(path):
        for name, shape, kind in lib.read_gguf(p)[1]:
            if kind not in NAMES:
                raise SystemExit("%s: tensor type %d is not supported here" % (name, kind))
            change = to_4bit(name, shape, kind, draft_from)
            if change:
                changed.append((name, NAMES[kind]))
            lines.append("^%s$=%s" % (name.replace(".", "\\."), "q4_K" if change else NAMES[kind]))
    return lines, changed


def dummy_imatrix(path):
    """llama-quantize refuses IQ3_XXS tensors without an importance matrix, even the ones it only copies; with a matrix that names no tensor of the
    model it copies them and converts the others without one (llama.cpp's old .dat format: entries, then name, calls, number of values, values)"""
    name = b"trunk4.none"
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", 1, len(name)) + name + struct.pack("<iif", 1, 1, 1.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src")
    ap.add_argument("--out")
    ap.add_argument("--bin", help="folder with llama-quantize")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.src:
        folder = (os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth") + "/" + QUANT
        found = sorted(glob.glob(folder + "/*-00001-of-*.gguf"))
        if not found:
            raise SystemExit("no model in %s: bin/bun-engine download %s, or --in FILE" % (folder, QUANT))
        a.src = found[0]
    out = a.out or ROOT + "/runs/trunk4/" + os.path.basename(a.src).split("-00001-of-")[0].replace(".gguf", "") + "-trunk4.gguf"
    if os.path.abspath(out) == os.path.abspath(a.src):
        raise SystemExit("--out must not be the input")
    lines, changed = plan(a.src)
    say("model   : %s" % a.src)
    say("to Q4_K : %d matrices (%s), e.g. %s" % (len(changed), ", ".join(sorted({t for _, t in changed})) or "none", ", ".join(n for n, _ in changed[:3]) or "-"))
    say("kept    : %d tensors, byte for byte" % (len(lines) - len(changed)))
    bin_dir = a.bin or LLAMA + "/bin"
    quantize = bin_dir + "/llama-quantize"
    cmd = [quantize, "--allow-requantize", "--imatrix", out + ".imatrix", "--tensor-type-file", out + ".types", a.src, out, "Q4_K"]
    if a.dry_run:
        say("command : " + " ".join(cmd))
        return
    if not changed:
        raise SystemExit("nothing to convert in this model")
    if not os.access(quantize, os.X_OK):
        if a.bin or not os.path.isdir(LLAMA):
            raise SystemExit("no %s: run bin/bun-engine llama build first" % quantize)
        say("building llama-quantize")
        subprocess.run(["cmake", "--build", LLAMA, "-j", str(os.cpu_count()), "--target", "llama-quantize"], check=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    need = sum(os.path.getsize(p) for p in model_files(a.src))
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(out))).free
    if free < need:
        raise SystemExit("not enough disk: the new file needs about %.0f GB, %.0f GB are free" % (need / 1e9, free / 1e9))
    with open(out + ".types", "w") as f:
        f.write("\n".join(lines) + "\n")
    dummy_imatrix(out + ".imatrix")
    ok = subprocess.run(cmd).returncode == 0
    for helper in (out + ".types", out + ".imatrix"):
        os.remove(helper)
    if not ok:
        if os.path.exists(out):
            os.remove(out)  # half a model must not stay
        raise SystemExit("llama-quantize failed")
    old = {n: t for p in model_files(a.src) for n, _, t in lib.read_gguf(p)[1]}
    say("ready   : %s (%d matrices changed to 4 bits)" % (out, sum(old[n] != t for n, _, t in lib.read_gguf(out)[1])))
    say("compare : cmake --build %s --target llama-perplexity, then llama-perplexity -m FILE -f TEXT.txt for both files, same text of" % os.path.dirname(bin_dir))
    say("          at least twice the context (-c) in tokens; lower is better")


if __name__ == "__main__":
    main()

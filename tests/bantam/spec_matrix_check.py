#!/usr/bin/env python3
"""Which combinations of engine, --dflash, --mtp, --experts and boards does "bun-engine cluster" start, and are the boards used?

Runs copies of the real scripts against stand-in binaries and an empty model file (GGUF header only): two GPUs, 0 or 4 boards.
Checks plans and command lines, not llama.cpp. No model, GPU or board needed. With --table it prints every combination.
"""
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = HERE + "/../../scripts"
SERVER = r'''#!/usr/bin/env python3
import json, os, sys
if "--list-devices" in sys.argv:
    print("Available devices:\n  CUDA0: NVIDIA GeForce RTX 2060 (6144 MiB, 5800 MiB free)\n  CUDA1: NVIDIA GeForce GTX 1660 (6144 MiB, 5800 MiB free)")
    if os.environ.get("GGML_BACKEND_PATH"):
        print("  BUN_ENGINE: bun-engine experts (0 MiB, 0 MiB free)")
else:
    json.dump({"bin": sys.argv[0], "args": sys.argv[1:], "env": {k: v for k, v in os.environ.items() if k.startswith(("BUN_ENGINE_", "GGML_BACKEND"))}}, open(os.environ["SPEC_OUT"], "w"))
'''
# 100 MiB per layer, 320 MiB for the experts of a layer that no -ot rule moves to the host, 600 MiB for the context
FIT = r'''#!/usr/bin/env python3
import re, sys
a = sys.argv[1:]
opt = lambda k: a[a.index(k) + 1]
rules = [re.compile(a[i + 1].rsplit("=", 1)[0]) for i, x in enumerate(a) if x == "-ot"]
devs = opt("--device").split(",")
ts = [int(x) for x in opt("-ts").split(",")] if "-ts" in a else [41]
il = 0
for d, n in zip(devs, ts):
    mib = sum(100 + 320 * (i < 40 and not any(r.search("blk.%d.ffn_up_exps.weight" % i) for r in rules)) for i in range(il, il + n))
    il += n
    print(d, mib, 300, 300)
'''


def gguf(path, layers=40, draft_block=True):
    s = lambda x: struct.pack("<Q", len(x)) + x.encode()
    n = layers + draft_block
    kv = [s("qwen4exp." + k) + struct.pack("<II", 4, v) for k, v in (("block_count", n), ("nextn_predict_layers", int(draft_block)))]
    t = [s("blk.%d.ffn_%s_exps.weight" % (i, k)) + struct.pack("<I3QIQ", 3, *((512, 2048) if k == "down" else (2048, 512)), 256, 18, 0)
         for i in range(n) for k in ("gate", "up", "down")]
    with open(path, "wb") as f:
        f.write(struct.pack("<IIQQ", 0x46554747, 3, len(t), len(kv)) + b"".join(kv + t))


def install(root):
    """the scripts of this repository with everything that they expect next to them"""
    for d in ("bin", "scripts", "build-bantam", "build-fast", "third_party/bantam/llama.cpp/build/bin", "runs/bantam/llama.cpp-fast/build/bin"):
        os.makedirs(root + "/" + d)
    shutil.copy(SCRIPTS + "/../bin/bun-engine", root + "/bin/bun-engine")
    for f in ("cluster.py", "launchlib.py", "bantam_layers.py", "make_trunk_gguf.py", "tune.py", "bench_tps.py"):
        shutil.copy(SCRIPTS + "/" + f, root + "/scripts/" + f)
    for d in ("third_party/bantam/llama.cpp/build/bin", "runs/bantam/llama.cpp-fast/build/bin"):
        for name, text in (("llama-server", SERVER), ("llama-fit-params", FIT)):
            with open("%s/%s/%s" % (root, d, name), "w") as f:
                f.write(text)
            os.chmod(f.name, 0o755)
    for d in ("build-bantam", "build-fast"):
        open(root + "/" + d + "/libggml-bun-engine.so", "w").close()
    gguf(root + "/model.gguf")
    gguf(root + "/draft.gguf", 5, False)
    # a machine with plenty of RAM: cluster.py reads the real /proc/meminfo, so make the experts look small enough
    path = root + "/scripts/cluster.py"
    text = open(path).read()
    assert text.count('open("/proc/meminfo").read()') == 1
    with open(path, "w") as f:
        f.write(text.replace('open("/proc/meminfo").read()', '"MemTotal: %d kB" % (int(os.environ["SPEC_RAM_GIB"]) << 20)'))


def start(root, engine, cards, *args, ram="64", **env):
    """(exit code, output, what the stand-in server was started with or None)"""
    out = root + "/started.json"
    if os.path.exists(out):
        os.remove(out)
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("BUN_ENGINE_", "GGML_BACKEND", "LLAMA_ARG_", "Q4_")) and k not in ("CPU_SHARE", "CPU_BW", "MTP_N", "DFLASH_N", "THREADS")}
    e = dict(clean, ENGINE=engine, CARDS=str(cards), CLUSTER_MODEL=root + "/model.gguf", DFLASH_MODEL=root + "/draft.gguf", SPEC_OUT=out, SPEC_RAM_GIB=ram,
             PYTHONDONTWRITEBYTECODE="1", **env)
    p = subprocess.run([sys.executable, root + "/bin/bun-engine", "cluster", *args], env=e, capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout + p.stderr, json.load(open(out)) if os.path.exists(out) else None


def boards(run):
    """what the boards do according to the command line and the environment"""
    env, a = run["env"], run["args"]
    if "BUN_ENGINE_LAYERS" not in env:
        return "idle"
    n = len(env["BUN_ENGINE_LAYERS"].split(","))
    if env.get("BUN_ENGINE_MISSES") == "1":
        return "misses of %d layers" % n if float(a[a.index("--moe-cache-cpu-share") + 1]) > 0 else "idle"
    return "%d layers" % n if any(x.endswith("=BUN_ENGINE") for x in a) else "idle"


def table(root):
    print("| Engine | Boards | Draft | --experts | Result |\n|---|---|---|---|---|")
    for engine in ("bantam", "fast"):
        for cards in (0, 1, 4):
            for draft in ([], ["--mtp"], ["--dflash"], ["--mtp", "--dflash"]):
                for mode in ("auto", "cache", "main", "misses", "place"):
                    code, text, run = start(root, engine, cards, "--experts", mode, *draft)
                    result = "starts, boards: " + boards(run) if run else "refused: " + (text.strip().splitlines() or ["?"])[-1]
                    print("| %s | %d | %s | %s | %s |" % (engine, cards, " ".join(draft) or "-", mode, result))


def main():
    results = []

    def check(name, ok, text=""):
        results.append(bool(ok))
        print("[%s] %s" % ("PASS" if ok else "FAIL", name))
        if not ok:
            print(text)

    with tempfile.TemporaryDirectory() as root:
        install(root)
        if "--table" in sys.argv:
            return table(root)
        has = lambda run, *x: run and " ".join(x) in " ".join(run["args"])

        # the combination of docs/agent-tasks.md 025
        code, text, run = start(root, "fast", 4, "--dflash", "--experts", "misses")
        check("fast engine, 4 boards, --dflash --experts misses starts", code == 0 and run and "llama.cpp-fast" in run["bin"], text)
        check("  the boards get the misses", run and boards(run).startswith("misses") and has(run, "--moe-cache-cpu-share 0.8"), text)
        check("  DFlash2 drafts on the main GPU", has(run, "--spec-type ngram-mod,draft-dflash2") and has(run, "-devd CUDA0"), text)
        check("  the experts are pinned (the lookup in the graph needs it)", has(run, "-lm none"), text)
        check("  threads of the plugin and the engine leave two CPUs free", run and run["env"]["BUN_ENGINE_THREADS"] == run["args"][run["args"].index("-t") + 1]
              and int(run["env"]["BUN_ENGINE_THREADS"]) <= max(1, os.cpu_count() - 2), text)
        check("  no warning about the batch size with 3 drafted tokens", "tokens per step" not in text, text)
        code, text, run = start(root, "fast", 4, "--dflash", "--experts", "misses", DFLASH_N="8")
        check("DFLASH_N=8 warns: 9 tokens leave the lookup in the graph", run and "9 tokens per step" in text, text)
        code, text, run = start(root, "fast", 4, "--dflash", "--experts", "misses", ram="16")
        check("too little RAM: starts with a warning, not pinned", run and "not enough RAM to pin" in text and not has(run, "-lm none"), text)

        code, text, run = start(root, "fast", 4, "--mtp", "--experts", "misses")
        check("--mtp --experts misses starts, the boards get the misses", run and boards(run).startswith("misses") and has(run, "draft-mtp"), text)
        for engine in ("bantam", "fast"):
            code, text, run = start(root, engine, 4, "--mtp", "--experts", "place")
            check("%s: --mtp --experts place puts the draft head on the boards" % engine, run and "40" in run["env"]["BUN_ENGINE_LAYERS"].split(","), text)
        for mode in ("cache", "main"):
            code, text, run = start(root, "fast", 4, "--dflash", "--experts", mode)
            check("--experts %s says that the boards are idle" % mode, run and boards(run) == "idle" and "boards are not used" in text, text)

        # CPU next to the boards: awake threads and extra rows only where llama.cpp computes no experts on the CPU
        extras = lambda run: run and (run["env"].get("BUN_ENGINE_SPIN_US"), run["env"].get("BUN_ENGINE_CPU_BW"))
        code, text, run = start(root, "fast", 4, "--experts", "misses")
        check("misses: the expert threads stay awake, CPU speed is measured", extras(run) == ("2000", "auto"), text)
        code, text, run = start(root, "fast", 4, "--experts", "place", "--ctx", "65536")
        check("place, nothing on the CPU: the same", "CPU     : experts of 0 layers" in text and extras(run) == ("2000", "auto"), text)
        code, text, run = start(root, "fast", 1, "--experts", "place", CPU_SHARE="0")
        check("place, layers on the CPU: neither", "experts of 0 layers" not in text and extras(run) == (None, "0"), text)
        code, text, run = start(root, "fast", 4, "--experts", "misses", CPU_BW="12", BUN_ENGINE_SPIN_US="50")
        check("CPU_BW and BUN_ENGINE_SPIN_US win", extras(run) == ("50", "12"), text)

        # refusals
        for name, want, args in (
                ("Bantam's engine with --dflash", "needs the newer engine", ("bantam", 4, "--dflash")),
                ("--dflash together with --mtp", "replaces --mtp", ("fast", 4, "--dflash", "--mtp")),
                ("--experts misses without a board", "needs a board", ("fast", 0, "--dflash", "--experts", "misses")),
                ("--miss-share 0 (idle boards)", "--miss-share must be", ("fast", 4, "--experts", "misses", "--miss-share", "0")),
                ("--cache-cpu-share with --experts misses", "--miss-share", ("fast", 4, "--experts", "misses", "--cache-cpu-share", "0.5"))):
            code, text, run = start(root, *args)
            check("refused: " + name, code != 0 and run is None and want in text, text)

        # which plugin and binary "cluster" takes (bun-engine)
        code, text, run = start(root, "fast", 4, "--dflash", "--experts", "misses")
        check("the newer engine gets the plugin that was built against it", run and run["env"]["GGML_BACKEND_PATH"].endswith("/build-fast/libggml-bun-engine.so"), text)
        shutil.rmtree(root + "/build-bantam")
        code, text, run = start(root, "fast", 4, "--dflash", "--experts", "misses")
        check("Bantam's plugin is not needed for it", run and boards(run).startswith("misses"), text)
        shutil.rmtree(root + "/runs/bantam/llama.cpp-fast")
        code, text, run = start(root, "fast", 0, "--dflash")
        check("refused: --dflash without build-fast", code != 0 and run is None and "build-fast" in text, text)

        # tune must not try --mtp and --dflash together
        sys.dont_write_bytecode = True
        spec = importlib.util.spec_from_file_location("tune", SCRIPTS + "/tune.py")
        m = importlib.util.module_from_spec(spec)
        os.environ.update(TUNE_DIR=root + "/tune", CARDS="4")
        spec.loader.exec_module(m)
        tried = []
        m.attempt = lambda c, tokens: tried.append(c) or {"gen": 20 + 5 * bool(c.get("--dflash")), "prompt": 100, "graph": True}
        argv, sys.argv = sys.argv, ["tune.py", "--dflash"]
        stdout, sys.stdout = sys.stdout, open(os.devnull, "w")
        try:
            m.main()
        finally:
            sys.stdout.close()
            sys.argv, sys.stdout = argv, stdout
        check("tune --dflash compares with --mtp, never both", any(c.get("--mtp") for c in tried) and not any(c.get("--mtp") and c.get("--dflash") for c in tried), str(tried))
    sys.exit(not all(results))


if __name__ == "__main__":
    main()

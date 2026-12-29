#!/usr/bin/env python3
"""bin/bun-engine llama tune [cluster options, e.g. --ctx 32768 --rpc HOST:PORT] [--tokens N]

Starts the model with one setting after another, measures each (bench_tps.py) and keeps a change only if it is at least 2 % faster.
CARDS, QUANT_NAME and CUDA_VISIBLE_DEVICES (one GPU: =0) apply as for "cluster". Every try loads the model again.
Writes runs/bantam/start-tuned.sh (the fastest command) and runs/bantam/tune.json (all results).
"""
import glob
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.request

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/benchmarks"]
from bench_tps import filled, measure  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE = os.environ.get("TUNE_DIR") or ROOT + "/runs/bantam"
LAUNCH = shlex.split(os.environ.get("TUNE_LAUNCH", "")) or [ROOT + "/bin/bun-engine", "cluster"]  # the tests replace it
# settings that are not options of "cluster" but variables of the environment
VARS = {"host_lookup": {"LLAMA_MOE_CACHE_IN_GRAPH": "0"},   # the cache lookup outside the GPU graph
        "short_spin": {"BUN_ENGINE_SPIN_US": "200"},       # our threads leave the CPU to llama.cpp's soon after a layer
        "fixed_rows": {"CPU_BW": "0"},                     # the CPU takes only the rows that the boards cannot hold
        "mtp2": {"MTP_N": "2"}}                            # two drafted tokens of the MTP head instead of one
# llama-server's options that "cluster" does not set, tried one by one (from a user's report, docs/bun-engine.md)
FLAGS = {"lazy": ["--lazy-mode", "on"],
         "ple_cpu": ["-ot", r"^per_layer_token_embd\.weight$=CPU"],
         "mlock": ["--load-mode", "mmap+mlock"]}
LOCAL = ("numa", "short_ngram", *FLAGS, *VARS)
KEEP = ("CARDS", "QUANT_NAME", "CUDA_VISIBLE_DEVICES", "CPU_SHARE", "THREADS", "CLUSTER_MODEL", "MTP_N", "DFLASH_N", "DFLASH_MODEL", "Q4_MODELS", "BUN_ENGINE_FPGA", "BUN_ENGINE_SPIN_US", "CPU_BW")


def dflash_file():
    return os.environ.get("DFLASH_MODEL") or (os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth") + "/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def variables(c):
    return {k: v for name in VARS if c.get(name) for k, v in VARS[name].items()}


def command(c, port=None):
    args = [x for k, v in c.items() if k not in LOCAL and v not in (None, False) for x in ([k] if v is True else [k, str(v)])]
    if port:
        args += ["--port", str(port)]
    extra = ["--numa", "isolate"] if c.get("numa") else []
    if c.get("short_ngram"):  # drafts of at most 8 tokens: longer ones leave the boards idle (docs/bantam.md)
        extra += ["--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "7"]
    extra += [x for name, flags in FLAGS.items() if c.get(name) for x in flags]
    return args + (["--"] + extra if extra else [])


def run_once(cmd, env, path, port, tokens, fill=0, runs=None, then=None, ready=None):
    """starts a server and measures it: {gen, prompt, graph, filled, long_read} or {error}; path: its output; fill: also behind a prompt of that many tokens
    runs: keeps every request; then(url): more to ask the server before it stops, its dict joins the result; ready(): called once it answers"""
    with open(path, "w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    try:
        began = time.time()
        url, end = "http://127.0.0.1:%d" % port, began + 1800
        while True:
            if p.poll() is not None:
                lines = [x for x in open(path, errors="replace").read().splitlines() if x.strip()]
                why = [x for x in lines if any(w in x.lower() for w in ("error", "failed", "does not", "no room", "not "))] or lines
                return {"error": why[-1][:200] if why else "no output"}
            try:
                health = json.load(urllib.request.urlopen(url + "/health", timeout=2))
                if health.get("status") == "ok" and health.get("loaded", True):
                    break
            except Exception:
                pass
            if time.time() > end:
                return {"error": "not ready after 30 minutes"}
            time.sleep(0.2)
        load = time.time() - began
        if ready:
            ready()
        gen, prompt = measure(url, tokens, show=False, prompt_lines=int(os.environ.get("TUNE_PROMPT_LINES", 250)), runs=runs, warm=env.get("TUNE_WARM") == "1")
        behind = []
        long = {"filled": filled(url, fill, runs=behind, show=False)} if fill else {}
        read = next((x["timings"] for x in behind if x["text"] == "log"), None)  # the long prompt itself, read cold
        if read:
            long["long_read"] = [read["prompt_n"], read["prompt_per_second"]]
        long.update(then(url) if then else {})
        log_text = open(path, errors="replace").read()
        return dict(long, gen=gen, prompt=prompt, load=load, graph="fill the cache within the graph" in log_text, misses="cache misses of" in log_text)
    except Exception as e:  # the server died or hung in the middle: a result as well
        return {"error": "%s: %s" % (type(e).__name__, e)}
    finally:
        p.terminate()
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def attempt(c, tokens):
    port = free_port()
    return run_once(LAUNCH + command(c, port), dict(os.environ, **variables(c)), STATE + "/tune.log", port, tokens)


def main():
    argv = sys.argv[1:]
    if "-h" in argv or "--help" in argv:
        raise SystemExit(__doc__)
    base, tokens = {}, 256
    while argv:
        k = argv.pop(0)
        if k in ("--port", "--dry-run", "--"):
            raise SystemExit("tune: %s is not possible here" % k)
        v = True if k in ("--mtp", "--dflash") else argv.pop(0) if argv else None
        if v is None or not k.startswith("--"):
            raise SystemExit("tune: a value is missing at " + k)
        if k == "--tokens":
            tokens = int(v)
        else:
            base[k] = v
    os.makedirs(STATE, exist_ok=True)
    cards = os.environ.get("CARDS", "")
    results, best = [], None

    def go(label, **change):
        nonlocal best
        c = dict(best["config"] if best else base)
        c.update({k if k in LOCAL else "--" + k.replace("_", "-"): v for k, v in change.items()})
        if any(r["config"] == c for r in results):
            return
        r = dict(attempt(c, tokens), label=label, config=c)
        results.append(r)
        if "error" in r:
            print("%-34s failed: %s" % (label, r["error"]), flush=True)
        else:
            old = best
            better = not old or r["gen"] > old["gen"] * 1.02
            # a bigger micro-batch is for the prompt: it only must not cost generation speed
            if old and "ub" in change:
                better = r["gen"] >= old["gen"] * 0.98 and r["prompt"] > old["prompt"] * 1.1
            print("%-34s %6.1f tok/s, prompt %5.0f tok/s%s%s" % (label, r["gen"], r["prompt"], ", cache in the graph" if r["graph"] else "", "   <- best" if better else ""), flush=True)
            if better:
                best = r
        json.dump(results, open(STATE + "/tune.json", "w"), indent=1)

    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,pcie.link.gen.max,pcie.link.width.current,memory.used", "--format=csv,noheader"], capture_output=True, text=True)
        for line in smi.stdout.splitlines():
            print("GPU     : %s  (index, name, PCIe generation, lanes, memory in use)" % line)
    except OSError:
        pass
    go("as given")
    if not best:
        raise SystemExit("nothing starts; see %s/tune.log" % STATE)
    for mode in ["cache", "main", "place"] + ["misses"] * (cards != "0"):
        if base.get("--experts") != mode:
            go("experts: " + mode, experts=mode, **({"cache_cpu_share": None} if mode == "misses" else {}))  # misses has --miss-share instead
    if best["config"].get("--dflash"):
        go("--mtp instead of --dflash", mtp=True, dflash=False)  # only one of them at a time
    else:
        go("without --mtp" if best["config"].get("--mtp") else "with --mtp", mtp=not best["config"].get("--mtp"))
    if not base.get("--dflash") and os.path.exists(dflash_file()):
        go("DFlash2 draft model", dflash=True, mtp=False)
    if best["config"].get("--experts") not in ("place", "misses"):
        for share in (0.5, 0.92, 0.99):
            go("CPU computes %.0f %% of the misses" % (100 * share), cache_cpu_share=share)
    if best.get("misses"):  # the boards compute a part of the cache misses, the rest is uploaded: what is faster here? (default 0.8)
        for share in (0.5, 0.65, 0.95, 1.0):
            go("boards compute %.0f %% of the misses" % (100 * share), miss_share=share)
    if cards != "0" and best["config"].get("--experts") not in ("cache", "main"):  # the boards work: how much CPU goes with them?
        go("expert threads sleep sooner", short_spin=True)
        go("CPU takes only leftover rows", fixed_rows=True)
    if len(glob.glob("/sys/devices/system/node/node[0-9]*")) > 1:
        go("one CPU socket (--numa isolate)", numa=True)
    if best["config"].get("--mtp") or best["config"].get("--dflash"):
        go("shorter repeated-text drafts", short_ngram=True)
    if best["graph"]:  # the lookup within the GPU graph adds kernel launches (docs/gpu-launches.md): is it worth them here?
        go("cache lookup on the host", host_lookup=True)
    for ub in (1024, 2048):
        go("--ub %d" % ub, ub=ub)
    if best["config"].get("--mtp"):
        go("MTP drafts 2 tokens", mtp2=True)
    if not base.get("--kv"):
        go("--kv q8_0", kv="q8_0")
    if not base.get("--threads"):
        go("--threads 8", threads=8)
    go("tensors read on demand (--lazy-mode on)", lazy=True)
    go("per-layer embeddings on the CPU", ple_cpu=True)
    if os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") >= 30 * 2**30:  # locking the model into RAM needs more than 16 GB
        go("model locked in RAM (mmap+mlock)", mlock=True)
    if base.get("--rpc"):
        go("without the second machine", rpc=None, experts=None)
    env = {k: os.environ[k] for k in KEEP if k in os.environ}
    env.update(variables(best["config"]))
    path = STATE + "/start-tuned.sh"
    with open(path, "w") as f:
        f.write("#!/usr/bin/env bash\n# written by bin/bun-engine tune: %.1f tok/s\n%s exec %s \"$@\"\n"
                % (best["gen"], " ".join("%s=%s" % (k, shlex.quote(v)) for k, v in env.items()), " ".join(map(shlex.quote, LAUNCH + command(best["config"])))))
    os.chmod(path, 0o755)
    print("best    : %s, %.1f tok/s (first try: %s)\nstart it: %s" % (best["label"], best["gen"], "%.1f" % results[0]["gen"] if "gen" in results[0] else "failed", path))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""scripts/launchers/cluster.py end to end: two CPU RPC servers stand in for the GPUs, a mock board for the FPGA; greedy tokens vs. llama.cpp alone.

usage: cluster_check.py --bin LLAMA_BIN --plugin SO --model MODEL.gguf --tokens PROMPT.json [--n 16] [--vram RPC0=2100,RPC1=2700] [--board-layers 2] [--mtp] [--cache | --fixed | --misses]
                        [--env NAME=VALUE ...] [--fault fail|hot]
Small --vram / --board-layers keep it within 8 GB of RAM. Exit code 0: equal up to a near tie of the reference.
With a board, the time per layer (BUN_ENGINE_TRACE) is checked too.
--fault: instead, the simulated board fails or overheats after a few jobs: that request and the next one have to end in errors.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

ap = argparse.ArgumentParser()
for x in ("bin", "plugin", "model", "tokens"):
    ap.add_argument("--" + x, required=True)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--vram", default="RPC0=2100,RPC1=2700")
ap.add_argument("--board-layers", default="2")
ap.add_argument("--mtp", action="store_true")
ap.add_argument("--misses", action="store_true", help="the board computes cache misses")
ap.add_argument("--fixed", action="store_true", help="no board: fixed layers on one GPU, an expert cache on the main GPU")
ap.add_argument("--cache", action="store_true", help="no board: the GPUs' shared expert cache instead")
ap.add_argument("--users", type=int, default=1, help="send the prompt this many times at once; every answer has to match")
ap.add_argument("--env", action="append", default=[], metavar="NAME=VALUE", help="a further setting of the cluster run, e.g. BUN_ENGINE_EXPERT_GROUPS=...")
ap.add_argument("--fault", choices=("fail", "hot"))
o = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
prompt = json.load(open(o.tokens))
clean = {k: v for k, v in os.environ.items() if not k.startswith(("BUN_ENGINE_", "GGML_BACKEND_PATH", "LLAMA_ARG_"))}


def start(name, cmd, env):
    """the server, once it answers /health, and its log"""
    log = open("/tmp/cluster_check_%s.log" % name, "w")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    for _ in range(900):
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:18096/health", timeout=2)).get("status") == "ok":
                return p, log
        except Exception:
            pass
        if p.poll() is not None:
            sys.exit("%s exited:\n%s" % (name, open(log.name).read()[-2500:]))
        time.sleep(1)
    p.kill()
    sys.exit("%s: not ready" % name)


def run(name, cmd, env, users=1):
    p, log = start(name, cmd, env)
    try:
        body = {"prompt": prompt, "n_predict": o.n, "temperature": 0, "return_tokens": True, "cache_prompt": False, "ignore_eos": True, "n_probs": 20}
        req = urllib.request.Request("http://127.0.0.1:18096/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        rs = [None] * users

        def ask(i):
            rs[i] = json.load(urllib.request.urlopen(req, timeout=1800))

        ts = [threading.Thread(target=ask, args=(i,)) for i in range(users)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        # the answer that leaves the reference first
        r = min(rs, key=lambda x: next((i for i, (a, b) in enumerate(zip(x["tokens"], ref)) if a != b), 10**6)) if users > 1 else rs[0]
    finally:
        p.terminate()
        p.wait()
    print("%-8s %s" % (name, r["tokens"]))
    return r["tokens"], [{t["id"]: t["logprob"] for t in c["top_logprobs"]} for c in r["completion_probabilities"]], open(log.name).read()


small = ["--cache-ram", "0", "--no-repack"]
if o.cache or o.misses or o.fixed:
    small += ["-lv", "4"]  # shows the cache size and hit rate
ref, prob, _ = run("alone", [o.bin + "/llama-server", "-m", o.model, "-cmoe", "-c", "512", "-np", "1", "-t", "2", "--fit", "off", "-ub", "64", "-b", "64", "--port", "18096"] + small, clean)
workers = [subprocess.Popen([o.bin + "/ggml-rpc-server", "-H", "127.0.0.1", "-p", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for p in ("18071", "18072")]
try:
    time.sleep(2)
    cmd = [sys.executable, here + "/../../scripts/launchers/cluster.py", "--bin", o.bin, "--model", o.model, "--plugin", os.path.abspath(o.plugin), "--cards", "0" if o.fixed else "1", "--threads", "2",
           "--rpc", "127.0.0.1:18071,127.0.0.1:18072", "--main", "RPC1", "--vram", o.vram, "--board-layers", o.board_layers, "--ctx", str(512 * o.users), "--users", str(o.users), "--ub", "64", "--port", "18096"]
    cmd += ["--mtp"] * o.mtp + ["--experts", "cache"] * o.cache + ["--experts", "misses" if o.misses else "main" if o.fixed else "place"] * (not o.cache) + ["--"] + small
    env = dict(clean, BUN_ENGINE_FPGA="--fpga-mock", **dict(x.split("=", 1) for x in o.env))
    if o.fault:
        after = 640 * int(o.board_layers) + 8  # the uploads at load time (write and read back 320 matrices per layer), then a few jobs
        env["BUN_ENGINE_FPGA"] += " --fpga-mock-%s-after %d" % (o.fault, after)
        p, log = start("fault", cmd, env)
        got = []
        try:
            for i in range(2):  # the second one comes after the fault: the board must stay unused
                try:
                    body = {"prompt": prompt, "n_predict": o.n, "temperature": 0, "return_tokens": True, "cache_prompt": False}
                    req = urllib.request.Request("http://127.0.0.1:18096/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
                    got.append(json.load(urllib.request.urlopen(req, timeout=1800))["tokens"])
                except Exception as e:
                    print("request %d ended in an error: %s" % (i + 1, e))
        finally:
            p.terminate()
            p.wait()
        text = open(log.name).read()
        print("\n".join("  " + x[:170] for x in text.splitlines() if "[bun-engine] ERROR" in x or "Compute error" in x))
        ok = not got and {"fail": "error flags", "hot": "temperature"}[o.fault] in text and "stopped after an earlier fault" in text
        print("[%s] cluster: a %s board stops the answer and every later one%s" % ("PASS" if ok else "FAIL", {"fail": "failing", "hot": "hot"}[o.fault], ", but tokens came: %s" % got if got else ""))
        sys.exit(0 if ok else 1)
    trace = "/tmp/cluster_check_trace.csv"
    if os.path.exists(trace):
        os.remove(trace)
    tok, _, log = run("cluster", cmd, dict(env, BUN_ENGINE_TRACE=trace), o.users)
finally:
    for w in workers:
        w.terminate()
print("\n".join("  " + line[:150] for line in log.splitlines() if "bun-engine]" in line or line.startswith(("RPC", "FPGA", "CPU", "cache", "draft")) or "hit rate" in line or "MoE cache size" in line))
first = next((i for i, (a, b) in enumerate(zip(ref, tok)) if a != b), None)
bad = len(ref) != len(tok) or ("hit rate" if o.cache or o.fixed else "MoE layer calls on the FPGAs") not in log
if not (o.cache or o.fixed):  # one line of the trace per layer call on the board
    lines = [x.split(",") for x in open(trace).read().splitlines()] if os.path.exists(trace) else [[]]
    calls = re.search(r"experts: (\d+) MoE layer calls on the FPGAs", log)
    mode = "miss" if o.misses else "kq"
    ok = lines[0][:4] == ["t_us", "mode", "layer", "tokens"] and calls and len(lines) - 1 == int(calls[1]) and all(x[1] == mode and min(int(v) for v in x[2:]) >= 0 for x in lines[1:])
    print("time per layer: %d lines of mode %s" % (len(lines) - 1, mode) if ok else "the time per layer (BUN_ENGINE_TRACE) is missing or wrong: %d lines, %s calls" % (len(lines) - 1, calls and calls[1]))
    bad |= not ok
if first is not None:
    margin = prob[first][ref[first]] - prob[first].get(tok[first], -99)
    print("first difference at token %d, margin %.4f" % (first, margin))
    bad |= margin > 0.15
print("[FAIL] cluster" if bad else "[PASS] cluster: %d of %d tokens compared equal" % (first if first is not None else len(ref), len(ref)))
sys.exit(bad)

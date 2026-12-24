#!/usr/bin/env python3
"""Speculative decoding with the MTP draft head, its experts on the boards: the greedy tokens must not change (up to near ties).

usage: mtp_check.py --server LLAMA_SERVER --plugin SO --model MODEL.gguf --tokens PROMPT.json
                    [--layers 0,1,40] [--fpga "--fpga-mock --fpga-cards 3"] [--n 24] [--threads N]
MODEL is an ordinary quant with an MTP block (make_synthetic_model.py OUT 1 iq3mtp). Four runs: llama.cpp alone and with the plugin,
each without and with draft-mtp. --layers name the layers whose experts go to the boards; the MTP block (40) must be one of them.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
for a in ("server", "plugin", "model", "tokens"):
    ap.add_argument("--" + a, required=True)
ap.add_argument("--layers", default="0,1,40")
ap.add_argument("--fpga", default="--fpga-mock --fpga-cards 3")
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--threads", default="2")
ap.add_argument("--port", default="18097")
o = ap.parse_args()
prompt = json.load(open(o.tokens))


PROBS = {}


def run(name, plugin, spec):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRITFABRIC_", "GGML_BACKEND_PATH", "LLAMA_ARG_"))}
    if plugin:
        env.update(GGML_BACKEND_PATH=os.path.abspath(o.plugin), TRITFABRIC_LAYERS=o.layers, TRITFABRIC_FPGA=o.fpga, TRITFABRIC_THREADS=o.threads,
                   LLAMA_ARG_OVERRIDE_TENSOR=r"^blk\.(%s)\.ffn_(gate|up|down)_exps\.weight$=TRITFABRIC" % o.layers.replace(",", "|"))
    cmd = [o.server, "-m", o.model, "-ngl", "99", "-cmoe", "-c", "512", "-np", "1", "-t", o.threads, "--fit", "off", "--port", o.port,
           "--cache-ram", "0", "-ub", "64", "-b", "64", "--no-repack"]
    if spec:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]
    logname = "/tmp/mtp_check_%s.log" % name
    log = open(logname, "w")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    url = "http://127.0.0.1:%s/" % o.port
    try:
        for _ in range(900):
            try:
                if json.load(urllib.request.urlopen(url + "health", timeout=2)).get("status") == "ok":
                    break
            except Exception:
                pass
            if p.poll() is not None:
                sys.exit("server exited:\n" + open(logname).read()[-2000:])
            time.sleep(1)
        body = {"prompt": prompt, "n_predict": o.n, "temperature": 0, "return_tokens": True, "cache_prompt": False, "ignore_eos": True, "n_probs": 20}
        t0 = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request(url + "completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
        t = r.get("timings", {})
        print("%-10s %d tokens in %.0f s, drafted %s, accepted %s" % (name, len(r["tokens"]), time.time() - t0, t.get("draft_n", "-"), t.get("draft_n_accepted", "-")))
    finally:
        p.terminate()
        p.wait()
    lines = [line.rstrip() for line in open(logname) if "tritfabric]" in line]
    for line in lines:
        print("    " + line)
    PROBS[name] = [{x["id"]: x["logprob"] for x in c["top_logprobs"]} for c in r.get("completion_probabilities", [])]
    return r["tokens"], t, lines


plain, _, _ = run("plain", False, False)
ours, _, _ = run("plugin", True, False)
mtp, t, lines = run("plugin+mtp", True, True)
ctrl, _, _ = run("plain+mtp", False, True)  # control: what drafting does to llama.cpp's own output
for name, tok in (("plain", plain), ("plugin", ours), ("plain+mtp", ctrl), ("plugin+mtp", mtp)):
    print("  %-10s %s" % (name, tok))
bad = []
for name, tok, ref, key in (("plugin", ours, plain, "plain"), ("plugin+mtp", mtp, ctrl, "plain+mtp")):  # each against llama.cpp in the same mode
    first = next((i for i, (a, b) in enumerate(zip(ref, tok)) if a != b), None)
    if len(tok) != len(ref):
        bad.append("%s: %d tokens, llama.cpp alone %d" % (name, len(tok), len(ref)))
    if first is None:
        continue
    # IQ3 on the boards' Q4_K engine is not exact: a different token is accepted only where llama.cpp itself is nearly tied
    d = PROBS[key][first] if len(PROBS[key]) > first else {}
    margin = d[ref[first]] - d[tok[first]] if ref[first] in d and tok[first] in d else float("inf")
    if margin <= 0.15:
        print("near tie: %s leaves llama.cpp at token %d (margin %.4f); only %d tokens compared" % (name, first, margin, first))
    else:
        bad.append("%s differs from llama.cpp alone from token %d (margin %.4f)" % (name, first, margin))
if ctrl != plain:
    print("note: llama.cpp alone gives other tokens with drafting than without (not caused by the plugin)")
if not t.get("draft_n"):
    bad.append("nothing was drafted")
if not any(re.search(r"experts: [1-9]\d* MoE layer calls on the FPGAs", line) for line in lines):
    bad.append("no expert call reached the boards")
print("\n".join(bad))
print("[FAIL] mtp" if bad else "[PASS] mtp")
sys.exit(bool(bad))

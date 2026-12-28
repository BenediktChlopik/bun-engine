#!/usr/bin/env python3
"""End-to-end check: Bantam's llama-server + libggml-bun-engine.so against a TFTRACE1 trace of bun-engine's own engine.

usage: e2e_check.py --server LLAMA_SERVER --plugin SO --trunk TRUNK.gguf --experts ORIG.gguf --tokens PROMPT.json --trace REF.trace
                    [--fpga "OPTIONS"] [--hotness JSON] [--threads N] [--max-dlogp 0.15] [-- extra llama-server args]
Feeds the trace's tokens one position at a time (teacher forcing), so one different token does not hide the rest.
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
for a in ("server", "plugin", "trunk", "experts", "tokens", "trace"):
    ap.add_argument("--" + a, required=True)
ap.add_argument("--fpga", default="")
ap.add_argument("--hotness", default="")
ap.add_argument("--threads", default="2")
ap.add_argument("--port", default="18099")
ap.add_argument("--max-dlogp", type=float, default=0.15)
ap.add_argument("extra", nargs="*")
o = ap.parse_args()

prompt = json.load(open(o.tokens))
with open(o.trace, "rb") as f:
    assert f.read(8) == b"TFTRACE1"
    vocab, n_tok, n_rows, _ = struct.unpack("<4I", f.read(16))
    ref = struct.unpack("<%di" % n_tok, f.read(4 * n_tok))
    rows = [struct.unpack("<%df" % vocab, f.read(4 * vocab)) for _ in range(n_rows)]

env = dict(os.environ, GGML_BACKEND_PATH=os.path.abspath(o.plugin), BUN_ENGINE_EXPERTS=o.experts, BUN_ENGINE_FPGA=o.fpga,
           BUN_ENGINE_HOTNESS=o.hotness, BUN_ENGINE_THREADS=o.threads)
cmd = [o.server, "-m", o.trunk, "-ngl", "99", "-cmoe", "-ot", "^bun-engine-load-hook$=CPU", "-c", "512", "-np", "1", "-t", o.threads, "--fit", "off", "--port", o.port] + o.extra
log = open("/tmp/e2e_server.log", "w")
p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
url = "http://127.0.0.1:%s/" % o.port
bad = 0
try:
    for _ in range(900):
        try:
            if json.load(urllib.request.urlopen(url + "health", timeout=2)).get("status") == "ok":
                break
        except Exception:
            pass
        if p.poll() is not None:
            sys.exit("server exited: see /tmp/e2e_server.log")
        time.sleep(1)
    worst = 0.0
    same = ties = 0
    t0 = time.time()
    for i in range(min(n_tok, n_rows)):
        body = {"prompt": prompt + list(ref[:i]), "n_predict": 1, "temperature": 0, "n_probs": 5, "cache_prompt": True}
        r = json.load(urllib.request.urlopen(urllib.request.Request(url + "completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
        top = r["completion_probabilities"][0]["top_logprobs"]
        m = max(rows[i])
        lz = m + math.log(sum(math.exp(x - m) for x in rows[i]))
        d = max(abs(t["logprob"] - (rows[i][t["id"]] - lz)) for t in top)
        worst = max(worst, d) if d == d else float("inf")
        got = top[0]["id"]
        # llama.cpp's trunk kernels round differently from bun-engine's, so a token may flip when the reference itself is a near tie
        tie = got != ref[i] and rows[i][ref[i]] - rows[i][got] <= o.max_dlogp
        same += got == ref[i]
        ties += tie
        print("step %2d: ref %6d got %6d  max |dlogp| over top 5: %.5f%s" % (i, ref[i], got, d, "  (near tie)" if tie else ""))
    print("%d / %d greedy tokens equal (+ %d near ties), worst |dlogp| %.5f, %.1f s" % (same, n_tok, ties, worst, time.time() - t0))
    bad = same + ties != n_tok or not worst <= o.max_dlogp
finally:
    p.terminate()
    p.wait()
for line in open("/tmp/e2e_server.log"):
    if "bun-engine]" in line or "BUN_ENGINE" in line:
        print("  " + line.rstrip())
print("[FAIL] bantam e2e" if bad else "[PASS] bantam e2e")
sys.exit(bad)

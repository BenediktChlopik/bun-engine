#!/usr/bin/env python3
"""scripts/launchers/muse.py end to end: two CPU RPC servers stand in for the GPUs, mock boards for the FPGAs; greedy tokens vs. llama.cpp alone.

usage: muse_check.py --bin LLAMA_BIN --plugin SO --work DIR [--cards 2] [--cpu-rows auto|F] [--n 16] [--users 1] [--fault fail|hot]
--fault: instead, a simulated board fails or overheats after 200 descriptors: that request and the next one have to end in errors.
With boards, the time per layer (BUN_ENGINE_TRACE) is checked too.
--users N: N different prompts at the same time through muse.py --users N; every answer has to match llama.cpp alone.
Makes a random-weight Muse Glimmer with 5 instead of 52 layers but the real matrix sizes in DIR (1.5 GB; needs numpy and ~7 GB of RAM).
Exit code 0: the same tokens up to a near tie of the reference, with FFN layers on the boards.
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np

ap = argparse.ArgumentParser()
for x in ("bin", "plugin", "work"):
    ap.add_argument("--" + x, required=True)
ap.add_argument("--cards", default="2")
ap.add_argument("--cpu-rows", default="auto", help="as muse.py: share of the rows of the boards' layers that the CPU computes")
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--users", type=int, default=1)
ap.add_argument("--ternary", action="store_true", help="TQ1_0 feed-forward weights as in the muse-ternary files; use with --cards 0")
ap.add_argument("--vram", default="RPC0=1050,RPC1=1050")
ap.add_argument("--fault", choices=("fail", "hot"))
o = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
argv, sys.argv = sys.argv, sys.argv[:1]
from make_synthetic_model import ARR, BLK, BOOL, F32, FL, I32, Q4_K, Q6_K, STR, U32, fill, kv, s  # noqa: E402
sys.argv = argv
E, FF, VOCAB, LAYERS, PORT = 6656, 19968, 1024, 5, 18097


TQ1_0 = 34


def ternary_blocks(rng, n):
    """n blocks of 52 bytes of packed trits and one f16 scale"""
    b = rng.integers(0, 256, (n, 54), dtype=np.uint8)
    b[:, 52:] = np.frombuffer(np.float16(0.02).tobytes(), np.uint8)
    return b.tobytes()


def make(path):
    P = "muse-glimmer."
    k = [kv("general.architecture", STR, "muse-glimmer"), kv("general.name", STR, "synthetic")]
    k += [kv(P + a, U32, b) for a, b in [("block_count", LAYERS), ("context_length", 1048576), ("embedding_length", E), ("feed_forward_length", FF),
                                         ("attention.head_count", 32), ("attention.head_count_kv", 2), ("attention.key_length", 128),
                                         ("attention.value_length", 128), ("attention.sliding_window", 2048), ("rope.dimension_count", 128)]]
    k += [kv(P + a, FL, b) for a, b in [("attention.layer_norm_rms_epsilon", 1e-5), ("rope.freq_base", 5e5), ("logit_scale", 0.2), ("final_logit_softcapping", 20.0)]]
    k += [kv(P + "attention.sliding_window_pattern", ARR, (BOOL, [i % 4 != 3 for i in range(LAYERS)])), kv("tokenizer.ggml.model", STR, "gpt2"),
          kv("tokenizer.ggml.pre", STR, "gpt-2"), kv("tokenizer.ggml.tokens", ARR, (STR, ["<f%d>" % i for i in range(VOCAB)])),
          kv("tokenizer.ggml.token_type", ARR, (I32, [1] * VOCAB)), kv("tokenizer.ggml.merges", ARR, (STR, ["\u0120 \u0120"])), kv("tokenizer.ggml.eos_token_id", U32, 0)]
    t = [("token_embd.weight", Q4_K, [E, VOCAB]), ("output_norm.weight", F32, [E]), ("output.weight", Q6_K, [E, VOCAB])]
    for i in range(LAYERS):
        t += [("blk.%d.%s.weight" % (i, n), ty, ne) for n, ty, ne in [
            ("attn_norm", F32, [E]), ("post_attention_norm", F32, [E]), ("attn_q", Q4_K, [E, 4096]), ("attn_k", Q4_K, [E, 256]), ("attn_v", Q4_K, [E, 256]),
            ("attn_output", Q4_K, [4096, E]), ("attn_q_norm", F32, [128]), ("attn_k_norm", F32, [128]), ("attn_gate", Q4_K, [E, 4096]), ("ffn_norm", F32, [E]),
            ("post_ffw_norm", F32, [E]), ("ffn_gate", Q4_K, [E, FF]), ("ffn_up", Q4_K, [E, FF]),
            ("ffn_down", Q6_K if i == 1 else Q4_K, [FF, E])]]  # layer 1: a type the boards cannot take
    if o.ternary:
        t = [(n, TQ1_0 if ".ffn_" in n and not n.endswith("norm.weight") else ty, ne) for n, ty, ne in t]
    blk = {**BLK, TQ1_0: (256, 54)}
    size = lambda ty, ne: int(np.prod(ne)) // blk[ty][0] * blk[ty][1]
    head, off = [struct.pack("<IIQQ", 0x46554747, 3, len(t), len(k))] + k, 0
    for n, ty, ne in t:
        head.append(s(n) + struct.pack("<I%dQIQ" % len(ne), len(ne), *ne, ty, off))
        off += -(-size(ty, ne) // 32) * 32
    head = b"".join(head)
    rng = np.random.default_rng(3)
    with open(path + ".part", "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32))
        for n, ty, ne in t:
            b = ternary_blocks(rng, size(ty, ne) // 54) if ty == TQ1_0 else fill(rng, n, ty, ne)
            f.write(b + b"\0" * (-len(b) % 32))
    os.replace(path + ".part", path)


clean = {k: v for k, v in os.environ.items() if not k.startswith(("BUN_ENGINE_", "GGML_BACKEND_PATH", "LLAMA_ARG_"))}
rng = np.random.default_rng(4)
prompts = [[int(x) for x in rng.integers(1, VOCAB, 45)] for _ in range(o.users)]


def answer(prompt):
    body = {"prompt": prompt, "n_predict": o.n, "temperature": 0, "return_tokens": True, "cache_prompt": False, "ignore_eos": True, "n_probs": 20}
    req = urllib.request.Request("http://127.0.0.1:%d/completion" % PORT, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    return r["tokens"], [{t["id"]: t["logprob"] for t in c["top_logprobs"]} for c in r["completion_probabilities"]]


def start(name, cmd, env):
    """the server, once it answers /health, and its log file"""
    path = os.path.join(o.work, name + ".log")
    with open(path, "w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    for _ in range(900):
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2)).get("status") == "ok":
                return p, path
        except Exception:
            pass
        if p.poll() is not None:
            sys.exit("%s exited:\n%s" % (name, open(path).read()[-3000:]))
        time.sleep(1)
    p.kill()
    sys.exit("%s: not ready" % name)


def run(name, cmd, env, at_once=1):
    p, path = start(name, cmd, env)
    try:
        out = [None] * len(prompts)

        def ask(i):
            out[i] = answer(prompts[i])

        for first in range(0, len(prompts), at_once):
            ts = [threading.Thread(target=ask, args=(i,)) for i in range(first, min(first + at_once, len(prompts)))]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
    finally:
        p.terminate()
        p.wait()
    if None in out:
        sys.exit("%s: a request failed:\n%s" % (name, open(path).read()[-3000:]))
    for i, (tok, _) in enumerate(out):
        print("%-8s %s" % (name if i == 0 else "", tok), flush=True)
    return out, open(path).read()


os.makedirs(o.work, exist_ok=True)
model = os.path.join(o.work, "muse-synthetic-ternary.gguf" if o.ternary else "muse-synthetic.gguf")
if not os.path.exists(model):
    make(model)
small = ["--cache-ram", "0", "--no-repack"]
ref, _ = run("alone", [o.bin + "/llama-server", "-m", model, "-c", "512", "-np", "1", "-t", "2", "--fit", "off", "-ub", "64", "-b", "64", "--port", str(PORT)] + small, clean)
workers = [subprocess.Popen([o.bin + "/ggml-rpc-server", "-H", "127.0.0.1", "-p", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for p in ("18073", "18074")]
try:
    time.sleep(2)
    cmd = [sys.executable, HERE + "/../../scripts/launchers/muse.py", "--bin", o.bin, "--model", model, "--plugin", os.path.abspath(o.plugin), "--cards", o.cards, "--cpu-rows", o.cpu_rows, "--threads", "2",
           "--rpc", "127.0.0.1:18073,127.0.0.1:18074", "--main", "RPC1", "--vram", o.vram, "--ctx", str(512 * o.users), "--users", str(o.users), "--ub", "64", "--port", str(PORT), "--kv", "f16", "--"] + small
    if o.fault:
        fault = {"fail": "--fpga-mock-fail-after 200", "hot": "--fpga-mock-hot-after 200"}[o.fault]
        p, path = start("fault", cmd, dict(clean, BUN_ENGINE_FPGA="--fpga-mock " + fault))
        got = []
        try:
            for i in range(2):  # the second one comes after the fault: the boards must stay unused
                try:
                    got.append(answer(prompts[0])[0])
                except Exception as e:
                    print("request %d ended in an error: %s" % (i + 1, e))
        finally:
            p.terminate()
            p.wait()
        log = open(path).read()
        print("\n".join("  " + x[:170] for x in log.splitlines() if "[bun-engine] ERROR" in x or "Compute error" in x))
        word = {"fail": "error flags", "hot": "temperature"}[o.fault]
        ok = not got and word in log and "stopped after an earlier fault" in log
        print("[%s] muse: a %s board stops the answer and every later one%s" % ("PASS" if ok else "FAIL", {"fail": "failing", "hot": "hot"}[o.fault], ", but tokens came: %s" % got if got else ""))
        sys.exit(0 if ok else 1)
    trace = os.path.abspath(os.path.join(o.work, "trace.csv"))
    got, log = run("muse", cmd, dict(clean, BUN_ENGINE_FPGA="--fpga-mock", BUN_ENGINE_TRACE=trace), o.users)
finally:
    for w in workers:
        w.terminate()
print("\n".join("  " + x[:170] for x in log.splitlines() if "[bun-engine]" in x or x.startswith(("RPC", "FPGA", "CPU", "note", "users"))))
bad = "layer calls on the FPGAs" not in log and o.cards != "0"
share = re.search(r"^CPU rows: (\d+) %", log, re.M)
if o.cards != "0" and (not share or (int(share[1]) > 0) != ("[bun-engine] the CPU computes" in log)):
    print("the CPU's share of the plan did not arrive")
    bad = True
if o.users > 1:
    slots = set(re.findall(r"launch_slot_: id +(\d+) ", log))
    calls, tokens = map(int, re.search(r"FFN: (\d+) layer calls on the FPGAs, (\d+) tokens x layers", log).groups()) if not bad else (1, 0)
    print("slots used: %d, tokens per layer call on the boards: %.1f" % (len(slots), tokens / calls))
    bad |= len(slots) != o.users
if o.cards != "0":  # one line per layer and pass on the boards
    lines = [x.split(",") for x in open(trace).read().splitlines()] if os.path.exists(trace) else [[]]
    head = "t_us,mode,layer,tokens,copy_us,other_us,lock_us,load_us,compute_us".split(",")
    calls = re.search(r"FFN: (\d+) layer calls on the FPGAs", log)
    ok = lines[0] == head and calls and len(lines) - 1 == int(calls[1]) and all(x[1] == "dense" and min(int(v) for v in x[2:]) >= 0 for x in lines[1:])
    print("time per layer: %d lines in %s" % (len(lines) - 1, trace) if ok else "the time per layer (BUN_ENGINE_TRACE) is missing or wrong")
    bad |= not ok
same = 0
for (want, prob), (tok, _) in zip(ref, got):
    first = next((i for i, (a, b) in enumerate(zip(want, tok)) if a != b), None)
    bad |= len(want) != len(tok)
    same += first if first is not None else len(want)
    if first is not None:
        margin = prob[first][want[first]] - prob[first].get(tok[first], -99)
        print("first difference at token %d, margin %.4f" % (first, margin))
        bad |= margin > 0.05
print("[FAIL] muse" if bad else "[PASS] muse: %d of %d tokens compared equal" % (same, sum(len(x) for x, _ in ref)))
sys.exit(bad)

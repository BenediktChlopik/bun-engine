#!/usr/bin/env python3
"""benchmarks/cache_sim.py on small synthetic traces whose right answer is known. No model and no GPU needed.

usage: cache_sim_check.py [--llama LLAMA_CPP_DIR --recorder ROUTER_TRACE]
With --llama and --recorder (benchmarks/router_trace.cpp, built) also against the real engine: a tiny random MoE model, a CPU RPC server in place of the
GPU. The recorder and the engine's own trace must hold the same ids, and the simulator must count the engine's hits and misses exactly.
"""
import argparse
import contextlib
import io
import itertools
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmarks"))
import cache_sim as cs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--llama")
ap.add_argument("--recorder")
o = ap.parse_args()
bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, "  " + str(info) if info != "" else ""))


def misses(trace, slots, policy, skip=0, **kw):
    return round(cs.simulate(trace, [slots], policy, skip, **kw)[1] * (len(trace.tokens) - skip))


def one(ids, n_expert=16):  # one layer, one expert per token
    return cs.Trace(n_expert, 1, [{0: (e,)} for e in ids])


# ---- policies ----
loop = one([0, 1, 2, 3] * 25)
check("a loop over 4 experts, 3 slots: LRU never hits", misses(loop, 3, "lru") == 100)
check("the same with 4 slots: only the first round misses", misses(loop, 4, "lru") == misses(loop, 4, "lfu") == 4)
check("static set, learned in the first half: 3 of 4 hit", cs.simulate(loop, [3], "static", 48)[0] == 0.75, cs.simulate(loop, [3], "static", 48)[0])
check("ideal policy on the loop: the 3 kept experts always hit", misses(loop, 3, "belady") == 25, misses(loop, 3, "belady"))
# 0 is used three times; LRU drops it for 1, 2, LFU keeps it
seq = one([0, 0, 0, 1, 2, 0])
check("LRU evicts the oldest, LFU the rarest", (misses(seq, 2, "lru"), misses(seq, 2, "lfu")) == (4, 3))
shift = one([0, 1] * 20 + [2, 3] * 20)
check("static set of a topic that ended: no hit; with hindsight: all", (misses(shift, 2, "static", 40), misses(shift, 2, "static*", 40)) == (40, 0))
# engine: 0 gets CRF ~8 (class 3 or 2), then other experts pass through; plain LRU loses it, the engine must not
scan = one([0] * 8 + [1, 2, 3, 4, 5, 0], 16)
check("engine keeps an often used expert during a scan, LRU does not", (misses(scan, 3, "engine", warmup=False), misses(scan, 3, "lru")) == (6, 7))
check("engine starts with the first experts of the first layer", misses(one([0, 1, 2]), 3, "engine") == 0 and misses(one([3]), 3, "engine") == 1)


def exhaustive(looks, slots):
    """fewest misses over every start and every choice of what to keep"""
    keys = sorted(set(k for x in looks for k in x[3]))
    state = {frozenset(s): 0 for n in range(slots + 1) for s in itertools.combinations(keys, n)}
    for x in looks:
        new = {}
        for s, m in state.items():
            m += len(set(x[3]) - s)
            pool = s | set(x[3])
            for n in range(min(slots, len(pool)) + 1):
                for c in map(frozenset, itertools.combinations(sorted(pool), n)):
                    if m < new.get(c, 1e9):
                        new[c] = m
        state = new
    return min(state.values())


rng, wrong = random.Random(5), 0
for _ in range(150):
    t = cs.Trace(3, 2, [{la: tuple(rng.sample(range(3), 2)) for la in (0, 1)} for _ in range(5)])
    c = rng.randint(1, 4)
    looks = cs.lookups(t, [0, 1], rng.choice((1, 2)))
    wrong += sum(cs.belady(looks, c)) != exhaustive(looks, c)
check("ideal policy = exhaustive search on 150 random traces", wrong == 0, "%d differ" % wrong)
wrong = 0
for seed in range(6):
    t = cs.synth("topics" if seed % 2 else "sticky", 300, layers=4, n_expert=32, k=4, seed=seed, topic=50 * (seed % 2))
    for step in (1, 2, 4):
        m = {p: cs.simulate(t, [30], p, 100, step=step)[1] for p in cs.POLICIES}
        wrong += m["belady"] > min(m.values()) + 1e-9 or m["static*"] > m["static"] + 1e-9
check("no policy beats the ideal one, no fixed set the one chosen with hindsight", wrong == 0)
t = cs.synth("sticky", 200, layers=2, n_expert=32, k=4)
check("a cache for all experts never misses", all(misses(t, 64, p, 100) == 0 for p in ("engine", "belady", "static*")))
h = cs.simulate(t, [12], "engine", 100, cpu_share=1.0)
check("CPU share 1: every miss of the full cache stays out", h[1] == h[2] > 0, h)

# ---- steps, predictor ----
t = cs.Trace(64, 2, [{0: (4 * (i // 2) % 64, 4 * (i // 2) % 64 + 1)} for i in range(64)])  # every pair of experts serves two tokens in a row
with contextlib.redirect_stdout(io.StringIO()):
    r = cs.steps(t, ["50%"], 0)
check("distinct experts per step: 2, 2, 4, 8", [r[n][0] for n in (1, 2, 4, 8)] == [2, 2, 4, 8])
rng = random.Random(3)
perm = rng.sample(range(64), 64)
toks = []
for _ in range(1200):
    a = rng.sample(range(64), 4)
    toks.append({0: tuple(a), 1: tuple(perm[x] for x in a), 2: tuple(rng.sample(range(64), 4))})
with contextlib.redirect_stdout(io.StringIO()):
    r = cs.predict(cs.Trace(64, 4, toks), "20%", 600, ks=(4, 8))
# layer 1 follows from layer 0, layer 2 is random: (1 + k/64) / 2
check("next-layer predictor: finds a fixed rule, guesses the rest", all(abs(r["next-layer"][k] - (1 + k / 64) / 2) < 0.03 for k in (4, 8)), r["next-layer"])
check("most used experts of uniform layers: k of 64", all(abs(r["most used"][k] - k / 64) < 0.03 for k in (4, 8)), r["most used"])

# ---- files ----
tmp = tempfile.mkdtemp(prefix="cache_sim_check_")
t = cs.synth("sticky", 50, layers=3, n_expert=300, k=8)
cs.write_rtr(tmp + "/a.rtr", t)
u = cs.read_trace(tmp + "/a.rtr")
check("RTR1 file: written and read again", (u.tokens, u.batches, u.n_expert, u.k, u.synthetic) == (t.tokens, t.batches, 300, 8, True) and os.path.getsize(tmp + "/a.rtr") == 20 + 150 * 24)
with open(tmp + "/b.rtr", "wb") as f:  # weights, a batch of two tokens, then one of one token
    f.write(b"RTR1" + struct.pack("<4I", 1, 2, 16, 2))
    for tok, la, n, ids in ((0, 0, 2, (1, 2)), (1, 0, 2, (3, 4)), (0, 1, 2, (5, 6)), (1, 1, 2, (7, 8)), (2, 0, 1, (9, 10)), (2, 1, 1, (11, 12))):
        f.write(struct.pack("<IHH2H2f", tok, la, n, *ids, 0.5, 0.25))
u = cs.read_trace(tmp + "/b.rtr")
check("RTR1 file with weights and a batch", u.batches == [2, 1] and u.tokens == [{0: (1, 2), 1: (5, 6)}, {0: (3, 4), 1: (7, 8)}, {0: (9, 10), 1: (11, 12)}])
with open(tmp + "/c.mct", "wb") as f:  # two groups; the last layer runs for the last token of the batch only
    f.write(b"MCT1" + struct.pack("<3I", 2, 2, 2))
    for la in (0, 1):
        f.write(struct.pack("<3II2d3QI2Q", 0, 16, 1, la, 1.0, 1.0, 3200, 6400, 128, 2, 100, 100))
    for rec in ((0, 2, 4, 1, 2, 3, 4), (1, 2, 2, 7, 8), (0, 2, 2, 9, 10), (1, 2, 2, 11, 12)):
        f.write(struct.pack("<%di" % len(rec), *rec))
u = cs.read_trace(tmp + "/c.mct")
check("MCT1 file: groups, short last layer", u.groups == [[0], [1]] and u.batches == [2, 1] and u.tokens == [{0: (1, 2)}, {0: (3, 4), 1: (7, 8)}, {0: (9, 10), 1: (11, 12)}])


# ---- the real engine ----
def tiny_model(path, layers=6, n_expert=64, used=8, embd=64, ff=128, vocab=300, seed=1):
    """a qwen3moe GGUF with random weights: F32, the experts Q4_0"""
    rng = random.Random(seed)
    text = lambda b: struct.pack("<Q", len(b.encode())) + b.encode()
    u32 = lambda k, v: text(k) + struct.pack("<II", 4, v)
    f32 = lambda k, v: text(k) + struct.pack("<If", 6, v)
    string = lambda k, v: text(k) + struct.pack("<I", 8) + text(v)
    array = lambda k, ty, vals: text(k) + struct.pack("<IIQ", 9, ty, len(vals)) + b"".join(text(v) if ty == 8 else struct.pack("<i", v) for v in vals)
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    toks = [chr(b) for b in keep] + [chr(256 + i) for i in range(256 - len(keep))] + ["<f%d>" % i for i in range(256, vocab)]
    p = "qwen3moe."
    kvs = [string("general.architecture", "qwen3moe"), u32(p + "block_count", layers), u32(p + "context_length", 4096), u32(p + "embedding_length", embd),
           u32(p + "feed_forward_length", ff), u32(p + "expert_feed_forward_length", ff), u32(p + "attention.head_count", 2), u32(p + "attention.head_count_kv", 2),
           u32(p + "attention.key_length", 32), u32(p + "attention.value_length", 32), u32(p + "expert_count", n_expert), u32(p + "expert_used_count", used),
           f32(p + "attention.layer_norm_rms_epsilon", 1e-6), f32(p + "rope.freq_base", 1e6), string("tokenizer.ggml.model", "gpt2"),
           string("tokenizer.ggml.pre", "qwen2"), array("tokenizer.ggml.tokens", 8, toks), array("tokenizer.ggml.token_type", 5, [1] * vocab),
           array("tokenizer.ggml.merges", 8, ["\u0120 \u0120"]), u32("tokenizer.ggml.eos_token_id", vocab - 1)]
    ts = [("token_embd.weight", 0, (embd, vocab)), ("output_norm.weight", 0, (embd,)), ("output.weight", 0, (embd, vocab))]
    for i in range(layers):
        b = "blk.%d." % i
        ts += [(b + "attn_norm.weight", 0, (embd,)), (b + "ffn_norm.weight", 0, (embd,)), (b + "attn_k_norm.weight", 0, (32,)), (b + "attn_q_norm.weight", 0, (32,)),
               (b + "ffn_gate_inp.weight", 0, (embd, n_expert))]
        ts += [(b + "attn_%s.weight" % x, 0, (embd, embd)) for x in ("q", "k", "v", "output")]
        ts += [(b + "ffn_%s_exps.weight" % x, 2, (ff, embd, n_expert) if x == "down" else (embd, ff, n_expert)) for x in ("gate", "up", "down")]
    infos, data = [], b""
    for name, ty, ne in ts:
        n = 1
        for x in ne:
            n *= x
        infos.append(text(name) + struct.pack("<I%dQIQ" % len(ne), len(ne), *ne, ty, len(data)))
        if ty == 0:
            d = struct.pack("<%df" % n, *((1.0,) * n if "norm" in name else (rng.gauss(0, 1 if "embd" in name or "gate_inp" in name else 0.15) for _ in range(n))))
        else:  # Q4_0: a half float scale (0.02), 32 values of 4 bits
            d = b"".join(struct.pack("<e", 0.02) + rng.randbytes(16) for _ in range(n // 32))
        data += d + bytes(-len(d) % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(ts), len(kvs)) + b"".join(kvs) + b"".join(infos)
    with open(path, "wb") as f:
        f.write(head + bytes(-len(head) % 32) + data)


if bool(o.llama) != bool(o.recorder):
    sys.exit("--llama and --recorder belong together")
if o.llama:
    tiny_model(tmp + "/tiny.gguf")
    with open(tmp + "/p.txt", "w") as f:
        f.write("The quick brown fox jumps over the lazy dog; 40 layers, 256 experts.")
    server = subprocess.Popen([o.llama + "/build/bin/ggml-rpc-server", "-H", "127.0.0.1", "-p", "18075"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(2)
        for share, warmup in ((0.0, "1"), (0.0, "0"), (0.5, "1")):
            name = "engine, CPU share %.1f, %s start" % (share, "warm" if warmup == "1" else "cold")
            env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
            env.update(LLAMA_MOE_CACHE_TRACE=tmp + "/e.mct", LLAMA_MOE_CACHE_WARMUP=warmup)
            cmd = [o.recorder, tmp + "/r.rtr", "--weights", "-m", tmp + "/tiny.gguf", "-f", tmp + "/p.txt", "-n", "400", "--ignore-eos", "-c", "1024", "-t", "2", "-lv", "4",
                   "--fit", "off", "--no-repack", "--rpc", "127.0.0.1:18075", "-ngl", "99", "-cmoe", "--moe-cache-mib", "1", "--moe-cache-cpu-share", str(share), "-lm", "none"]
            run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
            log = run.stdout.decode(errors="replace")
            stats = re.findall(r"hits = (\d+), misses = (\d+) \((\d+) on the CPU\)", log)
            slots = re.findall(r"layers, \w+: +(\d+) slots", log)
            if run.returncode or not stats or len(slots) != 1:
                check(name, False, "exit code %d\n%s" % (run.returncode, log[-3000:]))
                break
            a, b = cs.read_trace(tmp + "/r.rtr"), cs.read_trace(tmp + "/e.mct")
            check(name + ": recorder = the engine's own trace", a.tokens == b.tokens and a.batches == b.batches, "%d tokens, %d layers" % (len(a.tokens), len(a.layers)))
            real = [sum(int(s[i]) for s in stats) for i in range(3)]
            hit, miss, left = cs.simulate(a, [int(slots[0])], "engine", 0, cpu_share=share, warmup=warmup == "1")
            sim = [round(miss * len(a.tokens) / (1 - hit) * hit), round(miss * len(a.tokens)), round(left * len(a.tokens))]
            check(name + ": simulated hits, misses, misses on the CPU = the engine's", sim == real, "%s, %s slots" % (real, slots[0]))
            if share == 0:
                check(name + ": size of the cache", b.budget(1) == [int(slots[0])])
    finally:
        server.terminate()
        server.wait()
print("[FAIL] %d checks" % bad if bad else "[PASS] cache_sim")
sys.exit(bool(bad))

#!/usr/bin/env python3
"""benchmarks/expert_groups.py on a made-up trace whose experts come in hidden fours: does it find them? No model needed.

usage: python3 tests/checks/expert_groups_check.py [-v]
"""
import json
import os
import random
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/benchmarks")
sys.dont_write_bytecode = True
import cache_sim  # noqa: E402

VERBOSE, failed = "-v" in sys.argv, []


def check(what, ok, more=""):
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", what, "" if ok else "  " + str(more)))
    if not ok:
        failed.append(what)


def trace(path, seed, hidden, tokens=600, layers=3):
    """every token takes two hidden fours of a layer, and now and then another expert instead of one of them"""
    r = random.Random(seed)
    out = []
    for _ in range(tokens):
        token = {}
        for layer in range(layers):
            a, b = r.sample(hidden[layer], 2)
            ids = a + b
            if r.random() < 0.2:
                ids[r.randrange(8)] = r.choice([e for e in range(64) if e not in ids])
            token[layer] = tuple(ids)
        out.append(token)
    cache_sim.write_rtr(path, cache_sim.Trace(64, 8, out, synthetic=True))


def run(*args):
    r = subprocess.run([sys.executable, ROOT + "/benchmarks/expert_groups.py", *args], capture_output=True, text=True, timeout=300)
    if VERBOSE:
        print(r.stdout + r.stderr)
    return r


d = tempfile.mkdtemp()
rng = random.Random(1)
hidden = []
for layer in range(3):
    ids = list(range(64))
    rng.shuffle(ids)
    hidden.append([ids[i:i + 4] for i in range(0, 64, 4)])
trace(d + "/a.rtr", 2, hidden)
trace(d + "/b.rtr", 3, hidden)
r = run(d + "/a.rtr", "--test", d + "/b.rtr", "--out", d + "/groups.json")
j = json.load(open(d + "/groups.json")) if r.returncode == 0 else {"layers": {}, "touched": {}}
found = {int(k): {frozenset(g) for g in v} for k, v in j["layers"].items()}
check("it runs", r.returncode == 0, r.stderr)
check("every hidden four is found", all(found.get(layer) == {frozenset(g) for g in hidden[layer]} for layer in range(3)))
t = j["touched"]
check("about 2.2 groups per token instead of about 6.7 (random)", t and t["found"] < 2.4 and t["random"] > 6 and t["file order"] > 6, t)
check("every expert is in exactly one group", all(sorted(e for g in v for e in g) == list(range(64)) for v in j["layers"].values()))
r = run(d + "/a.rtr")
check("without --test the end of the trace is held out", r.returncode == 0 and "540 token-layers held out" in r.stdout, r.stdout + r.stderr)
r = run(d + "/a.rtr", "--group", "5")
check("groups that do not fit the experts are refused", r.returncode != 0 and "do not make groups of 5" in r.stderr, r.stderr)
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

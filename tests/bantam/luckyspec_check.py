#!/usr/bin/env python3
"""research_notes/luckyspec/profiler/analyze.py on small inputs whose right answer is known. No model and no GPU needed."""
import contextlib
import io
import json
import os
import random
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.join(HERE, "..", "..", "research_notes", "luckyspec")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(RESEARCH, "profiler"))
import analyze as an  # noqa: E402

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, "  " + str(info) if info != "" else ""))


def close(a, b):
    return len(a) == len(b) and all(abs(x - y) < 1e-6 for x, y in zip(a, b))


def stops(call):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            call()
    except SystemExit as e:
        return str(e.code)
    return ""


def reference(rows, k_min, w_min):
    """CoPrune written a second time, expert by expert"""
    res = set()
    for e in {e for row in rows for e, _ in row}:
        core = any(e == x for row in rows for x, _ in row[:k_min])
        worth = sum(w / sum(v for _, v in row) for row in rows for x, w in row if x == e)
        if core or worth >= w_min:
            res.add(e)
    return res


# ---- the rules ----
# core = the first 2 experts of each token = {1, 2, 3}; the others are worth 4: 0.10, 5: 0.15, 6: 0.05. The second token's weights are
# half as large as they look in shares: only the shares count.
rows = [[(1, .4), (2, .3), (3, .2), (4, .1)], [(1, .25), (3, .15), (5, .075), (6, .025)]]
check("CoPrune keeps the core and the experts worth enough", an.coprune(rows, 2, 0.12) == {1, 2, 3, 5})
check("a higher threshold keeps the core only", an.coprune(rows, 2, 0.2) == {1, 2, 3})
check("no threshold keeps all", an.coprune(rows, 2, 0) == {1, 2, 3, 4, 5, 6})
check("at most one outside the core: the one worth most", an.coprune(rows, 2, 0, max_tail=1) == {1, 2, 3, 5})
check("dropped weight per token, as shares", close(an.dropped(rows, {1, 2, 3, 5}), [0.1, 0.05]), an.dropped(rows, {1, 2, 3, 5}))
check("budget 40 % of 6 experts drops the 2 least useful, 100 % never the core",
      (an.coprune(rows, 2, 9, budget=40), an.coprune(rows, 2, 0, budget=100)) == ({1, 2, 3, 5}, {1, 2, 3}))
rng, wrong = random.Random(7), 0
for _ in range(500):
    k = rng.randint(2, 8)
    window = [list(zip(rng.sample(range(20), k), sorted((rng.random() for _ in range(k)), reverse=True))) for _ in range(rng.randint(1, 6))]
    k_min, w_min = rng.randint(0, k), rng.choice((0, .05, .18, .5, 1))
    wrong += an.coprune(window, k_min, w_min) != reference(window, k_min, w_min)
check("CoPrune = a second implementation on 500 random checks", wrong == 0, "%d differ" % wrong)

first = [(e, None) for e in (10, 11, 12, 13, 14, 15, 16, 17)]
second = [(e, None) for e in (20, 11, 12, 13, 14, 15, 16, 17)]
everyone = {e for row in (first, second) for e, _ in row}
check("tail skip: the expert that every token has in the last slot goes", an.tail_skip([first, second], 0, 7, set()) == everyone - {17})
check("it stays if one token has it higher", 17 in an.tail_skip([first, [(17, None)] + second[:7]], 0, 7, set()))
check("it stays in VRAM, and VRAM is per layer", (an.tail_skip([first, second], 0, 7, {(0, 17)}) == everyone,
                                                  17 in an.tail_skip([first, second], 0, 7, {(1, 17)})) == (True, False))


# ---- files ----
def rtr(path, batches, n_layer=5, n_expert=16, k=4, seed=1):
    """as benchmarks/router_trace.cpp --weights writes it: rows by batch, layer, token"""
    r, at = random.Random(seed), 0
    with open(path, "wb") as f:
        f.write(b"RTR1" + struct.pack("<4I", 1, n_layer, n_expert, k))
        for n in batches:
            for layer in range(n_layer):
                for i in range(n):
                    p = sorted((r.random() / k for _ in range(k)), reverse=True)
                    f.write(struct.pack("<IHH%dH%df" % (k, k), at + i, layer, n, *r.sample(range(n_expert), k), *p))
            at += n


tmp = tempfile.mkdtemp()
path = lambda name: os.path.join(tmp, name)
rtr(path("t.rtr"), [2] + [1] * 8)
data = an.load(path("t.rtr"))
check("RTR1 with weights: kind, prompt and generated tokens",
      (data.kind, data.weighted, [t["phase"] for t in data.tokens]) == ("RTR1", True, ["prompt"] * 2 + ["generate"] * 8))
windows = an.checks(data, 4)
check("checks: 4 generated tokens each, per layer, prompt left out", len(windows) == 10 and all(len(r) == 4 for _, r in windows))
res = an.prune(data, window=4, k_min=2, w_min=0.3, protect=2)
union = lambda r: {e for row in r for e, _ in row}
want_all = sum(len(union(r)) for _, r in windows) / len(windows)
want_cut = sum(len(reference(r, 2, 0.3) if layer == 2 else union(r)) for layer, r in windows) / len(windows)
cut = res["CoPrune (core 2, min 0.3)"]
check("only the layers between the protected ones are pruned", close([res["no pruning"][0], cut[0]], [want_all, want_cut]) and want_cut < want_all,
      (res["no pruning"][0], cut[0], want_cut))
check("budgets drop more, step by step", res["budget 10 %"][0] >= res["budget 20 %"][0] >= res["budget 40 %"][0], [res["budget %d %%" % b][0] for b in (10, 20, 40)])
held = an.prune(data, window=4, resident=10**6)
check("all experts in VRAM: nothing is left to fetch, the skip drops none", held["no pruning"][1] == 0 and held["Strata tail skip, rank 7"][0] == want_all)

events = path("t.jsonl")
n = an.write_events(data, events)
again = an.load(events)
check("events: every activation, and the same result when read again",
      (n, again.kind, again.weighted) == (10 * 5 * 4, "events", True) and an.prune(again, window=4, k_min=2, w_min=0.3) == res)
with open(os.path.join(RESEARCH, "profiler", "events.schema.json")) as f:
    schema = json.load(f)
try:
    import jsonschema
    validator = jsonschema.Draft202012Validator(schema)
    with open(events) as f:
        errors = [e.message for line in f for e in validator.iter_errors(json.loads(line))]
    check("events fit events.schema.json", not errors, errors[:2] or "")
except ImportError:
    print("[skip] events.schema.json: the python module jsonschema is not installed")
check("the schema requires the fields that analyze.py requires", set(schema["required"]) == set(an.FIELDS))
with open(events) as f:
    lines = f.read().splitlines()
with open(path("bad.jsonl"), "w") as f:
    f.write(lines[0] + "\n" + lines[1].replace('"expert_id"', '"expert"') + "\n")
check("a broken event names its line", "line 2: no expert_id" in stops(lambda: an.load(path("bad.jsonl"))))


def strata_dump(path, checks_, k=8):
    """as Strata's --dump-routing writes the checks of a speculative decode: layer by layer, one record per token, zeros as weights"""
    r = random.Random(3)
    with open(path, "wb") as f:
        for n in checks_:
            for layer in (0, 1):
                for _ in range(n):
                    f.write(struct.pack("<2i%di%df" % (k, k), layer, k, *r.sample(range(256), k), *[0.0] * k))
        f.write(struct.pack("<2i", 0, k))  # cut off, as after a killed server


strata_dump(path("s.bin"), [3, 3])
dump = an.load(path("s.bin"))
check("Strata dump: checks come from the file, no weights", (dump.kind, dump.weighted, [len(r) for _, r in an.checks(dump, 99)]) == ("Strata dump", False, [3] * 4))
check("without weights only the counts and the tail skip", list(an.prune(dump)) == ["no pruning", "Strata tail skip, rank 7"])

with open(path("route.txt"), "w") as f:
    f.write("5 4 3 2 | 7:4:1 9:1:0 11:2:0\n6 4 2 1 | 3:1:2 4:4:1\n7 4 9")  # the last line is cut off
route = an.load(path("route.txt"))
s = an.summary(route, 4)
check("route dump: experts, misses and where they were", route.kind == "route dump" and close(
    [s["layer checks"], s["distinct experts per layer and check"], s["misses per layer and check"], s["share VRAM"], s["share skipped"],
     s["share used by one token only, checks of several tokens"]], [2, 2.5, 1.5, 0.4, 0.2, 0.4]), s)
check("a route dump cannot be pruned", "use summary" in stops(lambda: an.main(["prune", path("route.txt")])))

out = io.StringIO()
with contextlib.redirect_stdout(out):
    for name in ("t.rtr", "t.jsonl", "s.bin", "route.txt"):
        an.main(["summary", path(name)])
    an.main(["prune", path("t.rtr")])
    an.main(["prune", path("s.bin")])
check("the reports print", all(x in out.getvalue() for x in ("CoPrune (core 3, min 0.18)", "Strata tail skip, rank 7", "CoPrune needs router weights")))
check("hardware/collect.sh runs without a GPU or Strata", subprocess.run(["bash", os.path.join(RESEARCH, "hardware", "collect.sh")],
                                                                         stdout=subprocess.DEVNULL).returncode == 0)

print("[%s] luckyspec" % ("FAIL" if bad else "PASS"))
sys.exit(bool(bad))

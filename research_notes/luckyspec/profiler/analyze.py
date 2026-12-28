#!/usr/bin/env python3
"""LuckySpec research: reads router data and counts what pruning would remove. Standard library only; no engine is changed.

  analyze.py summary FILE           activations, distinct experts per check, reuse, router weight per expert, placement
  analyze.py prune FILE             distinct experts per check without and with pruning rules: a count, not a speed
  analyze.py events FILE OUT        the same data as events (events.schema.json), one JSON object per line

FILE is one of
  events                 JSON lines, events.schema.json
  RTR1 / MCT1            benchmarks/router_trace.cpp (--weights for CoPrune) or llama.cpp with LLAMA_MOE_CACHE_TRACE
  Strata --dump-routing  binary, one record per layer and token: int32 layer, int32 k, int32 ids[k], float weights[k]
  Strata STRATA_ROUTE_DUMP  text, one line per layer and check: "layer tokens distinct misses | expert:tokens:where ..." (summary only)

A check is the set of tokens that are verified together. Strata's --dump-routing keeps them together; for the other formats --window consecutive
generated tokens are taken as one check, as if every drafted token had been accepted.
"""
import argparse
import collections
import itertools
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "benchmarks"))
import cache_sim as cs  # noqa: E402

FIELDS = ("request_id", "layer", "token_idx", "expert_id", "router_weight", "placement", "cache_hit", "load_ms", "compute_ms", "transfer_bytes")
STRATA_PLACES = {0: "not in VRAM", 1: "VRAM", 2: "skipped"}  # third field of a STRATA_ROUTE_DUMP entry


# ---- reading ----

class Data:
    """tokens: in order, {"request", "token", "phase", "window" (None: not known), "layers": {layer: [(expert, weight or None), ...best first]}}"""

    def __init__(self, kind, tokens, events=()):
        self.kind, self.tokens, self.events = kind, tokens, events
        self.weighted = bool(tokens) and all(w is not None for t in tokens for row in t["layers"].values() for _, w in row)


def from_trace(path, name):
    trace = cs.read_trace(path)
    tokens = []
    for n in trace.batches:
        for _ in range(n):
            i = len(tokens)
            weights = trace.weights[i] if trace.weights else {}
            layers = {la: list(zip(ids, weights.get(la) or [None] * len(ids))) for la, ids in sorted(trace.tokens[i].items())}
            tokens.append({"request": name, "token": i, "phase": "prompt" if n > 1 else "generate", "window": None, "layers": layers})
    return tokens


def from_events(path):
    events, found = [], {}
    with open(path) as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                e = json.loads(line)
                missing = [x for x in FIELDS if x not in e]
                if missing:
                    raise ValueError("no " + ", ".join(missing))
                if not all(type(e[x]) is int for x in ("layer", "token_idx", "expert_id")) or type(e.get("window", 0)) not in (int, type(None)):
                    raise ValueError("layer, token_idx, expert_id and window must be integers")
                if type(e["router_weight"]) not in (int, float, type(None)):
                    raise ValueError("router_weight must be a number or null")
            except (ValueError, TypeError) as err:
                sys.exit("%s line %d: %s" % (path, number, err))
            events.append(e)
            key = e["request_id"], e.get("window"), e["token_idx"]
            token = found.setdefault(key, {"request": key[0], "token": key[2], "phase": e.get("phase", "generate"), "window": key[1], "layers": {}})
            token["layers"].setdefault(e["layer"], []).append((e["expert_id"], e["router_weight"]))
    requests = {r: i for i, r in enumerate(dict.fromkeys(k[0] for k in found))}
    tokens = sorted(found.values(), key=lambda t: (requests[t["request"]], t["token"], -1 if t["window"] is None else t["window"]))
    for t in tokens:
        for row in t["layers"].values():
            if all(w is not None for _, w in row):
                row.sort(key=lambda x: -x[1])  # without weights the order of the lines is the rank
    return tokens, events


def from_strata_dump(data):
    """records of one check follow each other with the same layer; inside checks with drafts the engine writes 0 instead of the weights"""
    tokens, pos, window, last = [], 0, -1, None
    while pos + 8 <= len(data):
        layer, k = struct.unpack_from("<2i", data, pos)
        if not (0 <= layer < 1024 and 1 <= k <= 64):
            sys.exit("not a trace this script knows (byte %d)" % pos)
        if pos + 8 + 8 * k > len(data):
            break  # the engine was stopped while it wrote
        ids = struct.unpack_from("<%di" % k, data, pos + 8)
        weights = struct.unpack_from("<%df" % k, data, pos + 8 + 4 * k)
        pos += 8 + 8 * k
        if layer != last:
            window, n, last = window + 1, 0, layer
        row = list(zip(ids, weights if any(weights) else [None] * k))
        tokens.append({"request": "strata", "token": n, "phase": "generate", "window": window, "layers": {layer: row}})
        n += 1
    return tokens


def from_route_dump(path):
    """[(layer, tokens, misses, [(expert, tokens that use it, where)])]"""
    res = []
    with open(path) as f:
        for line in f:
            head, bar, entries = line.partition("|")
            if not bar or not line.endswith("\n"):
                continue  # cut off
            layer, n, distinct, misses = map(int, head.split())
            rows = [tuple(map(int, x.split(":"))) for x in entries.split()]
            if len(rows) != distinct:
                sys.exit("a line of %s names %d experts but lists %d" % (path, distinct, len(rows)))
            res.append((layer, n, misses, rows))
    return res


def load(path):
    with open(path, "rb") as f:
        head = f.read(4096)
    name = os.path.splitext(os.path.basename(path))[0]
    if head[:4] in (b"RTR1", b"MCT1"):
        return Data(head[:4].decode(), from_trace(path, name))
    if head.lstrip()[:1] == b"{":
        return Data("events", *from_events(path))
    if head[:1].isdigit() and b"|" in head.split(b"\n")[0]:
        return Data("route dump", [], from_route_dump(path))
    with open(path, "rb") as f:
        return Data("Strata dump", from_strata_dump(f.read()))


def checks(data, window):
    """[(layer, [ranked experts of each token])]: one entry per layer and check, prompt tokens left out"""
    res, run, at, last = collections.OrderedDict(), 0, 0, None
    for t in data.tokens:
        if t["phase"] == "prompt":
            last = None
            continue
        if t["window"] is None:
            if t["request"] != last:
                run, at, last = run + 1, 0, t["request"]
            key, at = (t["request"], "run", run, at // window), at + 1
        else:
            key, last = (t["request"], "window", t["window"]), None
        for layer, row in t["layers"].items():
            res.setdefault(key + (layer,), (layer, []))[1].append(row)
    return list(res.values())


# ---- rules: (experts that stay, share of each token's router weight that is dropped) ----

def shares(row):
    total = sum(w for _, w in row)
    return [(e, w / total) for e, w in row]


def dropped(rows, kept):
    if any(w is None for row in rows for _, w in row):
        return []
    return [sum(w for e, w in shares(row) if e not in kept) for row in rows]


def coprune(rows, k_min, w_min, max_tail=None, budget=None):
    """CoPrune of the LuckySpec paper for one layer and check. The first k_min experts of every token are the core and stay, with all their entries.
    Every other expert is worth the sum of its normalized weights over the check and stays from w_min on, at most max_tail of them.
    budget (percent, not from the paper) replaces both: drop that share of the check's distinct experts, the least useful first, never the core."""
    core = {e for row in rows for e, _ in row[:k_min]}
    worth = collections.defaultdict(float)
    for row in rows:
        for e, w in shares(row):
            worth[e] += w
    tail = sorted((e for e in worth if e not in core), key=lambda e: (-worth[e], e))
    if budget is None:
        tail = [e for e in tail if worth[e] >= w_min][:max_tail]
    else:
        tail = tail[:max(0, len(tail) - budget * len(worth) // 100)]
    return core | set(tail)


def tail_skip(rows, layer, rank, resident):
    """STRATA_ROUTE_TAIL_SKIP=rank: an expert outside VRAM that every token using it has at this slot (from 0) or later is left out"""
    best = {}
    for row in rows:
        for slot, (e, _) in enumerate(row):
            best[e] = min(slot, best.get(e, slot))
    return {e for e, slot in best.items() if slot < rank or (layer, e) in resident}


def usage(windows):
    return collections.Counter((layer, e) for layer, rows in windows for row in rows for e, _ in row)


def measure(windows, resident, keep):
    """mean distinct experts per layer and check, mean of those outside VRAM, mean and largest dropped weight per token"""
    n = out = 0
    lost = []
    for layer, rows in windows:
        kept = keep(layer, rows)
        n += len(kept)
        out += sum((layer, e) not in resident for e in kept)
        lost += dropped(rows, kept)
    return n / len(windows), out / len(windows), sum(lost) / len(lost) if lost else None, max(lost) if lost else None


def prune(data, window=4, k_min=3, w_min=0.18, max_tail=None, protect=2, budgets=(10, 20, 30, 40), rank=7, resident=0, layers=None):
    """{rule: (experts, experts outside VRAM, mean dropped, max dropped)}; layers = the model's layer count, for the protected ones"""
    windows = checks(data, window)
    if not windows:
        sys.exit("no generated token in this file")
    vram = {key for key, _ in sorted(usage(windows).items(), key=lambda x: (-x[1], x[0]))[:resident]}
    layers = layers or max(layer for layer, _ in windows) + 1

    def everything(layer, rows):
        return {e for row in rows for e, _ in row}

    def pruned(**kw):
        return lambda layer, rows: coprune(rows, k_min, w_min, **kw) if protect <= layer < layers - protect else everything(layer, rows)

    res = {"no pruning": measure(windows, vram, everything)}
    if data.weighted:
        res["CoPrune (core %d, min %g%s)" % (k_min, w_min, "" if max_tail is None else ", tail %d" % max_tail)] = measure(windows, vram, pruned(max_tail=max_tail))
        for b in budgets:
            res["budget %d %%" % b] = measure(windows, vram, pruned(budget=b))
    res["Strata tail skip, rank %d" % rank] = measure(windows, vram, lambda layer, rows: tail_skip(rows, layer, rank, vram))
    return res


# ---- reports ----

def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def summary(data, window):
    """numbers of a file as a dict; the printed report shows the same"""
    if data.kind == "route dump":
        lines = data.events
        if not lines:
            sys.exit("no complete line in this route dump")
        entries = [x for line in lines for x in line[3]]
        several = [x for line in lines if line[1] > 1 for x in line[3]]
        res = {"layer checks": len(lines), "tokens per check": mean(line[1] for line in lines),
               "distinct experts per layer and check": mean(len(line[3]) for line in lines), "misses per layer and check": mean(line[2] for line in lines),
               "share used by one token only, checks of several tokens": mean(x[1] == 1 for x in several)}
        for code, place in STRATA_PLACES.items():
            res["share " + place] = mean(x[2] == code for x in entries)
        return res
    picks = [(t["request"], layer, t["token"], row) for t in data.tokens for layer, row in t["layers"].items()]
    if not picks:
        sys.exit("the file has no tokens")
    windows = checks(data, window)
    res = {"records (one layer of one token)" if data.kind == "Strata dump" else "tokens": len(data.tokens), "layers": len({p[1] for p in picks}),
           "experts per token": max(len(p[3]) for p in picks), "activations": sum(len(p[3]) for p in picks),
           "distinct (layer, expert)": len({(p[1], e) for p in picks for e, _ in p[3]})}
    if windows:
        res["distinct experts per layer and check"] = mean(len({e for row in rows for e, _ in row}) for _, rows in windows)
        res["tokens per check"] = mean(len(rows) for _, rows in windows)
    if data.kind != "Strata dump":  # its records do not say which token they belong to
        before, again, total = {}, 0, 0
        for request, layer, _, row in picks:
            ids = {e for e, _ in row}
            if (request, layer) in before:
                again, total = again + len(ids & before[request, layer]), total + len(ids)
            before[request, layer] = ids
        res["share also picked by the previous token"] = again / total if total else 0.0
    weight = collections.defaultdict(float)
    for _, layer, _, row in picks:
        for e, w in shares(row) if data.weighted else [(e, 1) for e, _ in row]:
            weight[layer, e] += w
    top = sorted(weight.items(), key=lambda x: (-x[1], x[0]))[:10]
    res["top experts by " + ("router weight" if data.weighted else "count")] = ", ".join("L%d:%d %.4g" % (la, e, v) for (la, e), v in top)
    if data.events:
        for field, n in sorted(collections.Counter(e["placement"] for e in data.events).items()):
            res["placement " + str(field)] = n / len(data.events)
        hits = [e["cache_hit"] for e in data.events if e["cache_hit"] is not None]
        if hits:
            res["cache hit share"] = mean(hits)
        for field in ("load_ms", "compute_ms", "transfer_bytes"):
            values = [e[field] for e in data.events if e[field] is not None]
            if values:
                res["sum " + field] = sum(values)
    return res


def write_events(data, path):
    if not data.tokens:
        sys.exit("a route dump has no tokens: no events from it")
    n = 0
    with open(path, "w") as f:
        for t in data.tokens:
            for layer, row in sorted(t["layers"].items()):
                for e, w in row:
                    f.write(json.dumps({"request_id": t["request"], "layer": layer, "token_idx": t["token"], "expert_id": e, "router_weight": w,
                                        "placement": "unknown", "cache_hit": None, "load_ms": None, "compute_ms": None, "transfer_bytes": None,
                                        "phase": t["phase"], "window": t["window"]}) + "\n")
                    n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("summary", "prune", "events"))
    ap.add_argument("file")
    ap.add_argument("out", nargs="?", help="events: the file to write")
    ap.add_argument("--window", type=int, default=4, help="tokens per check where the file does not say (4)")
    ap.add_argument("--k-min", type=int, default=3, help="core experts of every token (3, the paper's value for Qwen4-35B)")
    ap.add_argument("--w-min", type=float, default=0.18, help="least worth of another expert (0.18)")
    ap.add_argument("--max-tail", type=int, help="most experts outside the core per layer and check")
    ap.add_argument("--protect", type=int, default=2, help="first and last layers that CoPrune leaves alone (2)")
    ap.add_argument("--budget", default="10,20,30,40", help="percent budgets to try")
    ap.add_argument("--rank", type=int, default=7, help="Strata's tail skip from this slot, 1-9 (7)")
    ap.add_argument("--resident", type=int, default=0, help="count the N most used experts as held in VRAM (0: none, the most the skip can drop)")
    ap.add_argument("--layers", type=int, help="layers of the model (the highest one in the file + 1)")
    o = ap.parse_args(argv)
    if o.window < 1:
        ap.error("--window must be at least 1")
    data = load(o.file)
    if o.command == "events":
        if not o.out:
            ap.error("events needs the file to write")
        print("%d events -> %s" % (write_events(data, o.out), o.out))
        return
    print("%s: %s" % (o.file, data.kind))
    if o.command == "summary":
        for key, value in summary(data, o.window).items():
            print("%-56s %s" % (key, "%.3f" % value if isinstance(value, float) else value))
        return
    if data.kind == "route dump":
        sys.exit("a route dump has no ranks or weights: use summary")
    res = prune(data, o.window, o.k_min, o.w_min, o.max_tail, o.protect, [int(x) for x in o.budget.split(",") if x], o.rank, o.resident, o.layers)
    sizes = [len(rows) for _, rows in checks(data, o.window)]
    print("%d layer checks of %.1f tokens, generated tokens only; a count of experts, not a speed" % (len(sizes), sum(sizes) / len(sizes)))
    print("%-32s %9s %9s %7s %22s" % ("rule", "experts", "not VRAM", "fewer", "weight dropped/token"))
    base = res["no pruning"][1]
    for name, (n, out, lost, worst) in res.items():
        print("%-32s %9.2f %9.2f %6.1f%% %22s" % (name, n, out, 100 * (1 - out / base) if base else 0, "-" if lost is None else "%.3f (max %.3f)" % (lost, worst)))
    if not data.weighted:
        print("CoPrune needs router weights: record with benchmarks/router_trace.cpp --weights")


if __name__ == "__main__":
    main()

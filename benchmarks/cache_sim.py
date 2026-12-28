#!/usr/bin/env python3
"""Expert cache simulator: replays a router trace through several cache policies. Standard library only.

  cache_sim.py sim TRACE [--cache 11%,22%]       hit rate per policy; also --cache 1126 (experts) or 1967MiB (MCT1 traces only)
  cache_sim.py steps TRACE [--cache 11%,22%]     distinct experts and hit rate for steps of 1, 2, 4, 8 tokens (speculative decoding)
  cache_sim.py predict TRACE [--cache 11%]       guess the next layer's experts from this layer's
  cache_sim.py synth OUT.rtr [--kind sticky]     write a SYNTHETIC trace
  cache_sim.py bantam                            SYNTHETIC traces that hit like Bantam's published numbers: what would each policy gain?

TRACE is an RTR1 file (benchmarks/router_trace.cpp has the format) or the MCT1 file that llama.cpp writes with LLAMA_MOE_CACHE_TRACE=<file>.

Counting: a request is one distinct expert of one lookup (layer and step), as in llama.cpp's own "hit rate". The first --skip tokens (default:
half of the trace) warm the caches up and teach the static set and the predictor; only the rest is counted.
Policies (the current lookup's experts are never evicted; "slots" are shared by all layers of a group, as in the engine):
  static    the experts used most in the warm-up part (or in --train TRACE), fixed; misses do not enter the cache
  static*   the same, chosen with hindsight from the counted part: the best any fixed set can do
  lru, lfu  least recently used; least often used since the start (counts survive eviction)
  engine    llama.cpp's ClassLRU, see the class Engine
  belady    keeps what is needed soonest. Knows the future, may start with any contents and may leave a miss out: the bound for all others
"""
import argparse
import bisect
import collections
import heapq
import math
import random
import struct
import sys

INF = float("inf")
STEP_MAX = 32  # llama_moe_cache::impl::max_batch: larger batches do not go through the cache


# ---- traces ----

class Trace:
    """tokens[t] = {layer: (expert ids)}; batches = tokens per batch, in order; groups = lists of layers that share their slots;
    weights[t] = {layer: (router probabilities of these ids)}, only from an RTR1 file recorded with them"""

    def __init__(self, n_expert, k, tokens, batches=None, groups=None, synthetic=False, budget=None, weights=None):
        self.n_expert, self.k, self.tokens, self.synthetic = n_expert, k, tokens, synthetic
        self.weights = weights
        self.batches = batches or [1] * len(tokens)
        self.layers = sorted(set().union(*tokens)) if tokens else []
        self.groups = groups or [self.layers]
        self.budget = budget  # MiB -> slots of each group, only MCT1 knows the sizes

    def only(self, max_batch):
        """without the batches of more tokens (prompts)"""
        tokens, weights, batches, at = [], [], [], 0
        for n in self.batches:
            if n <= max_batch:
                tokens += self.tokens[at:at + n]
                weights += self.weights[at:at + n] if self.weights else []
                batches.append(n)
            at += n
        if not tokens:
            sys.exit("no batch of at most %d tokens in this trace (--max-batch)" % max_batch)
        return Trace(self.n_expert, self.k, tokens, batches, self.groups, self.synthetic, self.budget, weights or None)


def read_rtr(data):
    flags, _, n_expert, k = struct.unpack_from("<4I", data, 4)
    row = struct.Struct("<IHH%dH%s" % (k, "%df" % k if flags & 1 else ""))
    if (len(data) - 20) % row.size:
        sys.exit("the trace is cut off")
    tokens, weights, batches, last, first = [], [], [], None, 0
    for r in row.iter_unpack(memoryview(data)[20:]):
        token, layer, n = r[:3]
        if last is None or layer < last[1] or (layer == last[1] and token != last[0] + 1):  # rows: batch, layer, token
            first = len(tokens)
            tokens += [{} for _ in range(n)]
            weights += [{} for _ in range(n)]
            batches.append(n)
            base = token
        tokens[first + token - base][layer] = r[3:3 + k]
        if flags & 1:
            weights[first + token - base][layer] = r[3 + k:]
        last = token, layer
    return Trace(n_expert, k, tokens, batches, synthetic=bool(flags & 2), weights=weights if flags & 1 else None)


def write_rtr(path, trace):
    if any(n != 1 for n in trace.batches):
        sys.exit("only traces with one token per batch can be written")
    with open(path, "wb") as f:
        f.write(b"RTR1" + struct.pack("<4I", 2 * trace.synthetic, len(trace.layers), trace.n_expert, trace.k))
        for t, token in enumerate(trace.tokens):
            for layer, ids in sorted(token.items()):
                f.write(struct.pack("<IHH%dH" % trace.k, t, layer, 1, *ids))


def read_mct(data):
    pos = 4

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return v

    _, k, n_group = take("3I")
    groups, sizes, n_expert = [], [], 0
    for _ in range(n_group):
        _, n_expert, n = take("3I")
        groups.append(list(take("%dI" % n)))
        head = take("2d") + take("3Q")
        sizes.append(head + (take("%dQ" % take("I")[0]),))
    tokens, batches, last = [], [], None
    while pos + 12 <= len(data):
        layer, used, n_ids = struct.unpack_from("<3i", data, pos)
        if pos + 12 + 4 * n_ids > len(data):
            break  # the server was killed while it wrote
        ids = struct.unpack_from("<%di" % n_ids, data, pos + 12)
        pos += 12 + 4 * n_ids
        n = n_ids // used
        if last is None or layer <= last:
            tokens += [{} for _ in range(n)]
            batches.append(n)
        last = layer
        for i in range(n):  # the last layer can run for the last tokens of a batch only
            tokens[len(tokens) - n + i][layer] = ids[i * used:(i + 1) * used]

    def budget(mib):  # llama-moe-cache.cpp:1340-1409, without a CPU share
        res = []
        for g, (split, split_sum, host, dev_host, align, expert) in zip(groups, sizes):
            size = int(mib * 2**20 * split / split_sum * host / dev_host)
            n = 0
            while n < len(g) * n_expert and sum((b * (n + 2) + align - 1) // align * align for b in expert) <= size:
                n += 1
            res.append(n)
        return res
    return Trace(n_expert, k, tokens, batches, groups, budget=budget)


def read_trace(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] not in (b"RTR1", b"MCT1"):
        sys.exit("%s is neither an RTR1 nor an MCT1 trace" % path)
    return (read_rtr if data[:4] == b"RTR1" else read_mct)(data)


def lookups(trace, group, step=None):
    """[(first token, tokens, layer, [distinct keys], [ids of each token])]; step regroups the tokens, None keeps the recorded batches"""
    res, at, layers = [], 0, set(group)
    sizes = trace.batches if step is None else [min(step, len(trace.tokens) - i) for i in range(0, len(trace.tokens), step)]
    for n in sizes:
        part = trace.tokens[at:at + n]
        for layer in sorted(layers.intersection(*[set().union(*part)])):
            rows = [t[layer] for t in part if layer in t]
            res.append((at, len(rows), layer, [layer * trace.n_expert + e for e in dict.fromkeys(e for r in rows for e in r)], rows))
        at += n
    return res


# ---- policies: access(layer, keys, tokens, rows) returns the misses among the keys ----

class Static:
    def __init__(self, slots, counts):
        self.set = set(k for k, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:slots])

    def access(self, layer, keys, n, rows):
        return [k for k in keys if k not in self.set]


class LRU:
    def __init__(self, slots):
        self.slots, self.cache = slots, collections.OrderedDict()

    def access(self, layer, keys, n, rows):
        miss = [k for k in keys if k not in self.cache]
        for k in keys:  # the hits first go to the recent end, so the misses cannot evict them
            if k in self.cache:
                self.cache.move_to_end(k)
        for k in miss:
            if len(self.cache) >= self.slots:
                self.cache.popitem(last=False)
            self.cache[k] = True
        return miss


class LFU:
    def __init__(self, slots, n_expert):
        self.slots, self.n_expert, self.cache, self.heap = slots, n_expert, set(), []
        self.count, self.last, self.now = collections.Counter(), {}, 0

    def access(self, layer, keys, n, rows):
        self.now += 1
        miss = [k for k in keys if k not in self.cache]
        for k in keys:
            self.count[k] += sum(k - layer * self.n_expert in r for r in rows)
            self.last[k] = self.now
        for _ in range(len(self.cache) + len(miss) - self.slots):
            while True:
                c, last, k = heapq.heappop(self.heap)
                if k in self.cache and self.last[k] == last:  # else an outdated entry; the current keys have none that is valid
                    self.cache.remove(k)
                    break
        self.cache.update(miss)
        for k in keys:
            heapq.heappush(self.heap, (self.count[k], self.now, k))
        return miss


f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]


def class_limits():
    """the least float32 of each class 1..7: log2 rounds up just below a power of two (llama-moe-cache.cpp:174-194)"""
    res = []
    for c in range(1, 8):
        x = 2.0 ** c
        while f32(math.log2(x - 2.0 ** (c - 24))) >= c:
            x -= 2.0 ** (c - 24)
        res.append(x)
    return res


class Engine:
    """llama.cpp's ClassLRU, line numbers of src/llama-moe-cache.cpp at 38eff1303 with our patch.

    - Every (layer, expert) has a CRF: +1 per lookup that selects it, halved every 128 tokens of its layer, kept after an eviction (168-171).
    - The slots are in 8 LRU lists by class = floor(log2(CRF)), as of their last use (153-159, 276-287).
    - Victim: of the least recently used slot of each list, the one with the largest age / 2^class, age in tokens of its layer (217-240). The
      current lookup's experts are safe (197-205). So an expert used 2^c times recently survives 2^c times as long.
    - Every miss is uploaded and enters the cache (333-348), except with a CPU share: once the cache is full, that share of the misses, those with
      the lowest CRF, is computed elsewhere and stays out (289-331, 2528-2534).
    - One pool of slots for all layers of a device whose experts have the same types and shapes (1301-1323), filled at the start with whole layers from
      the front (2899-2951). Batches above 32 tokens do not go through it (2327).
    """

    def __init__(self, slots, n_expert, layers, cpu_share=0.0, k=8, warmup=True):
        self.slots, self.n_expert, self.k = slots, n_expert, k
        self.crf, self.last = {}, {}
        self.clock = dict.fromkeys(layers, 0)
        self.lists = [collections.OrderedDict() for _ in range(8)]  # key -> True, least recently used first
        self.where = {}  # key -> class list, only cached keys
        self.limits = class_limits()
        self.decay = [f32(2.0 ** (-d / 128)) for d in range(8192)]
        self.share, self.carry = round(f32(cpu_share) * 65536), dict.fromkeys(layers, 0)
        self.left = 0  # misses left to the CPU or the boards
        if warmup:
            for key in [layer * n_expert + e for layer in layers for e in range(n_expert)][:slots]:
                self.use(key, 0)
                self.where[key] = 0
                self.lists[0][key] = True

    def use(self, key, clock):
        d = clock - self.last.get(key, -1)
        self.crf[key] = f32(self.crf.get(key, 0.0) * (self.decay[d] if d < 8192 else 0.0) + 1.0)
        self.last[key] = clock

    def place(self, key):
        if key in self.where:
            del self.lists[self.where[key]][key]
        c = self.where[key] = bisect.bisect_right(self.limits, self.crf[key])
        self.lists[c][key] = True

    def victim(self, now):
        best, score = None, -1.0
        for c, entries in enumerate(self.lists):
            key = next((k for k in entries if k not in now), None)
            if key is not None:
                s = (self.clock[key // self.n_expert] - self.last[key]) / 2 ** c
                if s > score:
                    best, score = key, s
        return best

    def leave(self, miss, count, rows, layer):
        """the misses that do not enter the cache; each token has k zero slots for them on the device"""
        order = sorted(miss, key=lambda k: (self.crf[k], k))
        used, i = [0] * len(rows), 0
        while i < count:
            of = [t for t, r in enumerate(rows) if order[i] - layer * self.n_expert in r]
            z = next((z for z in range(self.k) if not any(used[t] >> z & 1 for t in of)), None)
            if z is None:
                count -= 1
                order[i], order[count] = order[count], order[i]
                continue
            for t in of:
                used[t] |= 1 << z
            i += 1
        return set(order[:count])

    def access(self, layer, keys, n, rows):
        miss = []
        for key in keys:
            self.use(key, self.clock[layer])
            if key in self.where:
                self.place(key)
            else:
                miss.append(key)
        acc = len(miss) * (self.share if len(self.where) == self.slots else 0) + self.carry[layer]
        self.carry[layer] = acc & 0xffff
        out = self.leave(miss, min(acc >> 16, len(miss)), rows, layer) if acc >> 16 else ()
        self.left += len(out)
        now = set(keys)
        for key in sorted(miss):
            if key not in out:
                if len(self.where) >= self.slots:
                    v = self.victim(now)
                    del self.lists[self.where.pop(v)][v]
                self.place(key)
        self.clock[layer] += n
        return miss


def belady(looks, slots):
    """misses of each lookup: after a lookup the cache keeps those of its contents and the new experts that are needed soonest"""
    later, nexts = {}, []
    for i in range(len(looks) - 1, -1, -1):
        nexts.append([later.get(k, INF) for k in looks[i][3]])
        for k in looks[i][3]:
            later[k] = i
    nexts.reverse()
    cache = dict(sorted(later.items(), key=lambda x: x[1])[:slots])  # the ideal start: the first ones needed
    heap = [(-n, k) for k, n in cache.items()]
    heapq.heapify(heap)
    res = []
    for look, nxt in zip(looks, nexts):
        res.append(sum(k not in cache for k in look[3]))
        for k, n in zip(look[3], nxt):
            cache.pop(k, None)
            if n < INF:
                cache[k] = n
                heapq.heappush(heap, (-n, k))
        while len(cache) > slots:
            n, k = heapq.heappop(heap)
            if cache.get(k) == -n:
                del cache[k]
    return res


# ---- reports ----

POLICIES = ("static", "static*", "lru", "lfu", "engine", "belady")


def usage(looks, n_expert):
    c = collections.Counter()
    for _, _, layer, _, rows in looks:
        for r in rows:
            c.update(layer * n_expert + e for e in r)
    return c


def simulate(trace, slots, policy, skip, step=None, train=None, cpu_share=0.0, warmup=True):
    """slots per group; returns (hit rate, misses per token, misses per token that are left to the CPU) after skip tokens"""
    req = miss = left = 0
    for group, n_slots in zip(trace.groups, slots):
        looks = lookups(trace, group, step)
        head, tail = [x for x in looks if x[0] < skip], [x for x in looks if x[0] >= skip]
        req += sum(len(x[3]) for x in tail)
        if policy == "belady":
            miss += sum(belady(tail, n_slots))
            continue
        if policy == "engine":
            p = Engine(n_slots, trace.n_expert, group, cpu_share, trace.k, warmup)
        elif policy in ("static", "static*"):
            p = Static(n_slots, usage(tail if policy == "static*" else lookups(train, group) if train else head, trace.n_expert))
        else:
            p = LRU(n_slots) if policy == "lru" else LFU(n_slots, trace.n_expert)
        for part in (head, tail):
            before = getattr(p, "left", 0)
            m = 0
            for _, n, layer, keys, rows in part:
                # llama-moe-cache.cpp:2327: such a lookup does not go through the cache, all its experts are computed elsewhere
                bypass = n > STEP_MAX or min(n * trace.k, trace.n_expert) > n_slots
                m += len(keys) if bypass and not policy.startswith("static") else len(p.access(layer, keys, n, rows))
        miss += m
        left += getattr(p, "left", 0) - before
    counted = len(trace.tokens) - skip
    return 1 - miss / req, miss / counted, left / counted


def slots_of(trace, text):
    """'11%', '1126' (experts in total) or '1967MiB' -> slots of each group; every group caches the same share of its experts"""
    total = len(trace.layers) * trace.n_expert
    if text.endswith("MiB"):
        if not trace.budget:
            sys.exit("only an MCT1 trace knows the size of the experts: give --cache in % or in experts")
        return trace.budget(float(text[:-3]))
    share = float(text[:-1]) / 100 if text.endswith("%") else int(text) / total
    return [min(len(g) * trace.n_expert, round(share * len(g) * trace.n_expert)) for g in trace.groups]


def describe(trace, skip):
    print("%s: %d tokens in %d batches, %d layers, %d of %d experts per token; %d tokens warm-up, %d counted" % (
        "SYNTHETIC trace, not the real model" if trace.synthetic else "trace", len(trace.tokens), len(trace.batches), len(trace.layers), trace.k, trace.n_expert,
        skip, len(trace.tokens) - skip))
    if len(trace.groups) > 1:
        print("groups with slots of their own (another device, type or shape): " + ", ".join("%d layers" % len(g) for g in trace.groups))


def table(trace, caches, skip, policies=POLICIES, **kw):
    """prints the hit rates, returns {policy: [(hit rate, misses per token, left out)]}"""
    slots = [slots_of(trace, c) for c in caches]
    total = len(trace.layers) * trace.n_expert
    res = {p: [simulate(trace, s, p, skip, **kw) for s in slots] for p in policies}
    print("%-9s" % "cache" + "".join("%22s" % ("%d (%.1f %%)" % (sum(s), 100 * sum(s) / total)) for s in slots))
    for p in policies:
        print("%-9s" % p + "".join("%22s" % ("%.1f %%  %6.1f miss" % (100 * h, m)) for h, m, _ in res[p]))
    print("(hit rate, missed experts per token)")
    if "engine" in res and "belady" in res:
        print("misses of the engine that the ideal policy avoids: " + ", ".join("%.0f %%" % (100 * (1 - b[1] / e[1])) if e[1] else "-" for e, b in zip(res["engine"], res["belady"])))
    if "engine" in res and kw.get("cpu_share"):
        print("of the engine's misses, not uploaded (computed by the CPU or the boards): " + ", ".join("%.1f of %.1f" % (e[2], e[1]) for e in res["engine"]))
    return res


def steps(trace, caches, skip):
    slots = [slots_of(trace, c) for c in caches]
    print("tokens per step   distinct experts per layer (largest)   of 8 x tokens   engine hit rate, misses per token" .replace("8 x", "%d x" % trace.k))
    res = {}
    for n in (1, 2, 4, 8):
        sizes = [len(x[3]) for g in trace.groups for x in lookups(trace, g, n) if x[0] >= skip and x[1] == n]
        sim = [simulate(trace, s, "engine", skip - skip % n, step=n) for s in slots]
        mean = sum(sizes) / len(sizes)
        res[n] = mean, sim
        print("%8d %21.1f (%d) %27.0f %%   %s" % (n, mean, max(sizes), 100 * mean / (n * trace.k), ", ".join("%.1f %% %.1f" % (100 * h, m) for h, m, _ in sim)))
    print("Every token of a step counts as accepted; tokens that are drafted and rejected add their experts on top.")
    return res


def predict(trace, cache, skip, ks=(8, 12, 16, 24)):
    """Guess the experts of layer L+1 from the ids of layer L of the same token. score(e) = sum of P(e | a) over the experts a of layer L"""
    N, layers = trace.n_expert, trace.layers
    pairs = {b: a for a, b in zip(layers, layers[1:])}
    cond = {b: [[0.0] * N for _ in range(N)] for b in pairs}
    pop = {b: [0] * N for b in pairs}
    for t in trace.tokens[:skip]:
        for b, a in pairs.items():
            if a in t and b in t:
                for x in t[a]:
                    row = cond[b][x]
                    for y in t[b]:
                        row[y] += 1
                for y in t[b]:
                    pop[b][y] += 1
    order = {b: sorted(range(N), key=lambda e: -pop[b][e]) for b in pairs}
    for rows in cond.values():
        for row in rows:
            n = sum(row) / trace.k
            if n:
                row[:] = [v / n for v in row]
    slots = slots_of(trace, cache)
    engines = [Engine(n, N, g) for g, n in zip(trace.groups, slots)]
    of = {layer: e for e, g in zip(engines, trace.groups) for layer in g}
    hit = {name: collections.Counter() for name in ("next-layer", "most used", "previous token")}
    total = missed = 0
    caught, extra = collections.Counter(), collections.Counter()
    before = {}
    for i, t in enumerate(trace.tokens):
        for b in layers:
            if b not in t:
                continue
            e, real = of[b], set(t[b])
            keys = [b * N + x for x in t[b]]
            if i >= skip and b in pairs and pairs[b] in t:
                score = [sum(v) for v in zip(*(cond[b][x] for x in t[pairs[b]]))]
                guess = heapq.nlargest(max(ks), range(N), key=lambda x: (score[x], pop[b][x]))
                cached = {x for x in guess if b * N + x in e.where}
                miss = {x for x in real if b * N + x not in e.where}
                total += trace.k
                missed += len(miss)
                hit["previous token"][trace.k] += len(real & set(before.get(b, ())))
                for k in ks:
                    top = set(guess[:k])
                    hit["next-layer"][k] += len(top & real)
                    hit["most used"][k] += len(real.intersection(order[b][:k]))
                    caught[k] += len(top & miss)
                    extra[k] += len(top - cached - real)
            e.access(b, keys, 1, [t[b]])
            before[b] = t[b]
    n = len(trace.tokens) - skip
    if not total:
        sys.exit("nothing to predict: the trace needs two layers and tokens after the warm-up")
    print("recall: share of layer L+1's experts among the first k guesses" + "".join("%9s" % ("k=%d" % k) for k in ks))
    res = {name: {k: c[k] / total for k in ks if k in c} for name, c in hit.items()}
    for name, label in (("next-layer", "from the ids of layer L (same token)"), ("most used", "the most used experts of layer L+1"), ("previous token", "layer L+1's experts of the previous token")):
        print("  %-60s" % label + "".join("%9s" % ("%.1f %%" % (100 * res[name][k]) if k in res[name] else "-") for k in ks))
    print("with the engine's cache of %d experts, %.1f misses per token (without the first layer):" % (sum(slots), missed / n))
    print("  %-60s" % "misses that a prefetch of these guesses would catch" + "".join("%9s" % ("%.1f %%" % (100 * caught[k] / missed) if missed else "-") for k in ks))
    print("  %-60s" % "uploads for nothing, per token" + "".join("%9.1f" % (extra[k] / n) for k in ks))
    return res


# ---- synthetic traces ----

# Two different explanations of the same published numbers. Every pick is, with probability reuse, one of the same layer's experts some tokens ago (geometric,
# mean age), else a draw from a popularity ~ 1 / (rank + flat)^skew. topic: after so many tokens the ranking is shuffled anew (0 = never). Fitted by hand to
# the two hit rates only. "sticky" also comes near the skew that Bantam's notebook (5.32) gives, 55 % / 75 % of the routed weight on the top 12.5 % / 25 %.
KINDS = {
    "sticky": dict(skew=2.0, flat=26, reuse=0.62, age=2, topic=0),
    "topics": dict(skew=2.2, flat=26, reuse=0.64, age=3, topic=400),
}


def synth(kind="sticky", tokens=4000, layers=40, n_expert=256, k=8, seed=1, **change):
    p = dict(KINDS[kind], **change)
    rng = random.Random(seed)
    cum, s = [], 0.0
    for i in range(n_expert):
        s += (i + p["flat"]) ** -p["skew"]
        cum.append(s)
    rank = [rng.sample(range(n_expert), n_expert) for _ in range(layers)]
    out = []
    back = math.log(1 - 1 / p["age"]) if p["age"] > 1 else -INF
    for t in range(tokens):
        if p["topic"] and t and t % p["topic"] == 0:
            rank = [rng.sample(range(n_expert), n_expert) for _ in range(layers)]
        token = {}
        for layer in range(layers):
            ids = {}
            while len(ids) < k:
                if t and rng.random() < p["reuse"]:
                    age = 1 + int(math.log(1 - rng.random()) / back)
                    ids[rng.choice(out[max(0, t - age)][layer])] = True
                else:
                    ids[rank[layer][bisect.bisect_left(cum, rng.random() * s)]] = True
            token[layer] = tuple(ids)
        out.append(token)
    return Trace(n_expert, k, out, synthetic=True)


def bantam(tokens, seed):
    print("Published by Bantam for the real model: 73 % hits with 11 % of the experts cached, 87 % with 22 % (comments in benchmarks/estimate_tps.py).")
    print("The traces below are invented so that the engine's policy hits like that. The gaps show what is possible, not what the real model does.")
    res = {}
    for kind in KINDS:
        trace = synth(kind, tokens, seed=seed)
        print("\n%s: %s" % (kind, KINDS[kind]))
        describe(trace, tokens // 2)
        res[kind] = table(trace, ["11%", "22%"], tokens // 2)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, cache in (("sim", "11%,22%"), ("steps", "11%,22%"), ("predict", "11%")):
        p = sub.add_parser(cmd)
        p.add_argument("trace")
        p.add_argument("--cache", default=cache, help="sizes, separated by commas: 11%%, 1126 (experts) or 1967MiB (MCT1 only)")
        p.add_argument("--skip", type=int, help="warm-up tokens that are not counted (default: half)")
        p.add_argument("--max-batch", type=int, help="leave out batches of more tokens, i.e. prompts (default: 8 for RTR1, 32 for MCT1)")
        if cmd == "sim":
            p.add_argument("--policies", default=",".join(POLICIES))
            p.add_argument("--step", type=int, help="regroup the tokens into steps of this size (default: the batches as recorded)")
            p.add_argument("--train", help="another trace that ranks the experts for the policy static")
            p.add_argument("--cpu-share", type=float, default=0.0, help="the engine's --moe-cache-cpu-share")
            p.add_argument("--no-warmup", action="store_true", help="the engine starts empty (LLAMA_MOE_CACHE_WARMUP=0)")
    p = sub.add_parser("synth")
    p.add_argument("out")
    p.add_argument("--kind", choices=KINDS, default="sticky")
    for q in (p, sub.add_parser("bantam")):
        q.add_argument("--tokens", type=int, default=4000)
        q.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "synth":
        return write_rtr(a.out, synth(a.kind, a.tokens, seed=a.seed))
    if a.cmd == "bantam":
        return bantam(a.tokens, a.seed)
    trace = read_trace(a.trace)
    trace = trace.only(a.max_batch or (STEP_MAX if trace.budget else 8))
    skip = len(trace.tokens) // 2 if a.skip is None else a.skip
    if not 0 <= skip < len(trace.tokens):
        sys.exit("--skip must be smaller than the %d tokens of the trace" % len(trace.tokens))
    describe(trace, skip)
    if a.cmd == "sim":
        table(trace, a.cache.split(","), skip, a.policies.split(","), step=a.step, train=a.train and read_trace(a.train), cpu_share=a.cpu_share, warmup=not a.no_warmup)
    elif a.cmd == "steps":
        steps(trace, a.cache.split(","), skip)
    else:
        predict(trace, a.cache.split(",")[0], skip)


if __name__ == "__main__":
    main()

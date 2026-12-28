#!/usr/bin/env python3
"""Which four experts should share a matrix on the boards (work package 018)? From router traces, per layer.

usage: scripts/expert_groups.py TRACE... [--test TRACE] [--out groups.json] [--group 4] [--random 5]
TRACE: MCT1 or RTR1 (docs/bun-engine.md#router-traces-and-the-cache-simulator). Without --test, the last 30 % of each trace are held out.
A job of the boards computes a whole group's down matrix, so what counts is how many groups the experts of a token touch: fewer is
faster. Compares the groups found here with today's layout (experts 0-3, 4-7, ...) and with random groups, on the held-out tokens.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_sim  # noqa: E402


def together(tokens, layer, n):
    """w[a][b]: in how many tokens experts a and b of this layer were chosen together; used[a]: tokens with a"""
    w, used = [[0] * n for _ in range(n)], [0] * n
    for t in tokens:
        ids = t.get(layer, ())
        for a in ids:
            used[a] += 1
            for b in ids:
                if a != b:
                    w[a][b] += 1
    return w, used


def grouped(w, used, size):
    """groups of `size` experts that are often chosen together: greedy from the busiest expert, then swaps while they help"""
    n = len(used)
    free, groups = set(range(n)), []
    while free:
        g = [max(free, key=lambda e: (used[e], -e))]
        free.remove(g[0])
        while len(g) < size and free:
            best = max(free, key=lambda e: (sum(w[e][x] for x in g), used[e], -e))
            g.append(best)
            free.remove(best)
        groups.append(g)
    group_of = {e: i for i, g in enumerate(groups) for e in g}
    pull = lambda e, g, but: sum(w[e][x] for x in groups[g] if x != but)
    for _ in range(20):
        changed = False
        for a in range(n):
            for b in range(a + 1, n):
                i, j = group_of[a], group_of[b]
                if i == j:
                    continue
                gain = pull(a, j, b) + pull(b, i, a) - pull(a, i, a) - pull(b, j, b)
                if gain > 0:
                    groups[i][groups[i].index(a)], groups[j][groups[j].index(b)] = b, a
                    group_of[a], group_of[b] = j, i
                    changed = True
        if not changed:
            break
    return [sorted(g) for g in groups]


def touched(tokens, layer, groups):
    """(groups touched, tokens) over the tokens that use this layer"""
    group_of = {e: i for i, g in enumerate(groups) for e in g}
    total = count = 0
    for t in tokens:
        ids = t.get(layer)
        if ids:
            total += len({group_of[e] for e in ids})
            count += 1
    return total, count


def evaluate(train, test, n_expert, size, seeds):
    """(per layer the groups found, mean groups per token and layer for found, file order and random)"""
    layers = sorted(set().union(*train))
    found, sums = {}, {"found": 0, "file order": 0, "random": 0.0}
    count = 0
    order = [list(range(i, min(i + size, n_expert))) for i in range(0, n_expert, size)]
    for layer in layers:
        w, used = together(train, layer, n_expert)
        found[layer] = grouped(w, used, size)
        total, c = touched(test, layer, found[layer])
        count += c
        sums["found"] += total
        sums["file order"] += touched(test, layer, order)[0]
        for seed in range(seeds):
            ids = list(range(n_expert))
            random.Random(seed * 1000 + layer).shuffle(ids)
            sums["random"] += touched(test, layer, [ids[i:i + size] for i in range(0, n_expert, size)])[0] / seeds
    if not count:
        sys.exit("the held-out tokens use none of the layers of the training tokens")
    return found, {k: v / count for k, v in sums.items()}, count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+", metavar="TRACE")
    ap.add_argument("--test", metavar="TRACE", help="measure on this trace instead of the end of the training ones")
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--random", type=int, default=5, metavar="N", help="average over N random groupings")
    ap.add_argument("--out", metavar="JSON", help="write the groups found")
    a = ap.parse_args()
    train, test, n_expert, k = [], [], None, None
    for path in a.traces:
        t = cache_sim.read_trace(path)
        if n_expert not in (None, t.n_expert) or k not in (None, t.k):
            sys.exit("%s is of another model" % path)
        n_expert, k = t.n_expert, t.k
        cut = len(t.tokens) if a.test else int(len(t.tokens) * 0.7)
        train += t.tokens[:cut]
        test += t.tokens[cut:]
    if a.test:
        t = cache_sim.read_trace(a.test)
        if (t.n_expert, t.k) != (n_expert, k):
            sys.exit("%s is of another model" % a.test)
        test = t.tokens
    if not train or not test:
        sys.exit("too few tokens")
    if n_expert % a.group:
        sys.exit("%d experts do not make groups of %d" % (n_expert, a.group))
    found, mean, count = evaluate(train, test, n_expert, a.group, a.random)
    print("%d tokens to choose the groups, %d token-layers held out to measure; %d of %d experts per layer" % (len(train), count, k, n_expert))
    print("groups of %d touched per token and layer (each costs one whole down matrix):" % a.group)
    for name in ("random", "file order", "found"):
        print("  %-10s %.2f" % (name, mean[name]))
    print("the groups found save %.0f %% of the down matrices against file order, %.0f %% against random groups" %
          (100 * (1 - mean["found"] / mean["file order"]), 100 * (1 - mean["found"] / mean["random"])))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"group": a.group, "n_expert": n_expert, "layers": {str(l): g for l, g in found.items()}, "touched": mean}, f)
            f.write("\n")


if __name__ == "__main__":
    main()

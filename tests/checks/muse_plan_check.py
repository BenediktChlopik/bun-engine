#!/usr/bin/env python3
"""Check of the layer split of scripts/launchers/muse.py on mixed cards, with a stand-in for llama-fit-params. python3 tests/checks/muse_plan_check.py"""
import os
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import launchlib as lib  # noqa: E402
import muse  # noqa: E402

FFN, REST = 200, 60  # MiB per layer: feed-forward, everything else


def plan(cards, ffn=FFN):
    """(layers per card, feed-forward layers kept per card) with the main card last"""
    def spare(a, order, args, draft):
        return [d[2] - n * REST - k * ffn for d, n, k in zip(order, p.blocks, p.keep)]
    lib.spare = spare
    lib.devices = lambda a: [("CUDA%d" % i, name, free) for i, (name, free) in enumerate(cards)]
    a = SimpleNamespace(cards=0, board_layers=1000, dflash="", ctx=16384, ub=512, users=1, kv="f16", main="", rpc="")
    p = muse.Plan(a, (6656, 19968, [(ffn, False)] * 52), lib.gpu_order(a))
    p.solve()
    return {d[1]: (n, k) for d, n, k in zip(p.order, p.blocks, p.keep)}, p.order[-1][1]


failed = 0


def check(name, ok):
    global failed
    failed += not ok
    print("%s  %s" % ("ok  " if ok else "FAIL", name))


T3060, T2060, T1660 = "NVIDIA GeForce RTX 3060", "NVIDIA GeForce RTX 2060", "NVIDIA GeForce GTX 1660"
got, main = plan([(T2060, 5600), (T3060, 11500), (T1660, 5600)])
check("the 3060 is the main card", main == T3060)
check("all fits: the 3060 takes as many layers as it has room for (11500 MiB / 260)", got[T3060][0] == 44)
check("all fits: 52 layers, all with their feed-forward weights", sum(n for n, _ in got.values()) == 52 and all(n == k for n, k in got.values()))
check("the 1660 has fewer layers than the 2060", got[T1660][0] < got[T2060][0])
got, _ = plan([(T3060, 11500), (T1660, 5600)], ffn=400)
check("does not fit: 52 layers, some outside the GPUs", sum(n for n, _ in got.values()) == 52 and sum(k for _, k in got.values()) < 52)
got, _ = plan([("some card", 8000), ("other card", 8000)], ffn=100)
check("unknown cards keep the split by memory", [n for n, _ in got.values()] == [26, 26])


def chosen(limit, **given):
    """the settings choose() takes for one 3060 whose free memory is limit MiB; KV and buffers cost memory"""
    cost = {"f16": 3000, "q8_0": 1800, "q4_0": 1000}

    def spare(a, order, args, draft):
        p_blocks, p_keep = [int(x) for x in [sum(current[0].blocks)]], sum(current[0].keep)
        return [order[0][2] - cost[a.kv] - a.ub - (0 if a.embd_cpu else 800) - p_blocks[0] * REST - p_keep * FFN]
    current = [None]
    real = muse.Plan.spare

    def track(self, blocks, keep):
        current[0] = self
        self.cache.clear()
        self.blocks, self.keep = list(blocks), list(keep)
        return [x - self.draft for x in spare(self.a, self.order, None, 0)]
    muse.Plan.spare = track
    lib.draft_mib = lambda *args: 5000
    a = SimpleNamespace(**dict(dict(cards=0, board_layers=1000, dflash="", ctx=16384, ub=None, users=1, kv=None, main="", rpc=""), **given))
    try:
        p, _ = muse.choose(a, (6656, 19968, [(FFN, False)] * 52), [("CUDA0", T3060, limit)])
    finally:
        muse.Plan.spare = real
    return p.a.kv, p.a.ub, p.a.embd_cpu, sum(p.keep)


check("room enough: q4_0, the usual buffers, all on the card", chosen(20000) == ("q4_0", 512, False, 52))
check("short of room: smaller buffers, then the embedding on the CPU, most layers kept", chosen(11000)[:3] == ("q4_0", 256, True))
check("still short: the smallest buffers keep all layers", chosen(14700) == ("q4_0", 128, True, 52))
check("a --kv the user gave stays", chosen(11000, kv="f16")[0] == "f16")
check("a draft model takes memory: smaller buffers rather than layers on the CPU", chosen(20000, dflash="draft.gguf") == ("q4_0", 256, True, 52))
check("--fast leaves the draft out when it would push layers off the card", chosen(16000, dflash="draft.gguf", fast=True) == ("q4_0", 512, False, 52))
check("--dflash alone keeps it", chosen(16000, dflash="draft.gguf")[3] < 52)
args = muse.Plan(SimpleNamespace(cards=0, board_layers=1000, dflash="", ctx=16384, ub=512, users=1, kv="q4_0", kv_host=True, rpc=""), (6656, 19968, [(FFN, False)] * 52),
                 [("CUDA0", T3060, 11500)])
args.blocks, args.keep = [52], [52]
line = args.args(True)
check("--kv-host reaches llama.cpp, and both cache types stay q4_0", "--kv-full-host" in line and "f16" not in line and line[line.index("-ctk") + 1] == "q4_0")
print("[PASS] muse_plan" if not failed else "%d failed" % failed)
sys.exit(1 if failed else 0)

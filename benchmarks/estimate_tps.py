#!/usr/bin/env python3
"""Decode speed model for GPU (Bantam) + FPGA boards. A model, not a measurement: python3 benchmarks/estimate_tps.py

Measured on one real board by the TritFabric authors (issue #140, m4-gate-g4-onboard.md, 175 MHz): ternary expert 5,614 cycles;
Q4_K engine 1 word per cycle and channel plus ~400 cycles per job; board round trip 2.7 us.
Measured on a GTX 1660 SUPER by Bantam's author (lab notebook 5.18, 5.20): ~22 ms per token without expert uploads, limited by
~2,550 kernel launches rather than by memory bandwidth; ~2 ms of it are the expert matmuls that move to the boards.
Assumed (nobody has measured this combination): the other GPUs scaled from that, GPU <-> CPU handoff, CPU speed, and the time
for expert layers that stay in Bantam's GPU cache.
"""
import math
import os
import random
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
from board import balanced, best_k, expert_ms, step_ms  # noqa: E402

CLK, JOB, TRIP = 175e6, 400, 2.7e-6
TRUNK = 2.1e9               # bytes the GPU reads per token
GPUS = {                    # memory bandwidth in bytes/s; time = 1660 SUPER time + the extra time to read the weights
    "GTX 1660": 192e9,
    "GTX 1660 SUPER / RTX 2060": 336e9,  # the 2060 has more compute, which does not shorten the launches: counted as equal
}
gpu_time = lambda bw: 20e-3 + TRUNK / bw - TRUNK / 336e9
HANDOFF = (4e-3, 8e-3)      # 40 layers, 0.1 .. 0.2 ms each
CPU_BW = 30e9               # Q4_K rows on the CPU, bytes/s
CACHE_LAYER = 0.33e-3       # one layer's experts in Bantam's GPU cache, including misses
N_TRIALS = 20000
random.seed(1)


def mean_max_load(n):       # experts on the busiest board when every expert lives on one board
    t = 0
    for _ in range(N_TRIALS):
        c = [0] * n
        for _ in range(8):
            c[random.randrange(n)] += 1
        t += max(c)
    return t / N_TRIALS


def ternary(n):
    if n == 1:  # 68 % of the experts fit one board; the CPU computes the others and at least 4 of 8 meanwhile (speeds measured on one PC: board.py)
        return expert_ms(4, 0.68, 1.0, 1) / 1e3, 0
    return 40 * (mean_max_load(n) * 5614 / CLK + TRIP), 0


GROUPS = 64 * (1 - math.comb(252, 8) / math.comb(256, 8))  # groups of 4 neighbouring experts that 8 of 256 experts fall into: 7.7


def q4k_whole_experts(n):   # for comparison: whole experts per board, second trip after the slowest board; down streams 4 x its words
    layers = {1: 10, 2: 21, 3: 31, 4: 40}[n]
    m = mean_max_load(n)
    return layers * (m * (8192 + JOB + 4 * 4096 + JOB) / CLK + 2 * TRIP), 40 - layers


def q4k_rows(n, layers=40):  # now: rows of every expert over all boards, overlapped trips, the rest on the CPU (kquant_experts.cpp: plan_rows)
    words, board, gu, dn = (2**25 - 8) // (layers * 256), 0, 0, 0
    for c in range(n):  # gate / up rows (16 words), then pairs of down rows (8 words stored, 4 x 8 streamed per group of 4 experts)
        even = (128 // n + (c < 128 % n)) * 4
        g = min(even, words // 64 * 4)
        d = even if words >= -(-128 // n) * 96 else min((words - 16 * g) // 32 * 4, 512 - dn)
        gu, dn = gu + g, dn + d
        board = max(board, 8 * (16 * g + JOB) + (GROUPS * (32 * d + JOB) if d else 0))
    cpu = 8 * (2304 * (512 - gu) + 1152 * (512 - dn)) / CPU_BW
    return layers * max(board / CLK + 2 * TRIP, cpu), 40 - layers


def show(name, gpu, t):
    lo, hi = (gpu + t[0] + h + t[1] * CACHE_LAYER for h in HANDOFF)
    print("  %-46s GPU %4.1f + experts %4.1f + GPU cache %3.1f + handoff 4 .. 8 ms = %2.0f - %2.0f tok/s"
          % (name, gpu * 1e3, t[0] * 1e3, t[1] * CACHE_LAYER * 1e3, 1 / hi, 1 / lo))


for g, bw in GPUS.items():
    print(g)
    show("1 board, AitherZeal (ternary)", gpu_time(bw), ternary(1))
    show("1 board, UD-IQ3_XXS, 21 layers on the board", gpu_time(bw), q4k_rows(1, 21))
    for n in (2, 3, 4):
        show("%d boards, AitherZeal (ternary)" % n, gpu_time(bw), ternary(n))
        show("%d boards, UD-IQ3_XXS, whole experts" % n, gpu_time(bw), q4k_whole_experts(n))
        show("%d boards, UD-IQ3_XXS, row split + CPU slice" % n, gpu_time(bw), q4k_rows(n))
print("ceiling for boards that work within the token (experts computed in no time, handoffs remain)")
for g, bw in GPUS.items():
    print("  %-46s = %2.0f - %2.0f tok/s" % (g, 1 / (gpu_time(bw) + HANDOFF[1]), 1 / (gpu_time(bw) + HANDOFF[0])))
# scripts/launchers/cluster.py: whole layers per GPU. Experts in VRAM cost the ~2 ms (all 40 layers, 1660 SUPER) of the profile above, more on
# the slower GTX 1660; only the board's layers need handoffs. Network: two crossings per token, 0.3 .. 1.5 ms each (assumed).
print("cluster: RTX 2060 (main) + GTX 1660 + 1 board, UD-IQ3_XXS, 16K context")


def cluster(n1660, n2060, board, net):
    f, s = gpu_time(336e9), gpu_time(192e9)
    t = f * (40 - n1660) / 40 + s * n1660 / 40 + 2e-3 * (n2060 + n1660 * 336 / 192) / 40
    b = q4k_rows(1, board)[0]
    lo, hi = (t + b + board * h / 40 + n for h, n in zip(HANDOFF, net))
    return t * 1e3, b * 1e3, 1 / hi, 1 / lo


for name, net in (("same PC", (0, 0)), ("1660 over the network", (0.6e-3, 3e-3))):
    print("  %-24s GPUs %4.1f + board %3.1f ms + handoff = %2.0f - %2.0f tok/s" % (name, *cluster(13, 8, 19, net)))
print("without any board, UD-IQ3_XXS")
print("  GTX 1660 alone (measured 1660 SUPER + slower memory)      = %2.0f - %2.0f tok/s" % tuple(1 / (1 / v + gpu_time(192e9) - gpu_time(336e9)) for v in (27, 30)))
t = gpu_time(336e9) * 27 / 40 + gpu_time(192e9) * 13 / 40 + 2e-3 * (8 + 13 * 336 / 192) / 40
# 19 layers' IQ3 experts on the CPU: 8 * 306 MiB / 256 each, at 10 .. 30 GB/s (assumed; IQ3 is slow on CPUs)
lo, hi = (1 / (t + 19 * (8 * 306 * 2**20 / 256 / bw + h / 40)) for bw, h in ((10e9, 8e-3), (30e9, 4e-3)))
print("  RTX 2060 + GTX 1660, 19 layers' experts on the CPU        = %2.0f - %2.0f tok/s" % (lo, hi))
# Both GPUs share Bantam's expert cache (cluster.py --experts cache). Measured by Bantam on one card: 73 % hits with 11 % of the experts
# cached, 87 % with 22 % (UD-IQ2_XXS); the hottest half carries 93 % of the routed weight. Assumed for 47 .. 56 % cached: 92 .. 96 % hits.
# Uploads at the measured 8.4 GB/s. Draft head, one token: a two-token step with drafting took ~1.45 x the GPU time of a plain one
# (derived from notebook 5.10, both runs at cache 600) and needs twice the uploads; measured acceptance 0.74 (prose) .. 0.93 (code).
gpu = gpu_time(336e9) * 17 / 40 + gpu_time(192e9) * 23 / 40 + 2e-3 * (17 + 23 * 336 / 192) / 40
up = lambda miss: 320 * miss * 306 * 2**20 / 256 / 8.4e9
print("  RTX 2060 + GTX 1660, shared expert cache                  = %2.0f - %2.0f tok/s" % (1 / (gpu + up(0.08)), 1 / (gpu + up(0.04))))
print("  the same + draft head (--mtp)                             = %2.0f - %2.0f tok/s" % (1.74 / (1.45 * gpu + 2 * up(0.10)), 1.93 / (1.45 * gpu + 2 * up(0.05))))
# bun-engine llama build: the lookup runs inside the GPU graph, no stop at the CPU per layer, plus fused kernels. Assumed: 0.05 .. 0.1 ms
# saved per layer (nobody has published a number for this model on these cards).
f = [gpu - 40 * x for x in (0.05e-3, 0.1e-3)]
print("  newer engine, shared expert cache                         = %2.0f - %2.0f tok/s" % (1 / (f[0] + up(0.08)), 1 / (f[1] + up(0.04))))
print("  newer engine + draft head                                 = %2.0f - %2.0f tok/s" % (1.74 / (1.45 * f[0] + 2 * up(0.10)), 1.93 / (1.45 * f[1] + 2 * up(0.05))))
# cluster.py --experts misses: the 1660 holds 13 layers, the 2060 caches the experts of 27 layers, the boards compute 80 % of its
# misses while it computes the hits. Assumed: 85 .. 92 % hits (the cache covers less than the shared one); each layer with a miss costs
# one more exchange with the host, 0.1 .. 0.2 ms with Bantam's engine, 0.03 .. 0.08 ms within the graph; board compute hides behind the GPU.
# The number of boards does not show: they work while the GPU does.
def misses(gain, slow, fast):
    res = []
    for hit, h, save in ((0.85, slow, gain[0]), (0.92, fast, gain[1])):
        t = gpu - 40 * save + 27 * 8 * (1 - hit) * 0.2 * 306 * 2**20 / 256 / 8.4e9 + 27 * (1 - hit**8) * h
        res.append((t, 27 * 8 * (1 - hit) * 0.2))
    return res


for name, args in (("Bantam's engine", ((0, 0), 0.2e-3, 0.1e-3)), ("newer engine, patched", ((0.05e-3, 0.1e-3), 0.08e-3, 0.03e-3))):
    (lo, _), (hi, _) = misses(*args)
    print("  boards take the cache misses, %-27s = %2.0f - %2.0f tok/s, with --mtp %2.0f - %2.0f"
          % (name, 1 / lo, 1 / hi, 1.74 / (1.45 * lo + 2e-3), 1.93 / (1.45 * hi + 1e-3)))
# 256K window. Bantam's own runs (UD-IQ2_XXS, notebook 5.31 - 5.35), after taking out the uploads that its smaller cache causes there, leave
# 6.5 .. 7.5 ms per token for a full window with its attention patch; a fresh chat pays only for the smaller cache. The newer engine has a
# row-list attention of its own (llama.cpp #33007), assumed to cost the same. Cache for two 6 GB cards from cluster.py: 34 % of the experts,
# 26 % with the draft head; hits read off Bantam's curve (6 % cached: 60 %, 14 %: 76 %, 22 %: 86 %): 89 .. 92 % and 87 .. 90 %.
print("256K window, UD-IQ3_XXS, no board: fresh chat / full window")
FULL = (7.5e-3, 6.5e-3)
for name, save in (("Bantam's engine", (0, 0)), ("newer engine", (0.05e-3, 0.1e-3))):
    for depth in ((0, 0), FULL):
        a = [gpu - 40 * s + d + up(m) for s, d, m in zip(save, depth, (0.11, 0.08))]
        b = [1.45 * (gpu - 40 * s + d) + 2 * up(m) for s, d, m in zip(save, depth, (0.13, 0.10))]
        # the boards take 80 % of the misses, an exchange per layer with a miss (see misses)
        h = (0.2e-3, 0.1e-3) if save[0] == 0 else (0.08e-3, 0.03e-3)
        c = [1.45 * (gpu - 40 * s + d) + 0.4 * up(m) + 1.45 * 27 * 0.65 * x for s, d, m, x in zip(save, depth, (0.13, 0.10), h)]
        print("  RTX 2060 + GTX 1660, %-16s %-12s %2.0f - %2.0f, --mtp %2.0f - %2.0f, --mtp + boards %2.0f - %2.0f tok/s"
              % (name, "full window" if depth[0] else "fresh chat", 1 / a[0], 1 / a[1], 1.74 / b[0], 1.93 / b[1], 1.74 / c[0], 1.93 / c[1]))
        # code: the ranges above run from prose (1.74 tokens per step) to code (1.93); here both ends with code
        print("    code only%31s--mtp %2.0f - %2.0f, --mtp + boards %2.0f - %2.0f tok/s" % ("", 1.93 / b[0], 1.93 / b[1], 1.93 / c[0], 1.93 / c[1]))
one = lambda bw, d, m: gpu_time(bw) + 2e-3 * 336e9 / bw + d + up(m)
for name, bw in (("RTX 2060 / 1660 SUPER", 336e9), ("GTX 1660", 192e9)):  # 600 .. 850 MiB of cache = 5 .. 7 % of the experts: 57 .. 62 % hits
    print("  %-22s fresh chat %2.0f - %2.0f, full window %2.0f - %2.0f tok/s" % (name, 1 / one(bw, 0, 0.43), 1 / one(bw, 0, 0.38), 1 / one(bw, FULL[0], 0.43), 1 / one(bw, FULL[1], 0.38)))
    code = [1.93 / (1.45 * (gpu_time(bw) + 2e-3 * 336e9 / bw + d) + 2 * up(m + 0.02)) for d, m in ((0, 0.43), (0, 0.38), (FULL[0], 0.43), (FULL[1], 0.38))]
    print("  %-22s writing code, --mtp: fresh chat %2.0f - %2.0f, full window %2.0f - %2.0f tok/s" % (name, *code))
print("for comparison, measured: GTX 1660 SUPER, Bantam alone, UD-IQ3_XXS, 16K context: 27 - 30 tok/s")
# bun-engine dual: the GPUs (no boards) and the boards (AitherZeal, no GPU) as two servers. Boards: the model of board.py, which fits the runs
# measured on one board; the board server has half the CPU, counted as 60 .. 100 % of an i7-5820K. Plain sums: both servers share the RAM's
# bandwidth, and nobody has measured how much that costs, so these are upper bounds. With Strata on the GPUs: estimate_strata.py.
print("two servers (dual), RTX 2060 + GTX 1660 without --mtp at 16K, upper bound, one request on each")
for n in range(1, 5):
    lo, hi = (1000 / step_ms(s, best_k(s, cpu, n, False), cpu, n, False) for cpu, s in ((c, balanced(c, n)) for c in (0.6, 1.0)))
    print("  %d board(s): GPUs %2.0f - %2.0f + boards %2.0f - %2.0f = up to %2.0f - %2.0f tok/s in total"
          % (n, 1 / (f[0] + up(0.08)), 1 / (f[1] + up(0.04)), lo, hi, 1 / (f[0] + up(0.08)) + lo, 1 / (f[1] + up(0.04)) + hi))
# bin/bun-engine muse: Muse Glimmer 1.5 30B, dense, Q4_K. Bytes from the shapes at 4.5 bits per weight: feed-forward 3 x 6656 x 19968 per
# layer; attention with its gate and the output go to the GPUs. Boards: 1 word per cycle and channel, columns padded to 8192 / 20480
# (dense_ffn.hpp). Assumed: 4.8 GB of weights fit a 6 GB card at 16K context, GPUs reach 75 % of their memory bandwidth, a handoff per
# layer outside the GPUs 0.1 .. 0.2 ms, the CPU 20 .. 40 GB/s. Nobody has measured any of it.
print("Muse Glimmer 1.5 30B, RTX 2060 + GTX 1660, 16K, no draft model")
FFN = 3 * 6656 * 19968 * 4.5 / 8
REST = 52 * (3 * 6656 * 4096 + 2 * 6656 * 256) * 4.5 / 8 + 6656 * 202048 * 4.5 / 8
on_gpu = int((2 * 4.8e9 - REST) / FFN)
gpus = sum((REST + on_gpu * FFN) / 2 / (0.75 * bw) for bw in (336e9, 192e9))
WORDS_CH = lambda n: -(-19968 // n) * 64 + -(-3328 // n) * 160  # words per layer, board and channel
for n in range(5):
    left = 52 - on_gpu
    b = min(left, (2**25 - 8) // WORDS_CH(n)) if n else 0
    board = b * (WORDS_CH(n) / CLK + 10 * JOB / CLK + 2 * TRIP) if n else 0
    t = [gpus + board + left * h / 40 + (left - b) * FFN / bw for h, bw in ((HANDOFF[1], 20e9), (HANDOFF[0], 40e9))]
    print("  %d board(s): %d layers on the GPUs, %d on the boards, %d on the CPU: GPUs %.0f + boards %.0f ms = %4.1f - %4.1f tok/s"
          % (n, on_gpu, b, left - b, gpus * 1e3, board * 1e3, 1 / t[0], 1 / t[1]))


for name, bw in (("RTX 2060", 336e9), ("GTX 1660", 192e9)):  # one card alone, no board (README)
    one = int((4.8e9 - REST) / FFN)
    t = [(REST + one * FFN) / (0.75 * bw) + (52 - one) * FFN / c for c in (20e9, 40e9)]
    print("  %s alone: %d layers on the GPU, %d on the CPU: %4.1f - %4.1f tok/s" % (name, one, 52 - one, 1 / t[0], 1 / t[1]))


# With the CPU share of muse.py (--cpu-rows auto, planned for its cautious 15 GB/s) the boards' layers run on boards and CPU together.
from muse import best_share, capacity, ffn_seconds  # noqa: E402
print("Muse Glimmer 1.5 30B, the same with the CPU computing a share of the rows of the boards' layers")
for n in range(1, 5):
    left = 52 - on_gpu
    f = best_share(6656, 19968, n, left, 15e9)
    b = min(left, capacity(6656, 19968, n, f))
    t = [gpus + left * h / 40 + ffn_seconds(6656, 19968, n, f, left, bw) for h, bw in ((HANDOFF[1], 20e9), (HANDOFF[0], 40e9))]
    print("  %d board(s): CPU share %.0f %% (%.1f GB of RAM), %d layers on boards + CPU, %d on the CPU alone: %4.1f - %4.1f tok/s"
          % (n, f * 100, f * b * FFN / 1e9, b, left - b, 1 / t[0], 1 / t[1]))


# Ternary Muse (HCHs, TQ1_0): the same model of the machine. Everything outside the feed-forward layers is INT4 as Q4_1 (5 bits), the boards
# cannot take these files. CUDA's TQ1_0 kernels on these cards: nobody has measured them, so they count like any other weights.
print("Muse Glimmer 1.5 30B ternary (TQ1_0), 16K, no draft model, no boards")
for name, bits in (("pure", 3 * 1.6875), ("hybrid", 2 * 1.6875 + 5)):
    layer, rest = 6656 * 19968 * bits / 8, REST * 5 / 4.5
    for cards, bws in (("RTX 2060 + GTX 1660", (336e9, 192e9)), ("RTX 2060", (336e9,)), ("GTX 1660", (192e9,))):
        on = max(0, min(52, int((len(bws) * 4.8e9 - rest) / layer)))
        gpu = sum((rest + on * layer) / len(bws) / (0.75 * bw) for bw in bws)
        t = [gpu + (52 - on) * layer / c for c in (20e9, 40e9)]
        print("  %-6s %-20s %2d layers on the GPUs: %4.1f - %4.1f tok/s" % (name, cards, on, 1 / t[0], 1 / t[1]))


# With an RTX 3060 12 GB (360 GB/s). A card holds its memory less 1.2 GB. If everything fits, muse.py fills the faster cards first (Plan.favour_fast);
# if not, every card is full and the CPU takes the other feed-forward layers.
def with_3060(layer, rest, cards):
    total, room = rest + 52 * layer, [(10.8e9 if name == "3060" else 4.8e9, bw) for name, bw in cards]
    if total <= sum(r for r, _ in room):
        t, left = 0, total
        for r, bw in sorted(room, key=lambda c: -c[1]):
            t, left = t + min(r, left) / (0.75 * bw), left - min(r, left)
        return 52, [t, t]
    on = int((sum(r for r, _ in room) - rest) / layer)
    gpu = sum((rest + on * layer) * r / sum(x for x, _ in room) / (0.75 * bw) for r, bw in room)
    return on, [gpu + (52 - on) * layer / c for c in (20e9, 40e9)]


R3060, R2060, G1660 = ("3060", 360e9), ("2060", 336e9), ("1660", 192e9)
print("Muse Glimmer 1.5 30B with an RTX 3060 12 GB, 16K, no draft model, no boards")
for name, layer, rest in (("Q4_K", FFN, REST), ("hybrid", 6656 * 19968 * (2 * 1.6875 + 5) / 8, REST * 5 / 4.5),
                          ("pure", 6656 * 19968 * 3 * 1.6875 / 8, REST * 5 / 4.5)):
    for cards in ((R3060,), (R3060, G1660), (R3060, R2060), (R3060, R2060, G1660)):
        on, t = with_3060(layer, rest, cards)
        print("  %-6s %-16s %2d layers on the GPUs: %4.1f - %4.1f tok/s" % (name, " + ".join(c[0] for c in cards), on, 1 / t[0], 1 / t[1]))

#!/usr/bin/env python3
"""Is a new bitstream worth it? Whole-system tok/s per option. A model, not a measurement: python3 benchmarks/estimate_bitstream.py

Constants come from estimate_tps.py (its sources are listed there). The decision and the room on the chip: docs/bitstream-decision.md.
  a  Q4_K engine with 2 words per cycle and channel; DDR4 then limits it to 36.47 GB/s (measured, m4-gate-g4-onboard.md) = 1.45 words
  b  core clock 200 MHz instead of 175 (every core cycle scales, also the PCIe part of a job: flatters b)
  c  native IQ3 engine at 1 word per cycle, so 1.41 x the weights per cycle (needs 1.41 x the multipliers) and 1.41 x the capacity
  d  SwiGLU + down chained on the board. The board then needs all of its down matrix' input, so experts can no longer be cut by rows:
     whole experts per board, or halves (256 columns each) on pairs of boards. Includes legal 512-column down matrices.
  e  512-column down matrices legal. Without e (and d) a down job reads four experts side by side: 4 x the words.
"""
import contextlib
import functools
import io
import itertools
import math
import sys

sys.dont_write_bytecode = True
with contextlib.redirect_stdout(io.StringIO()):
    import estimate_tps as E

CH_WORDS = 36.47e9 / 144                  # DDR4 words per second and channel, sustained
IQ3 = 306 * 2**20 / 256 * 8 / (3 * 2048 * 512)   # bits per weight of UD-IQ3_XXS' experts as estimate_tps.py sizes them (3.19)
DOWN, EXPERT = 589824, 1769472            # Q4_K bytes of one down matrix / of one expert
B4 = 36139 / 33889                        # board time for 4 tokens instead of 1 (measured, q4k_attn_q)
OPTIONS = "abcde"
load = functools.lru_cache(None)(E.mean_max_load)


class Core:
    def __init__(self, opts="", clk=None):
        self.o = opts
        self.clk = clk or (200e6 if "b" in opts else E.CLK)
        self.dens = 4.5 / IQ3 if "c" in opts else 1.0         # weights per DDR4 word, relative to Q4_K
        self.wps = min((2 if "a" in opts else 1) * self.clk, CH_WORDS)
        self.job = E.JOB / self.clk

    def t(self, words, dens=None):        # seconds to stream Q4_K-equivalent words per channel
        return words / (dens or self.dens) / self.wps


def expert_layer(core, n, layers, k, batch=1.0, cpu_batch=1.0, sw=False, cpu_down=False, cpu_bw=None):
    """Seconds for k experts of one layer on n boards; the CPU computes the rows that do not fit (as kquant_experts.cpp does).
    cpu_down: gate + up on the boards, down on the CPU, pipelined. sw: the best such plan and the best row split (software only)."""
    cpu = cpu_batch / (cpu_bw or E.CPU_BW)
    cap = (2**25 - 8) / (layers * 256) * core.dens            # Q4_K-equivalent words per expert, board and channel
    full = -(-128 // n) * 4
    res = []
    if cpu_down or sw:
        top = min(full, int(cap // 16 // 4 * 4))
        for r in range(4, top + 1, 4) if sw else (top,):
            tb = core.t(16 * r) * batch + core.job
            tc = (DOWN + (EXPERT - DOWN) * max(0, 512 - n * r) / 512) * cpu
            res.append(E.TRIP + tb + max(k - 1, 0) * max(tb, tc) + tc)
    if not cpu_down:
        down = 8 if set("de") & set(core.o) else 32
        top = min(full, int(cap // 24 // 4 * 4))
        for r in range(4, top + 1, 4) if sw else (top,):
            board = k * (core.t((16 + down) * r) * batch + 2 * core.job) + 2 * E.TRIP
            res.append(max(board, k * EXPERT * max(0, 512 - n * r) / 512 * cpu))
        for g in (1, 2) if "d" in core.o else ():             # chained layouts; g boards share an expert
            if n % g == 0 and 12288 * 256 * layers / n <= (2**25 - 8) * core.dens:
                busiest = load(n // g) * k / 8 if n > g else k
                res.append(max(1, busiest) * (core.t(12288 / g) * batch + core.job) + E.TRIP)
    return min(res)


def one_gpu(core, n, hand, **kw):
    return 1 / (E.gpu_time(336e9) + hand + 40 * expert_layer(core, n, 40, 8, **kw))


def one_gpu_ternary(core, n, hand):       # AitherZeal: the fused engine is limited by the core, so only the clock matters
    return 1 / (E.gpu_time(336e9) + hand + 40 * (load(n) * 5614 / core.clk + E.TRIP))


def misses(core, n, tokens=1, ctx="16K", good=True, hit=None, hand=None, acc=None, window=50e-6, share=0.8, distinct=0.8, **kw):
    """Two GPUs, newer engine: 27 layers of the 2060 are cached, the boards compute `share` of the misses. They work while the GPU computes
    the layer's hits (window: 50 us for all 8 experts, from its 2 ms per token); what takes longer is waited for."""
    hit = hit or {"16K": (0.85, 0.92), "256K": (0.80, 0.87)}[ctx][good]
    hand = hand or (0.08e-3, 0.03e-3)[good]
    acc = acc or (0.74, 0.93)[good]
    step = 1 if tokens == 1 else 1 + (0.45, 0.30)[good] * (tokens - 1)     # 1.45 for 2 tokens is derived, the rest is assumed
    gpu = (E.gpu - 40 * (0.05e-3, 0.1e-3)[good] + (E.FULL[good] if ctx == "256K" else 0)) * step
    slots, same = 8 * tokens, 1 if tokens == 1 else distinct               # misses of one step that need the same expert are one job
    wait = 0.0
    for m in range(1, slots + 1):
        p = math.comb(slots, m) * (1 - hit) ** m * hit ** (slots - m)
        k = max(1.0, m * same * share)
        t = expert_layer(core, n, 27, k, 1 if tokens == 1 else B4, 1 if tokens == 1 else 1 / distinct, **kw)
        wait += p * (hand + max(0.0, t - window * tokens * hit))
    upload = 27 * slots * (1 - hit) * same * (1 - share) * 306 * 2**20 / 256 / 8.4e9
    return sum(acc**i for i in range(tokens)) / (gpu + 27 * wait + upload)


def muse(core, n, hand, sw=False, cpu_bw=None):                # e: no padding to steps of 2,048 columns; c does not apply (the file is Q4_K)
    free = set("de") & set(core.o)
    words = -(-19968 // n) * (52 if free else 64) + -(-3328 // n) * (156 if free else 160)
    left = 52 - E.on_gpu
    b = min(left, (2**25 - 8) // words)
    jobs, trips = (8, 1) if "d" in core.o else (10, 2)
    layer, cpu = core.t(words, 1.0) + jobs * core.job + trips * E.TRIP, E.FFN / (cpu_bw or E.CPU_BW)
    if sw:                                # software only: the CPU computes rows of every layer in parallel (work package 086, issue #85)
        layer = 1 / (1 / layer + 1 / cpu)
    return 1 / (E.gpus + b * layer + left * hand / 40 + (left - b) * cpu)


# Boards only, AitherZeal: the table of issue #140, m5-live-heterogeneous.md 6.2 (one board, measured, 47.97 ms per token). Per class: ms, device
# GB/s, device share, limited by DDR4? Host and boards split every class so that both finish together; n boards = n x the device rate.
CLASSES = {"hc": (4.26, 22.46, .28, 0), "hc_up": (4.31, 23.18, .25, 0), "q4k": (8.38, 24.03, .38, 0), "q6k": (3.90, 35.44, .47, 1),
           "lm_head": (5.35, 35.77, .45, 1), "router": (1.56, 35.35, .65, 1), "moe": (5.05, 21.52, .50, 0)}


def boards_only(core, n):
    t = 47.97 - sum(c[0] for c in CLASSES.values())
    for name, (ms, dev, share, ddr) in CLASSES.items():
        host = dev * (1 - share) / share
        new = dev if ddr else min(36.47, dev * core.clk / E.CLK * (2 if name == "q4k" and "a" in core.o else 1))
        t += ms * (dev + host) / (n * new + host)
    return 1e3 / t


H = (E.HANDOFF[1], E.HANDOFF[0])          # slow, fast
SETUPS = []
for n in (3, 4):
    SETUPS.append(("RTX 2060, %d boards, UD-IQ3" % n, lambda c, g, n=n, **kw: one_gpu(c, n, H[g], **kw)))
for n in (3, 4):
    SETUPS.append(("RTX 2060, %d boards, AitherZeal" % n, lambda c, g, n=n, sw=0: one_gpu_ternary(c, n, H[g])))
for ctx, tok in itertools.product(("16K", "256K"), (1, 4)):
    SETUPS.append(("2 GPUs, misses, 3 boards, %s, %d tok" % (ctx, tok), lambda c, g, ctx=ctx, tok=tok, **kw: misses(c, 3, tok, ctx, bool(g), **kw)))
for n in (2, 3, 4):
    SETUPS.append(("Muse, 2 GPUs, %d boards" % n, lambda c, g, n=n, **kw: muse(c, n, H[g], **kw)))
for n in (1, 3):
    SETUPS.append(("boards only, AitherZeal, %d board(s)" % n, lambda c, g, n=n, sw=0: boards_only(c, n)))
COMBOS = ["".join(c) for r in range(6) for c in itertools.combinations(OPTIONS, r)]


def gain(f, o, clk=None, **kw):
    return [f(Core(o, clk), g, **kw) / f(Core(), g, **kw) - 1 for g in (0, 1)]


def table(**kw):
    print("  %-38s %-13s" % ("", "today") + "".join("%-12s" % o for o in OPTIONS) + "best combination")
    for name, f in SETUPS:
        cells = ["%+.0f..%+.0f%%" % tuple(100 * x for x in sorted(gain(f, o, **kw))) for o in OPTIONS]
        best = max(COMBOS, key=lambda o: sum(gain(f, o, **kw)) - 2e-3 * len(o))     # leave out what adds next to nothing
        print("  %-38s %-13s" % (name, "%.1f-%.1f" % tuple(sorted(f(Core(), g, **kw) for g in (0, 1)))) + "".join("%-12s" % c for c in cells)
              + "%.1f-%.1f (%+.0f%%, %s)" % (*sorted(f(Core(best), g, **kw) for g in (0, 1)), 100 * max(gain(f, best, **kw)), best or "none"))


if __name__ == "__main__":
    print("tok/s, pessimistic - optimistic assumptions; options as in the head of this file; gate: at least +10 %\n")
    print("1. Today = this bitstream with four experts side by side per down job")
    table()

    print("\n2. The same down matrices without a new bitstream: down on the CPU, gate + up on the boards (software only, %.0f GB/s assumed)"
          % (E.CPU_BW / 1e9))
    for name, f in SETUPS[:2] + SETUPS[4:8]:
        old, cpu, legal = ([f(Core(o), g, **kw) for g in (0, 1)] for o, kw in (("", {}), ("", {"cpu_down": True}), ("e", {})))
        print("  %-38s workaround %4.1f-%4.1f, down on CPU %4.1f-%4.1f, option e %4.1f-%4.1f" % (name, *sorted(old), *sorted(cpu), *sorted(legal)))

    print("\n3. Today = this bitstream with the best software (down matrices or more rows on the CPU at %.0f GB/s); the options get the same" % (E.CPU_BW / 1e9))
    table(sw=True)

    print("\n4. Sensitivity, RTX 2060 + 3 boards, UD-IQ3 (tok/s: workaround, best software, then best software + a, c, e, all)")
    row = lambda f: "  ".join("%5.1f" % x for x in (f(Core()), *(f(Core(o), sw=True) for o in ("", "a", "c", "e", "abcde"))))
    for h in (0.05, 0.1, 0.15, 0.2, 0.3):
        print("  handoff %.2f ms per layer        " % h + row(lambda c, **kw: one_gpu(c, 3, 40e-3 * h, **kw)))
    for bw in (10e9, 15e9, 20e9, 30e9, 50e9):
        print("  CPU %2.0f GB/s, handoff 0.15 ms   " % (bw / 1e9) + row(lambda c, **kw: one_gpu(c, 3, 6e-3, cpu_bw=bw, **kw)))

    print("\n5. Sensitivity, 2 GPUs + 3 boards on the misses, 16K (same columns)")
    for tok in (1, 4):
        for miss in (0.05, 0.10, 0.15, 0.25, 0.40):
            print("  %d token(s), miss rate %2.0f %%       " % (tok, 100 * miss) + row(lambda c, **kw: misses(c, 3, tok, hit=1 - miss, **kw)))
    for acc in (0.5, 0.74, 0.93):
        print("  4 tokens, acceptance %.2f        " % acc + row(lambda c, **kw: misses(c, 3, 4, good=False, acc=acc, **kw)))
    for h in (0.03e-3, 0.1e-3, 0.2e-3):
        print("  4 tokens, exchange %.2f ms       " % (h * 1e3) + row(lambda c, **kw: misses(c, 3, 4, good=False, hand=h, **kw)))
    for d in (0.5, 1.0):
        print("  4 tokens, %3.0f %% distinct experts " % (100 * d) + row(lambda c, **kw: misses(c, 3, 4, good=False, distinct=d, **kw)))
    for text, w in (("boards never waited for ", 1.0), ("GPU and boards in turn  ", 0.0)):
        print("  4 tokens, %s " % text + row(lambda c, **kw: misses(c, 3, 4, good=False, window=w, **kw)))
        print("  1 token,  %s " % text + row(lambda c, **kw: misses(c, 3, 1, good=False, window=w, **kw)))
    print("  Muse, 3 boards (no miss rate)     " + row(lambda c, **kw: muse(c, 3, 6e-3, **kw)))

    print("\n   Gain over the best software by CPU speed: e with RTX 2060, 3 / 4 boards (handoff 0.1 ms); a with Muse, 2 / 4 boards")
    for bw in (10e9, 15e9, 20e9, 25e9, 30e9, 40e9):
        x = [one_gpu(Core("e"), n, 4e-3, sw=True, cpu_bw=bw) / one_gpu(Core(), n, 4e-3, sw=True, cpu_bw=bw) - 1 for n in (3, 4)]
        x += [muse(Core("a"), n, 4e-3, True, bw) / muse(Core(), n, 4e-3, True, bw) - 1 for n in (2, 4)]
        print("   %2.0f GB/s: e %+.0f%% / %+.0f%%, a %+.0f%% / %+.0f%%" % (bw / 1e9, *(100 * v for v in x)))
    print("\n6. Core clock alone (gain over 175 MHz with the best software, the better end)")
    for mhz in (190, 200, 250):
        print("  %d MHz: " % mhz + ", ".join("%s %+.1f%%" % (SETUPS[i][0], 100 * max(gain(SETUPS[i][1], "", mhz * 1e6, sw=True))) for i in (0, 2, 9, 12)))

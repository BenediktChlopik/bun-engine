#!/usr/bin/env python3
"""New FPGA core (fpga/rtl/nc/README.md): the whole model on 1 .. 4 boards, tok/s from the real tensor list. Arithmetic, not a measurement.

Measured inputs: 36.47 GB/s of DDR4 per board (reports/m4-gate-g4-onboard.md); tokens accepted per step with DFlash2 and 8 tokens per step
as others measured them: 1.8 prose (llama.cpp issue 34109), 3.91 code and 5.8 math (RadixArk/Qwen4-35B-A3B-Dflash2).
Everything else is assumed and named in step().
"""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "bantam"))
import types
np = types.ModuleType("numpy")
try:
    import numpy as np
except ImportError: sys.modules["numpy"] = np
argv, sys.argv = sys.argv, ["x", "y"]
import make_synthetic_model as M
sys.argv = argv
BITS = {M.F32: 32, M.Q4_K: 4.5, M.Q5_0: 5.5, M.Q6_K: 6.5625, M.BF16: 16}
def prod(x):
    r = 1
    for v in x: r *= v
    return r
groups = {}
for name, ty, ne in M.tensors():
    if "embd" in name or "_exps" in name: continue
    n = prod(ne)
    g = "hc" if "hc_" in name else "lm_head" if name == "output.weight" else "router" if "gate_inp" in name else "matvec" if n > 200000 and "ple_" not in name else "small"
    groups.setdefault(g, [0, 0.0]); groups[g][0] += n; groups[g][1] += n * BITS[ty] / 8
if __name__ == "__main__":
    print("read per token, shipped formats:")
    for g, (n, b) in groups.items(): print("  %-8s %7.1f M weights %7.1f MB" % (g, n / 1e6, b / 1e6))
W = {g: v[0] for g, v in groups.items()}
EXP = 3 * 2048 * 512            # weights of one expert
DISTINCT = {1: 1.0, 2: .9, 3: .85, 4: .8, 6: .74, 8: .70}      # assumed, 0.8 for 4 tokens as in estimate_bitstream.py

GDN_CYCLES = 2491              # per head and step of up to 8 tokens, simulated (fpga/sim/nc/run.sh gdn); one unit per board

# weight formats of the matrix unit: bits per weight in DDR4, weights per cycle (two channels; 1 to 8 tokens cost the same). Simulated: run.sh mvu probe
FMT = {"q4_k": (4.5, 512), "nc8": (9, 256), "iq3_xxs": (3.09375, 512), "iq3_s": (3.515625, 512), "iq4_xs": (4.5, 256)}
# experts: layers, format of gate + up, format of down. "ud" = Unsloth's UD-IQ3_XXS file, read from its header on Hugging Face (2026-12-24)
EXPERTS = {"ternary": None, "ud": ((24, "iq3_xxs", "iq3_s"), (8, "iq4_xs", "q4_k"), (8, "iq3_s", "iq4_xs")), "all 3 bit": ((40, "iq3_xxs", "iq3_s"),), "q4_k": ((40, "q4_k", "q4_k"),)}
JOB = 60                         # cycles between two matrices, assumed

def step(N, B, fmt="new", experts="ternary", ctx=16384, eff=.85, clk=200e6, lat=2e-6, drafter=0.0, wide=1):
    """seconds for one step of B tokens. fmt shipped: BF16 packed without loss (0.787), Q6_K, Q4_K; safe: everything 8 bit; new: hc 8 bit, the rest 4.5 bit"""
    bw = 36.47e9 * eff
    bits = {"shipped": {"hc": 16 * .787, "lm_head": 6.5625, "router": 32, "matvec": groups["matvec"][1] * 8 / W["matvec"], "small": 16},
            "safe": {"hc": 9, "lm_head": 9, "router": 9, "matvec": 9, "small": 16}, "new": {"hc": 9, "lm_head": 4.5, "router": 9, "matvec": 4.5, "small": 16}}[fmt]
    parts = {}
    for g in W: parts[g] = max(W[g] * bits[g] / 8 / N / bw, W[g] / N / ((512 if bits[g] < 5 else 256 if bits[g] <= 9 else 128) / wide * clk))
    ex = 8 * B * DISTINCT[B] * EXP                                    # weights of the selected experts of one layer
    if experts == "ternary": parts["experts"] = 40 * max(ex * 1.75 / 8 / N / bw, ex / N / (960 * clk))
    else:
        parts["experts"] = 40 * 3 * 8 * B * DISTINCT[B] * JOB / clk
        for layers, gu, down in EXPERTS[experts]:
            for f, share in ((gu, 2 / 3), (down, 1 / 3)): parts["experts"] += layers * share * ex / N * max(FMT[f][0] / 8 / bw, wide / (FMT[f][1] * clk))
    parts["gdn"] = max(2 * 30 * 32 * 128 * 128 * 4 / N / bw, 30 * 32 * GDN_CYCLES / N / clk)
    kv = 10 * 2048 * 2 * 512 * 17 / 16 * (1 + .04 * (B - 1))
    idx = 10 * ctx / 4 * 128
    parts["attention"] = max(kv / N / bw, kv / N / (256 / wide * clk)) + max(idx * 17 / 16 / N / bw, idx * 4 / N / (256 / wide * clk))
    # exchanges between the boards: 8 per layer, 2048 values of 2 bytes per token each; pipelines fill 12 times per layer
    parts["exchange"] = 40 * 8 * (lat + 2048 * 2 * B * (N - 1) / N / 6.5e9) if N > 1 else 0
    parts["pipeline"] = 40 * 14 * 250 / clk
    parts["host/draft"] = 60e-6 + (drafter if B > 1 else 0)
    return sum(parts.values()), parts

def expert_bits(experts):
    return 1.75 if experts == "ternary" else sum(n * (2 * FMT[a][0] + FMT[b][0]) / 3 for n, a, b in EXPERTS[experts]) / 40

def capacity(experts, ctx, trunk=5.3):
    w = 10240 * EXP * expert_bits(experts) / 8 + sum(W[g] for g in W) * trunk / 8 + 10 * ctx * 2 * 512 * 17 / 16 + 63e6 + 10 * ctx / 4 * 128
    return w / 2**30
if __name__ == "__main__":
    print("\nexperts   bits per weight on the boards   GiB with 16K / 256K window (a board has 4.5)")
    for e in EXPERTS: print("  %-10s %5.2f %25.1f / %.1f" % (e, expert_bits(e), capacity(e, 16384), capacity(e, 262144)))
    fits = lambda e, n: "" if capacity(e, 16384) <= 4.45 * n else " (does not fit)"
    lohi = (dict(eff=.75, clk=175e6, lat=3e-6), dict(eff=.90, clk=225e6, lat=1.2e-6))
    print("\nA. one token per step, no drafts (tok/s; pessimistic eff .75, 175 MHz, 3 us .. optimistic .90, 225 MHz, 1.2 us)")
    for fmt, e in (("new", "ternary"), ("new", "ud"), ("safe", "ud")):
        print("  trunk %-5s experts %-8s: " % (fmt, e) + ", ".join("%d boards%s %3.0f-%3.0f" % (n, fits(e, n), *(1 / step(n, 1, fmt, e, **k)[0] for k in lohi)) for n in (2, 3, 4)))
    print("\nB. with DFlash2 drafts (drafter on the RTX 2060, 3-5 ms per step); best block size per text")
    AL = {"prose": 1.8, "code": 3.91, "math": 5.8}                 # measured by others with 8 tokens per step
    def accepted(al, B):                                           # geometric with the same mean at 8
        lo, hi = 0.0, .999
        for _ in range(60):
            a = (lo + hi) / 2
            if sum(a**i for i in range(8)) < al: lo = a
            else: hi = a
        return sum(a**i for i in range(B))
    for fmt, e in (("new", "ternary"), ("new", "ud"), ("safe", "ud"), ("new", "all 3 bit")):
        for n in (2, 3, 4):                                        # nc_xchg.sv connects 4 at most
            if fits(e, n): continue
            out = []
            for k_, al in AL.items():
                r = [max((accepted(al, B) / step(n, B, fmt, e, drafter=(5e-3, 3e-3)[j], **k)[0], B) for B in DISTINCT) for j, k in enumerate(lohi)]
                out.append("%s %3.0f-%3.0f (B=%d/%d)" % (k_, r[0][0], r[1][0], r[0][1], r[1][1]))
            print("  trunk %-5s experts %-9s %d boards: " % (fmt, e, n) + ", ".join(out))
    for e in ("ternary", "ud"):
        t, p = step(4, 8, "new", e, drafter=4e-3)
        print("\nms per step, 4 boards, %s, B=8: %.1f = " % (e, 1e3 * t) + ", ".join("%s %.1f" % (a, 1e3 * b) for a, b in p.items()))
    base = dict(eff=.82, clk=200e6, lat=2e-6)
    def code(B=8, al=3.91, experts="ud", fmt="new", dr=4e-3, N=4, **k): return al / step(N, B, fmt, experts, drafter=dr, **dict(base, **k))[0]
    print("\nC. what if? 4 boards, UD-IQ3_XXS, code, middle assumptions: %.0f tok/s" % code())
    for n, k in [("ternary experts", dict(experts="ternary")), ("experts of all layers IQ3_XXS / IQ3_S", dict(experts="all 3 bit")), ("experts as Q4_K, without the 3-bit decoder", dict(experts="q4_k")),
                 ("everything else at 8 bit", dict(fmt="safe")), ("exchange 10 us instead of 2", dict(lat=10e-6)), ("exchange 30 us", dict(lat=30e-6)), ("150 MHz", dict(clk=150e6)),
                 ("60 % of the DDR4 bandwidth", dict(eff=.6)), ("half the multipliers", dict(wide=2)), ("2.4 tokens accepted per step", dict(al=2.4)), ("256K window", dict(ctx=262144))]:
        print("  %-50s %.0f" % (n, code(**k)))

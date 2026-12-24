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

def step(N, B, fmt="new", ebits=1.75, ctx=16384, eff=.85, clk=200e6, macs=3072, lat=2e-6, drafter=0.0, spare=False):
    """seconds for one step of B tokens. fmt shipped: BF16 packed without loss (0.787), Q6_K, Q4_K; new: hc 8 bit, the rest 4.5 bit"""
    bw = 36.47e9 * eff
    bits = {"shipped": {"hc": 16 * .787, "lm_head": 6.5625, "router": 32, "matvec": groups["matvec"][1] * 8 / W["matvec"], "small": 16},
            "new": {"hc": 8.5, "lm_head": 4.5, "router": 8.5, "matvec": 4.5, "small": 16}}[fmt]
    t = 0; parts = {}
    for g in W:
        ddr = W[g] * bits[g] / 8 / N / bw
        mul = 4 if bits[g] > 9 else 2 if bits[g] > 5 else 1       # wider weights need more multipliers
        cmp = W[g] * B * mul / N / (macs * clk)
        parts[g] = max(ddr, cmp)
    ex = 40 * 8 * B * DISTINCT[B] * EXP
    parts["experts"] = max(ex * ebits / 8 / N / bw, 40 * 8 * B * EXP / N / (macs * clk) if ebits > 2 else ex / N / (960 * clk))
    parts["gdn"] = max(2 * 30 * 32 * 128 * 128 * 4 / N / bw, 30 * 32 * GDN_CYCLES / N / clk)
    kv = 10 * 2048 * 2 * 512 * 17 / 16 * (1 + .04 * (B - 1))
    idx = 10 * ctx / 4 * 128
    parts["attention"] = max(kv / N / bw, 10 * B * 16 * 2048 * 512 / N / (macs * clk)) + max(idx * 17 / 16 / N / bw, idx * 4 * B / N / (macs * clk))
    # exchanges between the boards: 8 per layer, 2048 values of 2 bytes per token each; pipelines fill 12 times per layer
    parts["exchange"] = 40 * 8 * (lat + 2048 * 2 * B * (N - 1) / N / 6.5e9) if N > 1 else 40 * 1 * 0
    parts["pipeline"] = 40 * 14 * 250 / clk
    parts["host/draft"] = 60e-6 + (drafter if B > 1 else 0)
    return sum(parts.values()), parts

def capacity(ebits, ctx, fmt="new"):
    w = 10240 * EXP * ebits / 8 + sum(W[g] for g in W) * 5.3 / 8 + 10 * ctx * 2 * 512 * 17 / 16 + 63e6 + 10 * ctx / 4 * 128
    return w / 2**30
if __name__ == "__main__":
    print("\ncapacity GiB: ternary 16K %.1f, 256K %.1f; 3.5 bit 16K %.1f, 256K %.1f (a board has 4.5)" % (capacity(1.75, 16384), capacity(1.75, 262144), capacity(3.5, 16384), capacity(3.5, 262144)))
    print("\nA. one token per step, no drafts (tok/s; pessimistic eff .75, 175 MHz, 3 us .. optimistic .90, 225 MHz, 1.2 us)")
    lohi = (dict(eff=.75, clk=175e6, lat=3e-6, macs=2048), dict(eff=.90, clk=225e6, lat=1.2e-6, macs=4096))
    for fmt, eb in (("shipped", 1.75), ("new", 1.75), ("new", 3.5)):
        print("  %-8s experts %.2f bit: " % (fmt, eb) + ", ".join("%d board%s %3.0f-%3.0f" % (n, "s"[:n > 1], *(1 / step(n, 1, fmt, eb, **k)[0] for k in lohi)) for n in (1, 2, 3, 4)))
    print("\nB. with DFlash2 drafts (drafter on the RTX 2060, 3-5 ms per step); best block size per text")
    AL = {"prose": 1.8, "code": 3.91, "math": 5.8}                 # measured by others with 8 tokens per step
    def accepted(al, B):                                           # geometric with the same mean at 8
        lo, hi = 0.0, .999
        for _ in range(60):
            a = (lo + hi) / 2
            if sum(a**i for i in range(8)) < al: lo = a
            else: hi = a
        return sum(a**i for i in range(B))
    for eb in (1.75, 3.5):
        for n in (2, 3, 4):
            out = []
            for k_, al in AL.items():
                r = []
                for j, k in enumerate(lohi):
                    r.append(max((accepted(al, B) / step(n, B, "new", eb, drafter=(5e-3, 3e-3)[j], **k)[0], B) for B in DISTINCT))
                out.append("%s %3.0f-%3.0f (B=%d/%d)" % (k_, r[0][0], r[1][0], r[0][1], r[1][1]))
            fits = capacity(eb, 16384) <= 4.4 * n
            print("  experts %.2f bit, %d boards%s: " % (eb, n, "" if fits else " (does not fit)") + ", ".join(out))
    for B in (1, 8):
        t, p = step(4, B, "new", 1.75, drafter=4e-3)
        print("\nms per step, 4 boards, ternary, B=%d: %.1f = " % (B, 1e3 * t) + ", ".join("%s %.1f" % (a, 1e3 * b) for a, b in p.items()))
    t, p = step(4, 1, "new", 1.75, ctx=262144); print("256K: %.1f ms" % (1e3 * t))
    base = dict(eff=.82, clk=200e6, lat=2e-6, macs=3072)
    def code(B=8, al=3.91, eb=1.75, fmt="new", dr=4e-3, N=4, **k): return al / step(N, B, fmt, eb, drafter=dr, **dict(base, **k))[0]
    print("\nC. what if? 4 boards, ternary, code, middle assumptions: %.0f tok/s" % code())
    for n, k in [("shipped formats (BF16, Q6_K) outside the experts", dict(fmt="shipped")), ("3.5 bit experts", dict(eb=3.5)), ("exchange 10 us instead of 2", dict(lat=10e-6)),
                 ("exchange 30 us", dict(lat=30e-6)), ("150 MHz", dict(clk=150e6)), ("60 % of the DDR4 bandwidth", dict(eff=.6)), ("half the multipliers", dict(macs=1536)),
                 ("2.4 tokens accepted per step", dict(al=2.4)), ("256K window", dict(ctx=262144))]:
        print("  %-50s %.0f" % (n, code(**k)))

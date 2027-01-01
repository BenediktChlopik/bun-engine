#!/usr/bin/env python3
"""New FPGA core (docs/new-fpga-core.md): the whole model on 1 .. 4 boards, tok/s. Arithmetic on top of simulated parts, not a measurement.

Where the numbers come from
  real tensor list     Unsloth's UD-IQ3_XXS file: formats read from its header on Hugging Face (2026-12-24), sizes from tests/checks/make_synthetic_model.py
  simulated            36.3 GB/s of DDR4 per board including every change between matrices, and the waiting times that are left (third_party/tritfabric/fpga/sim/nc/run.sh moe chain).
                       The memory model is built to match the 36.47 GB/s that was measured on a real board (issue #140, m4-gate-g4-onboard.md)
  measured by others   tokens accepted per step with DFlash2 and 8 tokens per step: 1.8 prose (llama.cpp issue 34109), 3.91 code, 5.8 math (RadixArk)
  assumed              everything marked with "assumed"
  "What if?" only      different experts at 4 tokens as measured by others: 21.9 of 32 on Qwen3.5-35B (8 of 256), arXiv 2610.38981, table 20; not Qwen4
"""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "checks"))
import types
try: import numpy                                                            # the tensor list needs none of it
except ImportError: sys.modules["numpy"] = types.ModuleType("numpy")
argv, sys.argv = sys.argv, ["x", "y"]
import make_synthetic_model as M
sys.argv = argv

# ---- weights that every step reads, whatever the text -------------------------------------------------------------------------------------------------
W = {}                                                                       # millions of weights are counted once per step, for all its tokens together
for name, ty, ne in M.tensors():
    if "embd" in name or "_exps" in name: continue
    n = 1
    for v in ne: n *= v
    g = "hc" if "hc_" in name else "lm_head" if name == "output.weight" else "router" if "gate_inp" in name else "qkv" if "attn_qkv_gate" in name \
        else "other" if n > 200000 and "ple_" not in name else "small"
    W[g] = W.get(g, 0) + n
# bits per weight in DDR4 (nc_mvu_ch.sv). file: the formats of the file, without loss; 4 bit: the big matrices converted to Q4_K, some quality lost
TRUNK = {"file": dict(hc=9, router=9, qkv=6.75, other=9, small=16, lm_head=6.75), "4 bit": dict(hc=9, router=9, qkv=4.5, other=4.5, small=16, lm_head=4.5)}
STATES = 2 * 30 * 32 * 64 * 1024 * 9 / 8                                      # linear attention: 30 layers, 32 heads, 64 KiB read and written, 512 of 576 bits used

# ---- experts --------------------------------------------------------------------------------------------------------------------------------------------
EXP = 3 * 2048 * 512                                                         # weights of one expert
DISTINCT = {1: 1.0, 2: .9, 3: .85, 4: .8, 6: .74, 8: .70}                    # share of the 8 B choices per layer that are different experts, assumed
PAPER = {1: 1.0, 2: .83, 3: .75, 4: .68, 6: .63, 8: .60}                     # for "What if?": only .68 at 4 tokens is measured (see above), the others are estimated
FMT = {"ternary": 1.75, "iq3_xxs": 3.09375, "iq3_s": 3.515625, "iq4_xs": 4.5, "q4_k": 4.5}
# layers, format of gate + up, format of down
EXPERTS = {"UD-IQ3_XXS": ((24, "iq3_xxs", "iq3_s"), (8, "iq4_xs", "q4_k"), (8, "iq3_s", "iq4_xs")), "all 3 bit": ((40, "iq3_xxs", "iq3_s"),),
           "Q4_K": ((40, "q4_k", "q4_k"),), "ternary": ((40, "ternary", "ternary"),)}
def expert_bits(e): return sum(n * (2 * FMT[a] + FMT[b]) / 3 for n, a, b in EXPERTS[e]) / 40
def expert_bytes(e, B, share=DISTINCT): return 40 * 8 * B * share[B] * EXP * expert_bits(e) / 8

SIM_BW = 36.3e9                                                              # per board, simulated
SIM_WAIT = {1: 1.07e-3, 2: .29e-3, 3: .20e-3, 4: .26e-3}                       # waiting that the read-ahead does not hide, per step, exchange 1 us + data (run.sh chain)
SIM_WAIT_PER_US = .27e-3                                                      # more of it for every us that the exchange takes longer (4 boards, 40 layers x 8 exchanges)
GPU_BW = 336e9 + 192e9                                                        # RTX 2060 + GTX 1660, data sheet

def step(N, B, trunk="file", experts="UD-IQ3_XXS", ctx=16384, bw=1.0, late=0.0, drafter=4e-3, clk=200e6, gpu=None, serial=False, share=DISTINCT):
    """seconds per part of one step of B tokens. bw: share of the simulated DDR4 speed; late: more us per exchange than simulated;
    gpu: share of their memory bandwidth that the GPUs reach on experts, None = GPUs only guess tokens; serial: linear attention not alongside"""
    b, t = SIM_BW * bw * N, TRUNK[trunk]
    p = {"trunk": sum(W[g] * t[g] / 8 for g in ("hc", "router", "qkv", "other", "small")) / b, "states": STATES / b}
    p["waiting"] = SIM_WAIT[N] + SIM_WAIT_PER_US * late + (1.8e-3 * 4 / N if serial else 0)
    # sparse attention: no unit yet. 16 heads x 2,048 cells x 256 x (keys + values), 256 8-bit products per cycle and token; the index has 4 heads, a cell for 4 tokens
    p["attention*"] = (10 * 2048 * (1 + .04 * (B - 1)) * 16 * 512 + 10 * ctx / 4 * 128 * 4) / N / (256 * clk)
    ex, head = expert_bytes(experts, B, share), W["lm_head"] * t["lm_head"] / 8
    if gpu is None: p["experts"], p["output"] = ex / b, head / b
    else:                                                                    # assumed: hot experts in 8.8 GB of video memory serve 80 % of the choices; 12 us per layer for the way there and back; 20 % lost to uneven shares
        g = GPU_BW * gpu
        p["experts"] = 1.2 * min(max(s / 100 * ex / g + 40 * 12e-6, (1 - s / 100) * ex / b) for s in range(0, 81))
        p["output"] = head / (b + 336e9 * gpu)
    p["guessing*"] = (drafter if B > 1 else 0) + 60e-6
    return sum(p.values()), p

def gib(experts, N, ctx, trunk="file", hot=0.0):
    """GiB per board"""
    return (10240 * EXP * expert_bits(experts) / 8 * (1 - hot) + sum(W[g] * TRUNK[trunk][g] / 8 for g in W) + 10 * ctx * 2 * 512 * 9 / 8 + STATES / 2 + 10 * ctx / 4 * 144) / N / 2**30

ACCEPT = {"prose": 1.8, "code": 3.91, "math": 5.8}                             # tokens per step of 8, measured by others
def accepted(al, B):                                                          # geometric with the same mean at 8
    lo, hi = 0.0, .9999
    for _ in range(60):
        a = (lo + hi) / 2
        lo, hi = (a, hi) if sum(a**i for i in range(8)) < al else (lo, a)
    return sum(a**i for i in range(B))
def tps(text, N, **k):                                                        # best number of tokens per step
    if text is None: return 1 / step(N, 1, **k)[0], 1
    return max((accepted(ACCEPT[text], B) / step(N, B, **k)[0], B) for B in DISTINCT)

LOW, HIGH = dict(bw=.85, late=4, drafter=5e-3, clk=175e6), dict(bw=1.0, late=0, drafter=3e-3, clk=200e6)
if __name__ == "__main__":
    print("One step of 8 tokens, UD-IQ3_XXS as in the file, 16K window (ms; * = part that is not built)")
    for N, g in ((4, None), (3, None), (2, None), (4, .5), (3, .5), (2, .5)):
        t, p = step(N, 8, gpu=g)
        print("  %d boards%s %5.1f = " % (N, " + GPUs*" if g else "       ", 1e3 * t) + ", ".join("%s %.1f" % (a, 1e3 * v) for a, v in p.items()))
    print("\nGiB per board (4.5 there), 16K / 256K window")
    for e in EXPERTS: print("  %-11s " % e + ", ".join("%d boards %4.1f / %4.1f" % (n, gib(e, n, 16384), gib(e, n, 262144)) for n in (2, 3, 4)))
    print("  %-11s " % "hot on GPUs" + ", ".join("%d boards %4.1f / %4.1f" % (n, gib("UD-IQ3_XXS", n, 16384, hot=.62), gib("UD-IQ3_XXS", n, 262144, hot=.62)) for n in (2, 3, 4)))
    print("\ntok/s, UD-IQ3_XXS, from: DDR4 15 % slower than simulated, 4 us more per exchange, 5 ms of guessing, 175 MHz; to: as simulated, 3 ms of guessing")
    for title, k, boards in (("boards compute, RTX 2060 guesses", {}, (4,)), ("the same, trunk at 4 bit", dict(trunk="4 bit"), (4,)),
                             ("GPUs compute hot experts too*", dict(gpu=1), (2, 3, 4))):
        for N in boards:
            out = []
            for text in (None, "prose", "code", "math"):
                a, b = (tps(text, N, **dict(r, **k, **({"gpu": g} if "gpu" in k else {}))) if "gpu" not in k else tps(text, N, **dict(r, gpu=g)) for r, g in ((LOW, .4), (HIGH, .57)))
                out.append("%s %.0f-%.0f (%d tokens)" % (text or "no guesses", a[0], b[0], b[1]))
            print("  %-34s %d boards: " % (title, N) + ", ".join(out))
    mid = dict(bw=.95, late=1)
    def code(N=4, **k): return tps("code", N, **dict(mid, **k))[0]
    print("\nWhat if? 4 boards, code, middle values: %.0f tok/s" % code())
    for n, k in (("different experts: .68 at 4 tokens, rest estimated", dict(share=PAPER)), ("linear attention after its matrix, not alongside", dict(serial=True)), ("everything but the experts at 4 bit", dict(trunk="4 bit")), ("all experts IQ3_XXS / IQ3_S", dict(experts="all 3 bit")),
                 ("experts as Q4_K, without the 3-bit decoder", dict(experts="Q4_K")), ("ternary experts (no decoder in this core)", dict(experts="ternary")), ("exchange 10 us longer", dict(late=10)),
                 ("60 % of the DDR4 speed", dict(bw=.6)), ("guessing in 2 ms", dict(drafter=2e-3)), ("256K window", dict(ctx=262144)), ("GPUs compute hot experts*, half their bandwidth", dict(gpu=.5)),
                 ("the same with 3 boards", dict(gpu=.5, N=3)), ("the same with 2 boards", dict(gpu=.5, N=2))):
        print("  %-50s %4.0f" % (n, code(**k)))
    # Two people: one pass over the weights, 4 of the 8 tokens each. Each has its own linear-attention state and window, so "states" and
    # "attention" are paid twice; 8 tokens of two texts share fewer experts (80 % different instead of 70 %, assumed). The unit for two is not built.
    print("\nTwo people at once, 16K window each: tok/s per person / both")
    for title, boards, gpus in (("boards compute, RTX 2060 guesses", 4, (None, None)), ("GPUs compute hot experts too*", 3, (.4, .57)), ("GPUs compute hot experts too*", 4, (.4, .57))):
        out = []
        for text in ("prose", "code"):
            v = []
            for r, g in zip((LOW, HIGH), gpus):
                t, p = step(boards, 8, gpu=g, **r)
                t += p["states"] + p["attention*"] + p["experts"] * (.80 / DISTINCT[8] - 1)
                v.append(accepted(ACCEPT[text], 4) / t)
            out.append("%s %.0f-%.0f / %.0f-%.0f" % (text, v[0], v[1], 2 * v[0], 2 * v[1]))
        print("  %-34s %d boards: " % (title, boards) + ", ".join(out))
    one = (10 * 16384 * 2 * 512 * 9 / 8 + STATES / 2 + 10 * 16384 / 4 * 144) / 2**30
    print("  memory for the second person: %.2f GiB per board with 4 boards, %.2f with 3 (4.5 there, %.1f / %.1f used by one)"
          % (one / 4, one / 3, gib("UD-IQ3_XXS", 4, 16384), gib("UD-IQ3_XXS", 3, 16384, hot=.62)))

#!/usr/bin/env python3
"""Speed model for Qwen4-35B-A3B (UD-IQ3_XXS) on Strata with an RTX 2060 and a GTX 1660: python3 scripts/estimate_strata.py

A model, not a measurement: nobody has published a run with these two cards. At the end it is compared with runs of others (Strata's repository,
commit 64056e7d70, and issue #9394 there). They lie between 0.7 and 1.3 of the model. An RTX 2060 has the memory bandwidth and the integer speed
of the RTX 3060 Laptop, but fewer tuned kernels, so the estimates are 0.56 to 0.80 of the model.
"""
MiB, GB = 2**20, 1e9
# ---- the file (tests/bun-engine/make_synthetic_model.py: tensor list; formats of the experts read from the real header)
DENSE, HEAD = 1.78e9, 0.417e9                 # bytes that every step reads: all layers without experts; the word table of the output (Q6_K)
EXPERT = 1.384e6                              # one expert, mean of the 40 layers
VOCAB = {"full": 1.0, "latin": 62102 / 248320, "en": 40525 / 248320}
KV, INDEX = {"int8": 10560, "q4_0": 5760}, 1280  # bytes per token of the window: keys and values, and the index that is searched
# ---- cards: GB/s and units from the data sheets
CARDS = {"RTX 2060": (336, 30, 5900), "GTX 1660": (192, 22, 5900), "RTX 2080 Ti": (616, 68, 11000), "RTX 4070": (504, 46, 11900), "RTX 3060": (360, 28, 11900)}
# ---- assumed
EFF, EFF_HEAD, EFF_EXPERT = .58, .65, .48     # share of the memory bandwidth on the layers' tables, the word table, the experts
LAUNCH, SYNC = 2.5e-3, 25e-6                  # starting the kernels of a step; one stop at the CPU per layer
ROW = .6e-3                                   # every further token of a step on an RTX 2060 (attention, norms, arithmetic)
TRIP = 30e-6                                  # one layer's inputs to the helper card and its results back
CPU_BW, CPU_FIX = 37e9, 10e-6                 # experts on the CPU
FIXED = 1100                                  # MiB: CUDA, kernels, graphs, reserve
DISTINCT = {1: 8, 2: 14.5, 3: 19.5, 4: 24}    # different experts per layer for the tokens of a step (8 each)
RIGHT = {"prose": (.74, .65, .60), "code": (.93, .90, .87)}  # chance that the next draft is right, if all before were (first one: Bantam)
SCORE = 78.2e-6 / 131072 / 3 * 68             # search of the index: s per token of the window, layer and token of a step, times units (docs/QSAROWS.md: RTX 2080 Ti)
SCORE_ROWS = 49.2 / 78.2                      # the same with STRATA_QSA_ROWS=1


def hits(share):
    """share of the choices that the most used experts serve (Bantam's curve; 22 % also fits Strata's 80 to 87 %)"""
    pts = ((0, 0), (.06, .60), (.11, .73), (.14, .76), (.22, .86), (.35, .91), (.50, .94), (.75, .98), (1, 1))
    for (a, x), (b, y) in zip(pts, pts[1:]):
        if share <= b:
            return x + (y - x) * (share - a) / (b - a)
    return 1


def step(main="RTX 2060", helper="GTX 1660", T=3, vocab="latin", ctx=262144, filled=0, resident=32768, kv="int8", draft_mib=923, rows=False, expert_gain=1.0, dense=DENSE, expert=EXPERT,
         cpu=CPU_BW, slots=None, parts=False):
    """seconds of one step that checks T tokens (T - 1 of them guesses)"""
    bw, units, mib = CARDS[main]
    bw *= GB
    held = min(resident, ctx)
    room = mib - FIXED - (dense + HEAD) / MiB - (draft_mib + HEAD * VOCAB[vocab] * (vocab != "full") / MiB) * (T > 1) - held * KV[kv] / MiB - ctx * INDEX / MiB
    on_main = slots or max(0, room * MiB / expert)
    on_helper = (CARDS[helper][2] - 800) * MiB / expert if helper else 0
    h_main, h_all = hits(min(1, on_main / 10240)), hits(min(1, (on_main + on_helper) / 10240))
    n = DISTINCT[T]
    t_main = n * h_main * expert / (EFF_EXPERT * expert_gain * bw)
    t_help = n * (h_all - h_main) * expert / (EFF_EXPERT * expert_gain * CARDS[helper][0] * GB) + TRIP if helper else 0
    t_cpu = n * (1 - h_all) * expert / cpu + CPU_FIX
    p = {"layers": dense / (EFF * bw), "launches": LAUNCH, "more tokens": ROW * (T - 1) * 30 / units, "experts": 40 * (max(t_main, t_help, t_cpu) + SYNC), "output": HEAD / (EFF_HEAD * bw),
         "drafts": (T - 1) * (HEAD * VOCAB[vocab] / (EFF_HEAD * bw) + .6e-3 * 336e9 / bw), "search": 10 * filled * SCORE / units * T * (SCORE_ROWS if rows else 1)}
    return (sum(p.values()), p, on_main, h_main, h_all) if parts else sum(p.values())


def tokens(T, text):
    n, c = 1, 1
    for r in RIGHT[text][:T - 1]:
        c *= r
        n += c
    return n


def show(name, low=.56, high=.80, **k):
    v = lambda text, f: tokens(k.get("T", 3), text) / step(**dict(k, filled=f))
    f = k.get("ctx", 262144) - 16384
    print("  %-58s" % name + " | ".join("%3.0f-%-3.0f" % (low * x, high * x) for x in (v("prose", 0), v("code", 0), v("prose", f), v("code", f))) + " tok/s")


if __name__ == "__main__":
    print("one step with 3 tokens, RTX 2060 + GTX 1660, window 256K, new chat")
    t, p, slots, a, b = step(parts=True)
    print("  " + ", ".join("%s %.1f" % (k, 1e3 * v) for k, v in p.items()) + " = %.1f ms" % (1e3 * t))
    print("  %d experts on the RTX 2060 serve %.0f %% of the choices, both cards together %.0f %%" % (slots, 100 * a, 100 * b))
    print("estimates%52s prose   | code    | prose, window full | code, full" % "")
    show("RTX 2060 + GTX 1660, 256K window")
    show("  as Strata sets it up: whole word table for drafts", vocab="full")
    show("  with 1.2 x faster expert and search kernels (tune)", rows=True, expert_gain=1.2)
    show("  32K window", ctx=32768)
    show("RTX 3060 12 GB alone, 256K window", main="RTX 3060", helper=None)
    show("RTX 2060 alone, 256K window", helper=None)
    show("GTX 1660 alone, 256K window, smaller draft layer", main="GTX 1660", helper=None, draft_mib=400)
    print("published runs, one card each, new chat")
    for name, got, T, k in (("RTX 3060 Laptop 6 GB, as set up / best tuning", (54.4, 74.8), 3, dict(vocab="full")),
                            ("RTX 2080 Ti, Q4_K_M, WSL2, 2,299 experts on the card", (90.4,), 2, dict(main="RTX 2080 Ti", expert=1.77e6, slots=2299, cpu=60e9, dense=1.25e9, vocab="full")),
                            ("RTX 4070, UD-Q4_K_XL, 128K window, 3,117 experts", (132.6,), 3, dict(main="RTX 4070", expert=2.04e6, slots=3117, cpu=65e9, ctx=131072, vocab="full"))):
        v = tokens(T, "prose") / step(helper=None, T=T, **k)
        print("  %-54s measured %s tok/s, model %.0f (%s of it)" % (name, " / ".join("%.1f" % g for g in got), v, " / ".join("%.2f" % (g / v) for g in got)))

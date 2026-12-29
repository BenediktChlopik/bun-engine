#!/usr/bin/env python3
"""Run Muse Glimmer 1.5 30B, a dense model, on one or more GPUs plus the FPGA boards. Started by: bin/bun-engine muse

  bin/bun-engine muse [--ctx N] [--users N] [--ub N] [--kv q4_0|q8_0|f16] [--kv-host] [--port P] [--dflash] [--fast] [--mmproj FILE] [--main DEVICE]
                         [--draft-alpha A] [--lookup DIR[:DIR]] [--lookup-text FILE[:FILE]] [--lookup-session]
                         [--vram DEV=MIB,...] [--no-ngram] [--board-layers N] [--cpu-rows F] [--cpu-bw GB/S] [--dry-run] [--plan-compare]
                         [-- extra llama-server args]

Text that came up before is drafted again, up to 32 tokens at a time (llama.cpp's ngram-mod; needs no memory; the answers come from the
same probabilities). It helps most where the model repeats text, as in code edits. On by default for one user when no board computes layers.

--dflash also drafts with a small model (DFlash2). --fast takes a smaller 3-bit file and a small draft model (bin/bun-engine download
muse-fast) and leaves the draft model out if it would push layers off the GPU. --draft-alpha A (the paper takes 2.2) lets the draft model
draft up to 15 tokens and hands the target only as many as it is sure of (LibraSpec, patches/llama.cpp/05).

--lookup also drafts from the files of project folders, --lookup-text from reference files, and both from earlier requests;
--lookup-session from earlier requests only (AgSpec, patches/llama.cpp/06; docs/lookup.md). The server keeps them in memory, and all
its users share them.

--kv-host keeps the K/V cache of the 13 full-attention layers in RAM (about 940 MiB at 256K); the 39 sliding-window layers stay on the
GPU. The answers do not change, but the CPU computes those layers' attention, slower the longer the conversation is.

--users N answers N requests at the same time; --ctx is shared equally. A board computes up to 4 tokens in the time of one, so the
total speed grows with the users while each one gets less than alone. "bin/bun-engine serve --muse" adds keys and equal turns.

Every token needs every weight, and 16 GB of them do not fit two 6 GB cards. Attention, KV cache and output (a fifth of the model) always
go to the GPUs, which then take as many feed-forward layers as fit. The boards hold the rest in their own memory, all of them working on
one layer together, while the CPU computes the share F of its rows; what does not fit there either stays with the CPU alone. llama.cpp
estimates the memory (llama-fit-params). See docs/muse.md.
"""
import argparse
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import launchlib as lib  # noqa: E402
from launchlib import say  # noqa: E402

ARCH = "muse-glimmer"
Q4_K = 12
PATTERN = r"^blk\.(%s)\.ffn_(gate|up|down)\.weight$=%s"
WORDS = 2**25 - 8  # per board and channel


def cpu_rows(rows, share):
    """rows per channel that the CPU computes: the same formula as cpu_rows in third_party/tritfabric/host/src/bantam/dense_ffn.cpp"""
    return min(int(share * (rows // 4) + 0.5), rows // 4 - 1) * 4


def board_words(n_embd, n_ff, boards, share=0.0):
    """words per layer and channel on the fullest board"""
    stored = lambda cols: -(-cols // 2048) * 2048 // 256 * 2  # words per row and channel, padded to whole activation beats
    cut = lambda rows, c: rows // 4 * c // boards * 4
    gu, dn = (r - cpu_rows(r, share) for r in (n_ff, n_embd // 2))
    return max((cut(gu, c + 1) - cut(gu, c)) * stored(n_embd) + (cut(dn, c + 1) - cut(dn, c)) * stored(n_ff) for c in range(boards))


def capacity(n_embd, n_ff, boards, share=0.0):
    """layers that the boards hold: the same formula as layer_capacity in third_party/tritfabric/host/src/bantam/dense_ffn.cpp"""
    if not boards or n_embd % 256 or n_ff % 256:
        return 0
    return WORDS // board_words(n_embd, n_ff, boards, share)


def ffn_seconds(n_embd, n_ff, boards, share, layers, bw, most=1000):
    """Speed model, not a measurement: seconds per token for `layers` feed-forward layers outside the GPUs. Boards: 1 word per cycle and channel
    at 175 MHz, ~10 jobs of 400 extra cycles and 2 round trips of 2.7 us per layer. CPU: limited by reading its weights at bw bytes/s. Both
    work on the same layer at the same time, so the slower one counts; layers that the boards cannot hold are the CPU's alone."""
    whole = 3 * n_embd * n_ff * 144 / 256 / bw
    n = min(layers, capacity(n_embd, n_ff, boards, share), most)
    return n * max(board_words(n_embd, n_ff, boards, share) / 175e6 + 4000 / 175e6 + 5.4e-6, share * whole) + (layers - n) * whole if n else layers * whole


def best_share(n_embd, n_ff, boards, layers, bw, most=1000):
    """the CPU share with the shortest time, in steps of 1 %"""
    if not layers or not capacity(n_embd, n_ff, boards):
        return 0.0
    return min((i / 100 for i in range(91)), key=lambda f: (ffn_seconds(n_embd, n_ff, boards, f, layers, bw, most), f))


def read_model(path):
    """(n_embd, n_ff, [(MiB of the feed-forward weights, the boards can take them)] per layer)"""
    size, good, shapes = {}, {}, set()
    kv, tensors = lib.read_gguf(path)
    for name, ne, t in tensors:
        m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)\.weight", name)
        if m:
            il = int(m[1])
            size[il] = size.get(il, 0) + lib.mib(name, ne, t)
            good[il] = good.get(il, True) and t == Q4_K
            dims = [d for d in ne if d != 1]  # some files pad a matrix with dimensions of size 1
            shapes.add(tuple(dims if m[2] != "down" else dims[::-1]))
    if kv.get("general.architecture") != ARCH:
        raise SystemExit("this command is for Muse Glimmer; the file says '%s'" % kv.get("general.architecture"))
    n = lib.field(kv, "block_count")
    if len(shapes) != 1 or sorted(size) != list(range(n)):
        raise SystemExit("unexpected feed-forward layers in " + path)
    (n_embd, n_ff), = shapes
    return n_embd, n_ff, [(size[il], good[il]) for il in range(n)]


class Plan:
    """blocks[i]: number of layers of the i-th GPU; keep[i]: how many of them keep their feed-forward weights there"""

    def __init__(self, a, model, order):
        self.a, self.order = a, order
        self.n_embd, self.n_ff, self.layers = model
        self.set_share(0.0)
        self.draft = lib.draft_mib(a.dflash, a.ctx, a.ub, a.users) if a.dflash else 0
        self.blocks, self.keep, self.cache = [], [], {}

    def set_share(self, share):
        """share of the rows of the boards' layers that the CPU computes"""
        self.share = share
        self.cap = min(capacity(self.n_embd, self.n_ff, self.a.cards, share), self.a.board_layers)

    def place(self):
        """(layers of the boards, layers of the CPU)"""
        out, start = [], 0
        for n, k in zip(self.blocks, self.keep):
            mine = sorted(range(start, start + n), key=lambda il: (self.layers[il][1], il))  # the GPU first keeps what the boards cannot take
            out += mine[k:]
            start += n
        fpga = sorted(il for il in out if self.layers[il][1])[:self.cap]
        return fpga, sorted(set(out) - set(fpga))

    def args(self, dry):
        fpga, cpu = self.place()
        if dry:
            fpga, cpu = [], sorted(fpga + cpu)  # the dry run needs no plugin: both are outside the GPUs
        # -np also tells llama-fit-params about the KV cells that every further user needs (its own sliding window)
        v = ["--device", ",".join(d[0] for d in self.order), "-ngl", "99", "-fa", "on", "-c", str(self.a.ctx), "-ctk", self.a.kv, "-ctv", self.a.kv,
             # with a draft model, llama.cpp keeps -b rows of the target's hidden states on the GPU for it: fewer rows, less memory
             "-b", str(max(1024 if self.tight() or self.a.dflash else 2048, self.a.ub)), "-ub", str(self.a.ub), "-np", str(self.a.users)]
        if getattr(self.a, "kv_host", False):
            v += ["--kv-full-host"]
        v = lib.rpc(self.a) + v
        if getattr(self.a, "embd_cpu", False):  # and with it a tied output layer; saves video memory
            v += ["-ot", r"token_embd\.weight=CPU"]
        if len(self.order) > 1:
            v += ["-ts", ",".join(map(str, self.blocks[:-1] + [self.blocks[-1] + 1]))]  # + 1: the output layer
        for x, b in ((fpga, "BUN_ENGINE"), (cpu, "CPU")):
            if x:
                v += ["-ot", PATTERN % (lib.ranges(x), b)]
        return v

    def tight(self):
        """smaller buffers, because the usual ones leave layers outside the GPUs"""
        return self.a.ub < 512 or getattr(self.a, "embd_cpu", False)

    def spare(self, blocks, keep):
        """MiB left on every GPU"""
        key = (tuple(blocks), tuple(keep))
        if key not in self.cache:
            self.blocks, self.keep = list(blocks), list(keep)
            free = lib.spare(self.a, self.order, self.args(True), self.draft)
            self.cache[key] = free, getattr(lib, "parts", None), getattr(lib, "host_kv", 0)
        self.blocks, self.keep = list(blocks), list(keep)
        free, self.parts, self.host_kv = self.cache[key]
        return free

    def fill(self, blocks):
        """as many feed-forward layers as fit on every GPU; None: not even the rest fits"""
        keep = [0] * len(blocks)
        if min(self.spare(blocks, keep)) < 0:
            return None
        for i, n in enumerate(blocks):
            keep[i] = lib.largest(0, n, lambda k: self.spare(blocks, keep[:i] + [k] + keep[i + 1:])[i] >= 0)
        return keep

    def favour_fast(self, blocks):
        """Everything fits the GPUs: move layers from the slower cards to the faster ones as far as they have room. A token passes the cards
        one after the other, so every layer is computed sooner on a faster card. Each card keeps at least one layer."""
        speed = [lib.gpu_speed(d[1]) for d in self.order]
        for slow in sorted(range(len(blocks)), key=lambda i: speed[i]):
            for fast in sorted(range(len(blocks)), key=lambda i: -speed[i]):
                if not 0 < speed[slow] < speed[fast]:  # an unknown card is left alone
                    continue

                def moved(k):
                    b = list(blocks)
                    b[slow], b[fast] = b[slow] - k, b[fast] + k
                    return b
                blocks = moved(lib.largest(0, blocks[slow] - 1, lambda k: min(self.spare(moved(k), moved(k))) >= 0))
        return blocks

    def solve(self):
        n, free = len(self.layers), [d[2] for d in self.order]
        blocks = [max(1, round(n * f / sum(free))) for f in free[:-1]]
        blocks.append(n - sum(blocks))
        if blocks[-1] < 1:
            raise SystemExit("too many GPUs for %d layers" % n)
        best, tried = None, set()
        while tuple(blocks) not in tried:  # a GPU that keeps all its layers takes one more from the GPU that keeps the smallest part
            tried.add(tuple(blocks))
            keep = self.fill(blocks)
            if keep and (best is None or sum(keep) > sum(best[1])):
                best = (list(blocks), keep)
            if not keep:
                s = self.spare(blocks, [0] * len(blocks))
                full, tight = s.index(max(s)), s.index(min(s))
            else:
                part = [k / b for k, b in zip(keep, blocks)]
                full, tight = part.index(max(part)), part.index(min(part))
                if keep[full] < blocks[full] or full == tight:
                    break
            if blocks[tight] < 2 or full == tight:
                break
            blocks[tight] -= 1
            blocks[full] += 1
        if best is None:
            programs = lib.gpu_programs()
            raise SystemExit("not even attention and KV cache fit the GPUs, with %s MiB free. %s" % (
                ", ".join(str(d[2]) for d in self.order),
                "These programs hold video memory, stop them:\n  " + "\n  ".join(programs) if programs else
                "If another program holds video memory, stop it (nvidia-smi lists them); otherwise use a smaller --ctx or --ub 128"))
        if best[0] == best[1]:  # no layer is outside the GPUs
            blocks = self.favour_fast(best[0])
            best = (blocks, list(blocks))
        return self.spare(*best)


def choose(a, model, order):
    """(plan, spare MiB) as search() finds it; --fast drops the draft model where it costs layers on the GPU"""
    plan, spare = search(a, model, order)
    outside = lambda p: sum(map(len, p.place()))
    if getattr(a, "fast", False) and a.dflash and not a.cards and outside(plan):
        alone = search(argparse.Namespace(**dict(vars(a), dflash="")), model, order)
        if outside(alone[0]) < outside(plan):
            return alone
    return plan, spare


def search(a, model, order):
    """(plan, spare MiB). The KV cache is q4_0 unless --kv says otherwise. Without boards and --ub: the first setting with all layers on the
    GPUs, or else the one with the most: smaller buffers first, then the embedding on the CPU, then the smallest buffers. --ub 32, the last
    step, is slower at reading the prompt and is taken only if it gets every layer onto the GPUs."""
    kvs = [a.kv or "q4_0"]
    sizes = [(a.ub, False), (a.ub, True)] if a.ub else [(512, False), (256, False), (256, True), (128, True), (32, True)]
    if a.cards:
        sizes = [(a.ub or 512, False)]
    best = error = None
    for kv in kvs:
        for ub, embd_cpu in sizes:
            c = argparse.Namespace(**dict(vars(a), kv=kv, ub=ub, embd_cpu=embd_cpu))
            plan = Plan(c, model, order)
            try:
                spare = plan.solve()
            except SystemExit as e:
                error = e
                continue
            outside = sum(map(len, plan.place()))
            if not outside:
                return plan, spare
            if best is None or (outside < best[0] and (ub != 32 or a.ub)):
                best = (outside, plan, spare)
    if best is None:
        raise error
    return best[1], best[2]


def compare(a, model, order):
    """--plan-compare: a line per KV type and buffer size, so that nobody has to guess and run again"""
    say("%-5s %5s %-9s %15s %12s" % ("--kv", "--ub", "embedding", "layers not GPU", "MiB spare"))
    for kv in (a.kv,) if a.kv else ("q4_0", "q8_0", "f16"):
        for ub in (a.ub,) if a.ub else (512, 256, 128, 32):
            for embd_cpu in (False, True):
                c = argparse.Namespace(**dict(vars(a), kv=kv, ub=ub, embd_cpu=embd_cpu))
                plan = Plan(c, model, order)
                try:
                    spare = plan.solve()
                    outside = sum(map(len, plan.place()))
                except SystemExit:
                    spare, outside = None, None
                if outside == 0 or embd_cpu:  # the embedding leaves the card only when that is needed
                    break
            say("%-5s %5d %-9s %15s %12s" % (kv, ub, "CPU" if embd_cpu else "GPU", "-" if outside is None else outside,
                                             "no fit" if spare is None else ", ".join(map(str, spare))))


def options():
    ap = argparse.ArgumentParser(usage=__doc__)
    lib.common_options(ap)
    ap.add_argument("--kv", choices=("f16", "q8_0", "q4_0"), help="KV cache type (default: q4_0, the smallest)")
    ap.add_argument("--kv-host", action="store_true", help="KV cache of the full-attention layers in RAM, their attention on the CPU")
    ap.set_defaults(ub=None)
    ap.add_argument("--plan-compare", action="store_true", help="print the plan's result for every --kv and --ub, start nothing")
    ap.add_argument("--users", type=int, default=1, help="answer this many requests at a time; --ctx is shared equally")
    ap.add_argument("--dflash", default="", metavar="GGUF")
    ap.add_argument("--fast", action="store_true", help="leave the --dflash model out if it would push layers off the GPU")
    ap.add_argument("--draft-alpha", type=float, default=0.0, metavar="A", help="cut drafts of the --dflash model by its confidence; 2.2 in the paper (0: off)")
    ap.add_argument("--lookup", default="", metavar="DIR[:DIR]", help="draft from the files of these folders and from earlier requests")
    ap.add_argument("--lookup-text", default="", metavar="FILE[:FILE]", help="draft from these texts and from earlier requests")
    ap.add_argument("--lookup-session", action="store_true", help="draft from earlier requests")
    ap.add_argument("--ngram", action=argparse.BooleanOptionalAction, help="draft from text that came up before (default: one user, no layers on boards)")
    ap.add_argument("--mmproj", default="", metavar="GGUF", help="image input; the vision encoder runs on the CPU")
    ap.add_argument("--board-layers", type=int, default=1000, help="at most this many feed-forward layers on the boards")
    ap.add_argument("--cpu-rows", default="auto", metavar="F", help="share of the rows of the boards' layers that the CPU computes, 0 .. 0.9 (default: from a speed model)")
    ap.add_argument("--cpu-bw", type=float, metavar="GB/S", help="how fast the CPU works through Q4_K weights, for --cpu-rows auto (default: measured at the start)")
    argv, extra = lib.split_extra()
    a = ap.parse_args(argv)
    if not 0 <= a.cards <= 8 or a.board_layers < 0:
        raise SystemExit("0 .. 8 boards, --board-layers 0 or more")
    if not 1 <= a.users <= 64 or a.ctx // a.users < 1:
        raise SystemExit("--users 1 .. 64, at most --ctx")
    try:
        a.share = None if a.cpu_rows == "auto" else float(a.cpu_rows)
    except ValueError:
        a.share = -1
    if not a.draft_alpha >= 0:
        raise SystemExit("--draft-alpha 0 or more")
    for name, paths, is_there in (("--lookup", a.lookup, os.path.isdir), ("--lookup-text", a.lookup_text, os.path.isfile)):
        for x in filter(None, paths.split(":")):
            if not is_there(x):
                raise SystemExit("%s: no such %s: %s" % (name, "folder" if name == "--lookup" else "file", x))
    a.store = bool(a.lookup or a.lookup_text or a.lookup_session)
    if (a.share is not None and not 0 <= a.share <= 0.9) or (a.cpu_bw is not None and not a.cpu_bw > 0):
        raise SystemExit("--cpu-rows auto or 0 .. 0.9, --cpu-bw above 0")
    # tokens of one step: one per user, with a draft the drafted ones too. A board computes up to 4 tokens in the time of one and takes
    # longer steps in several jobs; the CPU reads its rows once per job, so its speed counts for at most 4 tokens
    a.step = a.users * (1 + int(os.environ.get("DFLASH_N", "3")) if a.dflash else 1)
    if a.cpu_bw is None:
        tile = min(a.step, 4)
        a.cpu_bw = (lib.cpu_speed(a.plugin, a.threads, tile) if a.cards and a.share is None else None) or (15.0 if tile == 1 else 6.0)
    return a, extra


def tell(a, plan, spare, layers, fpga, cpu, can_host, seconds):
    """the plan in words: what is on which card, on the boards and on the CPU, and what could be better"""
    main_gpu = plan.order[-1][0]
    start = 0
    for (dev, name, free), n, k, s in zip(plan.order, plan.blocks, plan.keep, spare):
        say("%-8s: %s, %d MiB free: layers %d-%d%s, feed-forward weights of %d of them, %d MiB spare"
            % (dev, name, free, start, start + n - 1, " + output" if dev == main_gpu else "", k, s))
        start += n
    for (dev, _, free), p in zip(plan.order, getattr(plan, "parts", None) or []):
        say("VRAM    : %s: weights %d + KV cache %d + buffers %d + reserve %d%s = %d of %d MiB free"
            % (dev, *p[:4], " + draft %d" % p[4] if p[4] else "", sum(p), free))
    if a.kv_host:
        say("kv      : full-attention cache in RAM, %d MiB; the CPU computes its attention, slower the longer the conversation is" % plan.host_kv)
    gb = lambda part: sum(layers[il][0] for il in part) * 2**20 / 1e9
    say("FPGA    : %d board(s): feed-forward weights of %d layers, %.1f GB (room for %d)" % (a.cards, len(fpga), gb(fpga), plan.cap))
    if fpga:
        rows = 2 * (cpu_rows(plan.n_ff, plan.share) * plan.n_embd + cpu_rows(plan.n_embd // 2, plan.share) * plan.n_ff)
        say("CPU rows: %.0f %% of the rows of the boards' layers (%s), %.1f GB of RAM; estimate at %g GB/s: %.0f ms per %s for these layers, %.0f ms with --cpu-rows 0"
            % (100 * plan.share, "auto" if a.share is None else "--cpu-rows", len(fpga) * rows / 256 * 144 / 1e9, a.cpu_bw, seconds(plan.share) * 1e3,
               "token" if a.step == 1 else "step of %d tokens" % a.step, seconds(0.0) * 1e3))
    say("CPU     : feed-forward weights of %d layers, %.1f GB" % (len(cpu), gb(cpu)))
    if cpu and not fpga:
        say("note    : these %d layers are much slower on the CPU; free the cards (about %d MiB more video memory would hold them, "
            "nvidia-smi shows what uses it), or take a smaller --ctx or a smaller file" % (len(cpu), max(1, sum(layers[il][0] for il in cpu) - sum(spare))))
        if a.dflash:
            say("note    : the draft model takes memory that these layers need: without --dflash / --fast they may fit, which is likely faster")
        if can_host and not a.kv_host and a.ctx >= 65536:
            say("note    : --kv-host moves the full-attention KV cache to RAM and frees about %d MiB of video memory" % (a.ctx * 13 * 288 // 2**20))
        for x in lib.gpu_programs():
            say("note    : holds video memory: " + x)
    if a.cards and not fpga:
        say("note    : the boards have nothing to do" + ("" if any(g for _, g in layers) else ": they need Q4_K feed-forward weights"))  # also for ternary (TQ1_0) files
    if a.dflash:
        say("draft   : DFlash2 on %s, %d MiB" % (main_gpu, plan.draft))
    if a.ngram:
        say("ngram   : drafts up to 32 tokens from text that came up before (--no-ngram: off)")
    if a.draft_alpha:
        say("alpha   : drafts cut by the draft model's confidence, %g" % a.draft_alpha if a.dflash else
            "note    : --draft-alpha does nothing without a draft model (--dflash, --fast)")
    if a.store:
        say("lookup  : drafts also from earlier requests%s%s; all users of this server share them"
            % (", folders " + a.lookup if a.lookup else "", ", texts " + a.lookup_text if a.lookup_text else ""))
    if a.users > 1:
        say("users   : %d at a time, %d tokens of context each" % (a.users, a.ctx // a.users))


def command(a, plan, cpu):
    """llama-server with the plan's layers and the ways to draft"""
    main_gpu = plan.order[-1][0]
    # Meta's recommended sampling; a request can override it
    cmd = [a.bin + "/llama-server", *plan.args(False), "-m", a.model, "--fit", "off", "-t", a.threads, "--jinja", "--temp", "1.0", "--top-p", "0.95",
           "--top-k", "64", "--host", a.host, "--port", a.port, *lib.CACHE_ARGS]
    # the first with a draft wins: ngram-mod (24 tokens matched), then the store, then the draft model
    # "draft-dflash" takes DFlash and DFlash2 files; "draft-dflash2" would refuse a plain DFlash file and then draft nothing
    drafts = (["ngram-mod"] if a.ngram else []) + (["store"] if a.store else []) + (["draft-dflash"] if a.dflash else [])
    if cpu or a.embd_cpu:
        cmd += ["--load-mode", "none"]  # llama.cpp advises it when tensors stay on the CPU; options after "--" override it
    if drafts:
        cmd += ["--spec-type", ",".join(drafts)]
    if a.ngram:  # n-min 0: also short continuations; n-max 32 was the best of 16, 32 and llama.cpp's defaults for code on an RTX 3060 (0xVirlx)
        cmd += ["--spec-ngram-mod-n-min", "0", "--spec-ngram-mod-n-max", "32"]
    if a.store:  # beside a draft model the store speaks only after a long match, else its short guesses would replace the model's
        cmd += ["--spec-store-min-match", "8" if a.dflash else "4"]
        for flag, paths in (("--spec-store-dir", a.lookup), ("--spec-store-text", a.lookup_text)):
            if paths:
                cmd += [flag, paths]
    if a.dflash:  # 3 drafted tokens with boards: a board computes up to 4 tokens in the time of one. With --draft-alpha the engine
        # takes the whole block of the draft model (at most 15) and cuts it
        cmd += lib.dflash_args(a, main_gpu, 15 if a.draft_alpha else 3 if a.cards else 4) + ["--spec-draft-n-ubatch", str(min(a.ub, 256))]
        if a.draft_alpha:
            cmd += ["--spec-draft-alpha", str(a.draft_alpha)]
    if a.mmproj:
        cmd += ["--mmproj", a.mmproj, "--no-mmproj-offload"]
    return cmd


def environment(a, plan, fpga, cpu, cmd):
    """the variables for the server; where the engine cannot share its time, cmd gets the option that helps a little"""
    env = {k: v for k, v in os.environ.items() if k not in ("BUN_ENGINE_LAYERS", "BUN_ENGINE_MISSES", "BUN_ENGINE_FFN_LAYERS", "BUN_ENGINE_FFN_CPU_ROWS", "GGML_BACKEND_PATH")}
    if cpu or a.embd_cpu:  # weights in RAM in 2 MB pages (glibc 2.35 or newer), no reservation needed
        env.setdefault("GLIBC_TUNABLES", "glibc.malloc.hugetlb=1")
    if a.users > 1:
        if lib.shares_time(a.bin):
            env.setdefault("LLAMA_FAIR_PROMPT", "256")  # patches/llama.cpp/02: long prompts of one user do not stop the others
        else:
            cmd += ["-b", str(a.ub)]
            say("note    : this engine lacks the equal time split: while one user's long prompt is read, the others get slow")
    if fpga:
        env.update(lib.board_env(a, a.threads, busy_cpu=bool(cpu)), BUN_ENGINE_FFN_LAYERS=",".join(map(str, fpga)), BUN_ENGINE_FFN_CPU_ROWS=repr(plan.share))
    return env


def main():
    a, extra = options()
    model = read_model(a.model)
    layers = model[2]
    can_host = lib.has_option(a.bin, "--kv-full-host")
    if a.kv_host and not can_host:
        raise SystemExit("this engine has no --kv-full-host: run bin/bun-engine llama build again")
    for wanted, flag in ((a.draft_alpha and a.dflash, "--spec-draft-alpha"), (a.store, "--spec-store-dir")):
        if wanted and not lib.has_option(a.bin, flag):
            raise SystemExit("this engine has no %s: run bin/bun-engine llama build again" % flag)
    if a.plan_compare:
        return compare(a, model, lib.gpu_order(a))
    plan, spare = choose(a, model, lib.gpu_order(a))
    if a.dflash and not plan.a.dflash:
        say("draft   : left out, it would push layers to the CPU: free the card for it (desktop, other programs) or take a smaller --ctx")
    a = plan.a  # with the chosen --kv and --ub
    say("plan    : --kv %s --ub %d%s" % (a.kv, a.ub, ", input embedding in RAM" if a.embd_cpu else ""))
    n_out = sum(1 for part in plan.place() for il in part if layers[il][1])  # layers outside the GPUs that the boards can take
    jobs = -(-a.step // 4)  # per layer and step, one after the other
    seconds = lambda f: jobs * ffn_seconds(plan.n_embd, plan.n_ff, a.cards, f, n_out, a.cpu_bw * 1e9, a.board_layers)
    plan.set_share(best_share(plan.n_embd, plan.n_ff, a.cards, n_out, a.cpu_bw * 1e9, a.board_layers) if a.share is None else a.share)
    fpga, cpu = plan.place()
    if a.ngram is None:
        a.ngram = a.users == 1 and not fpga  # a board computes up to 4 tokens in one pass, so long drafts that miss would cost there
    tell(a, plan, spare, layers, fpga, cpu, can_host, seconds)
    cmd = command(a, plan, cpu)
    env = environment(a, plan, fpga, cpu, cmd)  # before the next line: it may add an option to cmd
    lib.start(a, cmd + extra, env)


if __name__ == "__main__":
    main()

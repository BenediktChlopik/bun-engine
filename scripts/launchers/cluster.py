#!/usr/bin/env python3
"""Run one ordinary quant (UD-IQ3_XXS ...) on several GPUs plus the FPGA boards. Started by: bin/bun-engine cluster

  bin/bun-engine cluster [--rpc HOST:PORT[,...]] [--main DEVICE] [--ctx N] [--ub N] [--kv f16|q8_0|q4_0] [--port P] [--trim-loops on|off]
                            [--mtp] [--vram DEV=MIB,...] [--board-layers N] [--experts auto|cache|misses|place] [--dry-run] [-- extra llama-server args]

Every GPU gets whole layers. The "main" GPU (the fastest one in this machine) has the last layers and the output; each other GPU
gets a block of layers WITH their experts, so a token enters and leaves it once, also over the network (--rpc). The main GPU
fills its memory with experts too, the boards take what is left, and only what does not fit there either goes to the CPU.
Without boards the GPUs instead share Bantam's expert cache (--experts cache): all experts wait in pinned RAM, and every GPU keeps the
ones its own layers use most. About half of all experts fit on two 6 GB cards, so few have to be uploaded per token.
With boards and enough RAM (--experts misses) the other GPUs hold whole layers, the main GPU alone caches the experts of the rest, and the
boards compute most of its cache misses while the GPU computes the hits, instead of waiting for uploads.
llama.cpp itself estimates the memory (llama-fit-params, a dry run without allocation). See docs/bantam.md, "Cluster".
"""
import argparse
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
from bantam_layers import GOOD, capacity  # noqa: E402
import launchlib as lib  # noqa: E402

TEMPLATE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/templates/qwen4/qwen4-chat-template.loopguard-v2.jinja"
from launchlib import say  # noqa: E402

PATTERN = r"^blk\.(%s)\.ffn_(gate|up|down)_exps\.weight$=%s"


def read_model(path):
    """n_all (blocks, with the draft block), n_trunk, {layer: (MiB of its experts, the boards can take them)}"""
    kv, tensors = lib.read_gguf(path)
    size, good = {}, {}
    for name, shape, t in tensors:
        m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", name)
        if m:
            il = int(m[1])
            size[il] = size.get(il, 0) + lib.mib(name, shape, t)
            good[il] = good.get(il, True) and t in GOOD
    n_all = lib.field(kv, "block_count")
    return n_all, n_all - lib.field(kv, "nextn_predict_layers"), {il: (size[il], good[il]) for il in size}


class Plan:
    """blocks[i]: layers of the i-th other GPU (experts included); n_main: layers whose experts the main GPU holds"""

    def __init__(self, a, model, order, cards):
        self.a, self.order, self.cards = a, order, cards
        self.n_all, self.n_trunk, self.experts = model
        self.blocks, self.n_main, self.cache, self.misses = [], 0, None, []
        self.fixed = False  # with a cache: the other GPUs hold their own experts, only the main GPU has a cache
        # the draft layer's experts and its context live on the main GPU; with boards its experts go there
        self.draft = lib.draft_mib(a.dflash, a.ctx, a.ub) if a.dflash else 0 if not a.mtp else 600 + (0 if cards else sum(self.experts[il][0] for il in range(self.n_trunk, self.n_all)))

    def place(self):
        if self.cache is not None:
            return [], [], list(range(sum(self.blocks) if self.fixed else 0, self.n_trunk))  # "CPU" = pinned RAM behind the GPUs' cache
        start = sum(self.blocks)
        rest = list(range(start, self.n_trunk))
        cap = min(capacity(self.cards, self.a.cpu_share) - self.a.mtp, self.a.board_layers) if self.cards else 0
        # the main GPU first takes what the boards cannot
        main = sorted(rest, key=lambda il: (self.experts[il][1], il))[:self.n_main]
        left = [il for il in rest if il not in main]
        fpga = [il for il in left if self.experts[il][1]][:max(cap, 0)]
        cpu = [il for il in left if il not in fpga]
        draft = list(range(self.n_trunk, self.n_all))
        if self.a.mtp and self.cards:
            fpga += draft
        return main, fpga, cpu

    def args(self, dry):
        main, fpga, cpu = self.place()
        if dry and self.a.mtp:
            fpga = [il for il in fpga if il < self.n_trunk]
        if dry:
            cpu, fpga = cpu + fpga, []  # the dry run needs no plugin: both are outside the GPUs
        ot = [PATTERN % (lib.ranges(x), b) for x, b in ((fpga, "BUN_ENGINE"), (cpu, "CPU")) if x]
        start = sum(self.blocks)
        v = lib.rpc(self.a) + ["--device", ",".join(d[0] for d in self.order), "-ngl", "99", "-fa", "on", "-c", str(self.a.ctx), "-ctk", self.a.kv, "-ctv",
                           self.a.kv, "-b", "2048", "-ub", str(self.a.ub), "-np", str(self.a.users)]
        if self.a.users > 1 and not dry:  # llama-fit-params does not know it
            v += ["-kvu"]  # one pool of cells: llama.cpp's long-context attention and pausing a request need it
        if len(self.order) > 1:
            v += ["-ts", ",".join(map(str, self.blocks + [self.n_all + 1 - start]))]
        for x in ot:
            v += ["-ot", x]
        return v

    def spare(self):
        """MiB left on every GPU"""
        return lib.spare(self.a, self.order, self.args(True), self.draft)

    def fits(self, blocks, n_main):
        self.blocks, self.n_main = list(blocks), n_main
        return self.spare()

    def solve(self):
        """largest blocks first, then the main GPU's experts; memory grows with every layer, so bisect"""
        n_other = len(self.order) - 1
        blocks = [1] * n_other
        for i in range(n_other):
            most = self.n_trunk - 1 - sum(blocks[:i]) - (n_other - 1 - i)
            blocks[i] = lib.largest(0, most, lambda n: self.fits(blocks[:i] + [n] + blocks[i + 1:], 0)[i] >= 0)
            if blocks[i] == 0:
                raise SystemExit("%s (%s) has no room for a single layer: free memory or use a smaller --ctx / --ub" % self.order[i][:2])
        spare = self.fits(blocks, lib.largest(0, self.n_trunk - sum(blocks), lambda n: self.fits(blocks, n)[-1] >= 0))
        if min(spare) < 0:
            raise SystemExit("this context does not fit (short by %d MiB): use a smaller --ctx, --ub 256 or --kv q8_0" % -min(spare))
        return spare

    def solve_main(self, boards=True):
        """the other GPUs hold their layers' experts, the main GPU caches the rest; the boards (if any) compute its misses"""
        cards = self.cards if boards else 0
        self.__init__(self.a, (self.n_all, self.n_trunk, self.experts), self.order, 0)
        self.solve()
        blocks = self.blocks
        self.cache, self.fixed = 0, True
        spare = self.fits(blocks, 0)
        self.cache = spare[-1]
        # rows that do not fit the boards are computed by the CPU at the same time; a miss is one expert, so it may take more of them here
        mine = [il for il in range(sum(blocks), self.n_trunk) if self.experts[il][1]]
        self.misses = [] if not cards else mine[:min(capacity(cards, max(self.a.cpu_share, 0.75) if self.a.cpu_share else 0), self.a.board_layers)]
        return spare

    def solve_cache(self):
        """llama.cpp splits the cache budget like the layers (-ts): find the split whose common budget is largest"""
        n, total, seen = len(self.order), self.n_all + 1, {}
        self.__init__(self.a, (self.n_all, self.n_trunk, self.experts), self.order, 0)  # the boards take no part
        self.cache = 0

        def budget(blocks):
            key = tuple(blocks)
            if key not in seen:
                spare = self.fits(blocks, 0)
                share = blocks + [total - sum(blocks)]
                room = [s * total / k for s, k in zip(spare, share)]
                seen[key] = (min(room), room)
            return seen[key]

        free = [d[2] for d in self.order]
        blocks = [max(1, min(self.n_trunk - n, round(self.n_trunk * f / sum(free)))) for f in free[:-1]]
        while True:
            best, room = budget(blocks)
            tight, loose = room.index(min(room)), room.index(max(room))
            new = list(blocks)  # one layer from the tightest to the loosest GPU
            if tight < n - 1:
                new[tight] -= 1
            if loose < n - 1:
                new[loose] += 1
            if tight == loose or min(new, default=1) < 1 or sum(new) >= self.n_trunk or budget(new)[0] <= best:
                break
            blocks = new
        spare = self.fits(blocks, 0)
        self.cache = int(best)
        return spare


def options():
    ap = argparse.ArgumentParser(usage=__doc__)
    lib.common_options(ap)
    ap.add_argument("--cpu-share", type=float, default=0.5)
    ap.add_argument("--users", type=int, default=1, help="answer this many requests at a time; --ctx is shared equally (bin/bun-engine serve)")
    ap.add_argument("--kv", choices=("f16", "q8_0", "q4_0"), help="default: f16, above 64K context q4_0")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--trim-loops", choices=("on", "off"), default="on", help="Qwen4: on, earlier thinking that looped is not shown again "
                    "(templates/qwen4); off, the model file's own chat template")
    ap.add_argument("--dflash", default="", metavar="GGUF", help="draft with this DFlash2 model instead of the MTP head (of MTP)")
    ap.add_argument("--board-layers", type=int, default=40, help="at most this many trunk layers on the boards")
    ap.add_argument("--experts", default="auto", choices=("auto", "cache", "main", "misses", "place"),
                    help="cache: one cache over all GPUs; main: the others hold fixed layers, only the main GPU has a cache; misses: main + "
                         "the boards compute its misses; place: fixed layers everywhere")
    ap.add_argument("--cache-cpu-share", type=float, default=0, help="cache / main: part of the misses that the CPU computes instead of uploading them")
    ap.add_argument("--miss-share", type=float, default=0.8, help="--experts misses: part of the misses for the boards, the rest refreshes the cache")
    argv, extra = lib.split_extra()
    a = ap.parse_args(argv)
    for bad, why in ((not 0 <= a.cpu_share <= 0.9, "CPU_SHARE must be 0 .. 0.9"),
                     (a.users < 1, "--users must be at least 1"),
                     (a.dflash and a.mtp, "--dflash replaces --mtp: use one of them"),
                     (a.experts == "misses" and not a.cards, "--experts misses needs a board"),
                     (not 0 <= a.cache_cpu_share <= 1, "--cache-cpu-share must be 0 .. 1"),
                     (not 0 < a.miss_share <= 1, "--miss-share must be above 0 (the boards would be idle: use --experts main) and at most 1"),
                     (a.experts == "misses" and a.cache_cpu_share, "--cache-cpu-share does not apply to --experts misses: use --miss-share")):
        if bad:
            raise SystemExit(why)
    a.kv = a.kv or ("q4_0" if a.ctx > 65536 else "f16")
    return a, extra


def choose(a, model, order, need, pinned):
    """(the plan for --experts, MiB left on every GPU)"""
    plan, mode = Plan(a, model, order, a.cards), a.experts
    if mode == "auto":
        if order[-1][0].startswith("RPC"):
            mode = "place"  # a cache on a remote GPU would send experts over the network for every token
        elif a.cards:
            mode = "misses" if pinned else "place"
        elif a.rpc:  # no shared cache: its remote part would do the same
            mode = "main" if pinned else "place"
            if pinned:
                spare = plan.solve()
                if not plan.place()[2]:  # no expert is left for the CPU: nothing to cache
                    return plan, spare
        else:
            mode = "cache" if need > sum(d[2] for d in order) * 0.75 else "place"  # otherwise try to hold all of them for good
    if mode in ("main", "misses"):
        spare = plan.solve_main(mode == "misses")
        if plan.cache >= 300 and (mode == "main" or plan.misses):
            return plan, spare
        # everything fits the GPUs, or nothing is left for a cache
        if a.experts != "auto":
            raise SystemExit("--experts %s does not work here: %d MiB left for a cache, %d layers for the boards" % (mode, plan.cache, len(plan.misses)))
    elif mode == "cache":
        spare = plan.solve_cache()
        if plan.cache >= 300:
            return plan, spare
        if a.experts == "cache":
            raise SystemExit("no room for an expert cache: use a smaller --ctx or --ub")
    plan = Plan(a, model, order, a.cards)
    return plan, plan.solve()


def report_fixed(a, model, plan, pinned):
    """--experts main / misses"""
    first = 0
    for (dev, name, free), n in zip(plan.order, plan.blocks):
        say("%-8s: %s, %d MiB free: layers %d-%d with their experts" % (dev, name, free, first, first + n - 1))
        first += n
    rest = sum(model[2][il][0] for il in range(first, model[1]))
    say("%-8s: %s, %d MiB free: layers %d-%d + output, expert cache %d of %d MiB (%.0f %%)"
        % (*plan.order[-1], first, model[1] - 1, min(plan.cache, rest), rest, min(100, 100 * plan.cache / rest)))
    if plan.misses:
        say("FPGA    : %d board(s): cache misses of %d layers, %.0f %% of the misses" % (a.cards, len(plan.misses), 100 * a.miss_share))
    elif a.cards:
        say("note    : the boards are not used with --experts main")
    if not pinned:
        say("warning : not enough RAM to pin the experts: slower, and the cache cannot work inside the GPU graph")


def report_cache(a, model, plan, need, ram, pinned):
    """--experts cache"""
    first, share = 0, [n / (model[0] + 1) for n in plan.blocks + [model[0] + 1 - sum(plan.blocks)]]
    for (dev, name, free), n, s in zip(plan.order, plan.blocks + [model[1] - sum(plan.blocks)], share):
        say("%-8s: %s, %d MiB free: layers %d-%d%s, expert cache %d MiB" % (dev, name, free, first, first + n - 1, " + output" * (dev == plan.order[-1][0]), plan.cache * s))
        first += n
    say("cache   : %d of %d MiB of experts (%.0f %%), the rest in %s RAM" % (min(plan.cache, need), need, min(100, 100 * plan.cache / need), "pinned" if pinned else "file-backed"))
    if a.cards:
        say("note    : the boards are not used with --experts cache")
    if not pinned:
        say("warning : these experts want %.0f GiB of RAM, this machine has %.0f: misses will be slow. Try QUANT_NAME=UD-IQ2_XXS" % (need / 1024 + 6, ram / 1024))


def report_place(a, model, plan, spare):
    """--experts place"""
    (on_main, fpga, cpu), first = plan.place(), 0
    for (dev, name, free), n, s in zip(plan.order, plan.blocks + [0], spare):
        what = "layers %d-%d with their experts" % (first, first + n - 1) if n else "layers %d-%d + output, experts of %d of them" % (first, model[1] - 1, len(on_main))
        say("%-8s: %s, %d MiB free: %s, %d MiB left over" % (dev, name, free, what, s))
        first += n
    say("FPGA    : %d board(s): experts of %d layers%s" % (a.cards, sum(il < model[1] for il in fpga), " + the draft head" if a.mtp and a.cards else ""))
    say("CPU     : experts of %d layers" % sum(il < model[1] for il in cpu))
    if a.cards and not fpga:
        say("note    : everything fits on the GPUs, the boards stay idle (a longer --ctx would change that)")


def report_draft(a, plan, fpga, cpu):
    main_gpu = plan.order[-1][0]
    if a.mtp:
        say("draft   : repeated text (ngram-mod), then the MTP head, its experts on %s" % ("the boards" if fpga else main_gpu))
    if a.dflash:
        say("draft   : repeated text (ngram-mod), then DFlash2 on %s, %d MiB" % (main_gpu, plan.draft))
    step = 1 + int(os.environ.get("DFLASH_N", "3") if a.dflash else os.environ.get("MTP_N", "1") if a.mtp else 0)
    if a.users > 1:
        say("users   : %d at a time, %d tokens of context each" % (a.users, a.ctx // a.users))
        if plan.cache and step <= 8 < step * a.users:
            say("note    : %d users x %d tokens per step: above 8 llama.cpp looks up the expert cache outside the GPU graph, which is slower" % (a.users, step))
    if plan.cache and step > 8:
        say("note    : %d tokens per step: llama.cpp looks up the cache within the GPU graph for at most 8, use %s=7 or less" % (step, "DFLASH_N" if a.dflash else "MTP_N"))
    if main_gpu.startswith("RPC") and (fpga or cpu) and not plan.cache:
        say("warning : no GPU in this machine: every layer outside the GPUs crosses the network twice per token")


def command(a, plan, pinned, fpga, cpu):
    """(llama-server's command line, its environment)"""
    # the lookup within the GPU graph needs two free CPU threads when the host or a board computes misses
    threads = str(max(1, min(int(a.threads), (os.cpu_count() or 4) - 2))) if plan.misses or (plan.cache and a.cache_cpu_share) else a.threads
    cmd = [a.bin + "/llama-server", *plan.args(False), "-m", a.model, "--fit", "off", "-t", threads, "--jinja", "--host", a.host, "--port", a.port,
           *lib.CACHE_ARGS]
    if a.trim_loops == "on" and "qwen4" in os.path.basename(a.model).lower():  # its own template shows the model earlier loops again; a file named behind "--" wins
        cmd += ["--chat-template-file", TEMPLATE]
    if a.mtp:
        # repeated text first (free), then the draft head: Bantam measured the pair 17 - 26 % above the head alone (notebook 5.10)
        cmd += ["--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", os.environ.get("MTP_N", "1")]
    if a.dflash:
        cmd += ["--spec-type", "ngram-mod,draft-dflash2", *lib.dflash_args(a, plan.order[-1][0])]
    if plan.cache:
        cmd += ["--moe-cache-mib", str(plan.cache)] + (["-lm", "none"] if pinned else [])
        share = a.miss_share if plan.misses else a.cache_cpu_share
        if share:
            cmd += ["--moe-cache-cpu-share", str(share)]
    env, layers = dict(os.environ), plan.misses or fpga
    if a.users > 1:
        cmd += ["--kv-unified-per-slot", str(a.ctx // a.users)]
        if lib.shares_time(a.bin):
            env.setdefault("LLAMA_FAIR_PROMPT", "256")  # patches/llama.cpp/02: long prompts of one user do not stop the others
        else:
            cmd += ["-b", str(a.ub)]
            say("note    : this engine lacks the equal time split: while one user's long prompt is read, the others get slow. "
                "Run bin/bun-engine llama build again")
    if layers:
        busy_cpu = bool(cpu) and not plan.misses  # layers whose experts llama.cpp computes on the CPU
        env.update(lib.board_env(a, threads, busy_cpu), BUN_ENGINE_LAYERS=",".join(map(str, sorted(layers))))
        # the CPU's experts live in the page cache, which the plugin cannot tell from free RAM: then it takes only the rows it has to
        env["BUN_ENGINE_CPU_BW"] = os.environ.get("CPU_BW") or ("0" if busy_cpu else "auto")
        if plan.misses:
            env["BUN_ENGINE_MISSES"] = "1"
        if a.cpu_share == 0:
            env["BUN_ENGINE_CPU_ROWS"] = "0"
    return cmd, env


def main():
    a, extra = options()
    model = read_model(a.model)
    if a.mtp and model[0] == model[1]:
        raise SystemExit("--mtp: this file has no draft head")
    order = lib.gpu_order(a)
    need = sum(model[2][il][0] for il in range(model[1]))
    ram = int(re.search(r"MemTotal:\s+(\d+)", open("/proc/meminfo").read())[1]) / 1024
    pinned = need + 6 * 1024 <= ram  # Bantam's margin: 2.5 GiB for host buffers, 3.5 GiB for the system
    plan, spare = choose(a, model, order, need, pinned)
    if plan.fixed:
        report_fixed(a, model, plan, pinned)
    elif plan.cache:
        report_cache(a, model, plan, need, ram, pinned)
    else:
        report_place(a, model, plan, spare)
    _, fpga, cpu = plan.place()
    cpu = [il for il in cpu if il < model[1]]
    report_draft(a, plan, fpga, cpu)
    cmd, env = command(a, plan, pinned, fpga, cpu)
    if os.environ.get("BUN_ENGINE_LOSSY"):  # set by a start file of "llama tune --lossy"
        say("answers : can differ from the usual ones, by these settings of a tuning with --lossy: %s" % os.environ["BUN_ENGINE_LOSSY"])
    lib.start(a, cmd + extra, env)


if __name__ == "__main__":
    main()

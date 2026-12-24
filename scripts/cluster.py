#!/usr/bin/env python3
"""Run one ordinary quant (UD-IQ3_XXS ...) on several GPUs plus the FPGA boards. Started by: scripts/bantam.sh cluster

  scripts/bantam.sh cluster [--rpc HOST:PORT[,...]] [--main DEVICE] [--ctx N] [--ub N] [--kv f16|q8_0|q4_0] [--port P]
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
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bantam_layers import GOOD, capacity  # noqa: E402
from make_trunk_gguf import Reader  # noqa: E402

BLOCK = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 16: 66, 17: 74, 18: 98, 21: 110, 22: 82, 23: 136}  # bytes per 256 weights
SPEED = (("2060 super", 448), ("2060", 336), ("1660 super", 336), ("1660 ti", 288), ("1660", 192))      # GB/s
PATTERN = r"^blk\.(%s)\.ffn_(gate|up|down)_exps\.weight$=%s"


def say(*a):
    print(*a, flush=True)


def read_model(path):
    """n_all (blocks, with the draft block), n_trunk, {layer: (MiB of its experts, the boards can take them)}"""
    with open(path, "rb") as f:
        r = Reader(f)
        if r.raw(4) != b"GGUF" or r.u32() != 3:
            raise SystemExit("not a GGUF v3 file: " + path)
        n_tensors, n_kv = r.u64(), r.u64()
        n_all = nextn = 0
        for _ in range(n_kv):
            key = r.string().decode()
            raw, _ = r.value(r.u32())
            if key.endswith(".block_count"):
                n_all = int.from_bytes(raw, "little")
            elif key.endswith(".nextn_predict_layers"):
                nextn = int.from_bytes(raw, "little")
        size, good = {}, {}
        for _ in range(n_tensors):
            name = r.string().decode()
            n = 1
            for _ in range(r.u32()):
                n *= r.u64()
            t = r.u32()
            r.u64()
            m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", name)
            if m:
                il = int(m[1])
                if t not in BLOCK:
                    raise SystemExit("%s: tensor type %d is not supported here" % (name, t))
                size[il] = size.get(il, 0) + n // 256 * BLOCK[t] / 2**20
                good[il] = good.get(il, True) and t in GOOD
    return n_all, n_all - nextn, {il: (size[il], good[il]) for il in size}


def draft_mib(path, ctx, ub):
    """VRAM of a DFlash2 draft model: its file, its KV cache (q4_0) and room for its graph"""
    kv = {}
    with open(path, "rb") as f:
        r = Reader(f)
        if r.raw(4) != b"GGUF" or r.u32() != 3:
            raise SystemExit("not a GGUF v3 file: " + path)
        r.u64()
        for _ in range(r.u64()):
            key, kind = r.string().decode(), r.u32()
            raw, _ = r.value(kind)
            if kind in (4, 5, 10, 11):  # integers
                kv[key.split(".", 1)[-1]] = int.from_bytes(raw, "little")
    cells = ctx
    if kv.get("attention.sliding_window"):
        cells = min(ctx, kv["attention.sliding_window"] + ub)
    heads = kv.get("attention.head_count_kv", kv.get("attention.head_count", 8))
    size = kv.get("attention.key_length", 128) + kv.get("attention.value_length", 128)
    return os.path.getsize(path) / 2**20 + kv.get("block_count", 5) * heads * size * cells * 18 / 32 / 2**20 + 200


def shares_time(bin_dir):
    """is patches/fast-engine/02 in this build?"""
    for f in os.scandir(bin_dir):
        if "server" in f.name and f.is_file():
            with open(f.path, "rb") as x:
                if b"LLAMA_FAIR_PROMPT" in x.read():
                    return True
    return False


def devices(a):
    out = subprocess.run([a.bin + "/llama-server"] + rpc(a) + ["--list-devices"], capture_output=True, text=True)
    text = out.stdout + out.stderr
    found = [(m[1], m[2].strip(), int(m[3])) for m in re.finditer(r"^\s*((?:CUDA|RPC)\d+): (.*) \(\d+ MiB, (\d+) MiB free\)", text, re.M)]
    if a.rpc and sum(d[0].startswith("RPC") for d in found) < len(a.rpc.split(",")):
        raise SystemExit("not every --rpc machine answers (or this build has no RPC: scripts/bantam.sh build --rpc)\n" + text)
    limit = dict(x.split("=") for x in a.vram.split(",")) if a.vram else {}
    return [(d, n, min(free, int(limit.get(d, free)))) for d, n, free in found]


def rpc(a):
    return ["--rpc", a.rpc] if a.rpc else []


def ranges(ls):
    return "|".join(map(str, sorted(ls)))


class Plan:
    """blocks[i]: layers of the i-th other GPU (experts included); n_main: layers whose experts the main GPU holds"""

    def __init__(self, a, model, order, cards):
        self.a, self.order, self.cards = a, order, cards
        self.n_all, self.n_trunk, self.experts = model
        self.blocks, self.n_main, self.cache, self.misses = [], 0, None, []
        self.fixed = False  # with a cache: the other GPUs hold their own experts, only the main GPU has a cache
        # the draft layer's experts and its context live on the main GPU; with boards its experts go there
        self.draft = draft_mib(a.dflash, a.ctx, a.ub) if a.dflash else 0 if not a.mtp else 600 + (0 if cards else sum(self.experts[il][0] for il in range(self.n_trunk, self.n_all)))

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
        ot = [PATTERN % (ranges(x), b) for x, b in ((fpga, "TRITFABRIC"), (cpu, "CPU")) if x]
        start = sum(self.blocks)
        v = rpc(self.a) + ["--device", ",".join(d[0] for d in self.order), "-ngl", "99", "-fa", "on", "-c", str(self.a.ctx), "-ctk", self.a.kv, "-ctv",
                           self.a.kv, "-b", "2048", "-ub", str(self.a.ub), "-np", str(self.a.users)]
        if self.a.users > 1 and not dry:  # llama-fit-params does not know it
            v += ["-kvu"]  # one pool of cells: the newer engine's long-context attention and pausing a request need it
        if len(self.order) > 1:
            v += ["-ts", ",".join(map(str, self.blocks + [self.n_all + 1 - start]))]
        for x in ot:
            v += ["-ot", x]
        return v

    def spare(self):
        """MiB left on every GPU"""
        cmd = [self.a.bin + "/llama-fit-params", *self.args(True), "-m", self.a.model, "--fit-print", "on"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        used = {m[1]: int(m[2]) + int(m[3]) + int(m[4]) for m in re.finditer(r"^(\S+) (\d+) (\d+) (\d+)\s*$", r.stdout, re.M)}
        if not any(d[0] in used for d in self.order):
            raise SystemExit("llama-fit-params failed:\n" + r.stdout[-800:] + r.stderr[-1500:])
        # Bantam's reserve for the CUDA context and graphs (lab notebook 5.20); the draft context lives on the main GPU
        slack = 650 + self.a.ub // 8 + self.a.ctx // 2048
        return [d[2] - used.get(d[0], 0) - slack - (int(self.draft) if d is self.order[-1] else 0) for d in self.order]

    def fits(self, blocks, n_main):
        self.blocks, self.n_main = list(blocks), n_main
        return self.spare()

    def solve(self):
        """largest blocks first, then the main GPU's experts; memory grows with every layer, so bisect"""
        n_other = len(self.order) - 1
        blocks = [1] * n_other
        for i in range(n_other):
            lo, hi = 0, self.n_trunk - 1 - sum(blocks[:i]) - (n_other - 1 - i)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.fits(blocks[:i] + [mid] + blocks[i + 1:], 0)[i] >= 0:
                    lo = mid
                else:
                    hi = mid - 1
            if lo == 0:
                raise SystemExit("%s (%s) has no room for a single layer: free memory or use a smaller --ctx / --ub" % self.order[i][:2])
            blocks[i] = lo
        lo, hi = 0, self.n_trunk - sum(blocks)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.fits(blocks, mid)[-1] >= 0:
                lo = mid
            else:
                hi = mid - 1
        spare = self.fits(blocks, lo)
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


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--plugin", required=True)
    ap.add_argument("--cards", type=int, default=0)
    ap.add_argument("--cpu-share", type=float, default=0.5)
    ap.add_argument("--threads", default="4")
    ap.add_argument("--rpc", default="")
    ap.add_argument("--main", default="")
    ap.add_argument("--vram", default="")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--users", type=int, default=1, help="answer this many requests at a time; --ctx is shared equally (scripts/bantam.sh serve)")
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--kv", choices=("f16", "q8_0", "q4_0"), help="default: f16, above 64K context q4_0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default="8080")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--dflash", default="", metavar="GGUF", help="draft with this DFlash2 model instead of the MTP head (newer engine only)")
    ap.add_argument("--board-layers", type=int, default=40, help="at most this many trunk layers on the boards")
    ap.add_argument("--experts", default="auto", choices=("auto", "cache", "main", "misses", "place"),
                    help="cache: one cache over all GPUs; main: the others hold fixed layers, only the main GPU has a cache; misses: main + "
                         "the boards compute its misses; place: fixed layers everywhere")
    ap.add_argument("--cache-cpu-share", type=float, default=0, help="cache / main: part of the misses that the CPU computes instead of uploading them")
    ap.add_argument("--miss-share", type=float, default=0.8, help="--experts misses: part of the misses for the boards, the rest refreshes the cache")
    ap.add_argument("--dry-run", action="store_true")
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    a = ap.parse_args(argv)
    if not 0 <= a.cpu_share <= 0.9:
        raise SystemExit("CPU_SHARE must be 0 .. 0.9")

    if a.users < 1:
        raise SystemExit("--users must be at least 1")
    a.kv = a.kv or ("q4_0" if a.ctx > 65536 else "f16")
    model = read_model(a.model)
    if a.dflash and a.mtp:
        raise SystemExit("--dflash replaces --mtp: use one of them")
    if a.mtp and model[0] == model[1]:
        raise SystemExit("--mtp: this file has no draft head")
    gpus = devices(a)
    if not gpus:
        raise SystemExit("no GPU found")
    speed = lambda d: next((s for k, s in SPEED if k in d[1].lower()), 0)
    if a.main and a.main not in [d[0] for d in gpus]:
        raise SystemExit("--main %s: not one of %s" % (a.main, ", ".join(d[0] for d in gpus)))
    main_gpu = next((d for d in gpus if d[0] == a.main), None) or max(gpus, key=lambda d: (d[0].startswith("CUDA"), speed(d), d[2]))
    order = [d for d in gpus if d is not main_gpu] + [main_gpu]
    plan = Plan(a, model, order, a.cards)
    need = sum(model[2][il][0] for il in range(model[1]))
    ram = int(re.search(r"MemTotal:\s+(\d+)", open("/proc/meminfo").read())[1]) / 1024
    pinned = need + 6 * 1024 <= ram  # Bantam's margin: 2.5 GiB for host buffers, 3.5 GiB for the system
    spare = None
    if a.experts == "misses" and not a.cards:
        raise SystemExit("--experts misses needs a board")
    if not 0 <= a.cache_cpu_share <= 1:
        raise SystemExit("--cache-cpu-share must be 0 .. 1")
    if not 0 < a.miss_share <= 1:
        raise SystemExit("--miss-share must be above 0 (the boards would be idle: use --experts main) and at most 1")
    if a.experts == "misses" and a.cache_cpu_share:
        raise SystemExit("--cache-cpu-share does not apply to --experts misses: use --miss-share")
    mode = a.experts
    if mode == "auto":
        if main_gpu[0].startswith("RPC"):
            mode = "place"  # a cache on a remote GPU would send experts over the network for every token
        elif a.cards:
            mode = "misses" if pinned else "place"
        elif a.rpc:  # no shared cache: its remote part would do the same
            mode = "main" if pinned else "place"
            if pinned:
                spare = plan.solve()
                if not plan.place()[2]:
                    mode = "place"  # no expert is left for the CPU: nothing to cache
                else:
                    spare = None
        else:
            mode = "cache" if need > sum(d[2] for d in order) * 0.75 else "place"  # otherwise try to hold all of them for good
    if mode in ("main", "misses"):
        spare = plan.solve_main(mode == "misses")
        if plan.cache < 300 or (mode == "misses" and not plan.misses):  # everything fits the GPUs, or nothing is left for a cache
            if a.experts != "auto":
                raise SystemExit("--experts %s does not work here: %d MiB left for a cache, %d layers for the boards" % (mode, plan.cache, len(plan.misses)))
            spare, plan = None, Plan(a, model, order, a.cards)
    elif mode == "cache":
        spare = plan.solve_cache()
        if plan.cache < 300:
            if a.experts == "cache":
                raise SystemExit("no room for an expert cache: use a smaller --ctx or --ub")
            spare, plan = None, Plan(a, model, order, a.cards)
    if spare is None:
        spare = plan.solve()
    on_main, fpga, cpu = plan.place()
    if plan.fixed:
        first = 0
        for (dev, name, free), n in zip(order, plan.blocks):
            say("%-8s: %s, %d MiB free: layers %d-%d with their experts" % (dev, name, free, first, first + n - 1))
            first += n
        rest = sum(model[2][il][0] for il in range(first, model[1]))
        say("%-8s: %s, %d MiB free: layers %d-%d + output, expert cache %d of %d MiB (%.0f %%)"
            % (*main_gpu, first, model[1] - 1, min(plan.cache, rest), rest, min(100, 100 * plan.cache / rest)))
        if plan.misses:
            say("FPGA    : %d board(s): cache misses of %d layers, %.0f %% of the misses" % (a.cards, len(plan.misses), 100 * a.miss_share))
        elif a.cards:
            say("note    : the boards are not used with --experts main")
        if not pinned:
            say("warning : not enough RAM to pin the experts: slower, and the cache cannot work inside the GPU graph")
    elif plan.cache:
        first, share = 0, [n / (model[0] + 1) for n in plan.blocks + [model[0] + 1 - sum(plan.blocks)]]
        for (dev, name, free), n, s in zip(order, plan.blocks + [model[1] - sum(plan.blocks)], share):
            say("%-8s: %s, %d MiB free: layers %d-%d%s, expert cache %d MiB" % (dev, name, free, first, first + n - 1, " + output" * (dev == main_gpu[0]), plan.cache * s))
            first += n
        say("cache   : %d of %d MiB of experts (%.0f %%), the rest in %s RAM" % (min(plan.cache, need), need, min(100, 100 * plan.cache / need), "pinned" if pinned else "file-backed"))
        if a.cards:
            say("note    : the boards are not used with --experts cache")
        if not pinned:
            say("warning : these experts want %.0f GiB of RAM, this machine has %.0f: misses will be slow. Try QUANT_NAME=UD-IQ2_XXS" % (need / 1024 + 6, ram / 1024))
    trunk_fpga, cpu = [il for il in fpga if il < model[1]], [il for il in cpu if il < model[1]]

    first = 0
    for (dev, name, free), n, s in zip(order, plan.blocks + [0], spare) if not plan.cache else ():
        what = "layers %d-%d with their experts" % (first, first + n - 1) if n else "layers %d-%d + output, experts of %d of them" % (first, model[1] - 1, len(on_main))
        say("%-8s: %s, %d MiB free: %s, %d MiB left over" % (dev, name, free, what, s))
        first += n
    if not plan.cache:
        say("FPGA    : %d board(s): experts of %d layers%s" % (a.cards, len(trunk_fpga), " + the draft head" if a.mtp and a.cards else ""))
        say("CPU     : experts of %d layers" % len(cpu))
    if a.cards and not fpga and not plan.cache:
        say("note    : everything fits on the GPUs, the boards stay idle (a longer --ctx would change that)")
    if a.mtp:
        say("draft   : repeated text (ngram-mod), then the MTP head, its experts on %s" % ("the boards" if fpga else main_gpu[0]))
    if a.dflash:
        say("draft   : repeated text (ngram-mod), then DFlash2 on %s, %d MiB" % (main_gpu[0], plan.draft))
    step = 1 + int(os.environ.get("DFLASH_N", "3") if a.dflash else os.environ.get("MTP_N", "1") if a.mtp else 0)
    if a.users > 1:
        say("users   : %d at a time, %d tokens of context each" % (a.users, a.ctx // a.users))
        if plan.cache and step <= 8 < step * a.users:
            say("note    : %d users x %d tokens per step: above 8 the newer engine looks up the expert cache outside the GPU graph, which is slower" % (a.users, step))
    if plan.cache and step > 8:
        say("note    : %d tokens per step: the newer engine looks up the cache within the GPU graph for at most 8, use %s=7 or less" % (step, "DFLASH_N" if a.dflash else "MTP_N"))
    if main_gpu[0].startswith("RPC") and (fpga or cpu) and not plan.cache:
        say("warning : no GPU in this machine: every layer outside the GPUs crosses the network twice per token")

    # the lookup within the GPU graph needs two free CPU threads when the host or a board computes misses
    threads = str(max(1, min(int(a.threads), (os.cpu_count() or 4) - 2))) if plan.misses or (plan.cache and a.cache_cpu_share) else a.threads
    cmd = [a.bin + "/llama-server", *plan.args(False), "-m", a.model, "--fit", "off", "-t", threads, "--jinja", "--host", a.host, "--port", a.port]
    if a.mtp:
        # repeated text first (free), then the draft head: Bantam measured the pair 17 - 26 % above the head alone (notebook 5.10)
        cmd += ["--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", os.environ.get("MTP_N", "1")]
    if a.dflash:
        cmd += ["--spec-type", "ngram-mod,draft-dflash2", "-md", a.dflash, "-ngld", "all", "-devd", main_gpu[0], "-ctkd", "q4_0", "-ctvd", "q4_0",
                "--spec-draft-n-max", os.environ.get("DFLASH_N", "3")]
    if plan.cache:
        cmd += ["--moe-cache-mib", str(plan.cache)] + (["-lm", "none"] if pinned else [])
        if a.cache_cpu_share and not plan.misses:
            cmd += ["--moe-cache-cpu-share", str(a.cache_cpu_share)]
    env = dict(os.environ)
    if a.users > 1:
        cmd += ["--kv-unified-per-slot", str(a.ctx // a.users)]
        if shares_time(a.bin):
            env.setdefault("LLAMA_FAIR_PROMPT", "256")  # patches/fast-engine/02: long prompts of one user do not stop the others
        else:
            cmd += ["-b", str(a.ub)]
            say("note    : this engine lacks the equal time split: while one user's long prompt is read, the others get slow. "
                "Run scripts/bantam.sh build-fast again and use ENGINE=fast")
    cmd += extra
    if plan.misses:
        cmd += ["--moe-cache-cpu-share", str(a.miss_share)]
        fpga = plan.misses
        env["TRITFABRIC_MISSES"] = "1"
    if fpga:
        env.update(GGML_BACKEND_PATH=a.plugin, TRITFABRIC_LAYERS=",".join(map(str, sorted(fpga))), TRITFABRIC_THREADS=threads,
                   TRITFABRIC_FPGA="%s --fpga-cards %d" % (os.environ.get("TRITFABRIC_FPGA") or "--fpga", a.cards))
        if a.cpu_share == 0:
            env["TRITFABRIC_CPU_ROWS"] = "0"
    say("command : " + " ".join(cmd))
    if not a.dry_run:
        os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()

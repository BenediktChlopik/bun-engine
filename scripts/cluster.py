#!/usr/bin/env python3
"""Run one ordinary quant (UD-IQ3_XXS ...) on several GPUs plus the FPGA boards. Started by: scripts/bantam.sh cluster

  scripts/bantam.sh cluster [--rpc HOST:PORT[,...]] [--main DEVICE] [--ctx N] [--ub N] [--kv f16|q8_0|q4_0] [--port P]
                            [--mtp] [--vram DEV=MIB,...] [--board-layers N] [--dry-run] [-- extra llama-server args]

Every GPU gets whole layers. The "main" GPU (the fastest one in this machine) has the last layers and the output; each other GPU
gets a block of layers WITH their experts, so a token enters and leaves it once, also over the network (--rpc). The main GPU
fills its memory with experts too, the boards take what is left, and only what does not fit there either goes to the CPU.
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
        self.blocks, self.n_main = [], 0

    def place(self):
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
        elif draft:
            cpu += draft  # not loaded without --mtp
        return main, fpga, cpu

    def args(self, dry):
        main, fpga, cpu = self.place()
        if dry:
            cpu, fpga = cpu + fpga, []  # the dry run needs no plugin: both are outside the GPUs
        ot = [PATTERN % (ranges(x), b) for x, b in ((fpga, "TRITFABRIC"), (cpu, "CPU")) if x]
        start = sum(self.blocks)
        v = rpc(self.a) + ["--device", ",".join(d[0] for d in self.order), "-ngl", "99", "-fa", "on", "-c", str(self.a.ctx), "-ctk", self.a.kv, "-ctv",
                           self.a.kv, "-b", "2048", "-ub", str(self.a.ub)]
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
        return [d[2] - used.get(d[0], 0) - slack - (600 if self.a.mtp and d is self.order[-1] else 0) for d in self.order]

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
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--kv", default="f16", choices=("f16", "q8_0", "q4_0"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default="8080")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--board-layers", type=int, default=40, help="at most this many trunk layers on the boards")
    ap.add_argument("--dry-run", action="store_true")
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    a = ap.parse_args(argv)
    if not 0 <= a.cpu_share <= 0.9:
        raise SystemExit("CPU_SHARE must be 0 .. 0.9")

    model = read_model(a.model)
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
    spare = plan.solve()
    on_main, fpga, cpu = plan.place()
    trunk_fpga, cpu = [il for il in fpga if il < model[1]], [il for il in cpu if il < model[1]]

    first = 0
    for (dev, name, free), n, s in zip(order, plan.blocks + [0], spare):
        what = "layers %d-%d with their experts" % (first, first + n - 1) if n else "layers %d-%d + output, experts of %d of them" % (first, model[1] - 1, len(on_main))
        say("%-8s: %s, %d MiB free: %s, %d MiB left over" % (dev, name, free, what, s))
        first += n
    say("FPGA    : %d board(s): experts of %d layers%s" % (a.cards, len(trunk_fpga), " + the draft head" if a.mtp and a.cards else ""))
    say("CPU     : experts of %d layers" % len(cpu))
    if a.cards and not fpga:
        say("note    : everything fits on the GPUs, the boards stay idle (a longer --ctx would change that)")
    if main_gpu[0].startswith("RPC") and (fpga or cpu):
        say("warning : no GPU in this machine: every layer outside the GPUs crosses the network twice per token")

    cmd = [a.bin + "/llama-server", *plan.args(False), "-m", a.model, "--fit", "off", "-t", a.threads, "-np", "1", "--jinja", "--host", a.host, "--port", a.port]
    if a.mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", os.environ.get("MTP_N", "1")]
    cmd += extra
    env = dict(os.environ)
    if fpga:
        env.update(GGML_BACKEND_PATH=a.plugin, TRITFABRIC_LAYERS=",".join(map(str, sorted(fpga))), TRITFABRIC_THREADS=a.threads,
                   TRITFABRIC_FPGA="%s --fpga-cards %d" % (os.environ.get("TRITFABRIC_FPGA") or "--fpga", a.cards))
        if a.cpu_share == 0:
            env["TRITFABRIC_CPU_ROWS"] = "0"
    say("command : " + " ".join(cmd))
    if not a.dry_run:
        os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()

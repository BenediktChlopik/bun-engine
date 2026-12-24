#!/usr/bin/env python3
"""Run Muse Glimmer 1.5 30B, a dense model, on one or more GPUs plus the FPGA boards. Started by: scripts/bantam.sh muse

  scripts/bantam.sh muse [--ctx N] [--ub N] [--kv f16|q8_0|q4_0] [--port P] [--dflash] [--mmproj FILE] [--main DEVICE] [--vram DEV=MIB,...]
                         [--board-layers N] [--cpu-rows F] [--cpu-bw GB/S] [--dry-run] [-- extra llama-server args]

Every token needs every weight, and 16 GB of them do not fit two 6 GB cards. Attention, KV cache and output (a fifth of the model) always
go to the GPUs, which then take as many feed-forward layers as fit. The boards hold the rest in their own memory, all of them working on
one layer together, while the CPU computes the share F of its rows; what does not fit there either stays with the CPU alone. llama.cpp
estimates the memory (llama-fit-params). See docs/muse.md.
"""
import argparse
import os
import re
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cluster  # noqa: E402
from cluster import SPEED, devices, draft_mib, ranges, say  # noqa: E402
from make_trunk_gguf import Reader  # noqa: E402

ARCH = "muse-glimmer"
Q4_K = 12
BLOCK = {**cluster.BLOCK, 0: 1024, 1: 512, 2: 144, 3: 160, 6: 176, 8: 272, 20: 144, 30: 512}  # bytes per 256 weights
PATTERN = r"^blk\.(%s)\.ffn_(gate|up|down)\.weight$=%s"
WORDS = 2**25 - 8  # per board and channel


def cpu_rows(rows, share):
    """rows per channel that the CPU computes: the same formula as cpu_rows in host/src/bantam/dense_ffn.cpp"""
    return min(int(share * (rows // 4) + 0.5), rows // 4 - 1) * 4


def board_words(n_embd, n_ff, boards, share=0.0):
    """words per layer and channel on the fullest board"""
    stored = lambda cols: -(-cols // 2048) * 2048 // 256 * 2  # words per row and channel, padded to whole activation beats
    cut = lambda rows, c: rows // 4 * c // boards * 4
    gu, dn = (r - cpu_rows(r, share) for r in (n_ff, n_embd // 2))
    return max((cut(gu, c + 1) - cut(gu, c)) * stored(n_embd) + (cut(dn, c + 1) - cut(dn, c)) * stored(n_ff) for c in range(boards))


def capacity(n_embd, n_ff, boards, share=0.0):
    """layers that the boards hold: the same formula as layer_capacity in host/src/bantam/dense_ffn.cpp"""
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
    kv, size, good, shape = {}, {}, {}, set()
    with open(path, "rb") as f:
        r = Reader(f)
        if r.raw(4) != b"GGUF" or r.u32() != 3:
            raise SystemExit("not a GGUF v3 file: " + path)
        n_tensors, n_kv = r.u64(), r.u64()
        for _ in range(n_kv):
            key, t = r.string().decode(), r.u32()
            raw, _ = r.value(t)
            if key == "general.architecture":
                kv[key] = raw[8:].decode()
            elif key.endswith((".block_count", ".embedding_length", ".feed_forward_length")) and t in (4, 5, 10, 11):
                kv[key.split(".", 1)[1]] = int.from_bytes(raw, "little")
        for _ in range(n_tensors):
            name = r.string().decode()
            ne = [r.u64() for _ in range(r.u32())]
            t = r.u32()
            r.u64()
            m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)\.weight", name)
            if m:
                if t not in BLOCK:
                    raise SystemExit("%s: tensor type %d is not supported here" % (name, t))
                il = int(m[1])
                size[il] = size.get(il, 0) + ne[0] * ne[1] / 256 * BLOCK[t] / 2**20
                good[il] = good.get(il, True) and t == Q4_K
                shape.add(tuple(ne) if m[2] != "down" else tuple(ne[::-1]))
    if kv.get("general.architecture") != ARCH:
        raise SystemExit("this command is for Muse Glimmer; the file says '%s'" % kv.get("general.architecture"))
    n = kv.get("block_count", 0)
    if len(shape) != 1 or sorted(size) != list(range(n)):
        raise SystemExit("unexpected feed-forward layers in " + path)
    (n_embd, n_ff), = shape
    return n_embd, n_ff, [(size[il], good[il]) for il in range(n)]


class Plan:
    """blocks[i]: number of layers of the i-th GPU; keep[i]: how many of them keep their feed-forward weights there"""

    def __init__(self, a, model, order):
        self.a, self.order = a, order
        self.n_embd, self.n_ff, self.layers = model
        self.set_share(0.0)
        self.draft = draft_mib(a.dflash, a.ctx, a.ub) if a.dflash else 0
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
        v = ["--device", ",".join(d[0] for d in self.order), "-ngl", "99", "-fa", "on", "-c", str(self.a.ctx), "-ctk", self.a.kv, "-ctv", self.a.kv,
             "-b", str(max(2048, self.a.ub)), "-ub", str(self.a.ub)]
        if self.a.rpc:
            v = ["--rpc", self.a.rpc] + v
        if len(self.order) > 1:
            v += ["-ts", ",".join(map(str, self.blocks[:-1] + [self.blocks[-1] + 1]))]  # + 1: the output layer
        for x, b in ((fpga, "TRITFABRIC"), (cpu, "CPU")):
            if x:
                v += ["-ot", PATTERN % (ranges(x), b)]
        return v

    def spare(self, blocks, keep):
        """MiB left on every GPU"""
        key = (tuple(blocks), tuple(keep))
        if key not in self.cache:
            self.blocks, self.keep = list(blocks), list(keep)
            r = subprocess.run([self.a.bin + "/llama-fit-params", *self.args(True), "-m", self.a.model, "--fit-print", "on"], capture_output=True, text=True)
            used = {m[1]: int(m[2]) + int(m[3]) + int(m[4]) for m in re.finditer(r"^(\S+) (\d+) (\d+) (\d+)\s*$", r.stdout, re.M)}
            if not any(d[0] in used for d in self.order):
                raise SystemExit("llama-fit-params failed:\n" + r.stdout[-800:] + r.stderr[-1500:])
            slack = 650 + self.a.ub // 8 + self.a.ctx // 2048  # as cluster.py: CUDA context and graphs
            self.cache[key] = [d[2] - used.get(d[0], 0) - slack - (int(self.draft) if d is self.order[-1] else 0) for d in self.order]
        self.blocks, self.keep = list(blocks), list(keep)
        return self.cache[key]

    def fill(self, blocks):
        """as many feed-forward layers as fit on every GPU; None: not even the rest fits"""
        keep = [0] * len(blocks)
        if min(self.spare(blocks, keep)) < 0:
            return None
        for i, n in enumerate(blocks):
            lo, hi = 0, n
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.spare(blocks, keep[:i] + [mid] + keep[i + 1:])[i] >= 0:
                    lo = mid
                else:
                    hi = mid - 1
            keep[i] = lo
        return keep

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
            raise SystemExit("not even attention and KV cache fit the GPUs: use a smaller --ctx, --ub 256 or --kv q8_0")
        return self.spare(*best)


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    for x in ("bin", "model", "plugin"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--cards", type=int, default=0)
    ap.add_argument("--threads", default="4")
    ap.add_argument("--rpc", default="", help="tests only")
    ap.add_argument("--main", default="")
    ap.add_argument("--vram", default="")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--kv", choices=("f16", "q8_0", "q4_0"), default="f16")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default="8080")
    ap.add_argument("--dflash", default="", metavar="GGUF")
    ap.add_argument("--mmproj", default="", metavar="GGUF", help="image input; the vision encoder runs on the CPU")
    ap.add_argument("--board-layers", type=int, default=1000, help="at most this many feed-forward layers on the boards")
    ap.add_argument("--cpu-rows", default="auto", metavar="F", help="share of the rows of the boards' layers that the CPU computes, 0 .. 0.9 (default: from a speed model)")
    ap.add_argument("--cpu-bw", type=float, default=15.0, metavar="GB/S", help="how fast the CPU works through Q4_K weights, for --cpu-rows auto")
    ap.add_argument("--dry-run", action="store_true")
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    a = ap.parse_args(argv)
    if not 0 <= a.cards <= 8 or a.board_layers < 0:
        raise SystemExit("0 .. 8 boards, --board-layers 0 or more")
    try:
        share = None if a.cpu_rows == "auto" else float(a.cpu_rows)
    except ValueError:
        share = -1
    if (share is not None and not 0 <= share <= 0.9) or not a.cpu_bw > 0:
        raise SystemExit("--cpu-rows auto or 0 .. 0.9, --cpu-bw above 0")
    model = read_model(a.model)
    gpus = devices(a)
    if not gpus:
        raise SystemExit("no GPU found")
    if a.main and a.main not in [d[0] for d in gpus]:
        raise SystemExit("--main %s: not one of %s" % (a.main, ", ".join(d[0] for d in gpus)))
    speed = lambda d: next((s for k, s in SPEED if k in d[1].lower()), 0)
    main_gpu = next((d for d in gpus if d[0] == a.main), None) or max(gpus, key=lambda d: (d[0].startswith("CUDA"), speed(d), d[2]))
    plan = Plan(a, model, [d for d in gpus if d is not main_gpu] + [main_gpu])
    spare = plan.solve()
    n_out = sum(1 for part in plan.place() for il in part if model[2][il][1])  # layers outside the GPUs that the boards can take
    seconds = lambda f: ffn_seconds(plan.n_embd, plan.n_ff, a.cards, f, n_out, a.cpu_bw * 1e9, a.board_layers)
    plan.set_share(best_share(plan.n_embd, plan.n_ff, a.cards, n_out, a.cpu_bw * 1e9, a.board_layers) if share is None else share)
    fpga, cpu = plan.place()
    start = 0
    for (dev, name, free), n, k, s in zip(plan.order, plan.blocks, plan.keep, spare):
        say("%-8s: %s, %d MiB free: layers %d-%d%s, feed-forward weights of %d of them, %d MiB spare"
            % (dev, name, free, start, start + n - 1, " + output" if dev == main_gpu[0] else "", k, s))
        start += n
    say("FPGA    : %d board(s): feed-forward weights of %d layers, %.1f GB (room for %d)" % (a.cards, len(fpga), sum(model[2][il][0] for il in fpga) * 2**20 / 1e9, plan.cap))
    if fpga:
        rows = 2 * (cpu_rows(plan.n_ff, plan.share) * plan.n_embd + cpu_rows(plan.n_embd // 2, plan.share) * plan.n_ff)
        say("CPU rows: %.0f %% of the rows of the boards' layers (%s), %.1f GB of RAM; estimate at %g GB/s: %.0f ms per token for these layers, %.0f ms with --cpu-rows 0"
            % (100 * plan.share, "auto" if share is None else "--cpu-rows", len(fpga) * rows / 256 * 144 / 1e9, a.cpu_bw, seconds(plan.share) * 1e3, seconds(0.0) * 1e3))
    say("CPU     : feed-forward weights of %d layers, %.1f GB" % (len(cpu), sum(model[2][il][0] for il in cpu) * 2**20 / 1e9))
    if a.cards and not fpga:
        say("note    : the boards have nothing to do" + ("" if any(g for _, g in model[2]) else ": they need Q4_K feed-forward weights"))
    if a.dflash:
        say("draft   : DFlash2 on %s, %d MiB" % (main_gpu[0], plan.draft))
    # Meta's recommended sampling; a request can override it
    cmd = [a.bin + "/llama-server", *plan.args(False), "-m", a.model, "--fit", "off", "-t", a.threads, "-np", "1", "--jinja", "--temp", "1.0", "--top-p", "0.95",
           "--top-k", "64", "--host", a.host, "--port", a.port]
    if a.dflash:
        cmd += ["--spec-type", "draft-dflash2", "-md", a.dflash, "-ngld", "all", "-devd", main_gpu[0], "-ctkd", "q4_0", "-ctvd", "q4_0",
                "--spec-draft-n-max", os.environ.get("DFLASH_N", "3")]  # a board computes up to 4 tokens in the time of one
    if a.mmproj:
        cmd += ["--mmproj", a.mmproj, "--no-mmproj-offload"]
    cmd += extra
    env = dict(os.environ)
    for k in ("TRITFABRIC_LAYERS", "TRITFABRIC_MISSES", "TRITFABRIC_FFN_LAYERS", "TRITFABRIC_FFN_CPU_ROWS", "GGML_BACKEND_PATH"):
        env.pop(k, None)
    if fpga:
        env.update(GGML_BACKEND_PATH=a.plugin, TRITFABRIC_FFN_LAYERS=",".join(map(str, fpga)), TRITFABRIC_THREADS=a.threads,
                   TRITFABRIC_FFN_CPU_ROWS=repr(plan.share),
                   TRITFABRIC_FPGA="%s --fpga-cards %d" % (os.environ.get("TRITFABRIC_FPGA") or "--fpga", a.cards))
    say("command : " + " ".join(cmd))
    if not a.dry_run:
        os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()

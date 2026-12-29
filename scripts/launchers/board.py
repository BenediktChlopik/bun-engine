#!/usr/bin/env python3
"""bin/bun-engine fpga plan|rank|pack|tune|table [options]: the boards' own server (AitherZeal on board + CPU), fitted to this PC

  plan    measures the CPU, shows how board and CPU share the work and the expected speed
  rank [FILE ...]   one board: lets the model read some texts (yours, or German, English and code from this repository) and counts which
          experts it uses; "pack" then puts those on the board. 5 to 10 minutes on the CPU alone. The server goes on counting while it runs.
  pack    like plan, then writes the boards' images (about 5.5 GB per board, a few minutes) and their settings;
          scripts/start_server.sh and "dual" use them by themselves
  tune    after pack, boards bound, no server running: measures the real board, corrects the shares, tries the number of experts and
          threads for the CPU, keeps what is faster (about 15 minutes, needs 5.5 GB more disk space per board meanwhile)
  table   the estimate for slower and faster CPUs and 1 to 4 boards

  --alone           the server gets the whole CPU; default: the half that "dual" gives it
  --board-cores N   the same number as for "dual"
  --cpu GB/s        do not measure the CPU (bin/bun-engine cpu-speed)
  --dry-run         pack: print the command, write nothing

CARDS (boards; default: all bound to vfio-pci), MODEL, FPGA_IMAGES and HOTNESS as for scripts/start_server.sh.
Board and CPU compute every matrix together, each its share of the rows. Both should finish at the same time: with shares made for
another CPU the faster side waits. The times below were measured on one board with an i7-5820K (reports/m5-live-heterogeneous.md).
"""
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
from dual import board_node, cores, cpu_list, split  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = os.environ.get("MODEL") or os.environ.get("BUN_ENGINE_MODEL") or ROOT + "/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
IMAGES = os.environ.get("FPGA_IMAGES") or ROOT + "/runs/fpga-images-rebal"
OWN = os.environ.get("EXPERT_COUNTS") or ROOT + "/runs/oracle/hotness_own.json"
BUILDS = [os.environ.get("BUILD_DIR") or ROOT + "/build-linux", ROOT + "/build-bantam"]

# kind of matrix: (option of fpga_pack_weights, name in the engine's table, MB a board reads for all rows, GB/s of the board, ms the CPU needs for all rows)
KINDS = {
    "hc": ("--hc-down-fpga-frac", 341.8, 22.46, 4.18 / 0.72),
    "hc_up": ("--hc-up-fpga-frac", 382.4, 23.18, 4.31 / 0.75),
    "q4k": ("--q4k-fpga-frac", 529.6, 24.03, 8.38 / 0.62),
    "q6k": ("--q6k-fpga-frac", 294.2, 35.44, 3.84 / 0.53),
    "lm_head": ("--lm-fpga-frac", 417.2, 35.77, 5.35 / 0.55),
    "f32": ("--f32-fpga-frac", 84.0, 35.35, 1.56 / 0.35),
    "bf16": ("--bf16-fpga-frac", 34.3, 16.30, 0.59),
}
UNTIMED = ("bf16",)  # few, and computed together with q4k / q6k: their time is in REST
ORIGINAL = {"hc": 0.28, "hc_up": 0.25, "q4k": 0.38, "q6k": 0.47, "lm_head": 0.45, "bf16": 0.20, "f32": 0.65}  # best on the i7-5820K
REF_CPU = 39.2              # GB/s of Q4_K rows on that PC, 12 threads
REST = (2.4, 12.8)          # ms per token: PCIe and waiting; everything only the CPU does
MORE_BOARDS = 1.2           # ms per token for every further board: its own copies of the activations
BOARD_EXPERTS = (53.0, 18.2)  # us per layer, and per expert
CPU_EXPERTS = (58.0, 16.8)
SLOT_MB, BOARD_MB = 0.6912, 4831.8
# share of the choices that the most used x % of the experts serve (reports/m2b-expert-hotness.md, decode); new texts get about 7 % less
SERVED = ((0, 0), (10, 0.520), (20, 0.727), (30, 0.845), (40, 0.920), (50, 0.963), (55, 0.977), (60, 0.986), (80, 1.0), (100, 1.0))


def say(text):
    print(text, flush=True)


def served(share, ranked):
    """how many of the choices find their expert on a board that holds this share of them"""
    if not ranked:
        return min(1.0, share)
    x = 100 * min(1.0, share)
    for (a, ya), (b, yb) in zip(SERVED, SERVED[1:]):
        if x <= b:
            y = ya + (yb - ya) * (x - a) / (b - a)
            return y if x >= 100 else y * 0.93
    return 1.0


def expert_ms(k, hit, cpu, cards):
    """40 expert layers: board(s) and CPU compute the 8 chosen ones at the same time; the CPU takes at least k of them"""
    us = 0.0
    for here in range(9):
        p = math.comb(8, here) * hit**here * (1 - hit) ** (8 - here)
        take = max(0, min(k - (8 - here), here - 1))
        dev, host = here - take, 8 - here + take
        us += p * max((BOARD_EXPERTS[0] + BOARD_EXPERTS[1] * math.ceil(dev / cards)) if dev else 0, (CPU_EXPERTS[0] + CPU_EXPERTS[1] * host) / cpu if host else 0)
    return 40 * us / 1000


def step_ms(shares, k, cpu, cards=1, ranked=True):
    """one token, 64K window; cpu: speed relative to the i7-5820K"""
    ms = REST[0] + REST[1] / cpu + MORE_BOARDS * (cards - 1)
    for kind, (_, mb, gbs, host) in KINDS.items():
        if kind not in UNTIMED:
            ms += max(shares[kind] * mb / gbs / cards, (1 - shares[kind]) * host / cpu)
    room = cards * BOARD_MB - sum(shares[x] * KINDS[x][1] for x in KINDS)
    return ms + expert_ms(k, served(room / SLOT_MB / 10240, ranked), cpu, cards)


def balanced(cpu, cards=1):
    """board and CPU finish every kind of matrix at the same time"""
    out = {}
    for kind, (_, mb, gbs, host) in KINDS.items():
        board, own = mb / gbs / cards, host / cpu
        out[kind] = round(min(0.95, own / (own + board)), 3)
    return out


def best_k(shares, cpu, cards, ranked):
    if cards > 1:
        return 0  # the engine shares no resident experts with several boards; they hold all of them
    return min(range(8), key=lambda k: (round(step_ms(shares, k, cpu, cards, ranked), 3), k))


def cpu_only_ms(cpu):
    return sum(KINDS[x][3] for x in KINDS if x not in UNTIMED) / cpu + REST[1] / cpu + 40 * (CPU_EXPERTS[0] + 8 * CPU_EXPERTS[1]) / 1000 / cpu


def program(name):
    for d in BUILDS:
        if os.access(d + "/" + name, os.X_OK):
            return d + "/" + name
    raise SystemExit("board: %s is not built: bin/bun-engine fpga build" % name)


def counted():
    """tokens in the file that this PC's server and "rank" count into: (prompts, answers)"""
    try:
        t = json.load(open(OWN))["totals"]
        return t["prefill_tokens"], t["decode_tokens"]
    except (OSError, ValueError, KeyError):
        return 0, 0


def ranking():
    """(file, measured?): which experts are used most. Without a measured file every layer keeps the same number on the board."""
    given, prompts = os.environ.get("HOTNESS"), counted()[0]
    if given and not os.path.isfile(given):
        raise SystemExit("board: HOTNESS=%s not found" % given)
    for f in (given, OWN if prompts >= 5000 else None, ROOT + "/runs/oracle/hotness_3domain.json"):
        if f and os.path.isfile(f):
            return os.path.abspath(f), True
    f = ROOT + "/runs/oracle/hotness_even.json"
    os.makedirs(os.path.dirname(f), exist_ok=True)
    even(f)
    return f, False


def rank(files):
    """counts the experts that the model uses for these texts"""
    texts = files or [ROOT + "/" + f for f in ("docs/architecture.md", "research_notes/Mehr Nutzen für die FPGAs/bericht.md", "scripts/pool/pools.py", "scripts/launchers/cluster.py",
                                               "docs/faq.md")]
    for f in texts:
        if not os.path.isfile(f):
            raise SystemExit("board: no such file: " + f)
    os.makedirs(os.path.dirname(OWN), exist_ok=True)
    for f in texts:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8") as t:
            t.write(open(f, encoding="utf-8", errors="replace").read()[:12000])  # about 3000 to 4000 tokens
            t.flush()
            n = os.cpu_count() or 4
            cmd = [program("bun-engine"), "--model", MODEL, "--prompt-file", t.name, "--n-ctx", "8192", "--n-gen", "100", "--no-stop", "--quiet", "--threads", str(len(cores())),
                   "--threads-prefill", str(n), "--expert-counts", OWN]
            say("reading  : " + os.path.basename(f))
            if subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode:
                raise SystemExit("board: that failed: " + shlex.join(cmd))
    say("counted  : %d prompt and %d answer tokens so far, %s; next: bin/bun-engine fpga pack" % (*counted(), OWN))


def even(path):
    """a stand-in ranking: expert 0 of every layer first, then expert 1 of every layer ... so that board and CPU work at the same time in all
    layers. (The same count for all would put whole layers on the board, and the CPU would wait there.)"""
    row = [10**6 - e for e in range(256)]  # nearly equal counts: the tools then print the honest share of hits
    text = json.dumps({"note": "not measured: the same number of experts per layer", "counts": {"prefill": [row] * 40, "decode": [row] * 40, "total": [[2 * x for x in row]] * 40}})
    if not os.path.exists(path) or open(path).read() != text:
        with open(path, "w") as f:
            f.write(text)


def bound():
    n = 0
    for d in os.listdir("/sys/bus/pci/devices") if os.path.isdir("/sys/bus/pci/devices") else []:
        p = "/sys/bus/pci/devices/" + d
        try:
            n += open(p + "/vendor").read().strip() == "0x1172" and os.path.basename(os.path.realpath(p + "/driver")) == "vfio-pci"
        except OSError:
            pass
    return n


def pack_command(shares, k, cpu, cards, hot, images):
    cmd = [program("fpga_pack_weights"), "--model", MODEL, "--hotness", hot, "--out-dir", images, "--threads", str(os.cpu_count() or 4), "--bf16-raw"]
    for kind, (option, *_) in KINDS.items():
        cmd += [option, "%.3f" % shares[kind]]
    if cards > 1:
        return cmd + ["--cards", str(cards)]
    # reading prompts: 0.60 was best with the i7-5820K; a slower CPU leaves more rows to the board (estimate)
    p = "%.2f" % min(1.0, max(0.60, 0.60 + 1.6 * (1 - cpu)))
    return cmd + ["--prefill", "--prefill-q4k-frac", p, "--prefill-q6k-frac", p]


def settings(images, shares, k, cards, **more):
    # "@" = this folder, also when it is moved or mounted into a container (start_server.sh)
    args = ["--fpga-hotness", "@/ranking.json"] + (["--fpga-moe-host-share", str(k)] if cards == 1 else [])
    with open(images + "/server.args", "w") as f:
        f.write("\n".join(args) + "\n")
    with open(images + "/board.json", "w") as f:
        json.dump(dict(cards=cards, shares=shares, cpu_experts=k, **more), f, indent=1)


def run_pack(shares, k, cpu, cards, hot, images, log=None):
    """the images keep their own copy of the ranking: the engine only accepts the one they were made with, and the server's file changes"""
    os.makedirs(images, exist_ok=True)
    if not os.path.exists(images + "/ranking.json") or not os.path.samefile(hot, images + "/ranking.json"):
        shutil.copyfile(hot, images + "/ranking.json")
    with open(log or os.devnull, "a") as f:
        if subprocess.run(pack_command(shares, k, cpu, cards, images + "/ranking.json", images), stdout=f if log else None).returncode:
            raise SystemExit("board: packing failed" + (", see " + log if log else ""))


def free_gib():
    return int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) / 2**20


def measure(images, k, cards, cpus, threads, log):
    """(ms per token, {kind: (ms on the board, ms on the CPU)}) from the engine itself"""
    cmd = shlex.split(os.environ.get("BOARD_BENCH", "")) or [  # the tests replace it
        program("bench_decode_profile"), "--fpga", "--ctx", "8192", "--steps", "32", "--reps", "3", "--warmup", "8", "--fpga-prefill", "off" if cards > 1 else "auto",
        "--huge-weights", "all" if free_gib() > 16 else "trunk"]
    cmd = ["taskset", "-c", cpus] + cmd + ["--model", MODEL, "--threads", str(threads), "--fpga-images", images, "--fpga-hotness", images + "/ranking.json", "--fpga-chunks", "32"]
    cmd += ["--fpga-cards", str(cards)] if cards > 1 else ["--fpga-moe-host-share", str(k)]
    env = dict(os.environ, GLIBC_TUNABLES=os.environ.get("GLIBC_TUNABLES") or "glibc.malloc.hugetlb=1")  # as start_server.sh does
    out = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace").stdout
    with open(log, "a") as f:
        f.write("$ %s\n%s\n" % (shlex.join(cmd), out))
    ms = re.search(r"decode median ([\d.]+) ms/tok", out)
    if not ms:
        lines = [x for x in out.splitlines() if x.strip()]
        raise SystemExit("board: the measurement failed: %s (all of it: %s)" % (lines[-1] if lines else "no output", log))
    kinds = {}
    for name, _, _, busy, host in re.findall(r"^\[fpga\]   (\w+) +([\d.]+) +([\d.]+) +([\d.]+) +([\d.]+)", out, re.M):
        kinds[name] = (float(busy), float(host))
    return float(ms[1]), kinds


def corrected(shares, kinds):
    """shares with which board and CPU would have finished at the same time"""
    new = dict(shares)
    for kind, s in shares.items():
        busy, host = kinds.get(kind, (0, 0))
        if 0.02 < s < 0.98 and busy > 0.05 and host > 0.05:
            board, own = busy / s, host / (1 - s)
            new[kind] = round(min(0.95, own / (own + board)), 3)
    return new


def tune(cards, cpu, cpus, threads, logical):
    plan = json.load(open(IMAGES + "/board.json"))
    if plan["cards"] != cards:
        raise SystemExit("board: the images in %s are for %d board(s): CARDS=%d bin/bun-engine fpga pack" % (IMAGES, plan["cards"], cards))
    shares, k = plan["shares"], plan["cpu_experts"]
    log = os.path.dirname(IMAGES.rstrip("/")) + "/board-tune.log"
    open(log, "w").close()
    best, kinds = measure(IMAGES, k, cards, cpus, threads, log)
    say("as packed: %.1f ms per token = %.1f tok/s" % (best, 1000 / best))
    first = best
    for _ in range(2):
        new = corrected(shares, kinds)
        if max(abs(new[x] - shares[x]) for x in shares) < 0.02:
            say("shares   : board and CPU already finish together")
            break
        trial = IMAGES.rstrip("/") + "-next"
        shutil.rmtree(trial, ignore_errors=True)
        say("packing  : shares corrected after the measurement")
        run_pack(new, k, cpu, cards, IMAGES + "/ranking.json", trial, log)
        ms, seen = measure(trial, k, cards, cpus, threads, log)
        say("%s: %.1f ms per token = %.1f tok/s  %s" % ("faster   " if ms < best * 0.99 else "no gain  ", ms, 1000 / ms, " ".join("%s %.2f" % x for x in new.items())))
        if ms >= best * 0.99:
            shutil.rmtree(trial)
            break
        shutil.rmtree(IMAGES)
        os.rename(trial, IMAGES)
        shares, best, kinds = new, ms, seen
        settings(IMAGES, shares, k, cards, ms=best)
    if cards == 1:
        for way in (1, -1):
            moved = False
            while 0 <= k + way <= 7:
                ms, _ = measure(IMAGES, k + way, cards, cpus, threads, log)
                say("CPU takes at least %d experts: %.1f ms per token" % (k + way, ms))
                if ms >= best * 0.995:
                    break
                k, best, moved = k + way, ms, True
            if moved:
                break
    smt = False
    if logical > threads:
        ms, _ = measure(IMAGES, k, cards, cpus, logical, log)
        say("%d instead of %d threads: %.1f ms per token" % (logical, threads, ms))
        if ms < best * 0.98:
            best, smt = ms, True
    settings(IMAGES, shares, k, cards, ms=best, all_threads=smt)
    say("result   : %.1f tok/s, before %.1f; start_server.sh and dual use it from now on" % (1000 / best, 1000 / first))


def table():
    say("tok/s, one chat, 64K window, balanced shares; CPU speed relative to an i7-5820K with four memory channels (Q4_K rows: %.0f GB/s)" % REF_CPU)
    say("  CPU    no board   1 board: balanced / shares of the i7   2 boards   3 boards   4 boards")
    for cpu in (0.5, 0.6, 0.8, 1.0, 1.3, 1.6):
        row = []
        for n in range(1, 5):
            s = balanced(cpu, n)
            row.append(1000 / step_ms(s, best_k(s, cpu, n, False), cpu, n, False))
        say("  %.1f   %7.1f   %14.1f / %-19.1f   %8.1f   %8.1f   %8.1f" % (cpu, 1000 / cpu_only_ms(cpu), row[0], 1000 / step_ms(ORIGINAL, 4, cpu, 1, False), row[1], row[2], row[3]))
    say("check against the measured board: 50/50 shares %.1f ms (measured 81.5), original shares %.1f (48.0), CPU alone %.1f (65.1)"
        % (frozen_ms(), step_ms(ORIGINAL, 4, 1.0), cpu_only_ms(1.0)))


def frozen_ms():
    """the first map of the original project: half of every matrix, the hc kinds in the FOR-32 format"""
    ms = REST[0] + REST[1] + expert_ms(0, 0.9, 1.0, 1)
    for kind, (_, mb, gbs, host) in KINDS.items():
        if kind not in UNTIMED:
            ms += max({"hc": 8.80, "hc_up": 27.50}.get(kind, 0.5 * mb / gbs), 0.5 * host)
    return ms


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("plan", "rank", "pack", "tune", "table") or "-h" in argv or "--help" in argv:
        raise SystemExit(__doc__)
    cmd, opt = argv.pop(0), {"--cpu": 0.0, "--board-cores": 0}
    if cmd == "rank":
        return rank(argv)
    flags = {x: x in argv for x in ("--alone", "--dry-run")}
    argv = [x for x in argv if x not in flags]
    while argv:
        name = argv.pop(0)
        if name not in opt or not argv or not re.fullmatch(r"\d+(\.\d+)?", argv[0]):
            raise SystemExit("board: unknown option or missing number: " + name)
        opt[name] = float(argv.pop(0))
    if cmd == "table":
        return table()
    given = os.environ.get("CARDS", "")
    cards = int(given) if given.isdigit() and given != "0" else bound()
    if not 1 <= cards <= 8:
        raise SystemExit("board: no board bound to vfio-pci (sudo scripts/setup_linux_fpga.sh); to only look at the plan: CARDS=1")
    phys = cores()
    n = len(phys) if flags["--alone"] else int(opt["--board-cores"]) or max(1, len(phys) // 2)
    part = split(phys, min(n, len(phys)), board_node())[1]
    cpus, logical = cpu_list(part), sum(len(c) for _, c in part)
    gbs = opt["--cpu"]
    if not gbs:
        gbs = float(subprocess.run(["taskset", "-c", cpus, program("tf_cpu_speed"), str(len(part))], capture_output=True, text=True, check=True).stdout.split()[0])
    cpu = gbs / REF_CPU
    if cmd == "tune":
        if not os.path.exists(IMAGES + "/board.json"):
            raise SystemExit("board: no images of \"board pack\" in " + IMAGES)
        return tune(cards, cpu, cpus, len(part), logical)

    hot, ranked = ranking()
    shares = balanced(cpu, cards)
    k = best_k(shares, cpu, cards, ranked)
    say("CPU      : %d of %d cores (%s), %.1f GB/s of Q4_K rows; the PC that the original shares were made for: %.0f" % (len(part), len(phys), "whole CPU" if flags["--alone"] else "the rest is for the GPU server", gbs, REF_CPU))
    if cards == 1:
        say("ranking  : " + (hot if ranked else "none measured, so every layer keeps the same number of experts on the board; \"board rank\" is worth about %.0f %%"
                             % max(1, 100 * (step_ms(shares, k, cpu, 1, False) / step_ms(shares, best_k(shares, cpu, 1, True), cpu, 1, True) - 1))))
    say("shares   : board%s %s" % ("" if cards == 1 else "s", " ".join("%s %.2f" % x for x in shares.items())) + ("; CPU takes at least %d of 8 experts per layer" % k if cards == 1 else ""))
    say("estimate : %.0f tok/s in one chat; CPU alone %.0f%s" % (1000 / step_ms(shares, k, cpu, cards, ranked), 1000 / cpu_only_ms(cpu),
                                                               "; with the shares of the original PC %.0f" % (1000 / step_ms(ORIGINAL, 4, cpu, 1, ranked)) if cards == 1 else ""))
    if cmd == "plan":
        return
    say("command  : " + shlex.join(pack_command(shares, k, cpu, cards, hot, IMAGES)))
    if flags["--dry-run"]:
        return
    if not os.path.isfile(MODEL):
        raise SystemExit("board: model not found: %s (set MODEL=...)" % MODEL)
    run_pack(shares, k, cpu, cards, hot, IMAGES)
    settings(IMAGES, shares, k, cards, cpu_gbs=gbs, board_cores=len(part))
    say("ready    : %s; next: bin/bun-engine fpga tune, then CARDS=%d bin/bun-engine dual --strata" % (IMAGES, cards))


if __name__ == "__main__":
    main()

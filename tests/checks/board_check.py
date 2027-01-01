#!/usr/bin/env python3
"""scripts/launchers/board.py (pack, tune, rank) and what scripts/start_server.sh does with its result, against stand-ins for the engine's programs.
No model, no board. The speed model is compared with the runs that issue #140, m5-live-heterogeneous.md measured on a real board.
usage: python3 tests/checks/board_check.py [-v]
"""
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import board  # noqa: E402

VERBOSE, failed = "-v" in sys.argv, []


def check(what, ok, more=""):
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", what, "" if ok else "  " + str(more)))
    if not ok:
        failed.append(what)


near = lambda a, b, pct: abs(a / b - 1) * 100 < pct

# --- the model against the measured board (ms per token)
check("model: 50/50 shares, original shares, CPU alone: within 4 % of the measured 81.5, 48.0, 65.1 ms",
      near(board.frozen_ms(), 81.48, 4) and near(board.step_ms(board.ORIGINAL, 4, 1.0), 47.97, 4) and near(board.cpu_only_ms(1.0), 65.05, 4))
sweep = [({"hc": h}, 4, ms) for h, ms in ((0.25, 48.35), (0.28, 47.94), (0.30, 48.35), (0.35, 48.78))] + [({}, 3, 48.96), ({}, 5, 48.28), ({"q4k": 0.42}, 4, 48.78)]
check("model: the 7 other measured settings within 1.5 %", all(near(board.step_ms(dict(board.ORIGINAL, **s), k, 1.0), ms, 1.5) for s, k, ms in sweep))
check("balanced shares for the original PC = the shares found there by hand", all(abs(board.balanced(1.0)[x] - board.ORIGINAL[x]) < 0.03 for x in board.ORIGINAL))
check("a slower CPU leaves more to the board", all(board.balanced(0.5)[x] > board.balanced(1.0)[x] for x in board.KINDS) and board.best_k(board.balanced(0.5), 0.5, 1, True) < 4)

tmp = tempfile.mkdtemp()
build, images = tmp + "/build", tmp + "/images"
os.makedirs(build)
FAKE = '''#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
'''
programs = {
    "tf_cpu_speed": "print(os.environ.get('FAKE_CPU', '20.0'))",
    # one directory per packing; keeps its shares
    "fpga_pack_weights": '''
d = opt["--out-dir"]
assert os.path.samefile(opt["--hotness"], d + "/ranking.json")
json.dump({k: opt[k] for k in opt if k.endswith("-frac")}, open(d + "/shares.json", "w"))
open(d + "/ch0.bin", "w").close()
open(os.environ["LOG"], "a").write("pack " + " ".join(a) + "\\n")
''',
    # a board and a CPU whose real speeds are not those of the model
    "bench_decode_profile": '''
s = json.load(open(opt["--fpga-images"] + "/shares.json"))
true = json.loads(os.environ["TRUE"])            # kind: [ms for all rows on the board, ms on the CPU]
names = {"hc": "hc-down", "hc_up": "hc-up", "q4k": "q4k", "q6k": "q6k", "lm_head": "lm", "f32": "f32"}
k, total, rows = int(opt["--fpga-moe-host-share"]), 20.0, []
if int(opt["--threads"]) > int(os.environ.get("CORES", "99")): total *= float(os.environ.get("SMT", "1"))
for n, o in names.items():
    x = float(s["--%s-fpga-frac" % o])
    dev, host = x * true[n][0], (1 - x) * true[n][1]
    total += max(dev, host)
    rows.append("[fpga]   %-8s %8.1f %8.1f %10.3f %10.3f %10.3f %10.2f %8.2f" % (n, 1, 1, dev, host, max(0, dev - host), 1, 1))
total += 0.5 * abs(k - true["k"])
print("  decode median %.2f ms/tok (%.2f tok/s)  [rep medians: 1.0]  bytes/tok" % (total, 1000 / total))
print("[fpga] window per device class (per token; a ticket's host half / wait go to its largest class):")
print("\\n".join(rows))
open(os.environ["LOG"], "a").write("bench %s %s\\n" % (k, opt["--threads"]))
''',
    "bun-engine": '''
p = opt["--expert-counts"]
old = json.load(open(p))["totals"] if os.path.exists(p) else {"prefill_tokens": 0, "decode_tokens": 0}
row = [[l * 0 + (7 if e % 2 else 1) for e in range(256)] for l in range(40)]
n = len(open(opt["--prompt-file"]).read().split())
json.dump({"totals": {"prefill_tokens": old["prefill_tokens"] + 3000, "decode_tokens": old["decode_tokens"] + int(opt["--n-gen"])}, "counts": {"prefill": row, "decode": row, "total": row}}, open(p, "w"))
''',
    "server": "print('--expert-counts') if '--help' in a else print('ARGS ' + ' '.join(a), os.environ.get('GLIBC_TUNABLES'))",
}
for name, text in programs.items():
    with open(build + "/" + name, "w") as f:
        f.write(FAKE + text.strip("\n") + "\n")
    os.chmod(build + "/" + name, 0o755)
model = tmp + "/model.gguf"
open(model, "w").close()
base = dict(os.environ, BUILD_DIR=build, FPGA_IMAGES=images, MODEL=model, CARDS="1", LOG=tmp + "/log", EXPERT_COUNTS=tmp + "/own.json", FAKE_CPU="20.0")
base.pop("HOTNESS", None)


def run(*args, **env):
    p = subprocess.run([sys.executable, ROOT + "/scripts/launchers/board.py", *args], env=dict(base, **env), capture_output=True, text=True)
    if VERBOSE:
        print("$ board " + " ".join(args) + "\n" + p.stdout + p.stderr)
    return p.stdout + p.stderr, p.returncode


log = lambda: open(tmp + "/log").read().splitlines() if os.path.exists(tmp + "/log") else []
plan = lambda: json.load(open(images + "/board.json"))

out, code = run("pack", "--alone", "--dry-run")
check("pack --dry-run writes nothing", code == 0 and not os.path.exists(images) and "--bf16-raw" in out, out)
out, code = run("pack", "--alone")
args = open(images + "/server.args").read().split("\n")
want = board.balanced(20.0 / board.REF_CPU)
check("pack: shares for the measured CPU, its own copy of the ranking, both maps", code == 0 and plan()["shares"] == want and "--prefill " in log()[0]
      and args == ["--fpga-hotness", "@/ranking.json", "--fpga-moe-host-share", str(plan()["cpu_experts"]), ""], out)
ranks = json.load(open(images + "/ranking.json"))["counts"]["total"]
first = sorted(((-ranks[l][e], l, e) for l in range(40) for e in range(256)))[:5400]
check("no ranking: every layer keeps the same number of experts on the board", {sum(1 for x in first if x[1] == l) for l in range(40)} == {135})

# start_server.sh takes the settings; later options win over its own
server = dict(base, BACKEND="mock", BIN=build + "/server", PORT="8099")
line = subprocess.run([ROOT + "/scripts/start_server.sh", "fg"], env=server, capture_output=True, text=True).stdout.split("ARGS ")[-1].split()
last = lambda name: line[len(line) - 1 - line[::-1].index(name) + 1]
cores = len(board.cores())
check("start_server.sh: ranking, experts for the CPU, counting, large pages", last("--fpga-moe-host-share") == str(plan()["cpu_experts"]) and last("--fpga-hotness") == images + "/ranking.json"
      and last("--expert-counts") == tmp + "/own.json" and line[-1] == "glibc.malloc.hugetlb=1" and last("--threads") == str(cores), line)

# tune: this board is faster and this CPU slower than the model thinks
true = {k: [v[1] / v[2] * 0.8, v[3] / (20.0 / board.REF_CPU) * 1.3] for k, v in board.KINDS.items()}
true["k"] = plan()["cpu_experts"] + 2
best = lambda t: {k: t[k][1] / (t[k][0] + t[k][1]) for k in t if k != "k" and k != "bf16"}
out, code = run("tune", "--alone", TRUE=json.dumps(true), CORES=str(cores))
got = plan()
check("tune: shares of the real board, more experts for the CPU, trial folder gone", code == 0 and all(abs(got["shares"][k] - x) < 0.01 for k, x in best(true).items())
      and got["cpu_experts"] == true["k"] and not os.path.exists(images + "-next") and json.load(open(images + "/shares.json"))["--q4k-fpga-frac"] == "%.3f" % got["shares"]["q4k"], out)
check("tune: the server gets the new number of experts", "--fpga-moe-host-share\n%d\n" % true["k"] in open(images + "/server.args").read())
before, n = plan(), len(log())
out, code = run("tune", "--alone", TRUE=json.dumps(true), CORES=str(cores))
check("tune again: nothing to correct, no second packing", code == 0 and not any(x.startswith("pack") for x in log()[n:]) and plan()["shares"] == before["shares"], out)

# a measurement that misleads: the corrected shares are slower, so the old ones stay
odd = dict(true, hc=[true["hc"][0] * 1.5, true["hc"][1]])
flaky = open(build + "/bench_decode_profile").read()
open(build + "/bench_decode_profile", "w").write(flaky.replace("total += 0.5", "total += 30 * ('next' in opt['--fpga-images']) + 0.5"))
out, code = run("tune", "--alone", TRUE=json.dumps(odd), CORES=str(cores))
check("tune: slower shares are thrown away", code == 0 and plan()["shares"] == before["shares"] and not os.path.exists(images + "-next") and "no gain" in out, out)
open(build + "/bench_decode_profile", "w").write(flaky.replace('print("  decode', 'sys.exit("error: no board"); print("  decode'))
out, code = run("tune", "--alone", TRUE=json.dumps(true))
check("tune: a failed measurement ends with its message", code != 0 and "error: no board" in out, out)
open(build + "/bench_decode_profile", "w").write(flaky)

# one core with two logical CPUs: both, if that is faster
if len(os.sched_getaffinity(0)) > 1:
    with open(build + "/lscpu", "w") as f:
        f.write('#!/bin/sh\ncase "$1" in *cpu,*) printf "0,0,0,0\\n1,0,0,0\\n" ;; *) printf "0,0\\n0,0\\n" ;; esac\n')
    os.chmod(build + "/lscpu", 0o755)
    path = build + ":" + os.environ["PATH"]
    out, code = run("tune", "--alone", TRUE=json.dumps(true), CORES="1", SMT="0.5", PATH=path)
    line = subprocess.run([ROOT + "/scripts/start_server.sh", "fg"], env=dict(server, PATH=path, PREFILL_THREADS="2"), capture_output=True, text=True).stdout.split("ARGS ")[-1].split()
    check("tune: all logical CPUs when that is faster", plan().get("all_threads") and "2 instead of 1 threads" in out and last("--threads") == "2", out)
    out, code = run("tune", "--alone", TRUE=json.dumps(true), CORES="1", SMT="1.5", PATH=path)
    check("tune: one thread per core when that is faster", plan().get("all_threads") is False, out)

# rank: count, then pack uses it
text = tmp + "/a.txt"
open(text, "w").write("ein kurzer Text " * 500)
out, code = run("rank", text, text)
out2, _ = run("plan", "--alone")
check("rank: counted experts are used from then on", code == 0 and "6000 prompt" in out and tmp + "/own.json" in out2, out + out2)
out, code = run("rank", tmp + "/missing.txt")
check("rank: missing file", code != 0 and "no such file" in out)

# several boards
out, code = run("pack", "--alone", CARDS="3", FPGA_IMAGES=tmp + "/three")
check("three boards: --cards, no second map, no experts for the CPU", code == 0 and "--cards 3" in log()[-1] and "--prefill" not in log()[-1]
      and open(tmp + "/three/server.args").read() == "--fpga-hotness\n@/ranking.json\n", out)
out, code = run("tune", "--alone", CARDS="2", FPGA_IMAGES=tmp + "/three")
check("tune: images for another number of boards are refused", code != 0 and "for 3 board(s)" in out, out)

print("\n[%s] board" % ("FAIL: %d" % len(failed) if failed else "PASS"))
sys.exit(bool(failed))

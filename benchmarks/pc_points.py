#!/usr/bin/env python3
"""python3 benchmarks/pc_points.py [--part card,voice,cluster] [--only ID,ID] [--long] [--dry-run] [--fresh] [--pc me@laptop] [--helper me@gaming]
                               [--split 62,38] [--kv-pc me@third] [--name NAME] [-- options of "rusting run"]

The open points of issue #136 under "Voice", "Cluster und Pool" and "Eine Karte und Engines" that only real PCs can measure, one step after the other
on this PC. A step is the commands of this project (or a row of "cardtest"); while it runs, "vmstat 1", nvidia-smi (clock, temperature, power state, PCIe)
and the most RAM and swap in use are noted beside it. Run it once on each PC; the steps of several PCs (CL-..., KV-LAN...) from the PC without the model.

--dry-run  the plan: every step, its commands and what this PC lacks for it. Starts nothing, writes nothing, asks no other PC
--part     only these parts              --only  only these steps, also again if they are done
--long     also the steps that take hours (fieldtest, which tunes and keeps what it finds; featuretest, cardtest, switchbench, cluster tune)
--fresh    all from the start. Otherwise the same command goes on where it was stopped; what was left out is looked at again
--pc PC    the PC with the model files; --helper PC: a further one (may be given twice). Without them: "pcs" of the pool file ("cluster pcs"),
           whose PCs the steps with "cluster tune" always take
--split    for CL-SPLIT: percent of the layers for this PC and for the one with the files
--kv-pc    for KV-LAN: a PC that only keeps chats (patch 70)        --name  folder of the results (default: this PC's name)
Behind "--": options of "rusting run" for the steps on this PC alone; on a PC with several cards "-- --main 0", or "one card" takes them all.

Results: runs/pc-points/NAME/REPORT.md and a folder per step with its logs; the steps fieldtest, featuretest and cardtest report in their own folders of
runs/, as always. A step whose PC, model, build or program is missing is "skipped" with the reason. Nothing is downloaded or sent, no system setting
is changed, no update starts by itself on this PC. "cluster tune" works on a copy of the pool file. With --long, fieldtest also builds the engine here
(the build is not copied to other PCs). Stop your servers first. Never tried with an engine or a card."""
import argparse
import contextlib
import glob
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cardtest  # noqa: E402  runs a step: what it lacks, time limit, ending its server, the state and the report
import fieldtest  # noqa: E402  which servers run, masking
import measure  # noqa: E402  the most RAM and swap in use, the questions; puts the folders of scripts/ on the import path
import featuretest_tools as tools  # noqa: E402  asking a server and seeing what it did not have to read again
import speak  # noqa: E402
import voice_extras  # noqa: E402
import voice_models  # noqa: E402
from bench_tps import crowd, filled, measure as speeds  # noqa: E402
from cardtest_cases import CASES, case  # noqa: E402
from pool_tune_rpc import LEFT  # noqa: E402  what "cluster --rusting" says when a helper does not take part
from tune import free_port, run_once  # noqa: E402

ROOT = cardtest.ROOT
FILL = 22500  # the prompt of the project's figures; the same for 1, 2 and 3 cards
PLAIN = "measure rusting --only =plain --ctx 262144 --fill %d" % FILL  # the window and the prompt always: what "measure" takes without them differs
BY_ID = {c["id"]: c for c in CASES}
NEUTTS_GONE = "NeuTTS Mini 1 is not here (bin/bun-engine download neutts)"
PARTS = ("card", "voice", "cluster")
GPU = "timestamp,index,clocks.sm,temperature.gpu,pstate,power.draw,memory.used,utilization.gpu,pcie.link.gen.current"
SAMPLERS = (("vmstat.txt", ["vmstat", "-t", "1"]), ("gpu.csv", ["nvidia-smi", "--query-gpu=" + GPU, "--format=csv,noheader,nounits", "-l", "1"]))
DRAFTS = ("--", "--mtp", "1", "--set", "STRATA_PARALLEL_DRAFTS=1", "--set", "STRATA_MTP_WINDOW=32768")  # drafts with several chats, as the issue names them
OWN = ("voice-venv", "voice-files", "tinyasr", "voxtream", "speak-venv", "neutts-files", "files-pc", "helper", "kv-pc", "pcs")  # needs that cardtest does not know


def step(part, name, what, point, needs, minutes, *commands, long=False):
    return dict(case(name, what, point, needs, minutes, *commands), part=part, long=long)


def ref(part, name, point, more="", long=False):
    """a row of cardtest as it stands, so that a result of the night shift counts here, too"""
    old = BY_ID[name]
    # a PC that was never tuned would get a window of 16,384 from "measure rusting", too small for these prompts: the project's window then
    commands = [c if "--ctx" in c else c.replace("measure rusting ", "measure rusting --ctx 262144 ") for c in old["commands"]]
    return dict(old, part=part, points=point.split(), needs=old["needs"] + more.split(), long=long, commands=commands)


def fieldtest_step(out):
    # fieldtest runs "rusting build": without the list of the other PCs the build stays on this one, and without the source there would be a download
    alone = shlex.quote(out + "/FIELDTEST/no-pcs.json")
    return step("card", "FIELDTEST", "fieldtest: the missing figures; builds the engine, tunes and keeps the result", "fieldtest rusting-tune",
                "rusting model path:third_party/rustingstrata/.git", 240, "POOL_PCS=%s BUN_ENGINE_POOLS=%s fieldtest" % (alone, alone), long=True)


def card_steps(out):
    load = "rusting load --port {port} --fill 30000"
    own = "pc_points.py --chats ckpt -- rusting run --ctx 32768 {run} %s -- {engine}"
    folder = lambda name: shlex.quote("%s/%s/files" % (out, name))
    return [
        step("card", "PC", "the PC: PCIe, RAM, disk, free memory of each card, who computes on it", "free-vram disk idle-card", "", 5, "hardware", "pc_points.py --snapshot"),
        ref("card", "UNLOCK-CARDS", "gpu-unlock"),
        step("card", "ONE", "one card alone: 22,500 tokens and the fixed questions", "1-2-3-cards five-figures", "rusting model", 40,
             "pc_points.py --serve -- rusting run --ctx 262144 --mtp 1 {run} -- {engine}"),
        ref("card", "ENG-22K", "both-engines"),
        ref("card", "RS-NOCPU", "cpu-help"),
        ref("card", "RS-LOAD", "rusting-load"),
        ref("card", "RS-USERS", "users-1-2-4 several-chats"),
        ref("card", "RS-SSD", "vmstat-fill-60000"),
        ref("card", "RS-CHECK", "same-answers"),
        step("card", "RAM-SET", "the experts needed most stay in RAM while a prompt is read: off and on", "STRATA_RAM_SET", "rusting model", 40,
             PLAIN + " -- {run} -- {engine}", PLAIN + " -- {run} --set STRATA_RAM_SET=1 -- {engine}"),
        step("card", "LOAD-4", "rusting load with four chats", "rusting-load-users-4", "rusting model", 30,
             "start rusting --port {port} --users 4 {run} -- {engine}", load),
        step("card", "LOAD-NOCPU", "rusting load without the CPU's help", "no-prefill-cpu", "rusting model", 30,
             "start rusting --port {port} --no-prefill-cpu {run} -- {engine}", load),
        step("card", "DAY", "where a day of the server went", "logs-day", "", 5, "logs rusting --day", "logs qwen --day"),
        step("card", "CKPT-OFF", "read again after a changed message and another chat: as it starts", "checkpoints", "rusting model", 30, own % ""),
        step("card", "CKPT-EVERY", "... with a checkpoint every 1,024 tokens (turns under 4,096)", "checkpoints", "rusting model", 30, own % "--set STRATA_CKPT_EVERY=1024"),
        step("card", "CKPT-DIR", "... with the checkpoints in files (a chat switch)", "checkpoints", "rusting model", 30,
             own % ("--set " + shlex.quote("STRATA_CKPT_DIR=%s/CKPT-DIR/files" % out))),
        step("card", "CKPT-SHELF", "... with chats on the SSD, as --shelf keeps them", "checkpoints shelf", "rusting model", 30,
             own % ("--set STRATA_SHELF_GB=4 --set STRATA_SHELF=" + folder("CKPT-SHELF"))),
        ref("card", "RS-CHUNK", "chunk", long=True),
        ref("card", "RS-KNOBS", "kv-resident vram-margin", long=True),
        ref("card", "RS-PROFILE", "where-time-goes", long=True),
        ref("card", "RS-LONG", "190K-256K", long=True),
        ref("card", "ST-PIECES", "strata-reading", long=True),
        ref("card", "ST-MATRIX", "strata-ram", long=True),
        fieldtest_step(out),
        step("card", "FEATURETEST", "featuretest: every special feature", "featuretest", "rusting model", 600, "featuretest", long=True),
        step("card", "CARDTEST", "cardtest: every other open point with a card", "cardtest night-tests", "rusting model", 1440, "cardtest", long=True),
        step("card", "SWITCHES", "switchbench: patches off and on, three runs each", "patches-on-off", "rusting model", 1440, "switchbench", long=True),
    ]


def voice_steps():
    hear = "voice measure --repeat 3 --stt %s --tts %s"
    venv = "voice-venv voice-files"
    return [
        step("voice", "V-PIPER", "hearing and speaking with Piper: times, RAM", "voice-measure", venv, 30, hear % ("parakeet", "thorsten")),
        step("voice", "V-TINYASR", "the same with TinyASR as the ear", "tinyasr", venv + " tinyasr", 30, hear % ("tinyasr", "thorsten")),
        step("voice", "V-VOXTREAM", "the same with VoXtream3 as the voice", "voxtream3", venv + " voxtream", 60, hear % ("parakeet", "voxtream3")),
        step("voice", "V-NEUTTS", "NeuTTS Mini 1: first audio, speed, memory", "speak-measure", "speak-venv neutts-files", 30, "speak measure --repeat 3"),
        ref("voice", "VOICE", "bench-while-speaking RAM-beside-rusting", "voice-files"),
        ref("voice", "SPEAK", "bench-while-neutts", "neutts-files"),
    ]


def cluster_rows(helpers, split):
    """(step, what, point, further needs, further words of "cluster --rusting", options of --serve)"""
    three = [w for h in helpers for w in ("--helper", h)]
    chats, extra = three + ["--users", "3"], "--users 3"
    return (
        ("CL-2", "two cards as one model (one chat: MTP drafts)", "1-2-3-cards mtp-users-1", "", [], ""),
        ("CL-3", "three cards as one model", "1-2-3-cards helper-without-model-files", "helper", three, ""),
        ("CL-SPLIT", "--split %s, two PCs" % split, "split", "", ["--split", split], ""),
        ("CL-LANES", "--split lanes", "split-lanes", "", three + ["--split", "lanes"], ""),
        ("CL-MEMORY", "--split memory", "split-memory", "", three + ["--split", "memory"], ""),
        ("CL-FIRST", "the first helper computes the first layers", "first", "helper", three + ["--first", helpers[0] if helpers else "HELPER"], ""),
        ("CL-DIRECT", "--direct", "direct", "helper", three + ["--direct"], ""),
        ("CL-HANDOVER", "--hand-over", "hand-over", "", ["--hand-over"], ""),
        ("CL-DRAFTS-HO", "drafts with --hand-over", "A7-drafts", "", ["--hand-over", *DRAFTS], ""),
        ("CL-DRAFTS-2", "drafts with two chats", "A7-drafts", "", ["--users", "2", *DRAFTS], "--users 2"),
        ("CL-USERS3", "three PCs, three chats, without --stages", "stages", "helper", chats, extra),
        ("CL-STAGES", "... with --stages", "stages", "helper", chats + ["--stages"], extra),
        ("CL-STAGES2", "... with STRATA_RPC_STAGES=2", "stages-2", "helper", chats + ["--stages", "--", "--set", "STRATA_RPC_STAGES=2"], extra),
        ("CL-TIMES", "where the time of a token goes (patch 71)", "time-per-token", "", three + ["--", "--set", "STRATA_RPC_TIMES=1"], ""),
        ("CL-LOAD", "the work of \"cluster tune\" sent to the cluster", "bench-load", "", three, "--load"),
        ("CL-FILL60K", "a prompt of 60,000 tokens over the PCs", "vmstat-fill-60000", "", three, "--fill 60000"),
    )


def cluster_steps(a, out, pcs):
    files = a.pc or "FILES_PC"
    base = ["cluster", "--rusting", files, *(["--repo", pcs["repo"]] if pcs.get("repo") else []), "--ctx", "262144", "--users", "1", "--tuned", "off"]
    got = [ref("cluster", "CL-DRY", "cluster-tune-dry-run")]
    for name, what, point, needs, words, options in cluster_rows(a.helper, a.split):
        start = base if "--users" not in words else base[:base.index("--users")] + base[base.index("--users") + 2:]  # one number of chats
        command = "pc_points.py --serve %s -- %s" % (options, shlex.join(start + words))
        got.append(step("cluster", name, what, point, "rusting pc " + needs, 60, command))
    small = base[:base.index("--ctx")] + ["--ctx", "32768", "--users", "1"]
    one, ram = "pc_points.py --chats kv -- rusting run --ctx 32768 {run} -- {engine} --cache-ram %d", ("--", "--", "--cache-ram", "256")
    lan = lambda pc: "pc_points.py --chats kv -- " + shlex.join(small + ["--kv-store", pc, *ram])
    got += [
        step("cluster", "KV-BEFORE", "a chat comes back with 256 MB of --cache-ram: read anew, free RAM", "kv-memory", "rusting model", 30, one % 256),
        step("cluster", "KV-AFTER", "the same with 4 GB of --cache-ram", "kv-memory cache-ram", "rusting model", 30, one % 4096),
        step("cluster", "KV-LAN-OFF", "two PCs, no chat store", "kv-memory lan", "rusting pc", 60, lan("off")),
        step("cluster", "KV-LAN", "two PCs, the chats on a third one (patch 70): what LAN speed costs", "kv-memory lan", "rusting pc kv-pc", 60, lan(a.kv_pc or "KV_PC")),
        ref("cluster", "FT-KV", "kv-store"),
        ref("cluster", "FT-CLUSTER", "two-pcs port-50052"),
        ref("cluster", "FT-HANDOVER", "hand-over-same-tokens"),
    ]
    tune = lambda name: "BUN_ENGINE_POOLS=%s POOL_TUNE_DIR=%s STRATA_RPC_TIMES=1 cluster tune --keep-all" % (
        shlex.quote("%s/%s/pools.json" % (out, name)), shlex.quote(out + "/pool-tune"))
    got += [step("cluster", "CL-TUNE", "the baseline: cluster tune that leaves no PC out", "cluster-tune-baseline", "rusting pcs", 720, tune("CL-TUNE"), long=True),
            step("cluster", "CL-COMPARE", "each PC alone against all", "best-single-card", "rusting pcs", 720, tune("CL-COMPARE") + " --compare", long=True)]
    return got


def all_steps(a, out, pcs):
    return card_steps(out) + voice_steps() + cluster_steps(a, out, pcs)


def own_lack(need, a):
    if need == "voice-venv" and not os.path.isfile(voice_models.VENV + "/bin/python"):
        return "the voice assistant is not set up (bin/bun-engine voice setup)"
    if need == "voice-files" and voice_models.missing():
        return "voice files are not here (bin/bun-engine download voice)"
    if need == "tinyasr" and voice_extras.tiny_missing(voice_extras.heard_languages("de")):
        return "TinyASR is not here (bin/bun-engine voice setup --stt tinyasr, download voice --stt tinyasr)"
    if need == "voxtream" and not (os.path.isfile(voice_extras.VOXTREAM_VENV + "/bin/python") and os.path.isfile(voice_extras.reference_file())):
        return "VoXtream3 or its reference recording is not here (bin/bun-engine voice setup --tts voxtream3)"
    if need == "speak-venv" and not os.path.isfile(speak.VENV + "/bin/python"):
        return "NeuTTS is not set up (bin/bun-engine speak setup)"
    if need == "neutts-files" and not all(os.path.isfile("%s/%s" % (speak.MODEL, f)) for f in speak.MODEL_FILES):
        return NEUTTS_GONE
    if need == "files-pc" and not a.pc:
        return "no second PC: \"bin/bun-engine cluster pcs\", or --pc"
    if need == "helper" and not a.helper:
        return "no third PC: --helper, or a second one in \"cluster pcs\""
    if need == "kv-pc" and not a.kv_pc:
        return "no PC for the chat store: --kv-pc"
    if need == "pcs" and not (cardtest.read(cardtest.POOLS) or {}).get("pcs"):
        return "no \"pcs\" in the pool file: bin/bun-engine cluster pcs"
    return None


def lacks(test, found, a):
    """why this PC cannot run the step, or None. With --dry-run no PC is asked over SSH"""
    needs = [("files-pc" if n == "pc" and a.dry_run else n) for n in test["needs"]]
    for need in needs:
        why = own_lack(need, a) if need in OWN else None
        if why:
            return why
    return cardtest.missing(dict(test, needs=[n for n in needs if n not in OWN]), found, a.pc)


@contextlib.contextmanager
def sampled(folder):
    """vmstat and nvidia-smi beside a step, where the PC has them; only these two processes are ended afterwards"""
    os.makedirs(folder, exist_ok=True)
    running = []
    for name, command in SAMPLERS:
        with open(folder + "/" + name, "w") as f:
            with contextlib.suppress(OSError):
                running.append(subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.DEVNULL))
    try:
        yield
    finally:
        for p in running:
            p.terminate()
            p.wait()


def lines_of(file):
    try:
        with open(file, errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


def vmstat_said(file):
    names, rows = [], []
    for words in (x.split() for x in lines_of(file)):
        if "si" in words and "so" in words:
            names = words
        elif names and words and words[0].isdigit():
            rows.append(words)
    rows = rows[1:]  # the first line is the mean since the PC started
    if not rows:
        return "no vmstat"
    most = lambda n: max(int(r[names.index(n)]) for r in rows)
    return "vmstat max: swap in %d, out %d, disk read %d KB/s, waiting for I/O %d %%" % (most("si"), most("so"), most("bi"), most("wa"))


def cards_said(file):
    """per card: the clock while it was busy, the most heat, the power states"""
    seen = {}
    for row in ([x.strip() for x in line.split(",")] for line in lines_of(file)):
        if len(row) == len(GPU.split(",")) and row[2].isdigit() and row[3].isdigit():
            c = seen.setdefault(row[1], {"clock": [], "heat": 0, "memory": 0, "states": set(), "gen": set()})
            c["heat"], c["states"], c["gen"] = max(c["heat"], int(row[3])), c["states"] | {row[4]}, c["gen"] | {row[8]}
            c["memory"] = max(c["memory"], int(row[6])) if row[6].isdigit() else c["memory"]
            if row[7].isdigit() and int(row[7]) >= 50:
                c["clock"].append(int(row[2]))
    clock = lambda c: "%d-%d MHz while busy" % (min(c["clock"]), max(c["clock"])) if c["clock"] else "never busy"
    return "; ".join("card %s: %s, up to %d C and %d MiB, %s, PCIe gen %s" % (n, clock(c), c["heat"], c["memory"], "/".join(sorted(c["states"])), "/".join(sorted(c["gen"])))
                     for n, c in sorted(seen.items()))


def load_said(folder, peak):
    out = ["RAM up to %.1f GiB, swap up to %.1f GiB" % (peak["ram"], peak["swap"])] if "ram" in peak else []
    out += ["%.1f GiB read from disk" % peak["disk"]] if "disk" in peak else []
    return ", ".join(out + [vmstat_said(folder + "/vmstat.txt")]) + ("; " + cards_said(folder + "/gpu.csv") if lines_of(folder + "/gpu.csv") else "")


def not_as_asked(words, said):
    """the server started, but not with what the step is about: then the figures would stand under a wrong name. Else None"""
    left = next((x for x in said if LEFT.match(x)), None)
    if left:
        return "not there: a PC was left out, so these are not the asked cards (%s)" % left
    if "--hand-over" in words and any("hand-over: off for this start" in x for x in said):
        return "nothing to do: --hand-over was left off, the other PC cannot hold the model"
    store = words[words.index("--kv-store") + 1] if "--kv-store" in words else "off"
    none = next((x for x in said if x.startswith("store   : none")), None)
    return "nothing to do: no chat store (%s)" % none if store != "off" and none else None


def with_port(words, port):
    cut = words.index("--") if "--" in words else len(words)
    return words[:cut] + ["--port", str(port)] + words[cut:]


def write(name, got):
    folder = os.environ.get("MEASURE_DIR") or "."
    os.makedirs(folder, exist_ok=True)
    with open("%s/%s.json" % (folder, name), "w") as f:
        json.dump(got, f, indent=1)


def serve(argv):
    """--serve: starts the server of the words behind "--", measures it as "measure" does, --runs times, asks the fixed questions, stops it"""
    ap = argparse.ArgumentParser(prog="pc_points.py --serve")
    ap.add_argument("--users", type=int, default=0)
    ap.add_argument("--fill", type=int, default=FILL)
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--runs", type=int, default=3)
    a, words = ap.parse_args(argv[:argv.index("--")]), argv[argv.index("--") + 1:]
    folder = os.environ.get("MEASURE_DIR") or "."
    os.makedirs(folder, exist_ok=True)
    port, log = free_port(), folder + "/server.log"

    def more(url):
        got = {"answers": measure.answers(url), "again": [(speeds(url, 512, False)[0], filled(url, a.fill, show=False)) for _ in range(a.runs - 1)]}
        if a.users:
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                crowd(url, a.users)
            got["together"] = text.getvalue().strip().splitlines()[-1]
            print("together: " + got["together"], flush=True)
        if a.load:
            subprocess.run(cardtest.TOOL + ["bench", url, "--load"], check=False)
        return got

    r = run_once(cardtest.TOOL + with_port(words, port), dict(os.environ), log, port, 512, a.fill, then=more)
    said = lines_of(log)
    why = not_as_asked(words, said)
    if why or "error" in r:
        sys.exit(why or "failed: " + r["error"])
    for line in [x for x in said if x.startswith(("layers  :", "hand-over:", "direct  :"))] + [x for x in said if "rpc-times:" in x][-20:]:
        print(line)
    print("ready after %.0f s" % r["load"])
    write("serve", served(r, a.fill, [x for x in said if "rpc-times:" in x]))


def served(r, fill, times):
    """the figures of one server: the middle of its runs and how far they are apart; the long prompt was read cold once"""
    runs = {"gen": [r["gen"]] + [x[0] for x in r["again"]], "filled": [r["filled"]] + [x[1] for x in r["again"]] if "filled" in r else []}
    row = {k: statistics.median(v) for k, v in runs.items() if v}
    row.update({k: r[k] for k in ("prompt", "long_read") if k in r}, name="behind %d tokens" % fill, fill=fill)
    spread = ", ".join("%s %.1f-%.1f" % ({"gen": "writes", "filled": "behind the prompt"}[k], min(v), max(v)) for k, v in runs.items() if v)
    print("%d runs: %s tok/s" % (len(runs["gen"]), spread))
    return {"results": [row], "spread": spread, "answers": r["answers"], "ready": r["load"], "together": r.get("together"), "rpc_times": times}


def kv_asks(e):
    """three long chats, then the first again: with little RAM for put-aside chats it is read anew, unless a store or more RAM kept it"""
    chats = [[{"role": "system", "content": tools.filler(12000, 40 + i)}, {"role": "user", "content": "Say ready."}] for i in range(3)]
    answers = [e.ask(chat, 10) for chat in chats]
    again = chats[0] + [answers[0].message(), {"role": "user", "content": "Say it again."}]
    return [("first read", answers[0]), ("back after two other chats", e.ask(again, 10))]


def ckpt_asks(e):
    """what is read again when only the last message changed, in a short chat and after another chat: that needs a checkpoint before it"""
    ask = lambda system, text: e.ask([{"role": "system", "content": system}, {"role": "user", "content": text}], 10)
    short, long, other = tools.filler(3000, 51), tools.filler(10000, 52), tools.filler(3000, 53)
    ask(short, "Say ready.")
    got = [("short chat, last message changed", ask(short, "Say done."))]
    ask(long, "Say ready.")
    ask(other, "Say ready.")
    return got + [("long chat changed after another chat", ask(long, "Say yes."))]


def chats(argv):
    """--chats kv|ckpt: how much of a chat the server does not read again, and the RAM in use before and after"""
    kind, words = argv[0], argv[argv.index("--") + 1:]
    folder = os.environ.get("MEASURE_DIR") or "."
    os.makedirs(folder, exist_ok=True)
    own = os.path.dirname(os.path.abspath(folder)) + "/files"  # the step's; a folder that your own options name is never made or removed here
    mine = any(x.partition("=")[2] == own for x in words)
    if mine:
        os.makedirs(own, exist_ok=True)
    port, case_ = free_port(), tools.Case(folder, folder)
    before = measure.in_use()
    try:
        with case_.serve(with_port(words, port), port, "server", limit=2400) as e:
            why = not_as_asked(words, lines_of(folder + "/server.log"))
            if why:
                sys.exit(why)
            rows = (kv_asks if kind == "kv" else ckpt_asks)(e)
            after = measure.in_use()
    except tools.Broken as e:
        sys.exit("failed: %s" % e)
    finally:
        if mine:
            shutil.rmtree(own, ignore_errors=True)
    said = ["%s: %d of %d tokens not read again, %.1f s" % (what, a.cached, a.prompt, a.seconds) for what, a in rows]
    said += ["RAM in use %.1f GiB before, %.1f GiB with the chats, swap %.1f GiB" % (before[0], after[0], after[1])] if before and after else []
    print("\n".join(said))
    write("chats", {"switch": kind, "verdict": "; ".join(said)})


def snapshot():
    for query in ("--query-gpu=index,name,memory.free,memory.total,pcie.link.gen.max,pcie.link.width.current", "--query-compute-apps=gpu_uuid,pid,used_memory,name"):
        try:
            print(subprocess.run(["nvidia-smi", query, "--format=csv"], capture_output=True, text=True, timeout=30).stdout.strip())
        except (OSError, subprocess.SubprocessError):
            print("no nvidia-smi")
    print("free on this disk: %.0f GiB" % (shutil.disk_usage(ROOT).free / 2**30))


def arguments(argv):
    extra = []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser(prog="pc_points.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    for name in ("--long", "--dry-run", "--fresh"):
        ap.add_argument(name, action="store_true")
    ap.add_argument("--part", type=lambda x: x.split(","), default=list(PARTS))
    ap.add_argument("--only", type=lambda x: x.split(","), default=[])
    ap.add_argument("--pc")
    ap.add_argument("--helper", action="append", default=[])
    ap.add_argument("--split", default="62,38")
    ap.add_argument("--kv-pc")
    ap.add_argument("--name", default=socket.gethostname().split(".")[0] or "pc")
    a = ap.parse_args(argv)
    if set(a.part) - set(PARTS):
        ap.error("--part is of %s" % ", ".join(PARTS))
    if not re.fullmatch(r"\w[\w.-]*", a.name):
        ap.error("--name is a folder's name")
    return a, extra


def chosen(a, steps):
    unknown = set(a.only) - {s["id"] for s in steps}
    if unknown:
        sys.exit("pc_points: no step %s; --dry-run names them" % ", ".join(sorted(unknown)))
    return [s for s in steps if (s["id"] in a.only if a.only else s["part"] in a.part and (a.long or not s["long"]))]


def plan(todo, found, a, extra):
    minutes = 0
    cut = extra.index("--") if "--" in extra else len(extra)
    values = {"run": extra[:cut], "engine": extra[cut + 1:], "pc": a.pc or "FILES_PC", "port": "PORT", "url": "URL"}
    for s in todo:
        why = lacks(s, found, a)
        minutes += 0 if why else s["minutes"]
        print("%-13s %-7s %s%s" % (s["id"], s["part"], s["what"], "   [long]" if s["long"] else ""))
        for command in s["commands"]:
            env, words, beside = cardtest.expand(command, values)
            shown = ["%s=%s" % x for x in env.items()] + words
            print("      $ %s%s" % (shlex.join(shown), "   (beside the next one)" if beside else ""))
        print("      %s" % ("skipped: " + why if why else "would run, at most %d min" % s["minutes"]))
    print("\n%d steps; those that would run: at most %d min together. Nothing was started." % (len(todo), minutes))


def one(s, state, found, a, save):
    """takes over, skips or runs one step; entry is its line in the report"""
    entry = state["tests"].setdefault(s["id"], {})
    if entry.get("result") == "skipped" or a.only:
        entry.clear()
    if entry.get("result"):
        return print("%-13s %s (done before)" % (s["id"], entry["result"]), flush=True)
    got = None if a.only else cardtest.adopted(s, state["commit"], state["options"])
    why = None if got else lacks(s, found, a)
    if got or why:
        entry.update(zip(("result", "reason"), got or ("skipped", why)), minutes=0)
    else:
        print("%-13s %s (at most %d min)" % (s["id"], s["what"], s["minutes"]), flush=True)
        folder, peak = cardtest.OUT + "/" + s["id"], {}
        if "pcs" in s["needs"]:
            os.makedirs(folder, exist_ok=True)
            shutil.copyfile(cardtest.POOLS, folder + "/pools.json")  # "cluster tune" writes what it finds into its pool file: not into yours
        cut = state["options"].index("--") if "--" in state["options"] else len(state["options"])
        with measure.memory_peak(peak), sampled(folder):
            cardtest.attempt(s, entry, {"run": state["options"][:cut], "engine": state["options"][cut + 1:], "pc": a.pc}, save)
        entry["reason"] = " | ".join(x for x in (entry["reason"], load_said(folder, peak)) if x)
    print("%-13s %-8s %s" % (s["id"], entry["result"], entry["reason"][:200]), flush=True)


def ladder(out, tests):
    """the steps that served: speeds side by side, and whether the answers are those of one card alone. Only steps with a result in this run: the folder
    of one that was skipped or failed now can still hold the figures of an earlier run"""
    files = sorted(glob.glob(glob.escape(out) + "/*/*/serve.json"))
    got = {os.path.basename(os.path.dirname(os.path.dirname(f))): cardtest.read(f) for f in files}
    got = {name: g for name, g in got.items() if g and tests.get(name, {}).get("result") in ("measured", "passed")}
    if not got:
        return []
    base = "ONE" if "ONE" in got else "CL-2"  # the PC without the model has no "ONE"
    alone = {x["question"]: x["whole"] for x in (got.get(base) or {}).get("answers", [])}
    lines = ["", "## Side by side", "", "| Step | writes tok/s | behind the prompt | reads the prompt tok/s | ready after s | answers as %s | together | smallest-largest run |" % base,
             "|---|---:|---:|---:|---:|---|---|---|"]
    for name, g in got.items():
        r = g["results"][0]
        same = [x["whole"] == alone[x["question"]] for x in g["answers"] if x["question"] in alone and x["whole"] is not None]
        lines.append("| %s | %.1f | %s | %s | %.0f | %s | %s | %s |" % (name, r["gen"], "%.1f" % r["filled"] if r.get("filled") else "",
                     "%.0f" % r["long_read"][1] if r.get("long_read") else "", g["ready"], "%d of %d" % (sum(same), len(same)) if same else "", g.get("together") or "", g["spread"]))
    return lines + ["", "The middle of the runs. A difference counts only where the runs of two steps do not overlap. More PCs are only worth recommending where they",
                    "write or read faster than the best card alone (ONE, run on each PC)."]


def report(state, found, out):
    cardtest.report(state, found)
    with open(out + "/REPORT.md") as f:
        text = f.read().split("\n", 1)[1]
    with open(out + "/REPORT.md", "w") as f:
        f.write("# Points of issue #136 measured on this PC\n" + text + fieldtest.mask("\n".join(ladder(out, state["tests"])) + "\n"))


def run_all(todo, steps, a, extra, found, out):
    cardtest.OUT, cardtest.CASES = out, steps
    cardtest.LACKS = re.compile(cardtest.LACKS.pattern + "|no log yet|not here:|not set up yet")
    os.environ.update(BUN_ENGINE_AUTOUPDATE="0", BUN_ENGINE_RELEASES="0", CARGO_NET_OFFLINE="true")  # for what this starts: no update, no download
    os.makedirs(out, exist_ok=True)
    state = cardtest.load(a, extra)

    def save():
        with open(out + "/state.json.new", "w") as f:
            json.dump(state, f, indent=1)
        os.replace(out + "/state.json.new", out + "/state.json")

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        for s in todo:
            one(s, state, found, a, save)
            save()
            report(state, found, out)
    except KeyboardInterrupt:
        save()
        sys.exit("\npc_points: stopped. The same command goes on; so far: %s/REPORT.md" % out)
    print("\nreport  : %s/REPORT.md (on this PC only; look through it before you share it: names of other PCs are in it)" % out)


def main(argv):
    helpers = {"--serve": serve, "--chats": chats}
    if argv[:1] and argv[0] in helpers:
        return helpers[argv[0]](argv[1:])
    if argv == ["--snapshot"]:
        return snapshot()
    a, extra = arguments(argv)
    pcs = (cardtest.read(cardtest.POOLS) or {}).get("pcs") or {}
    a.pc = a.pc or pcs.get("files")
    a.helper = [x for x in a.helper or pcs.get("helpers", []) if x != a.pc]  # --pc may name a helper of the pool file
    if any(x and str(x).startswith("-") for x in (a.pc, a.kv_pc, *a.helper)):  # ssh would read it as an option; the pool file's names too
        sys.exit("pc_points: a PC is [USER@]PC")
    out = os.path.abspath(os.environ.get("PC_POINTS_DIR") or ROOT + "/runs/pc-points/" + a.name)
    steps = all_steps(a, out, pcs)
    todo, found = chosen(a, steps), cardtest.cards()
    if a.dry_run:
        return plan(todo, found, a, extra)
    busy = fieldtest.running()
    if busy:
        sys.exit("pc_points: %s runs and holds the card. First: bin/bun-engine stop" % " and ".join(busy))
    run_all(todo, steps, a, extra, found, out)


if __name__ == "__main__":
    main(sys.argv[1:])

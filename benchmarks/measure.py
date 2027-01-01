#!/usr/bin/env python3
"""bin/bun-engine measure muse|qwen|rusting [--lookup DIR] [--only TEXT] [--fill N] [--ctx N] [--list] [-- options for every start]

The measuring steps in one go. Starts the model once per setting, measures it (bench_tps.py), stops it, and writes
runs/measure/muse.md, qwen.md or rusting.md (send this back) with the .json beside it. Nothing is downloaded: a setting whose files are missing is left
out, and the report names the download. Close other programs that use the card first; every setting loads the model again.
muse   the ternary hybrid at 16K, 64K, 128K, 256K and 256K with --kv-host (from 64K on also behind a long prompt), and three sample answers;
       with the files of "download muse-fast" and "download muse-iq3" also those, at 16K. After "strata setup --muse" also Muse on Strata
       at 16K, with the same three questions, to compare
qwen   Strata, after "strata setup" (with runs/strata/start-tuned.sh of "strata tune" if it is there), also behind a long prompt, and
       the window in 4 bits (--kv q4_0), all experts copied into RAM (--ram all) and 2 requests at once; after "strata build" also with
       our own build of the engine, to compare; after "build" and "download UD-IQ3_XXS" also llama.cpp on the same model, with and
       without tandem.cpp's changes, and after "rusting build" RustingStrata. The last row runs Strata with its own clocks on: where the time goes.
       The fastest engine is noted for "bun-engine start qwen" (scripts/launchers/engine_choice.py)
       The report has the most RAM and swap in use during each setting. One card alone: -- --main N --helpers none
       (N as nvidia-smi counts); MEASURE_DIR=FOLDER keeps one report per card
rusting  RustingStrata on one card, after "rusting build": the settings of "rusting tune" if it has run, plain, the 4-bit KV cache, MTP drafts, context drafts, --fast, --fast
       --bridge (DraftBridge), 4 MTP drafts without and with --specfit; the same questions in every setting, and whether the answers
       are the same word for word; also what was read from the disks and swapped in. Window --ctx (the one that was tuned, else 16384; from 65536 on also
       behind a long prompt). Options of "rusting run" go behind --, engine options behind a second --: -- --main 1 -- --threads 6
--lookup DIR   also with drafts from the files of this folder (qwen: first "strata build")
--only TEXT    only the settings whose name contains TEXT; =NAME: only the one with exactly this name
--fill N       tokens of the long prompt (muse 30000, qwen 200000, rusting 8000, also with --ctx); 0: without it
--list         show the settings and what each needs, start nothing
"""
import argparse
import contextlib
import glob
import io
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import urllib.request

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/scripts"]
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import rusting  # noqa: E402
import rusting_tune  # noqa: E402
from bench_tps import TASKS, crowd, environment, summary  # noqa: E402
from strata import MUSE_FILES  # noqa: E402
import engine_choice  # noqa: E402
from tune import free_port, run_once  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.pop("RUSTING_SHELF", None)  # reading is what is measured, so nothing may come from the SSD
OUT = os.environ.get("MEASURE_DIR") or ROOT + "/runs/measure"
LAUNCH = shlex.split(os.environ.get("MEASURE_LAUNCH", "")) or [ROOT + "/bin/bun-engine"]  # the tests replace it
MODELS = os.environ.get("MEASURE_MODELS") or ROOT + "/models/muse-glimmer-1.5"  # the tests replace it
HYBRID = MODELS + "/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-hybrid-TQ1_0.gguf"
FAST = MODELS + "/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
DRAFT = MODELS + "/DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf"
IQ3 = MODELS + "/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"
STRATA_ROWS = {"GSQ-RCO-IQ3_XXS": "3-bit in Strata", "INT4-Q4_K": "Q4_K in Strata"}  # Strata's name of a file: the setting
TUNED = os.environ.get("STRATA_DIR") or ROOT + "/runs/strata"
# variables that would silently change what a setting means
UNSET = ("MUSE_MODEL", "MUSE_DRAFT", "MUSE_DFLASH", "DFLASH_N", "DFLASH_MODEL",
         "STRATA_DRAFTBRIDGE", "STRATA_SPECFIT", "STRATA_SNAP_DRAFTS")
QUESTIONS = ("Write a Python function that merges overlapping intervals, with two tests.",
             "Erkläre in fünf Sätzen, warum der Himmel blau ist.",
             "A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.")
# drafting from the context only shows on text that comes back, so RustingStrata gets such a question as well
EDIT = ("Repeat this function, renaming total to grand_total and adding type hints:\n\n"
        "def total(items):\n    result = 0\n    for item in items:\n        result += item.price * item.count\n    return result\n")


RUSTING_FILL = 8000  # the long prompt of "measure rusting" in a window that holds one: the same however the window was named, or reports do not compare
SMALL_WINDOW = "strata, window in 4 bits"
PHASES = "strata, where the time goes"
CLOCKS = {"STRATA_DECODE_TIMING": "1", "STRATA_VERIFY_PROFILE": "1", "STRATA_PREFILL_TIMING": "1", "STRATA_INSTANCE": "phases"}
PHASE_LINES = ("strata prefill timing", "strata decode timing", "strata decode GPU stages", "prompt eval time", " eval time =", "draft acceptance")
QWEN = (os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth") + "/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-0000%d-of-00002.gguf"
LLAMA = (os.environ.get("Q4_BIN") or ROOT + "/runs/llama.cpp/build/bin") + "/llama-server"
MEMINFO = os.environ.get("MEASURE_MEMINFO") or "/proc/meminfo"  # the tests replace it
DISKSTATS = os.environ.get("MEASURE_DISKSTATS") or "/proc/diskstats"  # the tests replace it
VMSTAT = os.environ.get("MEASURE_VMSTAT") or "/proc/vmstat"  # the tests replace it


def disk_use():
    """(GiB read from the disks, GiB swapped in) since the PC started; None where the system does not tell"""
    try:
        with open(DISKSTATS) as f:  # whole disks only, or their partitions count twice
            rows = [x.split() for x in f]
        sectors = sum(int(r[5]) for r in rows if len(r) > 5 and re.fullmatch(r"(s|v|xv)d[a-z]+|nvme\d+n\d+|mmcblk\d+", r[2]))
        with open(VMSTAT) as f:
            pages = int(re.search(r"^pswpin (\d+)", f.read(), re.M)[1])
        return sectors * 512 / 2**30, pages * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (OSError, ValueError, TypeError):
        return None


def in_use():
    """(RAM in use without the file cache, swap in use) in GiB; None where the system does not tell"""
    try:
        with open(MEMINFO) as f:
            v = {k: int(n) for k, n in re.findall(r"^(\w+):\s+(\d+)", f.read(), re.M)}
        return (v["MemTotal"] - v["MemAvailable"]) / 2**20, (v["SwapTotal"] - v["SwapFree"]) / 2**20
    except (OSError, KeyError):
        return None


def disk_read():
    """GiB read from the disks since the PC started; None where the system does not tell"""
    try:
        with open("/proc/vmstat") as f:
            return next(int(x.split()[1]) for x in f if x.startswith("pgpgin ")) / 2**20
    except (OSError, StopIteration):
        return None


@contextlib.contextmanager
def memory_peak(got):
    """puts into `got` what was in use before the block ("before") and the most while it ran ("ram", "swap"), looked at every second"""
    first, stop, disk = in_use(), threading.Event(), disk_read()

    def watch():
        while True:
            now = in_use()
            if now:
                got["ram"], got["swap"] = max(got.get("ram", 0), now[0]), max(got.get("swap", 0), now[1])
            if stop.wait(1):
                return

    if first:
        got["before"] = first
    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        if disk is not None:
            got["disk"] = disk_read() - disk


def say(*a):
    print(*a, flush=True)


def muse_settings(lookup):
    """(name, command, variables, fill, files with the download that brings them, users)"""
    hybrid = {HYBRID: "muse"}
    fast = {FAST: "muse-fast", DRAFT: "muse-fast"}

    def s(name, args, files, fill=0, **env):
        return (name, ["muse", *args], env, fill, files, 0)

    out = [s("hybrid 16K", ["--ctx", "16384"], hybrid)]
    out += [s("hybrid %dK" % (ctx // 1024), ["--ctx", str(ctx)], hybrid, 30000) for ctx in (65536, 131072, 262144)]
    out += [s("hybrid 256K, cache in RAM", ["--ctx", "262144", "--kv-host"], hybrid, 30000)]
    if lookup:
        out += [s("hybrid 16K, lookup", ["--ctx", "16384", "--lookup", lookup], hybrid)]
    out += [s("3-bit fast", ["--fast", "--ctx", "16384"], fast),
            s("3-bit fast, no draft model", ["--ctx", "16384"], {FAST: "muse-fast"}, MUSE_MODEL=FAST),
            s("3-bit fast, DFLASH_N=2", ["--fast", "--ctx", "16384"], fast, DFLASH_N="2"),
            s("3-bit fast, DFLASH_N=8", ["--fast", "--ctx", "16384"], fast, DFLASH_N="8"),
            s("3-bit fast, draft-alpha 2.2", ["--fast", "--draft-alpha", "2.2", "--ctx", "16384"], fast),
            s("IQ3_XXS", ["--ctx", "16384"], {IQ3: "muse-iq3"}, MUSE_MODEL=IQ3),
            s("IQ3_XXS, no n-gram drafts", ["--ctx", "16384", "--no-ngram"], {IQ3: "muse-iq3"}, MUSE_MODEL=IQ3)]
    for file, (build, download) in MUSE_FILES.items():  # only what "strata setup --muse" has set up
        if os.path.isfile(TUNED + "/src/terminal/strata-glimmer-%s.json" % build.lower()):
            path = MODELS + "/" + file
            out.append(s(STRATA_ROWS[build], ["--strata", "--ctx", "16384"], {path: download.split()[-1]}, MUSE_MODEL=path))
    return out


def qwen_settings(lookup):
    out = [("strata", [], {}, 200000, {}, 0)]
    if os.path.isfile(TUNED + "/own/build/strata"):
        out.append(("strata, our build", ["--own"], {}, 200000, {}, 0))
    if lookup:
        out.append(("strata, lookup", ["--lookup", lookup], {}, 0, {}, 0))
    out.append((SMALL_WINDOW, ["--kv", "q4_0"], {}, 200000, {}, 0))
    out.append(("strata, experts copied into RAM", ["--ram", "all"], {}, 0, {}, 0))
    out.append(("strata, 2 at once", ["--parallel", "2"], {}, 0, {}, 2))
    files = {QWEN % 1: "UD-IQ3_XXS", QWEN % 2: "UD-IQ3_XXS"}
    if os.path.isfile(LLAMA) or os.environ.get("MEASURE_LAUNCH"):
        for name in ("llama.cpp", "llama.cpp, tandem"):
            _, words, env = engine_choice.ENGINES["qwen"][name]
            out.append((name, words, env, 200000, files, 0))
    if os.path.isfile(rusting.BIN) or os.environ.get("MEASURE_LAUNCH"):  # after "rusting build"
        _, words, env = engine_choice.ENGINES["qwen"]["rustingstrata"]
        out.append(("rustingstrata", words, env, 200000, {rusting.model(): "UD-IQ3_XXS"}, 0))
    out.append((PHASES, [], CLOCKS, 0, {}, 0))
    return out


def rusting_tuned():
    """the options of "rusting tune", as "start" takes them: not when some of them stand behind "--" """
    tuned = rusting_tune.tuned_options()
    return [] if "--" in tuned else tuned


def rusting_window():
    """without --ctx: the window that "rusting tune" tuned for. Its settings put a long window into the RAM; in a window of 16384 tokens, which stays on
    the card, they look slower than they are (issue #45: 35.4 against 40.2 tok/s). 16384 if nothing is tuned"""
    tuned = rusting_tuned()
    return 0 if not tuned else int(tuned[tuned.index("--ctx") + 1]) if "--ctx" in tuned else 262144


def rusting_settings(ctx):
    files = {rusting.model(): "UD-IQ3_XXS"}
    fill = RUSTING_FILL if ctx >= 65536 else 0

    def s(name, *args, engine=()):
        return (name, ["--ctx", str(ctx), *args, *(("--", *engine) if engine else ())], {}, fill, files, 0)

    tuned = rusting_tuned()
    return ([("tuned", [*tuned, "--ctx", str(ctx)], {}, fill, files, 0)] if tuned else []) + [
            s("plain", "--mtp", "0"),
            s("kv q4", "--mtp", "0", engine=("--kv", "q4")),
            s("mtp 1", "--mtp", "1"),
            s("context drafts", "--mtp", "0", engine=("--spec-type", "ngram-mod")),
            s("fast", "--fast"),
            s("fast, bridge", "--fast", "--bridge"),
            s("mtp 4", "--mtp", "4"),
            s("mtp 4, specfit", "--mtp", "4", "--specfit"),
            s("mtp 3 while sure", "--draft-min-p", "0.5")]


def command(what, args, extra, port=()):
    if what == "rusting":  # run options, then behind "--" the engine's
        a = args.index("--") if "--" in args else len(args)
        e = extra.index("--") if "--" in extra else len(extra)
        engine = args[a + 1:] + extra[e + 1:]
        return LAUNCH + ["rusting", "run", *args[:a], *port, *extra[:e], *(["--", *engine] if engine else [])]
    if what == "qwen" and args[:1] == ["rusting"]:  # the third engine beside Strata, on the same card
        return LAUNCH + args + rusting_tuned() + list(port) + engine_choice.for_rusting(extra)
    args = args + list(port)
    if what == "qwen" and args[:1] == ["cluster"]:
        return LAUNCH + args + engine_choice.for_llama(extra)[0]
    if what == "qwen":
        tuned = TUNED + "/start-tuned.sh"
        start = ["bash", tuned] if os.path.isfile(tuned) and not os.environ.get("MEASURE_LAUNCH") else [*LAUNCH, "strata", "run"]
        return start + args + extra
    return LAUNCH + args + extra


def plan_lines(log):
    """what the planner said about memory"""
    try:
        with open(log, errors="replace") as f:
            return [x.rstrip() for x in f if x.startswith(("plan    :", "VRAM    :", "CPU     :", "kv      :", "draft   :", "note    :"))]
    except OSError:
        return []


def rusting_lines(log):
    """what the engine said about its settings and its memory"""
    words = ("settings:", "expert slots", "vram:", "--mtp:", "draftbridge", "specfit")
    try:
        with open(log, errors="replace") as f:
            return [x.rstrip() for x in f if any(w in x.lower() for w in words) or x.startswith(("card    :", "env     :"))]
    except OSError:
        return []


def phase_lines(log, instance):
    """what the engines say about their own time: the last line of each kind, from the server's output and Strata's own log"""
    found, own = {}, glob.glob("%s/**/*-%s.log" % (TUNED, instance), recursive=True) if instance else []
    for file in [log, *own]:
        try:
            with open(file, errors="replace") as f:
                for line in f:
                    kind = next((k for k in PHASE_LINES if k in line), None)
                    if kind:
                        found[kind] = line.strip()[-1500:]
        except OSError:
            pass
    return list(found.values())


def answers(url, questions=QUESTIONS):
    out = []
    for q in questions:
        body = {"messages": [{"role": "user", "content": q}], "max_tokens": 1200, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"}}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            m = json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]
            text = m.get("content") or "(no answer within 1200 tokens)"
            whole = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
        except (OSError, ValueError, LookupError) as e:
            text, whole = "(failed: %s)" % e, None
        out.append({"question": q, "answer": text, "whole": whole})
    return out


def measure(what, setting, extra, ask_questions, more_questions=()):
    name, args, env, fill, _, users = setting
    log = "%s/%s-%s.log" % (OUT, what, "".join(c if c.isalnum() else "-" for c in name).strip("-"))
    port, runs = free_port(), []
    full = {k: v for k, v in os.environ.items() if k not in UNSET} | env | (engine_choice.for_llama(extra)[1] if args[:1] == ["cluster"] else {})
    if "CUDA_VISIBLE_DEVICES" in full:
        full.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # so that the number is the one of nvidia-smi

    disk = []

    def more(url):
        got = {}
        now = disk_use()
        if disk and disk[0] and now:
            got["read"], got["swapped"] = now[0] - disk[0][0], now[1] - disk[0][1]
        if users:
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                crowd(url, users)
            got["together"] = text.getvalue().strip().splitlines()[-1]
        if ask_questions:
            got["answers"] = answers(url, (QUESTIONS + (EDIT,) if what == "rusting" else QUESTIONS) + tuple(more_questions))
        return got

    memory = {}
    with memory_peak(memory):
        r = run_once(command(what, args, extra, ["--port", str(port)]), full, log, port, 512, fill, runs=runs, then=more,
                     ready=lambda: disk.append(disk_use()))
    rates = [x["draft_acceptance"] for x in summary(runs) if x["draft_acceptance"] is not None]
    tasks = {x["text"]: x["median"] for x in summary(runs) if x["phase"] == "alone" and x["text"] in TASKS}
    lines = rusting_lines if what == "rusting" or args[:1] == ["rusting"] else plan_lines
    return dict(r, **memory, name=name, fill=fill, plan=lines(log), tasks=tasks, phases=phase_lines(log, env.get("STRATA_INSTANCE")),
                log=os.path.relpath(log, ROOT), accepted=sum(rates) / len(rates) if rates else None,
                command=shlex.join([k + "=" + v for k, v in env.items()] + command(what, args, extra)))


def free_memory():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def long_read(r):
    """tok/s at which the long prompt was read, with its length"""
    return "%.0f (%.1fK)" % (r["long_read"][1], r["long_read"][0] / 1000) if r.get("long_read") else ""


def same_answers(result, results):
    """how many answers are word for word those of the setting without drafting that has the same KV cache"""
    q4 = "--fast" in result["command"] or "--kv q4" in result["command"]
    base = next((r for r in results if r["name"] == ("kv q4" if q4 else "plain")), None)
    if base is result:
        return "(to compare with)"
    if not base or not base.get("answers") or not result.get("answers"):
        return ""
    pairs = list(zip(result["answers"], base["answers"]))
    same = sum(a["whole"] is not None and a["whole"] == b["whole"] for a, b in pairs)
    return "%d of %d as %s" % (same, len(pairs), base["name"])


def rusting_table(results):
    lines = ["| Setting | tok/s | reading tok/s | story | code | edit | reading a long prompt | behind a long prompt | drafts accepted | GiB read from disks | GiB swapped in | same answers |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in results:
        if "error" in r:
            lines.append("| %s | failed: %s | | | | | | | | | | |" % (r["name"], r["error"].replace("|", "/")))
            continue
        lines.append("| %s | %.1f | %.0f | %s | %s | %s | %s | %s | %s | %s |" % (
            r["name"], r["gen"], r["prompt"], " | ".join("%.1f" % r["tasks"][t] if t in r["tasks"] else "" for t in TASKS), long_read(r),
            "%.1f (%dK)" % (r["filled"], r["fill"] // 1000) if "filled" in r else "",
            "%.0f %%" % (100 * r["accepted"]) if r["accepted"] is not None else "",
            "%.1f" % r["read"] if "read" in r else "", "%.1f" % r["swapped"] if "swapped" in r else "", same_answers(r, results)))
    done = [r for r in results if "gen" in r]
    tuned = next((r for r in done if r["name"] == "tuned"), None)
    windows = sorted({r["command"].split("--ctx ")[1].split()[0] for r in done if "--ctx " in r["command"]}, key=int)
    lines += [""] + (["Window: %s tokens. Another window has other fastest settings." % ", ".join(windows)] if windows else [])
    ahead = max((r for r in done if tuned and not any(x in r["command"] for x in ("--fast", "--kv q4"))), key=lambda r: r["gen"], default=None)
    if ahead and ahead["gen"] > 1.08 * tuned["gen"]:  # the same setting twice differs by 6 to 8 % (issue #45)
        lines += ["**%s wrote %.0f %% more than the tuned settings in this window.** Their command is below. If a second run says the same, use it instead of start-tuned.sh." % (
            ahead["name"], 100 * (ahead["gen"] / tuned["gen"] - 1))]
    lines += ["", "tok/s is the mean of a story, a program and an edit, 512 tokens each. Drafts do not change the model, so with temperature 0",
              "the answers should match; where they do not, read them below (a near tie can be decided the other way, and the 4-bit KV",
              "cache is not the same arithmetic as the full one). Much read from disks or swapped in: the PC's memory is what holds it back.",
              "\"reading a long prompt\": tok/s and the tokens that were read. The first setting also fills the file cache. Values of \"rusting tune\", if it has run, hold in every setting."]
    return lines


def report(what, env, memory, results, skipped):
    lines = ["# Measured: %s" % what, "",
             "- time: %s, commit %s%s" % (env["time"], (env["commit"] or "?")[:9], ", with local changes" if env["modified"] else ""),
             "- cards before the start: %s" % ("; ".join(memory) or "nvidia-smi not found"), ""]
    if what != "rusting":
        lines += ["| Setting | tok/s | reading tok/s | reading a long prompt | behind a long prompt | drafts accepted | layers on the CPU |",
                  "|---|---:|---:|---:|---:|---:|---|"]
    for r in results if what != "rusting" else []:
        cpu = next((x.split(":", 1)[1].strip().replace("feed-forward weights of ", "") for x in r["plan"] if x.startswith("CPU     :")), "")
        if "error" in r:
            lines.append("| %s | failed: %s | | | | | %s |" % (r["name"], r["error"].replace("|", "/"), cpu))
        else:
            lines.append("| %s | %.1f | %.0f | %s | %s | %s | %s |" % (
                r["name"], r["gen"], r["prompt"], long_read(r), "%.1f (%dK)" % (r["filled"], r["fill"] // 1000) if "filled" in r else "",
                "%.0f %%" % (100 * r["accepted"]) if r["accepted"] is not None else "", cpu))
    if what == "rusting":
        lines += rusting_table(results)
    else:
        lines += ["", "tok/s is the mean of a story, a program and an edit, 512 tokens each. \"reading a long prompt\": tok/s and the tokens that were read."]
    if any("ram" in r for r in results):
        lines += ["", "Most in use on this PC during each setting, in GiB (RAM without the file cache; in brackets: before the start):", ""]
        lines += ["- %s: RAM %.1f (%.1f), swap %.1f (%.1f)" % (r["name"], r["ram"], r["before"][0], r["swap"], r["before"][1]) for r in results if "ram" in r]
    if any("load" in r for r in results):
        lines += ["", "Time until the server answers, and what was read from the disks from the start to the end of each setting:", ""]
        lines += ["- %s: %.0f s%s" % (r["name"], r["load"], ", %.1f GiB" % r["disk"] if "disk" in r else "") for r in results if "load" in r]
    if any(r.get("phases") for r in results):
        lines += ["", "## Where the time goes", "", "What the engines say themselves, the last request of each setting. \"%s\" is slowed down by its clocks." % PHASES]
        for r in results:
            if r.get("phases"):
                lines += ["", "%s:" % r["name"], "", "~~~~", *r["phases"], "~~~~"]
    for r in results:
        if r.get("together"):
            lines += ["", "%s: %s" % (r["name"], r["together"])]
    if skipped:
        lines += ["", "Left out (file missing):", ""] + ["- %s: `bin/bun-engine download %s`" % (n, ", ".join(sorted(set(d)))) for n, d in skipped]
    for r in results:
        if r.get("answers"):
            lines += ["", "## Answers (%s)" % r["name"]]
            for a in r["answers"]:
                lines += ["", "**%s**" % a["question"], "", "~~~~", a["answer"], "~~~~"]
    lines += ["", "## Commands and memory plans"]
    for r in results:
        lines += ["", "### %s" % r["name"], "", "`%s`" % r["command"], "", "~~~~", *(r["plan"] or ["(no plan printed; see %s)" % r["log"]]), "~~~~"]
    return "\n".join(lines) + "\n"


def main(argv):
    extra = []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("muse", "qwen", "rusting"))
    ap.add_argument("--lookup", metavar="DIR")
    ap.add_argument("--only", metavar="TEXT", default="")
    ap.add_argument("--fill", type=int, metavar="N")
    ap.add_argument("--ctx", type=int, metavar="N", help="rusting: the window in tokens (16384)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.lookup:
        a.lookup = os.path.abspath(a.lookup)
        if not os.path.isdir(a.lookup):
            ap.error("no such folder: " + a.lookup)
    if a.ctx is not None and a.what != "rusting":
        ap.error("--ctx is for rusting")
    if a.what == "rusting":
        settings = rusting_settings(a.ctx or rusting_window() or 16384)
    else:
        settings = (muse_settings if a.what == "muse" else qwen_settings)(a.lookup)
    only = a.only.lower()
    settings = [s for s in settings if (s[0].lower() == only[1:] if only.startswith("=") else only in s[0].lower())]
    if a.fill is not None:
        settings = [(n, args, env, a.fill if fill or a.what == "rusting" else 0, files, users) for n, args, env, fill, files, users in settings]
    ready, skipped = [], []
    for s in settings:
        missing = [d for f, d in s[4].items() if not os.path.isfile(f)]
        (skipped.append((s[0], missing)) if missing else ready.append(s))
    if a.list:
        for s in settings:
            missing = sorted({d for f, d in s[4].items() if not os.path.isfile(f)})
            say("%-30s %s" % (s[0], "needs: download " + ", ".join(missing) if missing else "ready"))
        return
    if not ready:
        sys.exit("measure: nothing to do: " + ("; ".join("%s needs download %s" % (n, ", ".join(sorted(set(d)))) for n, d in skipped) or "no setting has that name"))
    os.makedirs(OUT, exist_ok=True)
    env, memory, results = environment([]), free_memory(), []
    path = "%s/%s" % (OUT, a.what)
    for old in (path + ".md", path + ".json"):  # a run that is stopped early must not leave the report of the one before
        if os.path.isfile(old):
            os.remove(old)
    for i, s in enumerate(ready):
        say("%d/%d %s ..." % (i + 1, len(ready), s[0]))
        # answers beside the first ones; RustingStrata: in every setting, to compare
        r = measure(a.what, s, extra, a.what == "rusting" or i == 0 or s[0] == SMALL_WINDOW or s[0] in STRATA_ROWS.values())
        results.append(r)
        say("      " + ("failed: %s (%s)" % (r["error"], r["log"]) if "error" in r else "%.1f tok/s" % r["gen"]))
        with open(path + ".json", "w") as f:  # after every setting, so that a stop loses nothing
            json.dump(dict(env, memory=memory, results=results, skipped=skipped), f, indent=1, ensure_ascii=False)
        with open(path + ".md", "w") as f:
            f.write(report(a.what, env, memory, results, skipped))
    say("report: %s.md (send this back)" % os.path.relpath(path, ROOT))
    key = "qwen" if a.what == "qwen" else "muse --fast"
    choice = engine_choice.keep(key, results, memory, extra, env["time"])
    if choice:
        say("fastest: %s; \"bin/bun-engine start %s\" uses it from now on (--engine NAME takes another one)" % (choice["setting"], key))
    if all("error" in r for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])

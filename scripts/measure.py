#!/usr/bin/env python3
"""bin/bun-engine measure muse|qwen [--lookup DIR] [--only TEXT] [--fill N] [--list] [-- options for every start]

The measuring steps of the plan in README.md in one go. Starts the model once per setting, measures it (bench_tps.py), stops it, and writes
runs/measure/muse.md or qwen.md (send this back) with the .json beside it. Nothing is downloaded: a setting whose files are missing is left
out, and the report names the download. Close other programs that use the card first; every setting loads the model again.
muse   the ternary hybrid at 16K, 64K, 128K, 256K and 256K with --kv-host (from 64K on also behind a long prompt), and three sample answers;
       with the files of "download muse-fast" and "download muse-iq3" also those, at 16K. After "strata setup --muse" also Muse on Strata
       at 16K, with the same three questions, to compare
qwen   Strata, after "strata setup" (with runs/strata/start-tuned.sh of "strata tune" if it is there), also behind a long prompt, and
       the window in 4 bits (--kv q4_0), all experts copied into RAM (--ram all) and 2 requests at once; after "strata build" also with
       our own build of the engine, to compare; after "build" and "download UD-IQ3_XXS" also llama.cpp on the same model, with and
       without tandem.cpp's changes. The last row runs Strata with its own clocks on: where the time goes.
       The fastest engine is noted for "bun-engine start qwen" (scripts/engine_choice.py)
       The report has the most RAM and swap in use during each setting. One card alone: -- --main N --helpers none
       (N as nvidia-smi counts); MEASURE_DIR=FOLDER keeps one report per card
--lookup DIR   also with drafts from the files of this folder (qwen: first "strata build")
--only TEXT    only the settings whose name contains TEXT
--fill N       tokens of the long prompt (muse 30000, qwen 200000); 0: without it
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_tps import crowd, environment, summary  # noqa: E402
from strata import MUSE_FILES  # noqa: E402
import engine_choice  # noqa: E402
from tune import free_port, run_once  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
UNSET = ("MUSE_MODEL", "MUSE_DRAFT", "MUSE_DFLASH", "DFLASH_N", "DFLASH_MODEL")
QUESTIONS = ("Write a Python function that merges overlapping intervals, with two tests.",
             "Erkläre in fünf Sätzen, warum der Himmel blau ist.",
             "A train leaves at 9:40 and needs 2 hours 35 minutes. When does it arrive? Answer with the time and one line of reasoning.")


SMALL_WINDOW = "strata, window in 4 bits"
PHASES = "strata, where the time goes"
CLOCKS = {"STRATA_DECODE_TIMING": "1", "STRATA_VERIFY_PROFILE": "1", "STRATA_PREFILL_TIMING": "1", "STRATA_INSTANCE": "phases"}
PHASE_LINES = ("strata prefill timing", "strata decode timing", "strata decode GPU stages", "prompt eval time", " eval time =", "draft acceptance")
QWEN = (os.environ.get("Q4_MODELS") or ROOT + "/third_party/bantam/models/unsloth") + "/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-0000%d-of-00002.gguf"
LLAMA = (os.environ.get("Q4_BIN") or ROOT + "/runs/llama.cpp/build/bin") + "/llama-server"
MEMINFO = os.environ.get("MEASURE_MEMINFO") or "/proc/meminfo"  # the tests replace it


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
    out.append((PHASES, [], CLOCKS, 0, {}, 0))
    return out


def command(what, args, extra):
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


def answers(url):
    out = []
    for q in QUESTIONS:
        body = {"messages": [{"role": "user", "content": q}], "max_tokens": 1200, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"}}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            m = json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]
            text = m.get("content") or "(no answer within 1200 tokens)"
        except (OSError, ValueError, LookupError) as e:
            text = "(failed: %s)" % e
        out.append({"question": q, "answer": text})
    return out


def measure(what, setting, extra, ask_questions):
    name, args, env, fill, _, users = setting
    log = "%s/%s-%s.log" % (OUT, what, "".join(c if c.isalnum() else "-" for c in name).strip("-"))
    port, runs = free_port(), []
    full = {k: v for k, v in os.environ.items() if k not in UNSET} | env | (engine_choice.for_llama(extra)[1] if args[:1] == ["cluster"] else {})
    if "CUDA_VISIBLE_DEVICES" in full:
        full.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # so that the number is the one of nvidia-smi

    def more(url):
        got = {}
        if users:
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                crowd(url, users)
            got["together"] = text.getvalue().strip().splitlines()[-1]
        if ask_questions:
            got["answers"] = answers(url)
        return got

    memory = {}
    with memory_peak(memory):
        r = run_once(command(what, args + ["--port", str(port)], extra), full, log, port, 512, fill, runs=runs, then=more)
    rates = [x["draft_acceptance"] for x in summary(runs) if x["draft_acceptance"] is not None]
    return dict(r, **memory, name=name, fill=fill, plan=plan_lines(log), phases=phase_lines(log, env.get("STRATA_INSTANCE")), log=os.path.relpath(log, ROOT), accepted=sum(rates) / len(rates) if rates else None,
                command=shlex.join([k + "=" + v for k, v in env.items()] + command(what, args, extra)))


def free_memory():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def report(what, env, memory, results, skipped):
    lines = ["# Measured: %s" % what, "",
             "- time: %s, commit %s%s" % (env["time"], (env["commit"] or "?")[:9], ", with local changes" if env["modified"] else ""),
             "- cards before the start: %s" % ("; ".join(memory) or "nvidia-smi not found"), "",
             "| Setting | tok/s | reading tok/s | behind a long prompt | drafts accepted | layers on the CPU |",
             "|---|---:|---:|---:|---:|---|"]
    for r in results:
        cpu = next((x.split(":", 1)[1].strip().replace("feed-forward weights of ", "") for x in r["plan"] if x.startswith("CPU     :")), "")
        if "error" in r:
            lines.append("| %s | failed: %s | | | | %s |" % (r["name"], r["error"].replace("|", "/"), cpu))
        else:
            lines.append("| %s | %.1f | %.0f | %s | %s | %s |" % (
                r["name"], r["gen"], r["prompt"], "%.1f (%dK)" % (r["filled"], r["fill"] // 1000) if "filled" in r else "",
                "%.0f %%" % (100 * r["accepted"]) if r["accepted"] is not None else "", cpu))
    lines += ["", "tok/s is the mean of a story, a program and an edit, 512 tokens each."]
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
    ap.add_argument("what", choices=("muse", "qwen"))
    ap.add_argument("--lookup", metavar="DIR")
    ap.add_argument("--only", metavar="TEXT", default="")
    ap.add_argument("--fill", type=int, metavar="N")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.lookup:
        a.lookup = os.path.abspath(a.lookup)
        if not os.path.isdir(a.lookup):
            ap.error("no such folder: " + a.lookup)
    settings = (muse_settings if a.what == "muse" else qwen_settings)(a.lookup)
    settings = [s for s in settings if a.only.lower() in s[0].lower()]
    if a.fill is not None:
        settings = [(n, args, env, a.fill if fill else 0, files, users) for n, args, env, fill, files, users in settings]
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
        r = measure(a.what, s, extra, i == 0 or s[0] == SMALL_WINDOW or s[0] in STRATA_ROWS.values())  # answers beside the first ones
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

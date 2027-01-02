#!/usr/bin/env python3
"""bin/bun-engine fieldtest [--short] [--list] [--fresh] [-- options of "rusting run", such as --main 1]

The measurements that this project misses most, on your card, with one command: about two hours for one RTX 2060 or GTX 1660, most of it tuning.
"rusting tune" makes the same report at its end.
Writes one file, runs/fieldtest/REPORT.md: send this back. Nothing is sent or downloaded, and no setting of the system is changed. "rusting tune" writes
its best settings, which "start qwen" then uses. The model (bin/bun-engine download UD-IQ3_XXS) has to be there.

--short   without tuning and what follows it: about half an hour
--list    the steps and whether they are done; starts nothing
--fresh   from the start. Otherwise the same command goes on where a stopped one was (Ctrl-C loses the step that runs), and tries again what failed.
          After an update of the repository it starts over by itself, because old and new figures do not belong in one report

Needs the card for itself: stop your servers first, and close games and other programs. Addresses, the user's and the PC's name are masked in the report;
look through it before you send it, it holds the logs' last lines and sample answers.
"""
import argparse
import getpass
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("FIELDTEST_DIR") or ROOT + "/runs/fieldtest"
TOOL = shlex.split(os.environ.get("FIELDTEST_LAUNCH", "")) or [ROOT + "/bin/bun-engine"]  # the tests replace it
WINDOW, FILL = "262144", "22500"  # the project's window; the prompt of the figures so far (issues #23, #39, #45)
KEEP = 80  # lines of a step's output in the report
sys.path[:0] = [ROOT + "/scripts"]
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
from cli_base import ON_GPU  # noqa: E402  the servers that hold the card
from code_commit import code_commit  # noqa: E402  documents alone start nothing over
from tune import free_port  # noqa: E402


def steps(extra):
    """[{name, what it answers, minutes, commands, with --short?, folder of its report, always: run whatever happened before}]"""
    window, extra = ("--ctx", WINDOW), list(extra)
    if "--ctx" in extra[:-1]:
        i = extra.index("--ctx")
        window = tuple(extra[i:i + 2])
        del extra[i:i + 2]
    behind = ["--"] + extra if extra else []
    port = ("--port", str(free_port()))  # not the standard one: there the front door would take this server for yours
    measure = lambda what, only, *more: ["measure", what, *more, "--only", only, "--fill", FILL]
    return [
        dict(name="pc", what="what this PC is and what holds it down", minutes=1, commands=[["hardware"]], optional=True),
        dict(name="day", what="where a day of your server went, from its log", minutes=1, commands=[["logs", "qwen", "--day"], ["logs", "rusting", "--day"]], optional=True, any=True),
        dict(name="build", what="the engine with today's patches", minutes=7, commands=[["rusting", "build"]]),
        dict(name="usual", what="RustingStrata as it starts by itself, behind a new prompt", minutes=10, commands=[measure("rusting", "=mtp 1", *window) + behind], report="rusting"),
        dict(name="strata", what="Strata on the same prompt (only if it is set up)", minutes=10, commands=[measure("qwen", "=strata")], report="qwen", optional=True),
        dict(name="shelf", what="does a chat come back from the SSD after a restart, and how fast?", minutes=12, commands=[["featuretest", "--only", "shelf"]], optional=True),
        dict(name="embed", what="the downloaded embedding models: do their servers start, how fast, how many hits?", minutes=3, commands=[["embeddings", "bench"]], optional=True),
        dict(name="load", what="how busy card, CPU and SSD are; is the SSD read during a prompt?", minutes=8,
             commands=[["start", "rusting", *port, *window, *extra], ["rusting", "load", *port, "--fill", "30000"]], after=["stop", "rusting"]),
        dict(name="nocpu", what="the same prompt without the CPU's help: does it pay off?", minutes=10, commands=[measure("rusting", "=mtp 1", *window) + ["--"] + extra + ["--no-prefill-cpu"]], report="rusting"),
        dict(name="tune", what="the fastest settings", minutes=50, commands=[["rusting", "tune", "--quick", "--no-report", *(window if window[1] != WINDOW else ()), *extra]], long=True),
        dict(name="check", what="does the tuned engine give the same answers?", minutes=8, commands=[["rusting", "check"]], long=True, needs="tune"),
        dict(name="tuned", what="the tuned engine behind the same prompt", minutes=10, commands=[measure("rusting", "=tuned", *window) + behind], report="rusting", long=True, needs="tune")]


def commit():
    return code_commit(ROOT)


def mask(text):
    """without what belongs to one household: addresses, the names of the user and the PC"""
    text = re.sub(r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b)(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))(?:\.\d{1,3}){2,3}\b", "ADDRESS", text)
    text = text.replace(os.path.expanduser("~"), "~") if len(os.path.expanduser("~")) > 5 else text
    for word, name in ((getpass.getuser(), "USER"), (socket.gethostname().split(".")[0], "PC")):
        if len(word) > 3 and word not in ("root", "localhost"):
            text = re.sub(r"(?<![\w-])%s(?![\w-])" % re.escape(word), name, text)
    return text


def running():
    """servers of ours that hold the card, by name"""
    r = subprocess.run(TOOL + ["status", "--json"], capture_output=True, text=True)
    try:
        services = json.loads(r.stdout)["services"]
    except (ValueError, KeyError):
        return []
    return [n for n, x in services.items() if n in ON_GPU and x.get("state") in ("loading", "ready")]


def run(command, env, keep):
    """shows a command's output while it runs, keeps it; its exit code"""
    print("$ bin/bun-engine " + shlex.join(command), flush=True)
    keep.append("$ bin/bun-engine " + shlex.join(command))
    p = subprocess.Popen(TOOL + command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, errors="replace", env=env)
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            keep.append(line.rstrip("\n").split("\r")[-1])
        return p.wait()
    except KeyboardInterrupt:  # the command got it too and ends by itself
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            p.terminate()
        raise


def do(step):
    folder, lines, codes, began = OUT + "/" + step["name"], [], [], time.time()
    shutil.rmtree(folder, ignore_errors=True)
    env = dict(os.environ, MEASURE_DIR=folder)
    try:
        for c in step["commands"]:
            codes.append(run(c, env, lines))
            if codes[-1] and not step.get("any"):
                break
    finally:
        if step.get("after"):
            run(step["after"], env, lines)
    good = codes[-1] == 0 or step.get("any") and 0 in codes
    state = "done" if good else "left out" if step.get("optional") else "failed"
    got = {"state": state, "minutes": round((time.time() - began) / 60, 1), "output": lines}
    if step.get("report"):
        try:
            with open("%s/%s.json" % (folder, step["report"])) as f:
                rows = json.load(f)["results"]
            got["figures"] = [{k: r.get(k) for k in ("name", "gen", "prompt", "filled", "long_read", "error")} for r in rows]
            with open("%s/%s.md" % (folder, step["report"])) as f:
                got["report"] = f.read()
        except (OSError, ValueError, KeyError):
            pass
    return got


def figures(got):
    """one line for the table"""
    out = []
    for r in got.get("figures") or []:
        if r.get("error"):
            out.append("%s: %s" % (r["name"], str(r["error"])[:80]))
        elif r.get("gen"):
            out.append("writes %.1f tok/s%s%s" % (r["gen"], ", %.1f behind the long prompt" % r["filled"] if r.get("filled") else "",
                                                  "; read it at %.0f tok/s (%.1fK new)" % (r["long_read"][1], r["long_read"][0] / 1000) if r.get("long_read") else ""))
    if not out:  # "embeddings bench": a line for each model
        out = [" ".join(x.split()) for x in got["output"] if "right text first" in x]
    if not out:
        out = [x.strip() for x in got["output"] if re.match(r"\s*(best|goal|result|reading|writing|built|shelf)\s*:", x)][-4:]
    if not out and got["state"] != "done":
        out = [x.strip() for x in got["output"] if x.strip()][-1:]
    return " / ".join(out).replace("|", "\\|")


def report(plan, state):
    lines = ["# Field test of bun-engine", "", "Commit `%s`, %s. Made by `bin/bun-engine fieldtest`; every figure was measured on this PC." % (state["commit"], time.strftime("%Y-%m-%d %H:%M")), "",
             "| Step | Question | State | Minutes | Result |", "|---|---|---|---:|---|"]
    for s in plan:
        got = state["steps"].get(s["name"])
        lines.append("| %s | %s | %s | %s | %s |" % (s["name"], s["what"], got["state"] if got else "not run", got["minutes"] if got else "", figures(got) if got else ""))
    lines += ["", "**Not in here,** because it takes more than one PC or a day: a coding agent for a day on RustingStrata (then `bin/bun-engine logs --day`), and laptop and server as one model",
              "(`bin/bun-engine cluster --rusting me@laptop`) against one server on each.", ""]
    for s in plan:
        got = state["steps"].get(s["name"])
        if not got:
            continue
        cut = len(got["output"]) - KEEP
        text = "\n".join((["... %d lines before" % cut] if cut > 0 else []) + got["output"][-KEEP:])
        fence = "`" * max([3] + [len(x) + 1 for x in re.findall(r"`{3,}", text)])
        lines += ["## %s" % s["name"], "", fence + "text", text, fence, ""]
        if got.get("report"):
            lines += [re.sub(r"^(#+ )", r"##\1", got["report"], flags=re.M), ""]
    path = OUT + "/REPORT.md"
    with open(path + ".new", "w") as f:
        f.write(mask("\n".join(lines)))
    os.replace(path + ".new", path)
    return path


def main(argv):
    extra = []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--short", "--list", "--fresh"):
        ap.add_argument(name, action="store_true")
    ap.add_argument("--after-tune", metavar="FILE", help=argparse.SUPPRESS)  # "rusting tune" calls this at its end, with what it said
    ap.add_argument("--light", action="store_true", help=argparse.SUPPRESS)  # ... after a short one: only what needs no start of the engine
    a = ap.parse_args(argv)
    plan = [s for s in steps(extra) if not (a.short and s.get("long"))]
    now, file = commit(), OUT + "/state.json"
    state = {"commit": now, "options": extra, "steps": {}}
    if not a.fresh:
        try:
            with open(file) as f:
                old = json.load(f)
            if old["commit"] == now and old["options"] == extra:
                state = old
            else:
                print("starts over: %s" % ("other options" if old["commit"] == now else "the repository changed since the last run"))
        except (OSError, ValueError, KeyError):
            pass
    if a.after_tune:
        with open(a.after_tune) as f:
            told = dict(json.load(f), state="done", when=os.path.getmtime(a.after_tune))
        if state["steps"].get("tune", {}).get("when") != told["when"]:  # what was measured with the settings before it does not belong to it
            for name in ("pc", "day", "check", "tuned"):
                state["steps"].pop(name, None)
        state["steps"]["tune"] = told
        state["steps"].setdefault("build", {"state": "done", "minutes": 0, "output": ["the engine that was tuned"]})
        os.makedirs(OUT, exist_ok=True)
        with open(file, "w") as f:
            json.dump(state, f)
    left = [s for s in plan if not (a.light and s["name"] not in ("pc", "day")) and state["steps"].get(s["name"], {}).get("state") not in ("done", "left out")]
    for s in plan if a.list else ():
        print("%-7s %-70s about %2d min   %s" % (s["name"], s["what"], s["minutes"], state["steps"].get(s["name"], {}).get("state", "open")))
    if a.list:
        return
    busy = running() if any(s["name"] not in ("pc", "day", "build") for s in left) else []
    if busy:
        sys.exit("fieldtest: %s runs and holds the card. First: bin/bun-engine stop" % " and ".join(busy))
    os.makedirs(OUT, exist_ok=True)
    broken = []
    print("%d steps, about %d minutes. Ctrl-C stops; the same command goes on from there." % (len(left), sum(s["minutes"] for s in left)))
    try:
        for i, s in enumerate(left):
            if s.get("needs") in broken or "build" in broken:
                state["steps"].pop(s["name"], None)
                broken.append(s["name"])
                continue
            print("\n[%d/%d] %s: %s (about %d min)" % (i + 1, len(left), s["name"], s["what"], s["minutes"]), flush=True)
            state["steps"][s["name"]] = got = do(s)
            if got["state"] == "failed":
                broken.append(s["name"])
            with open(file, "w") as f:
                json.dump(state, f)
            report(plan, state)
    except KeyboardInterrupt:
        report(plan, state)
        sys.exit("\nstopped. What is done stays; the same command goes on. So far: %s" % os.path.relpath(OUT, ROOT) + "/REPORT.md")
    path = report(plan, state)
    print("\nreport  : %s (send this file back; look through it first)" % os.path.relpath(path, ROOT))
    if broken:
        sys.exit("not measured: %s. The same command tries again" % ", ".join(broken))


if __name__ == "__main__":
    main(sys.argv[1:])

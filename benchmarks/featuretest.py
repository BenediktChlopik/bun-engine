#!/usr/bin/env python3
"""bin/bun-engine featuretest [--short] [--list] [--only NAME,NAME] [--soak MINUTES] [--pc me@laptop] [--fresh] [-- options of "rusting run"]

Do the special features work with the real model on your card? "fieldtest" measures how fast it is; this one uses every feature the way a program would and
looks for its trace: endless chats, the context diet, chats on the SSD, loops, several people, thinking, the front door, reading ahead, mathematics and
JEPA, other ways to draft, pictures, two PCs, and at the end an hour of mixed work. Several hours in all, most of a night with StepJEPA and the arm.

--short    the features of everyday use and 15 minutes of mixed work: one and a half to two hours
--list     the cases, how long each takes (a guess), and how the last run went; starts nothing
--only     these cases, also again if they are done
--soak N   minutes of mixed work at the end (60; with --short 15)
--pc PC    also the two PCs as one model ("cluster --rusting PC")
--fresh    from the start. Otherwise the same command goes on where a stopped one was (Ctrl-C loses the case that runs) and tries again what failed.
           After an update of the repository it starts over by itself

What comes out, in runs/featuretest/:
  REPORT.md                  a table of all cases, then what each found
  featuretest-logs.tar.gz    the report and all logs, in one file to send back: the engine's log, every question and answer, RAM and card every 5 seconds
A case is "ok", "weak" (the feature did its part, the model's answer was not right: worth a look), "FAILED" (the feature does not do what it should, or the
engine ended), or "left out" (something is not installed; the line says how to get it).

It needs the card for itself: stop your servers first. It starts its own ones on free ports, keeps their files in its own folder, downloads nothing and does
not touch your settings, chats or tuning (step-jepa keeps its numbers in runs/rusting). When it starts over, the run before stays in
runs/featuretest.before. In the logs are only its own made-up chats; addresses, the user's and the PC's name are masked in the file to
send. What a case asks: benchmarks/featuretest_cases.py. Tried with a stand-in for the engine only (tests/checks/featuretest_check.py)."""
import argparse
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fieldtest  # noqa: E402  what the PC is, which servers run, masking
from featuretest_cases import CASES  # noqa: E402
from featuretest_tools import ROOT, Broken, Case, LeftOut  # noqa: E402

OUT = os.environ.get("FEATURETEST_DIR") or ROOT + "/runs/featuretest"
ORDER = ("FAILED", "weak", "left out", "ok")
SEND = (".log", ".jsonl", ".csv", ".json", ".md")


def do(case, a, extra):
    """one case: its state, minutes and notes, whatever happens in it"""
    name, _, _, run, _ = case
    folder, began = OUT + "/" + name, time.time()
    shutil.rmtree(folder, ignore_errors=True)
    t, state = Case(folder, OUT, extra, a.soak, a.pc), None
    try:
        run(t)
    except LeftOut as e:
        state = "left out"
        t.note("info", str(e))
    except Broken as e:
        t.note("FAIL", "it could not go on", e)
    except KeyboardInterrupt:
        raise
    except Exception as e:  # an answer that nobody expected must not end a run of hours
        t.note("FAIL", "an answer that the test does not understand: %s" % type(e).__name__, e)
        with open(t.path("error.log"), "w") as f:
            traceback.print_exc(file=f)
    found = {n[0] for n in t.notes}
    return {"state": state or ("FAILED" if "FAIL" in found else "weak" if "weak" in found else "ok"), "minutes": round((time.time() - began) / 60, 1), "notes": t.notes}


def report(state):
    """REPORT.md: first what needs a look"""
    done = state["cases"]
    count = {s: sum(x["state"] == s for x in done.values()) for s in ORDER}
    lines = ["# Feature test of bun-engine", "", "Commit `%s`, %s, options `%s`. Made by `bin/bun-engine featuretest` with the real engine." % (state["commit"], time.strftime("%Y-%m-%d %H:%M"),
             " ".join(state["options"]) or "none"), "", ", ".join("%d %s" % (count[s], s) for s in ORDER) + ", %d not run." % (len(CASES) - len(done)), "",
             "**ok:** the feature did its part. **weak:** it did, but an answer of the model was not right. **FAILED:** the feature does not do what it should.", "",
             "| Case | What | State | Minutes | First thing to look at |", "|---|---|---|---:|---|"]
    row = lambda text: " ".join(str(text).split()).replace("|", "\\|")
    for name, what, *_ in sorted(CASES, key=lambda c: ORDER.index(done[c[0]]["state"]) if c[0] in done else 9):
        got = done.get(name)
        first = next(("%s: %s" % (n[1], n[2]) for kind in ("FAIL", "weak") for n in (got or {"notes": []})["notes"] if n[0] == kind), "")
        if got and got["state"] == "left out":
            first = got["notes"][-1][1]
        lines.append("| %s | %s | %s | %s | %s |" % (name, row(what), got["state"] if got else "not run", got["minutes"] if got else "", row(first)[:220]))
    lines += ["", "Everything else is in the folder of each case: `engine.log` (the engine), `talk.jsonl` (every question and answer), `watch.csv` (RAM, swap, card), `commands.log`.", ""]
    for name, what, *_ in CASES:
        if name in done:
            lines += ["## %s: %s" % (name, done[name]["state"]), "", what, ""]
            lines += ["- %s: %s%s" % (n[0], n[1], " (%s)" % row(n[2]) if n[2] and n[0] != "ok" else "") for n in done[name]["notes"]] + [""]
    path = OUT + "/REPORT.md"
    with open(path + ".new", "w") as f:
        f.write(fieldtest.mask("\n".join(lines)))
    os.replace(path + ".new", path)
    return path


def pack():
    """the report and all logs as one file, masked"""
    path = OUT + "/featuretest-logs.tar.gz"
    with tarfile.open(path + ".new", "w:gz") as tar:
        for folder, inner, files in os.walk(OUT):
            inner[:] = sorted(x for x in inner if x != "shelf")
            for name in sorted(files):
                full = os.path.join(folder, name)
                if not name.endswith(SEND) or os.path.islink(full):
                    continue
                with open(full, encoding="utf-8", errors="replace") as f:
                    text = f.read()
                if len(text) > 40e6:
                    text = text[:20_000_000] + "\n... cut ...\n" + text[-20_000_000:]
                data = fieldtest.mask(re.sub(r"\b(tf-|hf_|sk-|ghp_)[A-Za-z0-9_-]{12,}", r"\1KEY", text)).encode()
                info = tarfile.TarInfo("featuretest/" + os.path.relpath(full, OUT))
                info.size, info.mtime = len(data), int(os.path.getmtime(full))
                tar.addfile(info, io.BytesIO(data))
    os.replace(path + ".new", path)
    return path


def about(state):
    """what this PC is, once at the start"""
    lines = []
    try:
        fieldtest.run(["hardware"], dict(os.environ), lines)
    except OSError as e:
        lines.append(str(e))
    with open(OUT + "/pc.log", "w") as f:
        f.write("commit %s\noptions %s\n%s\n" % (state["commit"], state["options"], "\n".join(lines)))


def load(a, extra):
    state = {"commit": fieldtest.commit(), "options": extra, "cases": {}}
    if a.fresh:
        return state
    try:
        with open(OUT + "/state.json") as f:
            old = json.load(f)
        if old["commit"] == state["commit"] and old["options"] == extra:
            return old
        print("starts over: %s" % ("other options" if old["commit"] == state["commit"] else "the repository changed since the last run"))
    except (OSError, ValueError, KeyError):
        pass
    return state


def arguments(argv):
    extra = []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser(prog="bun-engine featuretest", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--short", "--list", "--fresh"):
        ap.add_argument(name, action="store_true")
    ap.add_argument("--only", type=lambda x: x.split(","), default=[])
    ap.add_argument("--soak", type=float)
    ap.add_argument("--pc")
    a = ap.parse_args(argv)
    unknown = set(a.only) - {c[0] for c in CASES}
    if unknown:
        ap.error("no case %s; there are: %s" % (", ".join(sorted(unknown)), ", ".join(c[0] for c in CASES)))
    if a.pc and a.pc.startswith("-"):
        ap.error("--pc is [USER@]PC")
    a.soak = a.soak if a.soak is not None else 15 if a.short else 60
    if a.soak <= 0:
        ap.error("--soak is a number of minutes above 0")
    return a, extra


def main(argv):
    a, extra = arguments(argv)
    state = load(a, extra)
    done = lambda name: state["cases"].get(name, {}).get("state")
    if a.list:
        for name, what, minutes, _, long in CASES:
            print("%-12s about %3d min  %-6s %-9s %s" % (name, a.soak + 5 if name == "endurance" else minutes, "" if long else "short", done(name) or "open", what))
        return
    if a.only:
        left = [c for c in CASES if c[0] in a.only]
        if any(c[0] in ("bridge", "specfit", "draft-min-p", "draft-skip", "dflash") for c in left) and done("reference") != "ok" and "reference" not in a.only:
            left = [c for c in CASES if c[0] == "reference"] + left
    else:
        left = [c for c in CASES if not (a.short and c[4]) and done(c[0]) not in ("ok", "weak") and not (c[0] == "cluster" and not a.pc)]
    busy = fieldtest.running()
    if busy:
        sys.exit("featuretest: %s runs and holds the card. First: bin/bun-engine stop" % " and ".join(busy))
    if not state["cases"] and os.path.isdir(OUT):  # the run before this one stays beside it, until the next one
        shutil.rmtree(OUT + ".before", ignore_errors=True)
        os.rename(OUT, OUT + ".before")
    os.makedirs(OUT, exist_ok=True)
    about(state)
    print("%d cases, very roughly %.1f hours. Ctrl-C stops; the same command goes on from there." % (len(left), sum(a.soak + 5 if c[0] == "endurance" else c[2] for c in left) / 60), flush=True)
    stopped = False
    for i, case in enumerate(left):
        print("\n[%d/%d] %s: %s" % (i + 1, len(left), case[0], case[1]), flush=True)
        try:
            state["cases"][case[0]] = got = do(case, a, extra)
        except KeyboardInterrupt:
            stopped = True
            break
        print("   => %s, %.1f min" % (got["state"], got["minutes"]), flush=True)
        with open(OUT + "/state.json.new", "w") as f:
            json.dump(state, f)
        os.replace(OUT + "/state.json.new", OUT + "/state.json")
        report(state)
    path, packed = report(state), pack()
    print("\nreport  : %s\nlogs    : %s (%.1f MB, send this one back)" % (path, packed, os.path.getsize(packed) / 1e6))
    bad = [c[0] for c in CASES if done(c[0]) == "FAILED"]
    if stopped:
        sys.exit("stopped. What is done stays; the same command goes on")
    if bad:
        sys.exit("FAILED: %s. Once more only these: bin/bun-engine featuretest --only %s" % (", ".join(bad), ",".join(bad)))


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env python3
"""benchmarks/fieldtest.py against a stand-in for bin/bun-engine: what it runs, what a stop, a fault and an update leave. No model or card needed.

usage: python3 tests/checks/fieldtest_check.py"""
import json
import os
import re
import socket
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if sys.argv[1:2] == ["--stand-in"]:  # bin/bun-engine
    args, d = sys.argv[2:], os.environ["STANDIN"]
    if args[0] == "status":
        print(json.dumps({"services": {"web": {"state": "ready"}, "qwen": {"state": os.environ.get("QWEN", "stopped")}}}))
        sys.exit()
    with open(d + "/calls", "a") as f:
        f.write(json.dumps(args) + "\n")
    word = " ".join(args[:2])
    print("%s on %s, 192.168.1.20 and 127.0.0.1, by %s" % (word, socket.gethostname(), os.path.expanduser("~") + "/x"))
    if args[0] == "logs" and args[1] == "qwen" or word == os.environ.get("FAIL"):
        sys.exit("bun-engine: no luck with " + word)
    if args[0] == "measure":
        os.makedirs(os.environ["MEASURE_DIR"])
        with open("%s/%s.json" % (os.environ["MEASURE_DIR"], args[1]), "w") as f:
            json.dump({"results": [{"name": args[args.index("--only") + 1][1:], "gen": 31.4, "prompt": 200, "filled": 29.5, "long_read": [22500, 333.3]}]}, f)
        with open("%s/%s.md" % (os.environ["MEASURE_DIR"], args[1]), "w") as f:
            f.write("# Report\n\n```\nan answer\n```\n")
    if word == "rusting tune":
        print("\n".join("line %d" % i for i in range(200)) + "\nbest    : writes 36.0, reads 275 tok/s")
    sys.exit()

failed = []


def check(what, ok, more=""):
    print("%s %s" % ("ok  " if ok else "FAIL", what))
    if not ok:
        failed.append(what)
        print("     %s" % (more,))


with tempfile.TemporaryDirectory() as d:
    def test(*args, **env):
        open(d + "/calls", "w").close()
        r = subprocess.run([sys.executable, ROOT + "/benchmarks/fieldtest.py", *args], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, STANDIN=d, FIELDTEST_DIR=d + "/out", FIELDTEST_LAUNCH="%s %s --stand-in" % (sys.executable, os.path.abspath(__file__)), **env))
        with open(d + "/calls") as f:
            return r.returncode, r.stdout + r.stderr, [re.sub(r" --port \d+", "", " ".join(json.loads(x))) for x in f]  # a free port of each run

    def text():
        with open(d + "/out/REPORT.md") as f:
            return f.read()

    code, out, calls = test("--list")
    check("--list names twelve steps and starts nothing", code == 0 and out.count("min   open") == 12 and not calls and not os.path.exists(d + "/out"), out)
    code, out, calls = test(QWEN="ready")
    check("a server that holds the card: refused, the web page does not count", code == 1 and "qwen runs" in out and "web" not in out and not calls, out)
    code, out, calls = test("--short", FAIL="rusting load")
    check("--short: no tuning", code == 1 and not any("tune" in x or "check" in x for x in calls), calls)
    check("a step that fails: the server it started is stopped, the rest is measured, the end says so",
          calls[-4:-1] == ["start rusting --ctx 262144", "rusting load --fill 30000", "stop rusting"] and "not measured: load" in out, (calls, out))
    check("one log of two is enough for the day", "| day | " in text() and "| done |" in text().split("| day |")[1].splitlines()[0], text())
    code, out, calls = test()
    check("the same command goes on: only what failed and what is new", code == 0 and calls[0].startswith("start rusting") and "rusting build" not in calls
          and calls[-1] == "measure rusting --ctx 262144 --only =tuned --fill 22500", (calls, out))
    report = text()
    check("the table has the figures", "| tuned | the tuned engine behind the same prompt | done |" in report
          and "writes 31.4 tok/s, 29.5 behind the long prompt; read it at 333 tok/s (22.5K new)" in report and "best    : writes 36.0" in report, report)
    check("the steps' reports are in it, long output is cut", report.count("### Report") == 4 and "line 199" in report and "line 100\n" not in report, report)
    check("addresses and names are masked, 127.0.0.1 stays", "192.168" not in report and "ADDRESS" in report and "127.0.0.1" in report
          and (len(os.path.expanduser("~")) < 6 or os.path.expanduser("~") not in report), report)
    code, out, calls = test()
    check("all done: nothing runs again", code == 0 and not calls, calls)
    code, out, calls = test("--", "--main", "1")
    check("other options: starts over and hands them on", "starts over: other options" in out and "rusting tune --quick --no-report --main 1" in calls
          and "measure rusting --ctx 262144 --only =mtp 1 --fill 22500 -- --main 1" in calls and "start rusting --ctx 262144 --main 1" in calls, (calls, out))
    code, out, calls = test("--fresh", FAIL="rusting build")
    check("no engine: nothing after it is tried", code == 1 and calls[-1] == "rusting build" and "not measured: build" in out, (calls, out))
    with open(d + "/out/state.json") as f:
        state = json.load(f)
    with open(d + "/out/state.json", "w") as f:
        json.dump(dict(state, commit="old"), f)
    code, out, calls = test("--short")
    check("after an update: starts over", "the repository changed" in out and calls[0] == "hardware", (calls, out))
    code, out, calls = test("--fresh", FAIL="rusting tune")
    check("without tuning: what needs it is left open, the rest is there", calls[-1] == "rusting tune --quick --no-report" and "not measured: tune, check, tuned" in out and "| tuned | the tuned engine behind the same prompt | not run |" in text(), out)
    # as the last step of "rusting tune"
    with open(d + "/told.json", "w") as f:
        json.dump({"minutes": 180.5, "output": ["best    : writes 37.5, reads 300 tok/s", "patches : on: 02"]}, f)
    code, out, calls = test("--after-tune", d + "/told.json", "--light", "--", "--ctx", "131072", QWEN="ready")
    check("after a short tuning: nothing that starts the engine, its result is in the report", code == 0 and calls == ["hardware", "logs qwen --day", "logs rusting --day"]
          and "| tune | the fastest settings | done | 180.5 | best    : writes 37.5, reads 300 tok/s |" in text(), (calls, out))
    code, out, calls = test("--after-tune", d + "/told.json", "--", "--ctx", "131072")
    check("with everything: the other steps in that window, no build and no second tuning", code == 0 and "rusting build" not in calls and not any("tune" in x for x in calls[:-1])
          and calls[0] == "measure rusting --ctx 131072 --only =mtp 1 --fill 22500" and calls[-1] == "measure rusting --ctx 131072 --only =tuned --fill 22500" and "rusting check" in calls, (calls, out))
    code, out, calls = test("--after-tune", d + "/told.json", "--", "--ctx", "131072")
    check("the same tuning again: nothing is measured twice", code == 0 and not calls, calls)
    os.utime(d + "/told.json", (1, 1))
    code, out, calls = test("--after-tune", d + "/told.json", "--", "--ctx", "131072")
    check("a new tuning: only what hangs on its settings", calls[0] == "hardware" and "rusting check" in calls and calls[-1].endswith("=tuned --fill 22500") and not any("=mtp 1" in x for x in calls), calls)
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

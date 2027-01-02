#!/usr/bin/env python3
"""Every check of tests/checks/ that needs no model, GPU or board, several at once. The GitHub Action "checks" runs this on every push.
A push gets the quick ones; all of them: without --quick, or "Run workflow" on GitHub. A new *_check.py is taken along by itself.
GitHub runs them in parts, one machine each (--part, PARTS below): together they take longer than one job may, and the longest are late beside others.
A check that fails beside others is run once more alone, because some wait for programs and are late on a busy PC; the line says so.
A check with a limit of its own (LIMITS) that is the only one of a run is run once: it has nothing beside it, and a job has no time for a second run.

usage: python3 tests/run_checks.py [--quick] [--part NAME] [--jobs N] [NAME ...]      NAME: only these, such as cli options"""

import argparse
import concurrent.futures
import glob
import os
import subprocess
import sys
import time

FOLDER = os.path.dirname(os.path.abspath(__file__)) + "/checks/"
NEEDS = {"cluster": "a built llama.cpp", "e2e": "a built llama.cpp", "iq3_kernel": "the sources of llama.cpp", "mtp": "a built llama.cpp",
         "muse": "a built llama.cpp", "muse_draft": "a built llama.cpp"}  # left out here
SLOW = ("math", "rusting", "rusting_kernels", "strata", "strata_drafts")  # 2 to 6 minutes each; left out with --quick
ALONE = ("share",)  # never beside others: the game that it makes up is seen by every check that looks for one, which then leaves a PC out
LIMIT = 900  # seconds for one check
LIMITS = {"pool_tune_rpc": 1500}  # it takes about 15 minutes on GitHub's runner (#145); below the 30 minutes of a job, so that a hang still says where
PARTS = {"cluster-tune": ("pool_tune_rpc",), "rusting": ("rusting",), "slow": ("math", "rusting_kernels", "strata", "strata_drafts")}  # "rest": all others


os.environ["BUN_ENGINE_AUTOUPDATE"] = "0"  # a check that starts the web page's server must not update this checkout
os.environ["PYTHONUNBUFFERED"] = "1"  # of a check that is ended after its limit, what it had printed shows where it hung


def run(name):
    start, limit = time.time(), LIMITS.get(name, LIMIT)
    try:
        r = subprocess.run([sys.executable, FOLDER + name + "_check.py"], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=limit)
        code, out = r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:  # its output comes as bytes here, also with text=True
        code, out = 1, "".join(x.decode(errors="replace") for x in (e.stdout, e.stderr) if x) + "\nnot done after %d s" % limit
    return name, code, out, time.time() - start


def show(out):
    """what a failed check said: its first failed lines with what follows, else the end"""
    lines = out.splitlines()
    shown = [i for i, x in enumerate(lines) if x.startswith(("FAIL", "[FAIL]", "Traceback"))]
    picked = [x for i in shown[:5] for x in lines[i:i + 6]]
    if not picked or lines[-1].startswith("not done after"):  # a hang: the end says where it stands
        picked += lines[-15:]
    print("\n".join("     | " + x[:300] for x in picked))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="without %s" % ", ".join(SLOW))
    ap.add_argument("--part", choices=[*PARTS, "rest"], help="only this part of them, as a job on GitHub does")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("names", nargs="*", metavar="NAME")
    a = ap.parse_args()
    names = a.names or sorted(n for n in (os.path.basename(p)[:-len("_check.py")] for p in glob.glob(FOLDER + "*_check.py")) if n not in NEEDS and not (a.quick and n in SLOW))
    if a.part:
        elsewhere = {n for part in PARTS.values() for n in part}
        names = [n for n in names if (n in PARTS[a.part] if a.part != "rest" else n not in elsewhere)]
    once = [n for n in names if n in ALONE or n in LIMITS and len(names) == 1]  # not beside others, and not a second time
    again, failed = [], []
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        for done in concurrent.futures.as_completed([pool.submit(run, n) for n in names if n not in once]):
            name, code, _, seconds = done.result()
            print("%s %-18s %4.0f s" % ("ok  " if code == 0 else "?   ", name, seconds), flush=True)
            if code:
                again.append(name)
    for name, code, out, seconds in map(run, sorted(again) + once):
        print("%s %-18s %4.0f s, alone" % ("ok  " if code == 0 else "FAIL", name, seconds), flush=True)
        if code:
            failed.append(name)
            show(out)
    print("%d checks, %d failed%s" % (len(names), len(failed), ": " + " ".join(sorted(failed)) if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

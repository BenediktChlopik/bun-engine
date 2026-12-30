#!/usr/bin/env python3
"""The night shift: "rusting tune" in slices, with --tests also "idletest", "fieldtest" and "featuretest" after it, while nobody asks for anything.

usage: bin/bun-engine night [--tests] [--quiet 30] [--minutes 20] [--server qwen] [--door http://127.0.0.1:8092] [--dry-run] [-- options of "rusting tune"]
       --tests       when everything is tried, go on: "idletest", which only watches the running server for 10 minutes, then "fieldtest" and
                     "featuretest" in quiet times with the server stopped. A test is not cut into slices: it goes on until it is through or somebody
                     asks. Both go on the next time where they stopped, but the step or case that ran begins anew: some take hours and need as long a
                     quiet time. After an update of the repository they start over. Behind "--": options of "rusting tune" and "rusting run"
       --server      qwen or rusting: which server of "bun-engine start"; without it the one that runs
       --dry-run     only says what it would stop and start again

What it needs: Qwen4 on RustingStrata, started with "bin/bun-engine start qwen", and the front door before it ("start door"), with your programs behind the door.
What it does:  waits for quiet, stops the server, runs "rusting tune --minutes 20", starts the server again with the same options. "rusting tune" goes on the next
               time where it stopped. When it has tried everything, the night shift ends.
If somebody asks meanwhile, the door holds the request, the tuning ends at once and the server starts. That took 10 seconds on a laptop with the model still in RAM
(one start, by its owner's log); from the disk it takes longer. A program that asks the engine at its own port, past the door, finds nobody there during a slice.

What it costs: chats that the engine had put aside in RAM are gone after a slice, and the next message reads its chat anew ("start qwen --shelf 8" keeps them on the
SSD). The server starts with the best settings found so far, if you gave none of your own.
The server is started again whatever happens: at the end, after Ctrl-C, "kill" or an error. Only "kill -9" or a power cut prevents that; the next "night" makes up for
it. It ends nothing but this server and its own tuning or test. In a terminal it runs only when you start it. The web page's server starts "night --tests" by itself
while its switch "Tune and test while nobody asks" is on, which it is until you turn it off ("bin/bun-engine nightshift off"), once for each commit.
Checked with stand-ins (tests/checks/night_check.py), not with an engine or a card."""
import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import door  # noqa: E402  whether it is quiet, and whether somebody waits
import ports  # noqa: E402  every standard port, in one place

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE = os.environ.get("BUN_ENGINE_STATE") or ROOT + "/runs/cli"
RUSTING = os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting"
TOOL = [sys.executable, ROOT + "/bin/bun-engine"]
TUNE = shlex.split(os.environ.get("BUN_ENGINE_LAUNCH", "")) or TOOL  # the tests replace it
NOTE, LOG = STATE + "/night.json", STATE + "/night.log"
TESTS = ("tune", "idletest", "fieldtest", "featuretest")  # what "--tests" does, in this order
TRIED = STATE + "/nightshift.tried"  # for which commit all of it was through, or did not work: "nightshift auto" starts no second run of it
MINUTE = float(os.environ.get("NIGHT_MINUTE", 60))  # seconds; the tests take less
LOOK = min(5, MINUTE / 12)
# What a server was started with beside its options. Not all of its environment: the launcher adds the engine's switches there, and they would then count as yours
CARRY = ("QUANT_NAME", "Q4_MODELS", "Q4_HOST", "RUSTING_DIR", "RUSTING_BIN", "RUSTING_MODEL", "CARDS")


def say(text):
    print("night   : " + text, flush=True)


def die(text):
    sys.exit("night: " + text)


def read(file):
    try:
        with open(file) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def running(name):
    """what "bun-engine start" wrote about this server, if it still runs"""
    s = read("%s/%s.json" % (STATE, name))
    try:
        with open("/proc/%d/stat" % s["pid"]) as f:
            rest = f.read().rsplit(") ", 1)[1].split()
        with open("/proc/sys/kernel/random/boot_id") as f:
            return s if rest[0] != "Z" and int(rest[19]) == s["start"] and f.read().strip() == s["boot"] else None
    except (OSError, TypeError, KeyError, IndexError):
        return None


def plan(name):
    """{"server", "port", "options", "env"}: how the running server starts again; None if it does not run"""
    s = running(name)
    if not s:
        return None
    words = shlex.split(s["command"])
    at = words.index("--port")  # "bun-engine start" writes: launcher, --port N, the options it was given
    if "--muse" in words or not ("rusting" in words[:at] or words[0] == "bash" and "/start-tuned" in words[1]):
        return None
    env = {}
    try:
        with open("/proc/%d/environ" % s["pid"], "rb") as f:
            env = {k: v for k, v in (x.split("=", 1) for x in f.read().decode(errors="replace").split("\0") if "=" in x) if k in CARRY}
    except OSError:
        pass
    return {"server": name, "port": s["port"], "options": words[at + 2:], "env": env, "pid": s["pid"]}


def again(p):
    """the command that starts it"""
    return TOOL + ["start", p["server"], "--port", str(p["port"])] + p["options"]


def bring_back(p):
    """starts the server; tries it five times, because a card can hold the memory of what just ended for a moment. True: it answers"""
    here = ("127.0.0.1", p["port"])
    for i in range(5):
        if door.engine_state(here) == "ok":  # also: somebody else was faster
            forget()
            return True
        with open(LOG, "a") as log:  # a session of its own: Ctrl-C in this terminal must not end it before the server is on its way
            code = subprocess.call(again(p), env=dict(os.environ, **p["env"]), stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        if code == 0 or running(p["server"]):
            forget()
            return True
        time.sleep(LOOK)
    print("\nnight   : THE SERVER DID NOT START AGAIN. The reason is at the end of %s. Start it with:\n%s" % (LOG, shlex.join(["bin/bun-engine"] + again(p)[2:])), file=sys.stderr, flush=True)
    return False


def forget():
    if os.path.exists(NOTE):
        os.remove(NOTE)


TUNED = ((signal.SIGTERM, 20), (signal.SIGKILL, 10))
# a test ends its own engines, which are in sessions of their own, only on Ctrl-C; this is within the time that "job stop" gives us
TESTED = ((signal.SIGINT, 30), (signal.SIGTERM, 5), (signal.SIGKILL, 5))


def end_tuning(t, signals=TUNED):
    """ends the tuning (or the test) and the engine it tries, which are a session of their own"""
    for sig, seconds in signals:
        try:
            os.killpg(t.pid, sig)
        except ProcessLookupError:
            break
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            t.poll()  # or it stays a zombie of ours, and the group never ends
            try:
                os.killpg(t.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            continue
        break
    t.poll()


def calm(on):
    """while the server is being brought back a further Ctrl-C or "kill" must not get in between. No SIG_IGN: the server would inherit it"""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, (lambda *_: say("a moment, the server comes back first")) if on else stop)


def stop(*_):
    raise KeyboardInterrupt


def work(a, name):
    """the words behind "bin/bun-engine" that run while the server is stopped"""
    if name != "tune":
        return [name] + (["--"] + a.tune if a.tune else [])
    return ["rusting", "tune", "--minutes", "%g" % a.minutes] + a.tune


def begin(p, a, name):
    with open(LOG, "a") as log:
        return subprocess.Popen(TUNE + work(a, name), env=dict(os.environ, PYTHONUNBUFFERED="1", **p["env"]), stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


def watch(t, a, quiet, name):
    """waits while it runs. "asked": somebody waits, or nobody could knock; "slice": it ended, or a tuning took far longer than its slice"""
    began, what = time.monotonic(), "the tuning" if name == "tune" else "the test"
    while t.poll() is None:
        d = quiet.ask()
        if not d or d["waiting"]:
            say("somebody asks: %s ends, the server starts" % what if d else "the front door is gone, so nobody could knock: %s ends, the server starts" % what)
            return "asked"
        if name == "tune" and time.monotonic() - began > (a.minutes + 40) * MINUTE:  # one try may take long, but not that long
            say("the tuning does not come to an end: it is stopped")
            break
        time.sleep(min(LOOK, 0.3))
    return "slice"


def shift(p, a, quiet, todo):
    """one slice of tuning, or the tests that are left. Returns "asked", "slice", "failed" or "gone" (no server afterwards). A finished test leaves todo"""
    t, what, name = None, "slice", todo[0] if todo else "tune"
    with open(NOTE + ".new", "w") as f:
        json.dump({k: p[k] for k in ("server", "port", "options", "env")}, f)
    os.replace(NOTE + ".new", NOTE)
    try:
        try:
            os.killpg(p["pid"], signal.SIGTERM)  # at once: nobody asked a moment ago
        except ProcessLookupError:
            pass
        with open(LOG, "w") as log:
            subprocess.call(TOOL + ["stop", p["server"]], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        while True:
            t = begin(p, a, name)
            what = watch(t, a, quiet, name)
            if what == "asked":
                break
            if name == "tune":
                if t.returncode not in (0, 130, None):
                    what = "failed"
                break
            if t.returncode and not any(x in tail(3) for x in ("not measured:", "FAILED:")):  # it did not get to its end
                what = "failed"
                break
            say("%s is through%s" % (todo.pop(0), ", with problems that its report names" if t.returncode else ""))
            if not todo:
                break
            name = todo[0]
    finally:
        calm(True)
        try:
            if t:
                end_tuning(t, TUNED if name == "tune" else TESTED)
        finally:
            back = bring_back(p)
            calm(False)
    return what if back else "gone"


def watch_hardware(p, todo):
    """idletest only looks: the server stays, and whoever asks is answered"""
    say("first idletest: it watches the running server, 10 minutes (runs/idletest/REPORT.md)")
    with open(LOG, "w") as log:
        code = subprocess.call(TUNE + ["idletest", "--url", "http://127.0.0.1:%d" % p["port"]], env=dict(os.environ, **p["env"]), stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    say("idletest is through" if code == 0 else "idletest did not work: %s" % tail(1))
    todo.pop(0)


def commit():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def tried():
    with open(TRIED, "w") as f:
        f.write(commit())


def tail(n):
    try:
        with open(LOG, errors="replace") as f:
            return "\n".join(f.read().splitlines()[-n:])
    except OSError:
        return ""


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(prog="bun-engine night", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--quiet", type=float, default=30)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--server", choices=("qwen", "rusting"))
    ap.add_argument("--door", default="http://127.0.0.1:%d" % ports.DOOR)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tests", action="store_true")
    a = ap.parse_args(argv[:cut])
    a.tune = argv[cut + 1:]
    if a.quiet < 0 or a.minutes <= 0:
        die("--quiet and --minutes are minutes")
    if any(x.split("=")[0] in ("--minutes", "--fresh", "--dry-run") for x in a.tune):
        die("behind \"--\" not --minutes (it is an option of night), --fresh (every slice would begin anew) or --dry-run")
    os.makedirs(STATE, exist_ok=True)
    left = read(NOTE)
    names = [a.server] if a.server else ["qwen", "rusting"]
    if left and not a.dry_run and not any(map(running, names)):
        say("the night shift before did not end as it should: its server starts first")
        if not bring_back(left):
            sys.exit(1)
    p = next((x for x in map(plan, names) if x), None) or die("no Qwen4 on RustingStrata runs. First: bin/bun-engine start qwen")
    quiet = door.Quiet(a.door)
    d = quiet.ask() or die("no front door at %s. First: bin/bun-engine start door" % a.door)
    if not d["address"].endswith(":%d" % p["port"]):
        die("the door leads to %s, but %s listens on port %d" % (d["address"], p["server"], p["port"]))
    if quiet.seconds() is None:
        die(quiet.why)
    todo = list(TESTS) if a.tests else []
    tests = ', each time until everything is tried; then "idletest" while the server runs, then "fieldtest", then "featuretest"' if a.tests else ""
    say("after %g quiet minutes: stop %s, \"%s\"%s, then %s" % (a.quiet, p["server"], shlex.join(work(a, "tune")), tests, shlex.join(["bin/bun-engine"] + again(p)[2:])))
    if a.dry_run:
        return
    calm(False)
    since = time.monotonic() - 10 ** 9  # when the last slice ended
    try:
        while True:
            if todo[:1] == ["idletest"]:
                watch_hardware(p, todo)
            free = quiet.seconds()
            if free is None:
                die(quiet.why)
            if min(free, time.monotonic() - since) < a.quiet * MINUTE:
                time.sleep(LOOK)
                continue
            p = plan(p["server"])  # it may have been started anew with other options
            if not p:
                die("the server was stopped or is another one now")
            tuning = todo[:1] in ([], ["tune"])
            say("%s: nobody has asked for %.0f minutes. The %s begins (%s)" % (time.strftime("%H:%M"), free / MINUTE, "tuning" if tuning else "test", LOG))
            what = shift(p, a, quiet, todo)
            since = time.monotonic()
            if what == "gone":
                sys.exit(1)
            if what == "failed":
                if a.tests:
                    tried()
                die("the %s failed, the server runs again. The end of %s:\n%s" % ("tuning" if tuning else "test", LOG, tail(8)))
            if a.tests and not todo:
                tried()
                say("tuning and tests are through. The reports: runs/idletest/REPORT.md, runs/fieldtest/REPORT.md, runs/featuretest/REPORT.md")
                return
            if tuning and what == "slice" and (read(RUSTING + "/tune-state.json") or {}).get("done"):
                say("everything is tried. The server runs with what was fastest: bin/bun-engine rusting check compares the answers")
                if not a.tests:
                    return
                todo.pop(0)
                since = time.monotonic() - 10 ** 9  # the quiet time has been waited for; what follows stops the server only if it lasts
            say("%s: the server runs again; it goes on after %g quiet minutes" % (time.strftime("%H:%M"), a.quiet))
    except KeyboardInterrupt:
        say("stopped. The server %s" % ("runs" if running(p["server"]) else "DOES NOT RUN: " + shlex.join(["bin/bun-engine"] + again(p)[2:])))
        sys.exit(130)


if __name__ == "__main__":
    main()

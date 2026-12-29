#!/usr/bin/env python3
"""The night shift: "rusting tune" in slices, while nobody asks for anything.

usage: bin/bun-engine night [--quiet 30] [--minutes 20] [--server qwen] [--door http://127.0.0.1:8092] [--dry-run] [-- options of "rusting tune"]
       --quiet N     minutes in which nobody asked, before the server is stopped. They count anew after each slice
       --minutes N   how long one slice tunes. A try that has begun is finished, so it can be some minutes more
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
it. It ends nothing but this server and its own tuning, starts only when you start it, and never with the PC.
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


def end_tuning(t):
    """ends the tuning and the engine it tries, which are a session of their own"""
    for sig, seconds in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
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


def shift(p, a, quiet):
    """one slice. Returns "asked", "slice", "failed" or "gone" (no server afterwards)"""
    t, what = None, "slice"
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
        with open(LOG, "a") as log:
            t = subprocess.Popen(TUNE + ["rusting", "tune", "--minutes", "%g" % a.minutes] + a.tune, env=dict(os.environ, PYTHONUNBUFFERED="1", **p["env"]), stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=log, start_new_session=True)
        began = time.monotonic()
        while t.poll() is None:
            d = quiet.ask()
            if not d or d["waiting"]:
                what = "asked"
                say("somebody asks: the tuning ends, the server starts" if d else "the front door is gone, so nobody could knock: the tuning ends, the server starts")
                break
            if time.monotonic() - began > (a.minutes + 40) * MINUTE:  # one try may take long, but not that long
                say("the tuning does not come to an end: it is stopped")
                break
            time.sleep(min(LOOK, 0.3))
        if what == "slice" and t.returncode not in (0, 130, None):
            what = "failed"
    finally:
        calm(True)
        try:
            if t:
                end_tuning(t)
        finally:
            back = bring_back(p)
            calm(False)
    return what if back else "gone"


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
    say("after %g quiet minutes: stop %s, \"rusting tune --minutes %g%s\", then %s" % (a.quiet, p["server"], a.minutes, "".join(" " + shlex.quote(x) for x in a.tune), shlex.join(["bin/bun-engine"] + again(p)[2:])))
    if a.dry_run:
        return
    calm(False)
    since = time.monotonic() - 10 ** 9  # when the last slice ended
    try:
        while True:
            free = quiet.seconds()
            if free is None:
                die(quiet.why)
            if min(free, time.monotonic() - since) < a.quiet * MINUTE:
                time.sleep(LOOK)
                continue
            p = plan(p["server"])  # it may have been started anew with other options
            if not p:
                die("the server was stopped or is another one now")
            say("%s: nobody has asked for %.0f minutes. The tuning begins (%s)" % (time.strftime("%H:%M"), free / MINUTE, LOG))
            what = shift(p, a, quiet)
            since = time.monotonic()
            if what == "gone":
                sys.exit(1)
            if what == "failed":
                die("the tuning failed, the server runs again. The end of %s:\n%s" % (LOG, tail(8)))
            if (read(RUSTING + "/tune-state.json") or {}).get("done") and what == "slice":
                say("everything is tried. The server runs with what was fastest: bin/bun-engine rusting check compares the answers")
                return
            say("%s: the server runs again; the tuning goes on after %g quiet minutes" % (time.strftime("%H:%M"), a.quiet))
    except KeyboardInterrupt:
        say("stopped. The server %s" % ("runs" if running(p["server"]) else "DOES NOT RUN: " + shlex.join(["bin/bun-engine"] + again(p)[2:])))
        sys.exit(130)


if __name__ == "__main__":
    main()

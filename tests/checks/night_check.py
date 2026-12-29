#!/usr/bin/env python3
"""scripts/servers/night.py with the real "bun-engine start" and the real front door, and a stand-in for the engine and for "rusting tune": the slice begins only in quiet times, a request
ends it and is answered, and the server runs again after the end of a slice, a failure, Ctrl-C, "kill" and even "kill -9". No engine, no model, no card."""
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time

from quiet_standin import ROOT, D, Engine, aside, ask, until

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)), flush=True)
    if not ok:
        failed.append(name)


tmp = tempfile.TemporaryDirectory()
d = tmp.name
os.makedirs(d + "/rusting")
port, front = Engine().port, Engine().port  # two free ones
env = dict({k: v for k, v in os.environ.items() if k not in ("QUANT_NAME", "RUSTING_BIN")}, BUN_ENGINE_STATE=d + "/state", RUSTING_DIR=d + "/rusting", STANDIN=d, NIGHT_MINUTE="1", USERS_FILE=d + "/none",
           BUN_ENGINE_LAUNCH=shlex.join([sys.executable, ROOT + "/tests/checks/quiet_standin.py"]))
TOOL = [sys.executable, ROOT + "/bin/bun-engine"]


def tool(*words, **more):
    return subprocess.run(TOOL + list(words), capture_output=True, text=True, env=dict(env, **more), timeout=60)


def night(*words):
    return subprocess.Popen(TOOL + ["night", "--door", "http://127.0.0.1:%d" % front, *words], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)


def calls(word=None):
    try:
        with open(d + "/calls") as f:
            return [c for c in map(json.loads, f) if word is None or c["argv"][1] == word]
    except FileNotFoundError:
        return []


def tune(what):
    with open(d + "/tune", "w") as f:
        f.write(what)


def up():
    return D.engine_state(("127.0.0.1", port)) == "ok"


def runs(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rsplit(") ", 1)[1][0] != "Z"
    except OSError:
        return False


def child():
    with open(d + "/child") as f:
        return int(f.read())


OPTIONS = ["--ctx", "8192", "--", "--note", "two words"]
gate = subprocess.Popen(TOOL + ["door", "--port", str(front), "--engine", "http://127.0.0.1:%d" % port], stdout=subprocess.DEVNULL, env=env)
try:
    until(lambda: D.Quiet("http://127.0.0.1:%d" % front).ask())
    tune("slice")
    r = tool("night", "--door", "http://127.0.0.1:%d" % front)
    check("without a server there is nothing to do", r.returncode != 0 and "start qwen" in r.stderr, r.stdout + r.stderr)
    r = tool("start", "qwen", "--port", str(port), *OPTIONS, QUANT_NAME="UD-X")
    check("(the stand-in runs as the server)", r.returncode == 0 and up(), r.stdout + r.stderr)
    first = calls("run")[-1]
    r = tool("night", "--door", "http://127.0.0.1:9")
    check("without the front door it says how to start it", r.returncode != 0 and "start door" in r.stderr, r.stderr)
    r = tool("night", "--door", "http://127.0.0.1:%d" % front, "--dry-run", "--", "--ctx", "8192")
    check("--dry-run says what it would do and does nothing", r.returncode == 0 and "start qwen --port %d --ctx 8192 -- --note 'two words'" % port in r.stdout and '"rusting tune --minutes 20 --ctx 8192"' in r.stdout
          and len(calls()) == 1, r.stdout + r.stderr)
    check("--fresh is refused: every slice would begin anew", tool("night", "--", "--fresh").returncode != 0)

    # --- a slice, and the next one
    ask(front, {"messages": []})
    began = time.time()
    p = night("--quiet", "2", "--minutes", "3", "--", "--ctx", "8192")
    until(lambda: calls("tune"), 15)
    waited = calls("tune")[0]["at"] - began
    until(lambda: len(calls("run")) == 2 and up())
    second = calls("run")[-1]
    check("it begins only after the quiet time", waited > 1.5, waited)
    check("the server ends, the tuning runs, the server comes back with the same options", calls("tune")[0]["argv"] == ["rusting", "tune", "--minutes", "3", "--ctx", "8192"] and not runs(first["pid"])
          and second["argv"] == first["argv"] and second["quant"] == "UD-X" and calls("tune")[0]["quant"] == "UD-X", (first, second))
    tune("long")
    until(lambda: len(calls("tune")) == 2, 15)
    check("the next slice only after quiet again", calls("tune")[1]["at"] - second["at"] > 2)

    # --- somebody asks
    until(lambda: os.path.exists(d + "/child"))
    engine = child()
    t, got = aside(ask, front, {"messages": []})
    t.join(20)
    check("somebody asks: the tuning and its engine end, the server starts, the request is answered", got and got[0][0] == 200 and b"hello" in got[0][2] and not runs(calls("tune")[1]["pid"]) and not runs(engine)
          and calls("run")[-1]["argv"] == first["argv"], got)
    check("... within seconds, with this stand-in", got and got[0][3] < 8, got and got[0][3])

    # --- it is interrupted
    os.remove(d + "/child")
    for sig, name in ((signal.SIGINT, "Ctrl-C"), (signal.SIGTERM, "kill")):
        if p.poll() is not None:
            p = night("--quiet", "0.5", "--minutes", "3")
        n = len(calls("tune"))
        until(lambda: len(calls("tune")) > n and os.path.exists(d + "/child"), 20)
        engine = child()
        p.send_signal(sig)
        time.sleep(0.1)
        p.send_signal(sig)  # an impatient second time
        out = p.communicate(timeout=60)[0]
        check("%s in the middle, twice: the tuning ends, the server runs again" % name, p.returncode == 130 and up() and not runs(engine) and "The server runs" in out, out)
        os.remove(d + "/child")
    n = len(calls("tune"))
    p = night("--quiet", "0.5", "--minutes", "3")
    until(lambda: len(calls("tune")) > n and os.path.exists(d + "/child"), 20)
    p.kill()
    p.communicate()
    os.killpg(calls("tune")[-1]["pid"], signal.SIGKILL)
    down = not up()
    tune("done")
    p = night("--quiet", "0.5", "--minutes", "3")
    out = p.communicate(timeout=60)[0]
    check("\"kill -9\": the next night starts the server that was left", down and "its server starts first" in out and up() and calls("run")[-1]["argv"] == first["argv"], out)
    check("everything is tried: the night shift ends, the server runs", p.returncode == 0 and "everything is tried" in out and up(), out)

    # --- it goes wrong
    tune("fail")
    n = len(calls("tune"))
    p = night("--quiet", "0.5")
    out = p.communicate(timeout=60)[0]
    check("the tuning fails: said with its last lines, not tried all night, the server runs", p.returncode != 0 and "no model" in out and len(calls("tune")) == n + 1 and up(), out)
    tune("done")
    open(d + "/no-start", "w").close()
    out = night("--quiet", "0.5").communicate(timeout=60)[0]
    check("the server does not start at the first try: it is tried again", not os.path.exists(d + "/no-start") and up() and "everything is tried" in out, out)
    pid = calls("run")[-1]["pid"]
    with open("/proc/%d/status" % pid) as f:
        ignored = int(next(x for x in f if x.startswith("SigIgn:")).split()[1], 16)
    check("the server that comes back can be stopped as any other", not ignored & (1 << signal.SIGINT - 1 | 1 << signal.SIGTERM - 1 | 1 << signal.SIGHUP - 1) and tool("stop", "qwen").returncode == 0 and not runs(pid))
finally:
    tool("stop", "qwen")
    gate.terminate()
    gate.wait()
    tmp.cleanup()
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

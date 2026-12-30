#!/usr/bin/env python3
"""scripts/servers/night.py with the real "bun-engine start" and the real front door, and a stand-in for the engine and for "rusting tune": the slice begins only in quiet times, a request
ends it and is answered, and the server runs again after the end of a slice, a failure, Ctrl-C, "kill" and even "kill -9". The same for "--tests". No engine, no model, no card."""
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
            return [c for c in map(json.loads, f) if word is None or word in c["argv"][:2]]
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
gate = subprocess.Popen(TOOL + ["door", "--port", str(front), "--engine", "http://127.0.0.1:%d" % port], stdout=subprocess.DEVNULL, env=env, start_new_session=True)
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

    # --- the tests instead of the tuning
    check("(the server again)", tool("start", "qwen", "--port", str(port), *OPTIONS, QUANT_NAME="UD-X").returncode == 0 and up())
    first = calls("run")[-1]
    r = tool("night", "--tests", "--door", "http://127.0.0.1:%d" % front, "--dry-run")
    check("--tests --dry-run names the tuning and then the tests, in order", r.returncode == 0 and '"rusting tune --minutes 20"' in r.stdout and '"idletest" while the server runs, then "fieldtest", then "featuretest"' in r.stdout, r.stdout + r.stderr)
    ran = lambda n: [c["argv"] for c in calls()[n:] if c["argv"][0] != "rusting" or c["argv"][1] == "tune"]
    tune("done")
    n = len(calls())
    out = night("--tests", "--quiet", "0.5").communicate(timeout=60)[0]
    check("--tests: first the tuning, then idletest beside the running server, then fieldtest and featuretest, then the server comes back and the night ends",
          ran(n) == [["rusting", "tune", "--minutes", "20"], ["idletest", "--url", "http://127.0.0.1:%d" % port], ["fieldtest"], ["featuretest"]] and "tuning and tests are through" in out and up()
          and calls("run")[-1]["argv"] == first["argv"], (ran(n), out))
    tune("findings")
    out = night("--tests", "--quiet", "0.5").communicate(timeout=60)[0]
    check("a test that ends with failed cases is through, the next one runs", out.count("with problems that its report names") == 2 and "tuning and tests are through" in out and up(), out)
    tune("broken")
    n = len(calls())
    p = night("--tests", "--quiet", "0.5")
    out = p.communicate(timeout=60)[0]
    check("a test that does not get to its end: said with its last lines, the second is not started, the server runs", p.returncode != 0 and "the test failed" in out and "no model" in out
          and ["featuretest"] not in ran(n) and up(), out)
    tune("long-test")
    if os.path.exists(d + "/child"):
        os.remove(d + "/child")
    n = len(calls("fieldtest"))
    p = night("--tests", "--quiet", "0.5")
    until(lambda: len(calls("fieldtest")) > n and os.path.exists(d + "/child"), 20)
    engine = child()
    t, got = aside(ask, front, {"messages": []})
    t.join(30)
    check("somebody asks during a test: the test and its engine end, the server starts, the request is answered", got and got[0][0] == 200 and b"hello" in got[0][2] and not runs(calls("fieldtest")[-1]["pid"]) and not runs(engine), got)
    p.send_signal(signal.SIGINT)
    p.communicate(timeout=60)
    check("... and Ctrl-C ends the night, the server runs", p.returncode == 130 and up())

    # --- the switch: on until somebody says off; the web page asks every minute with "nightshift auto"
    def job():
        return json.loads(tool("status", "--json").stdout)["jobs"].get("night") or {}

    def due():
        r = tool("nightshift", "auto")
        return r, job().get("state") == "running"

    def behind_the_door():
        """what "start door" writes down; the door of this check leads to another port than the usual one, which "start door" cannot say"""
        with open("/proc/%d/stat" % gate.pid) as f, open("/proc/sys/kernel/random/boot_id") as b:
            start, boot = int(f.read().rsplit(") ", 1)[1].split()[19]), b.read().strip()
        with open(d + "/state/door.json", "w") as f:
            json.dump({"pid": gate.pid, "start": start, "boot": boot, "port": front, "url": "http://127.0.0.1:%d/v1" % front, "command": "door", "time": time.time(), "engine": None}, f)

    tune("done")
    os.remove(d + "/state/nightshift.tried")
    check("the switch is on without anybody touching it", tool("nightshift").stdout.startswith("nightshift: on") and json.loads(tool("status", "--json").stdout)["nightshift"] is True)
    r, started = due()
    check("without the front door before Qwen4 nothing starts, and nothing is said", r.returncode == 0 and not r.stdout and not started, r.stdout + r.stderr)
    behind_the_door()
    tool("nightshift", "off")
    r, started = due()
    check("switched off: nothing starts", not started and json.loads(tool("status", "--json").stdout)["nightshift"] is False, r.stdout + r.stderr)
    tool("nightshift", "on")
    r, started = due()
    check("switched on: it starts by itself", started, r.stdout + r.stderr)
    r, started = due()
    check("... once, not again while it runs", started and r.returncode == 0 and not r.stdout, r.stdout + r.stderr)
    r = tool("job", "stop", "night")
    check("\"Stop\" on the job turns the switch off, the server runs", tool("nightshift").stdout.startswith("nightshift: off") and job().get("state") != "running" and until(up, 30), r.stdout + r.stderr)
    tool("nightshift", "on")
    due()
    until(lambda: os.path.exists(d + "/state/nightshift.tried"), 120)
    check("through: not started again for the same commit", until(lambda: job().get("state") != "running", 30) and not due()[1], job())
    tool("nightshift", "on")
    check("... switched on again, it is", due()[1], job())
    tool("nightshift", "off")
    check("switched off while it runs: it ends, the server runs", job().get("state") != "running" and until(up, 30), job())
finally:
    tool("job", "stop", "night")
    tool("stop", "qwen")
    gate.terminate()
    gate.wait()
    tmp.cleanup()
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

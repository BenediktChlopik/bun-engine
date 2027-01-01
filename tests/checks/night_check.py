#!/usr/bin/env python3
"""scripts/servers/night.py with the real "bun-engine start" and the real front door, and a stand-in for the engine and for "rusting tune": the slice begins only in quiet times, a request
ends it and is answered, and the server runs again after the end of a slice, a failure, Ctrl-C, "kill" and even "kill -9". The same for "--tests". Then the cluster with a
model over several PCs: the real "start cluster", stand-ins for "cluster --rusting", "cluster tune" and ssh. No engine, no model, no card, no second PC."""
import contextlib
import io
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time

from quiet_standin import ROOT, D, Engine, aside, ask, until

import night as N  # the stand-in has put scripts/ on the import path

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)), flush=True)
    if not ok:
        failed.append(name)


tmp = tempfile.TemporaryDirectory()
d = tmp.name
os.makedirs(d + "/rusting")
port, front = Engine().port, Engine().port  # two free ones
env = dict({k: v for k, v in os.environ.items() if k not in ("QUANT_NAME", "RUSTING_BIN", "RUSTING_MODEL", "Q4_MODELS")}, BUN_ENGINE_STATE=d + "/state", RUSTING_DIR=d + "/rusting", STANDIN=d,
           NIGHT_MINUTE="1", USERS_FILE=d + "/none", SHARE_DIR=d + "/share", BUN_ENGINE_POOLS=d + "/pools.json", POOL_TUNE_DIR=d + "/pool-tune", CARDTEST_DIR=d + "/cardtest",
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


def back():
    """waits until the night is done with bringing the server back: it takes no Ctrl-C before that"""
    return until(lambda: not os.path.exists(d + "/state/night.json"), 30) and not time.sleep(0.5)


def job():
    return json.loads(tool("status", "--json").stdout)["jobs"].get("night") or {}


def due():
    r = tool("nightshift", "auto")
    return r, job().get("state") == "running"


def behind_the_door():
    """what "start door" writes down; the door of this check leads to a port of its own, which "start door" cannot say"""
    with open("/proc/%d/stat" % gate.pid) as f, open("/proc/sys/kernel/random/boot_id") as b:
        start, boot = int(f.read().rsplit(") ", 1)[1].split()[19]), b.read().strip()
    with open(d + "/state/door.json", "w") as f:
        json.dump({"pid": gate.pid, "start": start, "boot": boot, "port": front, "url": "http://127.0.0.1:%d/v1" % front,
                   "command": "door --engine http://127.0.0.1:%d" % port, "time": time.time(), "engine": None}, f)


# the ssh of the cluster's stand-in: a PC is free. With $STANDIN/playing (the tune "fail-playing" makes it) somebody plays on the helper, once; then the game is over and the next slice works
SSH = """#!/bin/sh
while [ "$1" = -o ]; do shift 2; done
if [ "$1" = me@gaming ] && [ -e "$STANDIN/playing" ]; then rm "$STANDIN/playing"; echo done > "$STANDIN/tune"; echo "busy: cs2"; exit 75; fi
exit 0
"""


def state():
    """{model: its state} of the cluster that runs"""
    try:
        with open(d + "/state/pool.state.json") as f:
            return {n: m["state"] for n, m in json.load(f)["models"].items()}
    except (OSError, ValueError):
        return {}


def cluster_up():
    return up() and state().get("qwen") == "ready" and state().get("small") == "ready"


def starts():
    """how often the model over all PCs was started"""
    return len(calls("--rusting"))


def forget_child():
    if os.path.exists(d + "/child"):
        os.remove(d + "/child")


def night_to_the_end(*words):
    """(exit code, output, the tuning and test calls) of a night that ends by itself"""
    n = len(calls())
    p = night("--quiet", "0.5", *words)
    out = p.communicate(timeout=120)[0]
    ran = [c["argv"] for c in calls()[n:] if c["argv"][0] in ("idletest", "fieldtest", "featuretest", "cardtest") or c["argv"][:2] == ["cluster", "tune"]]
    return p.returncode, out, ran


def night_in_a_slice():
    """a night whose "cluster tune" runs and does not end"""
    tune("long")
    forget_child()
    n = len(calls("tune"))
    p = night("--quiet", "0.5", "--minutes", "3")
    until(lambda: len(calls("tune")) > n and os.path.exists(d + "/child"), 30)
    return p


def set_up_the_cluster():
    with open(d + "/pools.json", "w") as f:  # "small" runs on this PC alone ("rpc": false), "qwen" over all PCs
        json.dump({"port": port, "pools": {"qwen": {"engine": "rusting", "gpus": [0]}, "small": {"engine": "rusting", "gpus": [1], "rpc": False}},
                   "pcs": {"files": "me@laptop", "helpers": ["me@gaming"]}}, f)
    os.makedirs(d + "/bin")
    with open(d + "/bin/ssh", "w") as f:
        f.write(SSH)
    os.chmod(d + "/bin/ssh", 0o755)
    env.update(POOLS_LAUNCH=env["BUN_ENGINE_LAUNCH"], PATH=d + "/bin" + os.pathsep + env["PATH"], RUSTING_MODEL=d + "/model.gguf")
    for name in ("nightshift.tried", "night.json", "door.json"):
        if os.path.exists(d + "/state/" + name):
            os.remove(d + "/state/" + name)


def the_cluster():
    set_up_the_cluster()
    other = Engine().port
    r = tool("start", "door", "--port", str(other), "--no-wait")
    with open(d + "/state/door.json") as f:
        command = json.load(f)["command"]
    check("\"start door\" with a model over several PCs set up leads to the cluster's port", "--engine http://127.0.0.1:%d" % port in command and "for the cluster" in r.stdout, (command, r.stdout + r.stderr))
    tool("stop", "door")
    behind_the_door()
    r = tool("start", "cluster")
    check("(the cluster runs, its model over several PCs by \"cluster --rusting\")", r.returncode == 0 and cluster_up() and calls("--rusting")[-1]["argv"][:5] == ["cluster", "--rusting", "me@laptop", "--helper", "me@gaming"]
          and "leads elsewhere" not in r.stdout, r.stdout + r.stderr)
    r = tool("night", "--tests", "--door", "http://127.0.0.1:%d" % front, "--dry-run")
    check("--dry-run for the cluster: idletest pool first, then cluster tune, then start pool; the tests with the model left out", r.returncode == 0 and 'first "idletest pool" while the cluster runs' in r.stdout
          and '"cluster tune --minutes 20 --lossy"' in r.stdout and "bin/bun-engine start pool" in r.stdout and "are left out" in r.stdout and d + "/model.gguf" in r.stdout, r.stdout + r.stderr)
    the_cluster_tests()
    the_cluster_is_interrupted()
    the_cluster_goes_wrong()
    the_cluster_waits()
    the_cluster_switch()


def more_pcs_beside_qwen():
    """Qwen4 runs alone here, but other PCs are set up: the night tunes them together, too"""
    with open(d + "/pools.json", "w") as f:
        json.dump({"pools": {"qwen": {"engine": "rusting", "gpus": [0]}}, "pcs": {"files": "me@laptop", "helpers": ["me@gaming"]}}, f)
    tune("done")
    r = tool("night", "--tests", "--door", "http://127.0.0.1:%d" % front, "--dry-run")
    check("other PCs are set up: --dry-run names \"cluster tune\" after the tuning of this PC", r.returncode == 0 and 'then "cluster tune" with the other PCs' in r.stdout, r.stdout + r.stderr)
    n = len(calls())
    out = night("--tests", "--quiet", "0.5").communicate(timeout=120)[0]
    ran = [c["argv"][:3] for c in calls()[n:] if c["argv"][0] != "rusting" or c["argv"][1] == "tune"]
    check("... and the night runs it between that tuning and the tests", ran == [["rusting", "tune", "--minutes"], ["cluster", "tune", "--minutes"], ["idletest", "--url", "http://127.0.0.1:%d" % port], ["bench", "qwen"], ["jepa", "bench", "--url"], ["fieldtest"], ["featuretest"], ["cardtest"]]
          and "everything is tried for the PCs together" in out and "tuning and tests are through" in out and up(), (ran, out))
    os.remove(d + "/pools.json")


def the_cluster_tests():
    tune("done")
    n = starts()
    code, out, ran = night_to_the_end("--tests")
    check("--tests with the cluster: idletest pool, the cluster stops, cluster tune, the cluster starts again; no fieldtest without the model",
          code == 0 and ran == [["idletest", "pool", "--url", "http://127.0.0.1:%d" % port], ["cluster", "tune", "--minutes", "20", "--lossy"]] and starts() == n + 1 and cluster_up()
          and "tuning and tests are through" in out and "REPORT-pool.md" in out and os.path.exists(d + "/state/nightshift.tried"), (ran, out))
    with open(d + "/rustingstrata", "w") as f:  # a build that knows a switch over three PCs (benchmarks/night_switches.py)
        f.write("STRATA_RPC_GUESS_FIRST")
    env["RUSTING_BIN"] = d + "/rustingstrata"
    code, out, ran = night_to_the_end("--tests")
    del env["RUSTING_BIN"]
    check("... with a build that knows a switch over these PCs, cardtest runs what needs no model here", code == 0 and [x[0] for x in ran] == ["idletest", "cluster", "cardtest"]
          and ran[-1] == ["cardtest", "--cluster"] and cluster_up() and "cardtest --cluster" in out, (ran, out))
    open(d + "/model.gguf", "w").close()
    code, out, ran = night_to_the_end("--tests")
    check("... with the model on this PC fieldtest, featuretest and all of cardtest run too", code == 0 and [x[0] for x in ran] == ["idletest", "cluster", "fieldtest", "featuretest", "cardtest"] and ran[-1] == ["cardtest"]
          and cluster_up() and "are left out" not in out, (ran, out))
    os.remove(d + "/model.gguf")


def the_cluster_is_interrupted():
    p = night_in_a_slice()
    engine, down = child(), not up()
    t, got = aside(ask, front, {"model": "qwen", "messages": []})
    t.join(60)
    check("somebody asks: cluster tune ends by Ctrl-C with what it started, the cluster starts, the request waits for the model and is answered",
          down and got and got[0][0] == 200 and b"hello" in got[0][2] and not runs(calls("tune")[-1]["pid"]) and not runs(engine) and until(cluster_up, 30), got)
    back()
    p.send_signal(signal.SIGINT)
    out = p.communicate(timeout=60)[0]
    check("... and Ctrl-C ends the night, the cluster runs", p.returncode == 130 and cluster_up() and "The server runs" in out, out)
    p = night_in_a_slice()
    p.kill()
    p.communicate()
    os.kill(child(), signal.SIGKILL)
    os.killpg(calls("tune")[-1]["pid"], signal.SIGKILL)
    down = not up()
    tune("done")
    code, out, ran = night_to_the_end()
    check("\"kill -9\": the next night starts the cluster that was left", down and "its server starts first" in out and code == 0 and cluster_up() and "everything is tried" in out, out)


def the_cluster_goes_wrong():
    tune("game")
    code, out, ran = night_to_the_end()
    check("a slice that a game spoiled, as it says: no failure, the next slice comes", code == 0 and len(ran) == 2 and "a game was in the way: game    : cs2 on me@gaming" in out
          and "no failure" in out and "everything is tried" in out and cluster_up(), (ran, out))
    tune("fail-playing")
    code, out, ran = night_to_the_end()
    check("a slice that did not work while somebody plays on a helper: no failure either", code == 0 and len(ran) == 2 and "a game was in the way: cs2 on me@gaming" in out and "everything is tried" in out and cluster_up(), (ran, out))
    tune("fail")
    code, out, ran = night_to_the_end()
    check("cluster tune fails without a game: tried once more, then said with its last lines, the cluster runs", code != 0 and len(ran) == 2 and "tried once more" in out and "the tuning failed" in out
          and "a PC broke off" in out and cluster_up(), (ran, out))
    tune("done")
    open(d + "/no-cluster", "w").close()
    n = starts()
    code, out, ran = night_to_the_end()
    check("the model over the PCs does not start at the first try: all of the cluster starts anew", code == 0 and not os.path.exists(d + "/no-cluster") and starts() == n + 2 and cluster_up(), (out, state()))


def the_cluster_waits():
    tune("done")
    log = d + "/state/pool-qwen.log"
    with open(log, "a") as f:
        f.write("game    : cs2 on me@gaming: it is left out until it is over\n")
    n, slices = starts(), len(calls("tune"))
    p = night("--quiet", "0.5")
    time.sleep(3)
    waited = (starts(), len(calls("tune")))
    with open(log, "a") as f:
        f.write("back    : me@gaming is free again\n")
    out = p.communicate(timeout=120)[0]
    check("the cluster goes without a helper: the tuning waits and does not stop the cluster; one slice once the helper is back",
          waited == (n, slices) and p.returncode == 0 and "the tuning waits: cs2 on me@gaming" in out and len(calls("tune")) == slices + 1 and cluster_up(), (waited, (n, slices), out))


def the_cluster_switch():
    quiet = N.ClusterQuiet("http://127.0.0.1:%d" % front)
    ask(front, {"model": "qwen", "messages": []})
    until(lambda: (quiet.seconds() or 0) > 3.5, 15)
    calm = quiet.seconds()
    ask(port, {"model": "qwen", "messages": []})
    past = quiet.seconds()
    check("the cluster's log counts too: a request past the door ends the quiet", calm > 3.5 and past is not None and past < 2, (calm, past, quiet.why))
    tool("nightshift", "on")
    r, started = due()
    check("the switch starts it for the cluster, too", started, (r.stdout + r.stderr, job()))
    tool("nightshift", "off")
    check("... and off, the cluster runs", job().get("state") != "running" and until(cluster_up, 60), job())
    r = tool("stop", "cluster")
    check("(the cluster stops)", r.returncode == 0 and not up() and until(lambda: not any(runs(c["pid"]) for c in calls("--rusting")), 30), r.stdout + r.stderr)


def new_switches_left():
    """"cardtest" used up its minutes for the new switches (benchmarks/cardtest.py): the night waits and calls it again in the next one"""
    os.makedirs(d + "/cardtest", exist_ok=True)

    def noted(night_of):
        with open(d + "/cardtest/new-budget.json", "w") as f:
            json.dump({"night": night_of, "spent": 130, "open": True, "took": {}}, f)

    tune("done")
    noted(time.strftime("%Y-%m-%d", time.localtime(time.time() - 12 * 3600)))
    n = len(calls("cardtest"))
    p = night("--tests", "--quiet", "0.5")
    until(lambda: len(calls("cardtest")) > n and up(), 60)
    time.sleep(8)  # many quiet times of half a second
    check("new switches left for the next night: the night goes on, the server runs, cardtest is not called again in this one",
          p.poll() is None and len(calls("cardtest")) == n + 1 and up(), calls("cardtest")[n:])
    noted("2000-01-01")  # what is noted is from an earlier night: the next one has begun
    until(lambda: len(calls("cardtest")) > n + 1, 30)
    out = p.communicate(timeout=60)[0]
    check("... and in the next night it is, and then the night ends", p.returncode == 0 and len(calls("cardtest")) == n + 2 and "left for the next night" in out and up(), out)
    os.remove(d + "/cardtest/new-budget.json")


def during_a_test():
    """a night in the middle of a test, with the test's own engine in a session of its own: (the night, that engine)"""
    if os.path.exists(d + "/child"):
        os.remove(d + "/child")
    n = len(calls("fieldtest"))
    p = night("--tests", "--quiet", "0.5")
    until(lambda: len(calls("fieldtest")) > n and os.path.exists(d + "/child"), 20)
    return p, child()


def something_else_goes_first():
    p, engine = during_a_test()
    r = tool("start", "qwen", "--port", str(port))
    check("you start the server during a test: the run and the engine it left end, the server is back when \"start\" returns",
          r.returncode == 0 and "the night shift has started it again" in r.stdout and up() and not runs(engine) and not runs(calls("fieldtest")[-1]["pid"]), r.stdout + r.stderr)
    p.send_signal(signal.SIGINT)
    p.communicate(timeout=60)
    p, engine = during_a_test()
    os.makedirs(d + "/share/hold", exist_ok=True)
    with open(d + "/share/hold/check", "w") as f:  # as "share pause" or a game started with "share play"
        json.dump({"text": "a game"}, f)
    check("a game during a test: the run and its engine end, the server comes back", until(lambda: up() and not runs(engine), 40))
    n = len(calls("fieldtest"))
    time.sleep(2)
    check("... and while the game runs no further run begins", len(calls("fieldtest")) == n and up())
    p.send_signal(signal.SIGINT)
    out = p.communicate(timeout=60)[0]
    check("... said why, and Ctrl-C ends the night", p.returncode == 130 and "a game" in out and up(), out)
    os.remove(d + "/share/hold/check")


OPTIONS = ["--ctx", "8192", "--", "--note", "two words"]
# not written down as a door in a terminal (BUN_ENGINE_INTERNAL): behind_the_door() does that, when the check wants a door to be there
gate = subprocess.Popen(TOOL + ["door", "--port", str(front), "--engine", "http://127.0.0.1:%d" % port], stdout=subprocess.DEVNULL, env=dict(env, BUN_ENGINE_INTERNAL="1"), start_new_session=True)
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
    check("--dry-run says what it would do and does nothing", r.returncode == 0 and "start qwen --port %d --ctx 8192 -- --note 'two words'" % port in r.stdout and '"rusting tune --minutes 20 --lossy --ctx 8192"' in r.stdout
          and "answers : CAN DIFFER" in r.stdout and len(calls()) == 1, r.stdout + r.stderr)
    check("--fresh is refused: every slice would begin anew", tool("night", "--", "--fresh").returncode != 0)
    r = tool("night", "--", "--lossy")
    check("--lossy behind \"--\" is refused: the tuning has it by itself", r.returncode != 0 and "--no-lossy" in r.stderr, r.stdout + r.stderr)
    dry = lambda *more: tool("night", "--door", "http://127.0.0.1:%d" % front, "--dry-run", *more).stdout
    without = lambda out: '"rusting tune --minutes 20"' in out and "runs without --lossy" in out and "CAN DIFFER" not in out
    out = dry("--no-lossy")
    check("--no-lossy: the tuning without --lossy", without(out), out)
    r, out = tool("nightshift", "lossy", "off"), dry()
    check("\"nightshift lossy off\": so does every night from then on", r.returncode == 0 and "runs without --lossy" in r.stdout and without(out), r.stdout + r.stderr + out)
    r, out = tool("nightshift", "lossy", "on"), dry()
    check("... until \"lossy on\"; \"lossy\" alone says how", "can differ" in r.stdout and "CAN DIFFER" in out and tool("nightshift", "lossy").returncode != 0, r.stdout + r.stderr + out)
    with open(d + "/rusting/start-tuned.sh", "w") as f:  # as "rusting tune --lossy" writes it
        f.write("#!/usr/bin/env bash\n# x (--lossy)\nBUN_ENGINE_LOSSY='STRATA_SK=4' exec x rusting run \"$@\"\n")
    with open(d + "/differ.json", "w") as f:
        json.dump({"pcs": {"files": "me@a"}, "pools": {"q": {"engine": "rusting", "gpus": [0], "over_pcs": {"pcs": ["me@a"], "lossy": {"--kv": "q4"}}}}}, f)
    said, N.RUSTING = io.StringIO(), d + "/rusting"
    with contextlib.redirect_stdout(said):
        N.answers({"server": "qwen"})
        N.answers({"server": "pool", "file": d + "/differ.json", "split": ["q"]})
    os.remove(d + "/rusting/start-tuned.sh")
    check("after the tuning the log names the settings with which answers can differ, on one PC and in the cluster",
          said.getvalue().count("answers : can differ") == 2 and "STRATA_SK=4" in said.getvalue() and "--kv q4" in said.getvalue(), said.getvalue())

    # --- a slice, and the next one
    ask(front, {"messages": []})
    began = time.time()
    p = night("--quiet", "2", "--minutes", "3", "--", "--ctx", "8192")
    until(lambda: calls("tune"), 15)
    waited = calls("tune")[0]["at"] - began
    until(lambda: len(calls("run")) == 2 and up())
    second = calls("run")[-1]
    check("it begins only after the quiet time", waited > 1.5, waited)
    check("the server ends, the tuning runs, the server comes back with the same options", calls("tune")[0]["argv"] == ["rusting", "tune", "--minutes", "3", "--lossy", "--ctx", "8192"] and not runs(first["pid"])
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
    check("--tests --dry-run names the tuning and then the tests, in order", r.returncode == 0 and '"rusting tune --minutes 20 --lossy"' in r.stdout and '"idletest" while the server runs, then "fieldtest", then "featuretest", then "cardtest"' in r.stdout, r.stdout + r.stderr)
    ran = lambda n: [c["argv"] for c in calls()[n:] if c["argv"][0] != "rusting" or c["argv"][1] == "tune"]
    tune("done")
    n = len(calls())
    out = night("--tests", "--quiet", "0.5").communicate(timeout=60)[0]
    url = "http://127.0.0.1:%d" % port
    asked = [["bench", "qwen"], ["jepa", "bench", "--url", url], ["pool", "talk", "--check"]]  # the experiments that ask the running server
    check("--tests: first the tuning, then idletest and the experiments beside the running server, then fieldtest, featuretest and cardtest, then the server comes back and the night ends",
          ran(n) == [["rusting", "tune", "--minutes", "20", "--lossy"], ["idletest", "--url", url], *asked, ["fieldtest"], ["featuretest"], ["cardtest"]] and "tuning and tests are through" in out and up()
          and calls("run")[-1]["argv"] == first["argv"], (ran(n), out))
    new_switches_left()
    tune("findings")
    out = night("--tests", "--quiet", "0.5").communicate(timeout=60)[0]
    check("a test that ends with failed cases is through, the next one runs", out.count("with problems that its report names") == 3 and "tuning and tests are through" in out and up(), out)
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
    back()
    p.send_signal(signal.SIGINT)
    p.communicate(timeout=60)
    check("... and Ctrl-C ends the night, the server runs", p.returncode == 130 and up())
    something_else_goes_first()

    # --- the switch: on until somebody says off; the web page asks every minute with "nightshift auto"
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
    more_pcs_beside_qwen()
    check("(the server stops)", tool("stop", "qwen").returncode == 0 and not up())
    the_cluster()
finally:
    tool("job", "stop", "night")
    tool("stop", "qwen")
    tool("stop", "pool")
    gate.terminate()
    gate.wait()
    tmp.cleanup()
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

#!/usr/bin/env python3
"""The night shift: "rusting tune" in slices, with --tests also "idletest", "fieldtest", "featuretest" and "cardtest" after it, while nobody asks for anything.

usage: bin/bun-engine night [--tests] [--quiet 30] [--minutes 20] [--server qwen|cluster] [--door http://127.0.0.1:8092] [--no-lossy] [--dry-run] [-- options of "rusting tune"]
       --tests       when everything is tried, go on: "idletest", which only watches the running server for 10 minutes, then "fieldtest" and
                     "featuretest" in quiet times with the server stopped, then "cardtest": the open points that need a graphics card
                     (runs/cardtest/REPORT.md).
                     Also the tests and experiments that the web page once had as buttons: "bench", "rusting load", "math bench" (if set up),
                     "jepa bench" and "pool talk --check" (without a pool) ask the running server; "rusting check", the comparison "rusting tune --jepa" and the simulated
                     arm run with it stopped (the last two need torch and transformers, once). What they said: night-tests.md beside night.log. With "idletest" also runs/idletest/DAY.md: where the server's time went ("logs --day") and its models. A test is not cut into slices: it goes on until it is through or somebody asks. They go on the next time
                     where they stopped, but the step, case or command that ran begins anew: some take hours and need as long a quiet time. After an
                     update of the repository they start over. Behind "--": options of "rusting tune" and "rusting run"
       --server      qwen, rusting or cluster ("pool"): which server of "bun-engine start"; without it the one that runs
       --dry-run     only says what it would stop and start again
       --no-lossy    the tuning without "--lossy". For the run that the web page starts: "bin/bun-engine nightshift lossy off"

ANSWERS CAN DIFFER: unless you say otherwise, both tunings run with "--lossy". Settings with which answers differ from the usual ones (and can get worse) are tried
and kept where faster, and the server starts with them from then on. The log, the start file, each start and "status" name them. A tuning without "--lossy" takes
none of them over; until one has written its settings, those of an earlier night stay.

What it needs: Qwen4 on RustingStrata, started with "bin/bun-engine start qwen", and the front door before it ("start door"), with your programs behind the door.
What it does:  waits for quiet, stops the server, runs "rusting tune --minutes 20", starts the server again with the same options. "rusting tune" goes on the next
               time where it stopped. When it has tried everything, the night shift ends.
If somebody asks meanwhile, the door holds the request, the tuning ends at once and the server starts. That took 10 seconds on a laptop with the model still in RAM
(one start, by its owner's log); from the disk it takes longer. A program that asks the engine at its own port, past the door, finds nobody there during a slice.

A game, "share pause" or another program that loads the card ends a run the same way, and so does a server, a job or a measuring command that you start: your
command waits until the server is back. While one of these holds the card no run begins.

The cluster ("start cluster") with a model over several PCs ("cluster pcs") works the same way, with these differences. The door has to lead to the cluster's port,
8000: "start door" does that by itself while the cluster runs or is set up. With --tests "idletest pool" watches every PC first, while the cluster runs. The
slices are "cluster tune --minutes 20" (its options, if any, behind "--"; it leaves no PC out, #134), until runs/pool-tune/best.json says "finished". "fieldtest", "featuretest" and "cardtest" need the
model file on this PC and are left out without it; only where a switch of benchmarks/night_switches.py is over several PCs, "cardtest --cluster" runs then.
While the cluster goes without a helper (a game, no answer), no slice begins and the cluster is not stopped. A slice that a game spoiled is no failure and is tried again later; so is one other slice that does not work,
the second one in a row ends the night. Starting the cluster again takes as long as any start of it; requests wait meanwhile.

A cluster that a systemd service of your own runs ("pool up" in it) counts too: the night shift stops that service for a slice and starts it again with
"systemctl --user start".

With --tests, and other PCs set up ("cluster pcs", or copies that an earlier "cluster tune" was told), "cluster tune --minutes 20" follows the tuning of this PC in
quiet times, until runs/pool-tune/best.json says "finished". The other PCs' cards have to be free then. If it does not work, the night goes on with the tests; a game
on one of the PCs is no failure and it is tried again.

What it costs: chats that the engine had put aside in RAM are gone after a slice, and the next message reads its chat anew ("start qwen --shelf 8" keeps them on the
SSD). The server starts with the best settings found so far, if you gave none of your own.
The server is started again whatever happens: at the end, after Ctrl-C, "kill" or an error. Only "kill -9" or a power cut prevents that; the next "night" makes up for
it. It ends nothing but this server and its own tuning or test. In a terminal it runs only when you start it. The web page's server starts "night --tests" by itself
while its switch "Tune and test while nobody asks" is on, which it is until you turn it off ("bin/bun-engine nightshift off"), once for each commit.
Checked with stand-ins (tests/checks/night_check.py), not with an engine, a card or a second PC."""
import argparse
import importlib.util
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
from code_commit import code_commit  # noqa: E402  documents alone start nothing over
import door  # noqa: E402  whether it is quiet, and whether somebody waits
import embed_models  # noqa: E402  the embedding models that are downloaded
import math_tool  # noqa: E402  whether the mathematics tool is set up
import live  # noqa: E402
import night_guard  # noqa: E402  games, your own use of the card, and what a run left behind
import pools_plan  # noqa: E402  which model of the pool file is split over several PCs
import ports  # noqa: E402  every standard port, in one place
import qwen4_files  # noqa: E402
import rusting_tuned  # noqa: E402  which settings of a start file change answers
import users  # noqa: E402  keys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE = os.environ.get("BUN_ENGINE_STATE") or ROOT + "/runs/cli"
RUSTING = os.environ.get("RUSTING_DIR") or ROOT + "/runs/rusting"
POOLTUNE = os.environ.get("POOL_TUNE_DIR") or ROOT + "/runs/pool-tune"  # where "cluster tune" keeps best.json
POOLS = os.path.abspath(os.environ.get("BUN_ENGINE_POOLS") or ROOT + "/runs/pools.json")
TOOL = [sys.executable, ROOT + "/bin/bun-engine"]
TUNE = shlex.split(os.environ.get("BUN_ENGINE_LAUNCH", "")) or TOOL  # the tests replace it
NOTE, LOG = STATE + "/night.json", STATE + "/night.log"
YIELD = STATE + "/night.yield"  # written when you start something that needs the card (cli_jobs.py)
LOSSY_OFF = STATE + "/nightshift.lossy-off"  # there after "nightshift lossy off" (cli_jobs.py): the tuning without --lossy
TESTS = ("tune", "clustertune", "idletest", "measure", "check", "fieldtest", "featuretest", "cardtest", "jepa", "arm")  # what "--tests" does, in this order
# The check of the tuned settings and the experiments: the words behind "bin/bun-engine", or a script of this repository. Whatever they find, the night goes on
OWN = {"check": ["rusting", "check"], "jepa": ["rusting", "tune", "--jepa"], "arm": ["research_notes/jepa_vla/jepa_vla.py", "all", "--out", "runs/jepa_vla"]}
REPORT = STATE + "/night-tests.md"  # what "measure" and the steps of OWN said
TRIED = STATE + "/nightshift.tried"  # for which commit all of it was through, or did not work: "nightshift auto" starts no second run of it
MINUTE = float(os.environ.get("NIGHT_MINUTE", 60))  # seconds; the tests take less
LOOK = min(5, MINUTE / 12)
# What a server was started with beside its options. Not all of its environment: the launcher adds the engine's switches there, and they would then count as yours
CARRY = ("QUANT_NAME", "Q4_MODELS", "Q4_HOST", "RUSTING_DIR", "RUSTING_BIN", "RUSTING_MODEL", "CARDS", "BUN_ENGINE_POOLS")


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


def split_models(s, file):
    """the models of the running pool that several PCs compute together ("pcs" in the pool file): loaded, or to be loaded on request"""
    cfg, state = read(file) or {}, read(STATE + "/pool.state.json") or {}
    loaded = state.get("models", {}) if state.get("pid") == s["pid"] else {}
    return [n for n, m in cfg.get("pools", {}).items() if pools_plan.split(cfg, m) and (n in loaded or not m.get("off") or cfg.get("auto"))]


def plan(name):
    """{"server", "port", "options", "env"}: how the running server starts again; None if it does not run, or is none that the night shift knows.
    "pool" is the cluster, if a model of it is one over several PCs; then also "split": the names of those, and "file": the pool file"""
    s = running(name)
    if name == "pool" and not s:
        return service_plan()
    if not s or s.get("terminal"):  # one in a terminal cannot be started again as it was
        return None
    words = shlex.split(s["command"])
    if name == "pool":  # "python3 pools.py up [--llama] FILE"
        split = [] if "--llama" in words else split_models(s, words[-1])
        if not split:
            return None
        got = {"options": [], "split": split, "file": words[-1]}
    else:
        at = words.index("--port")  # "bun-engine start" writes: launcher, --port N, the options it was given
        if "--muse" in words or not ("rusting" in words[:at] or words[0] == "bash" and "/start-tuned" in words[1]):
            return None
        got = {"options": words[at + 2:]}
    return dict(got, server=name, port=s["port"], env=carried(s["pid"]), pid=s["pid"])


def carried(pid):
    try:
        with open("/proc/%d/environ" % pid, "rb") as f:
            return {k: v for k, v in (x.split("=", 1) for x in f.read().decode(errors="replace").split("\0") if "=" in x) if k in CARRY}
    except OSError:
        return {}


def service_plan():
    """as plan("pool"), for a cluster that a systemd service of your own runs: "unit" is stopped and started with systemctl"""
    u = night_guard.cli_jobs.pool_service()
    split = split_models(u, u["file"]) if u else []
    if not split:
        return None
    return {"server": "pool", "unit": u["unit"], "pid": u["pid"], "port": (read(u["file"]) or {}).get("port", ports.POOL), "options": [], "split": split,
            "file": u["file"], "env": carried(u["pid"])}


def again(p):
    """the command that starts it"""
    if p.get("unit"):
        return ["systemctl", "--user", "start", p["unit"]]
    if p["server"] == "pool":  # it takes no port and no options: they are in the pool file
        return TOOL + ["start", "pool"]
    return TOOL + ["start", p["server"], "--port", str(p["port"])] + p["options"]


def typed(p):
    """again(), as you would type it"""
    return shlex.join(again(p) if p.get("unit") else ["bin/bun-engine"] + again(p)[2:])


def lame(p):
    """True: the cluster's pool server runs, but a model of it that is split over the PCs has ended: a PC was not ready. Then all of it starts anew"""
    s = running("pool") if p["server"] == "pool" else None
    state = (read(STATE + "/pool.state.json") or {}) if s else {}
    return bool(s) and state.get("pid") == s["pid"] and any(state["models"].get(n, {}).get("state") == "ended" for n in p.get("split", ()))


def bring_back(p):
    """starts the server; tries it five times, because a card can hold the memory of what just ended for a moment. True: it answers"""
    here = ("127.0.0.1", p["port"])
    for i in range(5):
        if lame(p):
            with open(LOG, "a") as log:
                subprocess.call(TOOL + ["stop", "pool"], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        elif door.engine_state(here) == "ok":  # also: somebody else was faster
            forget()
            return True
        with open(LOG, "a") as log:  # a session of its own: Ctrl-C in this terminal must not end it before the server is on its way
            code = subprocess.call(again(p), env=dict(os.environ, **p["env"]), stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        if (code == 0 or running(p["server"])) and not lame(p):
            forget()
            return True
        time.sleep(LOOK * (6 if p["server"] == "pool" else 1))  # the other PCs may need longer to let go of their cards and ports
    print("\nnight   : THE SERVER DID NOT START AGAIN. The reason is at the end of %s. Start it with:\n%s" % (LOG, typed(p)), file=sys.stderr, flush=True)
    return False


def forget():
    if os.path.exists(NOTE):
        os.remove(NOTE)


TUNED = ((signal.SIGTERM, 20), (signal.SIGKILL, 10))
# a test, and "cluster tune" on every PC, end their own engines, which are in sessions of their own, only on Ctrl-C; this is within the time that "job stop" gives us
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


def work(p, a, name):
    """the words behind "bin/bun-engine" that run while the server is stopped"""
    lossy = ["--lossy"] if a.lossy else []
    if name in OWN:
        return list(OWN[name])
    if name == "clustertune":  # beside Qwen4 alone: the options behind "--" are those of this PC's tuning, not of this one
        return ["cluster", "tune", "--minutes", "%g" % a.minutes] + lossy
    if name != "tune":
        only = ["--cluster"] if name == "cardtest" and getattr(a, "no_model", False) else []  # tests_for()
        return [name] + only + (["--"] + a.tune if a.tune else [])
    return ["cluster" if p["server"] == "pool" else "rusting", "tune", "--minutes", "%g" % a.minutes] + lossy + a.tune


def begin(p, a, name):
    with open(LOG, "a") as log:
        env = dict(os.environ, PYTHONUNBUFFERED="1", **p["env"], **{night_guard.RUN: str(os.getpid())})
        if work(p, a, name)[0] == "cluster":  # at night also where the time of a token goes (patch 71, runs/pool-tune/rpc-times.log)
            env.setdefault("STRATA_RPC_TIMES", "1")
        words = work(p, a, name)
        cmd = [sys.executable, ROOT + "/" + words[0]] + words[1:] if words[0].endswith(".py") else TUNE + words
        return subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


def games():
    """who else needs the card; our own engines and servers are none of those"""
    return night_guard.Games("%s=%d" % (night_guard.RUN, os.getpid()), "BUN_ENGINE_SERVER=", every=min(3, LOOK))


def watch(t, a, quiet, name, others):
    """waits while it runs. "asked": somebody waits, starts something or plays, or nobody could knock; "slice": it ended, or a tuning took far longer
    than its slice"""
    began, what = time.monotonic(), "the tuning" if name == "tune" else "the test"
    while t.poll() is None:
        why = "you start something" if os.path.exists(YIELD) else others.why() and "the card is needed (%s)" % others.why()
        if why:
            say("%s: %s ends, the server starts" % (why, what))
            return "asked"
        d = quiet.ask()
        if not d or d["waiting"]:
            say("somebody asks: %s ends, the server starts" % what if d else "the front door is gone, so nobody could knock: %s ends, the server starts" % what)
            return "asked"
        if name in ("tune", "clustertune") and time.monotonic() - began > (a.minutes + 40) * MINUTE:  # one try may take long, but not that long
            say("the tuning does not come to an end: it is stopped")
            break
        time.sleep(min(LOOK, 0.3))
    return "slice"


def stop_server(p):
    """ends the server. A Ctrl-C or "kill" meanwhile waits until it is down: bring_back() would find a cluster that is still ending, and leave it at that"""
    asked, was = [], {x: signal.getsignal(x) for x in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    for x in was:
        signal.signal(x, lambda *_: asked.append(1))
    try:
        if not p.get("unit"):
            try:
                os.killpg(p["pid"], signal.SIGTERM)  # at once: nobody asked a moment ago
            except ProcessLookupError:
                pass
        with open(LOG, "w") as log:
            subprocess.call(["systemctl", "--user", "stop", p["unit"]] if p.get("unit") else TOOL + ["stop", p["server"]], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    finally:
        for x, handler in was.items():
            signal.signal(x, handler)
    if asked:
        raise KeyboardInterrupt


def spoiled(p):
    """the cluster only: what says that a game is why a slice of "cluster tune" did not work, or None: a line of it, or a game on one of the PCs now"""
    said = next((x for x in tail(40).splitlines() if re.match(r"(game +: |busy: )", x)), None)
    if said:
        return said
    import rusting_cluster  # the question that the cluster itself asks a helper
    pcs = (read(p.get("file") or POOLS) or {}).get("pcs") or {}
    there = argparse.Namespace(repo=pcs.get("repo") or "bun-engine", port=0)
    for pc in [x for x in [pcs.get("files")] + pcs.get("helpers", []) if x]:
        try:
            why = rusting_cluster.look_at(there, pc)
        except OSError:
            continue
        if why and not why.startswith("it does not answer"):
            return "%s on %s" % (why, pc)
    return None


def shift(p, a, quiet, todo):
    """one slice of tuning, or the tests that are left. Returns (what, its last lines if it did not work). what: "asked", "slice", "failed", "game" (a game
    spoiled the slice: no failure) or "gone" (no server afterwards). A finished test leaves todo"""
    t, what, said, name, cluster = None, "slice", "", todo[0] if todo else "tune", p["server"] == "pool"
    with open("/proc/self/stat") as f:  # "start" from elsewhere is refused while this process has the card (cli_jobs.py)
        me = {"pid": os.getpid(), "start": int(f.read().rsplit(") ", 1)[1].split()[19])}
    others = games()
    if os.path.exists(YIELD):  # from a night before
        os.remove(YIELD)
    with open(NOTE + ".new", "w") as f:
        json.dump(dict({k: v for k, v in p.items() if k != "pid"}, holder=me), f)
    os.replace(NOTE + ".new", NOTE)
    try:
        stop_server(p)
        while True:
            t = begin(p, a, name)
            what = watch(t, a, quiet, name, others)
            if what == "asked":
                break
            if name in ("tune", "clustertune"):
                if t.returncode not in (0, 130, None):
                    what, said = "failed", tail(8)  # now: the server's start writes into the same log
                    if (cluster or name == "clustertune") and (why := spoiled(p)):
                        say("a game was in the way: %s" % why)
                        what = "game"
                break
            if name in OWN:
                keep(" ".join(OWN[name]), t.returncode, tail(20))
            elif t.returncode and not any(x in tail(3) for x in ("not measured:", "FAILED:")):  # it did not get to its end
                what, said = "failed", tail(8)
                break
            say("%s is through%s" % (todo.pop(0), ", with problems that its report names" if t.returncode else ""))
            if not todo:
                break
            name = todo[0]
    finally:
        calm(True)
        try:
            if t:
                end_tuning(t, TUNED if name == "tune" and not cluster else TESTED)
                # never two engines: a test's own servers are in sessions of their own
                if left := night_guard.sweep("%s=%d" % (night_guard.RUN, os.getpid())):
                    say("%d processes that the run left behind are ended" % left)
        finally:
            back = bring_back(p)
            calm(False)
    return what if back else "gone", said


def the_day(p):
    """runs/idletest/DAY.md, from what is there anyway: where the server's time went since its start ("logs --day": long reads and why) and the models it offers"""
    r = subprocess.run(TOOL + ["logs", p["server"], "--day"], env=dict(os.environ, **p["env"]), stdin=subprocess.DEVNULL, capture_output=True, text=True)
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % p["port"], timeout=10) as got:
            models = ", ".join(m["id"] for m in json.load(got)["data"])
    except (OSError, ValueError, KeyError, TypeError):
        models = "no answer"
    folder = os.environ.get("IDLETEST_DIR") or ROOT + "/runs/idletest"
    os.makedirs(folder, exist_ok=True)
    with open(folder + "/DAY.md", "w") as f:
        f.write("# The day of %s, %s\n\n```\n%s\n```\n\nModels at /v1/models: %s\n" % (p["server"], time.strftime("%Y-%m-%d %H:%M"), (r.stdout or r.stderr).strip(), models))


def watch_hardware(p, todo):
    """idletest only looks: the server stays, and whoever asks is answered"""
    cluster = p["server"] == "pool"
    say("first idletest%s: it watches the running %s, 10 minutes (runs/idletest/REPORT%s.md)" % ((" pool", "cluster", "-pool") if cluster else ("", "server", "")))
    words = ["idletest"] + ["pool"] * cluster + ["--url", "http://127.0.0.1:%d" % p["port"]]
    with open(LOG, "w") as log:
        code = subprocess.call(TUNE + words, env=dict(os.environ, **p["env"]), stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    say("idletest is through" if code == 0 else "idletest did not work: %s" % tail(1))
    the_day(p)
    todo.pop(0)


def keep(what, code, said):
    with open(REPORT, "a") as f:
        f.write("## %s  %s (%s)\n\n```\n%s\n```\n\n" % (time.strftime("%Y-%m-%d %H:%M"), what, "done" if code == 0 else "exit %s" % code, said.strip()))


def measure(p, todo):
    """what was measured from the web page: it asks the running Qwen4, which stays. Nothing of it ends the night"""
    url = "http://127.0.0.1:%d" % p["port"]
    runs = [["bench", p["server"]], ["rusting", "load", "--port", str(p["port"])]]
    if os.path.isfile(math_tool.VENV + "/bin/python"):  # "bun-engine math setup" was run
        runs.append(["math", "bench", "--url", url])
    runs.append(["jepa", "bench", "--url", url])  # made-up sources of the repository; it says "not measured" without numpy and the embedding model
    if any(embed_models.here(n) for n, m in embed_models.MODELS.items() if m["category"] != "sparse" and embed_models.startable(m)):
        runs.append(["embeddings", "bench"])  # the downloaded embedding models and rerankers, on the processor, each with a server of its own
    if not (read(POOLS) or {}).get("pools"):  # without a pool the running server speaks for both; a pool would be started
        runs.append(["pool", "talk", "--check"])
    say("measuring the running server: %s (%s)" % (", ".join(" ".join(x[:2]) for x in runs), REPORT))
    for words in runs:
        try:
            r = subprocess.run(TUNE + words, env=dict(os.environ, **p["env"]), stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=1800)
            keep(" ".join(words), r.returncode, "\n".join((r.stdout + r.stderr).splitlines()[-40:]))
        except subprocess.TimeoutExpired:
            keep(" ".join(words), "after 30 minutes", "")
    todo.pop(0)


def commit():
    return code_commit(ROOT)


def tried():
    with open(TRIED, "w") as f:
        f.write(commit())


def tail(n):
    try:
        with open(LOG, errors="replace") as f:
            return "\n".join(f.read().splitlines()[-n:])
    except OSError:
        return ""


class ClusterQuiet(door.Quiet):
    """door.Quiet for a cluster behind the door: the pool has no /api/stats. At GET /v1/cluster it says what its engines do, and its log when somebody last asked"""

    def cluster(self, address, more=""):
        keys = users.load_keys()
        headers = {"Authorization": "Bearer " + next(iter(keys))} if keys else {}
        with live.LOCAL.open(urllib.request.Request(address + "/v1/cluster" + more, headers=headers), timeout=5) as r:
            return json.load(r)

    def engine(self, address):
        try:
            states = [(x.get("live") or {}).get("state", "idle") if x["state"] == "ready" else x["state"] for x in self.cluster(address)["devices"]]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None
        return {"state": next((x for x in states if x in ("loading", "reading", "writing", "busy")), "idle")}

    def asked_last(self, address):
        lines = [x for x in self.cluster(address, "?log=0")["log"]["lines"] if re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d #\d+ ", x)]
        return time.mktime(time.strptime(lines[-1][:19], "%Y-%m-%d %H:%M:%S"))


def options(argv):
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(prog="bun-engine night", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--quiet", type=float, default=30)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--server", choices=("qwen", "rusting", "cluster", "pool"))
    ap.add_argument("--door", default="http://127.0.0.1:%d" % ports.DOOR)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tests", action="store_true")
    ap.add_argument("--no-lossy", action="store_true")
    a = ap.parse_args(argv[:cut])
    a.tune = argv[cut + 1:]
    a.lossy = not (a.no_lossy or os.path.exists(LOSSY_OFF))
    if a.quiet < 0 or a.minutes <= 0:
        die("--quiet and --minutes are minutes")
    if any(x.split("=")[0] in ("--minutes", "--fresh", "--dry-run") for x in a.tune):
        die("behind \"--\" not --minutes (it is an option of night), --fresh (every slice would begin anew) or --dry-run")
    if "--lossy" in a.tune:
        die("behind \"--\" not --lossy: the tuning has it by itself. Without it: night --no-lossy, or bin/bun-engine nightshift lossy off")
    return a


def find_server(a):
    """the plan() of what the night shift is for; first what the night before left stopped is started again"""
    os.makedirs(STATE, exist_ok=True)
    left = read(NOTE)
    names = ["pool" if a.server == "cluster" else a.server] if a.server else ["qwen", "rusting", "pool"]
    if left and not a.dry_run and not any(map(running, names)):
        say("the night shift before did not end as it should: its server starts first")
        if not bring_back(left):
            sys.exit(1)
    return next((x for x in map(plan, names) if x), None) or die(
        "no Qwen4 on RustingStrata runs. First: bin/bun-engine start qwen   (several PCs: bin/bun-engine start cluster, with a model split over them, \"cluster pcs\")")


def behind_the_door(a, p):
    """the door that knows when somebody asks; ends here unless it leads to this server"""
    quiet = (ClusterQuiet if p["server"] == "pool" else door.Quiet)(a.door)
    d = quiet.ask() or die("no front door at %s. First: bin/bun-engine start door" % a.door)
    if not d["address"].endswith(":%d" % p["port"]):
        die("the door leads to %s, but %s listens on port %d, so no request would wait for it. Start the door anew: bin/bun-engine stop door, then "
            "bin/bun-engine start door --engine http://127.0.0.1:%d" % (d["address"], "the cluster" if p["server"] == "pool" else p["server"], p["port"], p["port"]))
    if quiet.seconds() is None:
        die(quiet.why)
    return quiet


def model_file(p, a):
    """(the model file that "fieldtest" and "featuretest" would measure here, is it there?)"""
    named = [y for x, y in zip(a.tune, a.tune[1:]) if x == "--model"] + [x[8:] for x in a.tune if x.startswith("--model=")]
    r = subprocess.run(TOOL + ["rusting", "model"] + named[-1:], env=dict(os.environ, **p["env"]), stdin=subprocess.DEVNULL, capture_output=True, text=True)
    file = (r.stdout.strip().splitlines() or [""])[-1]
    return file, r.returncode == 0 and qwen4_files.whole(file)


def more_pcs():
    """are other PCs set up for "cluster tune": one model over all of them ("cluster pcs"), or copies whose PCs an earlier "cluster tune" was told"""
    cfg = read(POOLS) or {}
    if cfg.get("pcs") and any(pools_plan.split(cfg, m) for m in cfg.get("pools", {}).values() if not m.get("off")):
        return True
    return bool(read(POOLTUNE + "/pcs.json"))


def experiments():
    """(the experiments that are still to run and can run here; what does not and why). One that has its result is not run again"""
    arm = (read(ROOT + "/runs/jepa_vla/report.json") or {}).get("act") or {}
    steps, why = [], []
    for name, needs, done in (("jepa", ("torch", "transformers"), (read(RUSTING + "/tune-jepa.json") or {}).get("runs")),
                              ("arm", ("numpy", "torch", "transformers"), "success" in arm)):
        lacks = [m for m in needs if not importlib.util.find_spec(m)]
        if not done and lacks:
            why.append("the experiment \"%s\" does not run: Python lacks %s" % (name, " and ".join(lacks)))
        elif not done:
            steps.append(name)
    return steps, why


def cluster_switches():
    """is there a switch of benchmarks/night_switches.py over several PCs that what is built here knows, and enough PCs are set up for it?"""
    sys.path.append(ROOT + "/benchmarks")
    import cardtest
    import night_switches
    pcs = (read(POOLS) or {}).get("pcs") or {}
    count = 1 + bool(pcs.get("files")) * (1 + len(pcs.get("helpers") or []))
    return any(night_switches.over_pcs(e) and count >= int(e["where"][0]) and cardtest.knows_engine(night_switches.name_of(e)) for e in night_switches.SWITCHES)


def switches_wait():
    """True: "cardtest" left new switches for the next night (its --new-minutes), and that has not begun"""
    sys.path.append(ROOT + "/benchmarks")
    import cardtest
    return cardtest.budget_waits()


def tests_for(p, a):
    """(what "--tests" does here, in this order; what it leaves out and why)"""
    own, why = experiments()
    if p["server"] != "pool":
        return [x for x in TESTS if (x != "clustertune" or more_pcs()) and (x not in ("jepa", "arm") or x in own)], "; ".join(why)
    file, there = model_file(p, a)
    if there:
        return ["idletest", "tune", "fieldtest", "featuretest", "cardtest"] + own, "; ".join(why)
    without = "with the cluster it has none (%s is not here)" % (file or "the model file")
    if not cluster_switches():  # the cluster is not stopped for nothing
        return ["idletest", "tune"] + own, "; ".join(["\"fieldtest\", \"featuretest\" and \"cardtest\" are left out: they need the model on this PC, and " + without] + why)
    a.no_model = True  # of "cardtest" what needs only the other PCs runs
    return ["idletest", "tune", "cardtest"] + own, "; ".join(["\"fieldtest\", \"featuretest\" and the tests of \"cardtest\" that need the model are left out: " + without +
                                                          ". \"cardtest --cluster\" runs those over several PCs"] + why)


def announce(p, a, todo):
    """says what it is going to do"""
    start_it = typed(p)
    own = ", ".join(x for x in todo if x in ("measure", "check", "jepa", "arm"))
    own = " (also: %s)" % own if own else ""
    if p["server"] != "pool":
        together = '; then "cluster tune" with the other PCs' if "clustertune" in todo else ""
        tests = ', each time until everything is tried%s; then "idletest" while the server runs, then "fieldtest", then "featuretest", then "cardtest"' % together if todo else ""
        return say("after %g quiet minutes: stop %s, \"%s\"%s, then %s" % (a.quiet, p["server"], shlex.join(work(p, a, "tune")), tests + own, start_it))
    rest = ', then "fieldtest", then "featuretest", then "cardtest"' if "fieldtest" in todo else ', then "cardtest --cluster"' if "cardtest" in todo else ""
    tests = ", each time until everything is tried" + rest if todo else ""
    say("%safter %g quiet minutes: stop the cluster, \"%s\"%s, then %s" % ('first "idletest pool" while the cluster runs; then ' if todo else "", a.quiet,
                                                                       shlex.join(work(p, a, "tune")), tests + own, start_it))


def answers_note(a):
    """what the night says before it begins"""
    if not a.lossy:
        return "answers : the tuning runs without --lossy: it takes over no setting that an earlier tuning with it kept"
    return ("answers : CAN DIFFER from the usual ones: the tuning also takes settings that change them (--lossy), where faster. Without: night --no-lossy, or "
            "bin/bun-engine nightshift lossy off")


def answers(p):
    """says which tuned settings change answers, if any do"""
    if p["server"] == "pool":
        cfg = read(p["file"]) or {}
        found = "; ".join(x for x in (pools_plan.differs(cfg, cfg["pools"][n]) for n in p["split"] if n in cfg.get("pools", {})) if x)
    else:
        found = "; ".join(rusting_tuned.marks_of(RUSTING + "/start-tuned.sh"))
    if found:
        say("answers : can differ from the usual ones with these tuned settings: %s" % found)


def tuned(p):
    """is everything tried?"""
    if p["server"] == "pool":
        return (read(POOLTUNE + "/best.json") or {}).get("finished") is True
    return bool((read(RUSTING + "/tune-state.json") or {}).get("done"))


def left_out(p):
    """the cluster only: the helper that the running cluster goes without (a game, no answer), as the log of its model says, or None"""
    out = {}
    for name in p.get("split", ()):
        try:
            with open("%s/pool-%s.log" % (STATE, re.sub(r"[^\w.-]", "_", name)), errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            continue
        for line in lines:  # what rusting_cluster.py prints when a helper leaves and when it is taken back
            if got := re.match(r"warning : without (\S+): (.*)", line):
                out[got[1]] = got[2]
            elif got := re.match(r"game    : (.*) on (\S+): it is left out", line):
                out[got[2]] = got[1]
            elif got := re.match(r"back    : (\S+) is free again", line):
                out.pop(got[1], None)
    return next(("%s on %s" % (why, pc) for pc, why in out.items()), None)


def cluster_tuned(what, said, todo):
    """after a slice of "cluster tune" beside Qwen4 alone. It depends on the other PCs: if it does not work, the night goes on without it"""
    if what == "failed":
        say("\"cluster tune\" did not work, the night goes on without it. The end of %s:\n%s" % (LOG, said))
    elif (read(POOLTUNE + "/best.json") or {}).get("finished") is True:
        say("everything is tried for the PCs together (runs/pool-tune/best.json)")
    else:
        return
    todo.pop(0)


def once_more(cards, todo):
    """True: "cardtest" was just through and left new switches for the next night, so it is on the list again"""
    if not (cards and "cardtest" not in todo and switches_wait()):
        return False
    say("%s: new switches are left for the next night (runs/cardtest/REPORT.md, cardtest --new-minutes)" % time.strftime("%H:%M"))
    todo.append("cardtest")
    return True


def nights(p, a, quiet, todo):
    """slice after slice, then the tests, until everything is through"""
    since, failed = time.monotonic() - 10 ** 9, 0  # when the last slice ended; slices that did not work, one after the other
    waits = None  # why the tuning of the cluster is put off, as last said
    again = False  # "cardtest" comes once more, in the next night
    others, held = games(), None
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
        busy = others.why() or night_guard.card_used()
        if busy:  # a game, "share pause", a job or a test of yours: the server is not stopped
            if busy != held:
                say("%s: the card is needed (%s): the night shift waits" % (time.strftime("%H:%M"), busy))
            held, since = busy, time.monotonic()
            continue
        held = None
        if todo[:1] == ["measure"]:
            measure(p, todo)
            continue
        if again and todo == ["cardtest"] and switches_wait():  # the server keeps running until then
            time.sleep(LOOK)
            continue
        cards = "cardtest" in todo
        tuning, together = todo[:1] in ([], ["tune"]), todo[:1] == ["clustertune"]
        why = left_out(p) if tuning else None
        if why:  # "cluster tune" measures nothing without that PC, and stopping the cluster for it would only make requests wait
            if why != waits:
                say("%s: the tuning waits: %s. The cluster goes on without that PC and is not stopped" % (time.strftime("%H:%M"), why))
            waits, since = why, time.monotonic()
            continue
        waits = None
        kind = "tuning" if tuning else "tuning of the PCs together" if together else "test"
        say("%s: nobody has asked for %.0f minutes. The %s begins (%s)" % (time.strftime("%H:%M"), free / MINUTE, kind, LOG))
        what, said = shift(p, a, quiet, todo)
        since = time.monotonic()
        if what == "gone":
            sys.exit(1)
        if tuning or together:
            answers(p)
        if what == "game":
            say("%s: the server runs again. A game is no failure: the tuning goes on after %g quiet minutes" % (time.strftime("%H:%M"), a.quiet))
            continue
        if together and what != "asked":
            cluster_tuned(what, said, todo)
        elif what == "failed":
            failed += 1
            if p["server"] == "pool" and tuning and failed < 2:  # one of the other PCs may not have been ready
                say("the tuning did not work: it is tried once more after %g quiet minutes. The end of %s:\n%s" % (a.quiet, LOG, said))
                continue
            if a.tests:
                tried()
            die("the %s failed, the server runs again. The end of what it said (%s):\n%s" % ("tuning" if tuning else "test", LOG, said))
        failed = 0 if what == "slice" else failed
        if tuning and what == "slice" and tuned(p):
            say("everything is tried. The server runs with what was fastest%s" % (" (runs/pool-tune/best.json)" if p["server"] == "pool" else
                                                                            ": bin/bun-engine rusting check compares the answers"))
            if not a.tests:
                return
            todo.pop(0)
            since = time.monotonic() - 10 ** 9  # the quiet time has been waited for; what follows stops the server only if it lasts
        again = once_more(cards, todo) or again
        if a.tests and not todo:
            tried()
            report = "runs/idletest/REPORT%s.md" % ("-pool" if p["server"] == "pool" else "")
            more = ", runs/fieldtest/REPORT.md, runs/featuretest/REPORT.md, runs/cardtest/REPORT.md" if p["server"] != "pool" or model_file(p, a)[1] else ""
            say("tuning and tests are through. The reports: %s%s%s" % (report, more, ", " + REPORT if os.path.exists(REPORT) else ""))
            answers(p)
            return
        say("%s: the server runs again; it goes on after %g quiet minutes" % (time.strftime("%H:%M"), a.quiet))


def main(argv=None):
    a = options(list(sys.argv[1:] if argv is None else argv))
    p = find_server(a)
    quiet = behind_the_door(a, p)
    todo, left_out = tests_for(p, a) if a.tests else ([], "")
    announce(p, a, todo)
    say(answers_note(a))
    if left_out:
        say(left_out)
    if a.dry_run:
        return
    calm(False)
    try:
        nights(p, a, quiet, todo)
    except KeyboardInterrupt:
        say("stopped. The server %s" % ("runs" if running(p["server"]) else "DOES NOT RUN: " + typed(p)))
        sys.exit(130)


if __name__ == "__main__":
    main()

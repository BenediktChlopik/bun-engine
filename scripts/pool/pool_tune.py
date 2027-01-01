#!/usr/bin/env python3
"""Finds the fastest settings for a cluster.

With "pcs" in the pool file ("cluster pcs": one model that all PCs compute together) "cluster tune" without a PC tunes that model:
       bin/bun-engine cluster tune [--allow-drop] [--compare] [--minutes N] [--people N] [--fill N] [--fresh] [--dry-run]
With --compare also every PC that has the model runs it alone for the same work, and it says which way is the fastest, also if that leaves PCs out.
No PC or card is left out. With --allow-drop it is also measured without one, and said; such a result never goes into the pool file.
Every try starts the model on all PCs, gives it the same work and stops it. Tried, without changing answers or a chat's window: three stages, chats at once,
the pieces of a prompt, the division of the layers. The best goes into the model's entry of runs/pools.json ("over_pcs"; before: .bak). Stop the
cluster first; the other PCs need no model server.

For copies (several PCs that each run their own Qwen4 on RustingStrata behind one name; with "pcs" set: --copies or the PCs' names):
usage: bin/bun-engine cluster tune [NAME=[USER@]PC ...] [--copies] [options]
       NAME      what the pool calls that PC (as in "pool add NAME --url ..."); USER@PC: where SSH finds it ("ssh USER@PC true" has to ask for nothing).
                 This PC takes part by itself. The PCs are remembered: from the second time on no name is needed
         --people N    long chats at once (default: one more than there are PCs)     --fill N   tokens of the text each hands over (6000)
         --no-alone    does not tune the single PCs first                            --minutes N   no new try after so many minutes
         --cluster     also tries this PC and one other as one model ("cluster --rusting"; needs sshfs, reads the model over the network)
         --repo DIR    this repository on the other PCs, from the home folder on (bun-engine)
         --allow-drop  also measures without the slowest PC, and says it; the pool file keeps every PC
         --keep-all    the standard now, still taken so that older calls work
         --not-here    this PC only measures                                         --fresh   forgets what an earlier run measured
         --docker USER@PC=CONTAINER:/REPO   that PC runs the engine in a Docker container (such as me@192.168.1.20=engine:/work/repo); every step there is
                       "docker exec" in it, and the port of an engine goes to the container's address. Remembered like the PCs; several: with commas, or POOL_TUNE_DOCKER
         --dry-run     asks the PCs what they have and says what would be tried. Servers may run meanwhile; the tune itself needs the cards free

1. Every PC alone, all at the same time: "rusting tune --quick", where nothing was tuned yet or patches are newer. About 45 minutes.
2. All together: the same work for the whole pool in every try (long chats, one more than there are PCs, and short questions in between), while these change:
   how requests are shared out, how many chats each PC takes at once, whether one PC is kept free for short questions. About 5 minutes a try.
A setting is kept if answers are complete sooner or the pool writes more in total, by more than two equal runs differ, the other of the two and the wait of a
short question do not get notably worse, and a second run says the same. Settings that change answers are not tried, and not taken from a PC's tuning.
With --lossy they are (both ways above): a PC that was not tuned with it is tuned again ("rusting tune --quick --lossy"), and the result and every start say
which settings are on with which answers can differ.
The result goes into runs/pools.json (the file before: .bak) and into runs/pool-tune/best.json. Ctrl-C stops; the same command goes on from there.
Stop the servers on all PCs first (bin/bun-engine stop), and do not play on the gaming PC meanwhile.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import dual  # noqa: E402
import pool_tune_load as load  # noqa: E402
import pool_tune_use  # noqa: E402
import pool_tune_pc as here  # noqa: E402
import pools  # noqa: E402
from pools_plan import good_name  # noqa: E402
from rusting_cluster import NIX  # noqa: E402
from rusting_tuned import LOSSY, SAME, without  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATE = os.environ.get("POOL_TUNE_DIR") or ROOT + "/runs/pool-tune"
WAIT = float(os.environ.get("BUN_ENGINE_WAIT", 1800))  # seconds a server has to get ready
LEAST = 0.04  # a gain below this is chance
WORSE = {"mean": 1.05, "total": 1.05, "wait": 1.2}  # so much worse may the other figures get
FREE = 0.8  # of a card's memory: with less somebody plays, or a model is still loaded
FREE_MIB = {}  # --free-mib: {PC name: MiB that are enough, because a desktop keeps the rest}

NOISE = re.compile(r"(Shared )?[Cc]onnection to \S+ closed|Warning: Permanently added")  # what ssh says, not what happened there
WRONG = re.compile(r"error|can't|cannot|not found|denied|no such|fail|refused|timed out", re.I)


def say(text=""):
    print(text, flush=True)


def die(text):
    raise SystemExit("pool tune: " + text)


DOCKER = {}  # USER@PC: (container, repository in it), for the PCs that run the engine in a Docker container (the_docker)
ADDRESS = "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}"


def reason(text):
    """the line that says why: the last one that names an error, else the last one. ssh -tt ends with "Connection to ... closed.", which would hide it"""
    said = [x.strip() for x in text.splitlines() if x.strip() and not NOISE.match(x.strip())]
    errors = [x for x in said if WRONG.search(x)]
    return (errors or said or ["no output"])[-1]


class Pc:
    """a PC of the pool; to: where SSH finds it, None for this one. In a Docker container (box): every step is "docker exec" there"""

    lossy = False  # "cluster tune --lossy", set for all
    words = ""  # more options for pool_tune_pc.py, as shell words ("cluster tune --compare": the model of the cluster)

    def __init__(self, name, to, repo):
        self.name, self.to, self.repo, self.has = name, to, repo, {}
        self.box, self.ip = DOCKER.get(to) if to else None, None

    def where(self):
        """the address of the container, seen from its PC: the port of an engine is forwarded to it. On the network of the PC itself there is none: its own"""
        if self.ip is None:
            r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", self.to, "docker inspect -f %s %s" % (shlex.quote(ADDRESS), shlex.quote(self.box[0]))],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=60)
            if r.returncode:
                raise RuntimeError("the container %s on %s: %s" % (self.box[0], self.to, (r.stderr.strip().splitlines() or ["docker inspect failed"])[-1][:200]))
            self.ip = r.stdout.strip() or "127.0.0.1"
        return self.ip

    def command(self, line, port=None):
        """the words that run LINE in the repository of that PC. port: the server there listens on it, and it can be reached under the same number here"""
        if not self.to:
            return ["bash", "-c", line]
        if self.box:  # Q4_HOST: the engine listens beyond its own loopback, so that the forwarded port reaches it from the container's PC
            inner = "cd %s && " % shlex.quote(self.box[1]) + NIX % (shlex.quote(line), line)
            script, target = "docker exec -it -e Q4_HOST=0.0.0.0 %s bash -c %s" % (shlex.quote(self.box[0]), shlex.quote(inner)), self.where() if port else None
        else:
            script, target = "cd %s && " % shlex.quote(self.repo) + NIX % (shlex.quote(line), line), "127.0.0.1"
        how = ["-tt", "-o", "ExitOnForwardFailure=yes", "-L", "127.0.0.1:%d:%s:%d" % (port, target, port)] if port else ["-tt"]  # -tt: what runs there ends with the connection
        return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", *how, self.to, script]

    def ask(self):
        """what this PC has (pool_tune_pc.about), or {"error"}"""
        try:
            if self.box:
                self.where()  # once, here, so that a container that does not answer leaves the PC out with the reason
            r = subprocess.run(self.command("python3 scripts/pool/pool_tune_pc.py about" + self.words), cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=600)
        except subprocess.TimeoutExpired:
            return {"error": "no answer within 10 minutes"}
        except RuntimeError as e:  # the container
            return {"error": str(e)}
        except OSError as e:
            return {"error": "%s (is ssh installed on this PC?)" % e}
        found = [x for x in r.stdout.splitlines() if x.startswith(here.MARK)]
        if found:
            return json.loads(found[-1][len(here.MARK):])
        last = reason(r.stdout + r.stderr)
        return {"error": "%s   (does \"ssh %s true\" ask for nothing, and is this version of the repository in %s there?)" % (last[:200], self.to, self.box[1] if self.box else self.repo) if self.to else last[:200]}

    def problem(self, card=True):
        """why this PC cannot take part, or None. card=False: without asking whether its card is free just now"""
        h = self.has
        if "error" in h:
            return h["error"]
        if not h["card"]:
            return "nvidia-smi finds no card"
        if not h["built"]:
            return "RustingStrata is not built there: bin/bun-engine rusting build"
        if not h["model"]:
            return "the model is not there: bin/bun-engine download UD-IQ3_XXS"
        return self.busy() if card else None

    def busy(self):
        """why its card is not free for a try just now, or None"""
        h = self.has
        if "error" in h or h.get("free") is None or h["free"] >= FREE_MIB.get(self.name, FREE * h["mib"]):
            return None
        held = ", ".join("%s (%d MiB)" % (name, mib) for name, mib in h.get("on_card", []))
        return "its card is in use (%d of %d MiB free%s): stop the server (bin/bun-engine stop, or the service that runs the pool) or the game there" % (
            h["free"], h["mib"], "; on it: " + held if held else "")

    def to_tune(self):
        """was it never tuned alone, or before the newest patches, or (--lossy) without that?"""
        return not self.has["tuned"] or self.has["patches"] < self.has["newest"] or self.lossy and not self.has.get("lossy")


def at_once(work, items):
    """work(item) for all at the same time"""
    threads = [threading.Thread(target=work, args=(x,), daemon=True) for x in items]
    for t in threads:
        t.start()
    for t in threads:
        while t.is_alive():  # in pieces, so that Ctrl-C is heard
            t.join(0.3)


class Server:
    """one engine that runs for the tries: on one PC, or (other) on this PC and that one together"""

    def __init__(self, pc, chats, other=None):
        self.port, self.file, self.stop_with = pools.users.free_port(), "%s/%s.log" % (STATE, pc.name), signal.SIGTERM
        if other:
            self.stop_with = signal.SIGINT  # "cluster" then ends both PCs in order
            cmd = [ROOT + "/bin/bun-engine", "cluster", "--rusting", other.to, "--repo", other.repo, "--users", str(chats), "--port", str(self.port)]
        else:
            cmd = pc.command("exec python3 scripts/pool/pool_tune_pc.py serve --port %d --users %d%s" % (self.port, chats, " --lossy" if pc.lossy else ""), self.port)
        env = None if pc.lossy else dict(os.environ, **{SAME: "1"})  # for "cluster --rusting" (other)
        with open(self.file, "w") as log:
            self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)

    def ready(self):
        """None once it answers, else why it does not"""
        until = time.time() + WAIT
        while not dual.healthy(self.port):
            if self.proc.poll() is not None:
                with open(self.file, errors="replace") as f:
                    said = [x.strip() for x in f if x.strip()]
                why = [x for x in said if "error" in x.lower() or "fail" in x.lower()] or said or ["no output"]
                return "%s   (%s)" % (why[-1][:200], self.file)
            if time.time() > until:
                return "not ready after %.0f minutes   (%s)" % (WAIT / 60, self.file)
            time.sleep(0.2)
        return None

    def stop(self):
        for sig, wait in ((self.stop_with, 60), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
            if self.proc.poll() is None:
                try:
                    (os.kill if sig == signal.SIGINT else os.killpg)(self.proc.pid, sig)
                    self.proc.wait(wait)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass


class Fleet:
    """the engines on all PCs. Between two tries only those start again whose own settings change"""

    def __init__(self, pcs):
        self.pcs, self.up = {p.name: p for p in pcs}, {}  # up: {name: (what it was started with, Server)}

    def wanted(self, config):
        """{name: what its server is started with}"""
        out, pair = {n: (chats, None) for n, chats in config["chats"].items()}, config.get("pair")
        if pair:
            mine = next(n for n, p in self.pcs.items() if not p.to)
            del out[pair]
            out[mine] = (2, pair)
        return out

    def follow(self, config):
        """the names behind the pool's address, or {"error"}"""
        want = self.wanted(config)
        old = [n for n, (how, server) in self.up.items() if want.get(n) != how or server.proc.poll() is not None]
        at_once(lambda n: self.up[n][1].stop(), old)
        for n in old:
            del self.up[n]
        new = [n for n in want if n not in self.up]
        for n in new:
            chats, other = want[n]
            self.up[n] = (want[n], Server(self.pcs[n], chats, self.pcs.get(other)))
        errors = {}
        at_once(lambda n: errors.update({n: why} if (why := self.up[n][1].ready()) else {}), new)
        for n in errors:
            self.up.pop(n)[1].stop()
        return {"error": "; ".join("%s: %s" % x for x in errors.items())} if errors else [n for n in want if n not in config["without"]]

    def ports(self, names):
        return {n: self.up[n][1].port for n in names}

    def stop(self):
        at_once(lambda s: s[1].stop(), list(self.up.values()))
        self.up.clear()


class Saved:
    """what was measured, on the disk after every try, so that a stopped run goes on"""

    def __init__(self, about, fresh, name="state.json"):
        self.file, self.data = STATE + "/" + name, {"about": about, "speeds": {}, "tries": {}}
        try:
            with open(self.file) as f:
                old = json.load(f)
            if not fresh and old["about"] == about:
                self.data = dict(old, tries={k: [r for r in runs if "error" not in r] for k, runs in old["tries"].items()})  # what failed gets another chance
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def write(self):
        with open(self.file + ".new", "w") as f:
            json.dump(self.data, f, indent=1)
        os.replace(self.file + ".new", self.file)


def mean(runs):
    return {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]}


def told(r):
    return "an answer is complete after %.1f s, %.1f tok/s together, a short question waits %.1f s" % (r["mean"], r["total"], r["wait"])


def better(new, old, noise, waits=False):
    """is it a gain for the whole pool? One of the two figures that count gets better by more than chance, and nothing gets notably worse. waits:
    also if a short question waits half as long, and a second at least less"""
    sooner, more = old["mean"] / new["mean"], new["total"] / old["total"]
    if new["wait"] > max(old["wait"] * WORSE["wait"], old["wait"] + 1):
        return False
    short = waits and new["wait"] * 2 <= old["wait"] and old["wait"] - new["wait"] >= 1
    return (short or max(sooner, more) >= 1 + max(noise, LEAST)) and sooner >= 1 / WORSE["mean"] and more >= 1 / WORSE["total"]


class Tuner:
    def __init__(self, a, fleet, saved):
        self.a, self.fleet, self.saved, self.noise = a, fleet, saved, 0
        self.best, self.result, self.count, self.until = None, None, 0, time.time() + 60 * a.minutes if a.minutes else None

    def once(self, config):
        """the work once with these settings"""
        names = self.fleet.follow(config)
        if isinstance(names, dict):
            return names
        speeds, number = self.saved.data["speeds"], "%x" % time.time_ns()
        ports = self.fleet.ports(names)

        def measure(n):
            try:
                speeds[n] = load.speed(ports[n], number)
            except (OSError, RuntimeError, ValueError) as e:
                errors.append("%s: %s" % (n, e))
        errors = []
        if not config.get("pair"):  # two PCs as one are another server than the one with that name
            at_once(measure, [n for n in names if n not in speeds])
        if errors:
            return {"error": errors[0]}
        door = pools.gate(("127.0.0.1", 0), dict(ports), dict.fromkeys(ports, True), True, ready=set(ports), among={"all": names}, spread={"rule": config["rule"], "chats": config["chats"], "short": config.get("short")})
        spread = door.RequestHandlerClass.desk.spread
        spread.speed = {n: list(speeds[n]) for n in names if n in speeds and not config.get("pair")}
        threading.Thread(target=door.serve_forever, daemon=True).start()
        meter = pool_tune_use.Meter({n: (self.fleet.pcs[n].to, self.fleet.pcs[n].has.get("index", 0)) for n in names if n in self.fleet.pcs})
        try:
            got = load.day(door.server_address[1], number, self.a.people, self.a.fill)
        finally:
            use = meter.stop()
            door.shutdown()
            door.server_close()
        self.saved.data.setdefault("seen", {})[json.dumps(config, sort_keys=True)] = use  # beside the verdict: where each PC stood under the load
        for n, u in use.items():
            say("          %-10s %s" % (n, pool_tune_use.words(u)))
        ended = [n for n in names if self.fleet.up[n][1].proc.poll() is not None]  # the pool would hide that: another PC goes on for it
        return {"error": "the server on %s ended in the middle (a game, too little memory, the network?)" % " and ".join(ended)} if ended else got

    def runs(self, config, n):
        """n runs of a setting, also those of an earlier start of this command; the last one may be {"error"}"""
        kept = self.saved.data["tries"].setdefault(json.dumps(config, sort_keys=True), [])
        while len(kept) < n and not (kept and "error" in kept[-1]):
            kept.append(self.once(config))
            self.saved.write()
        return kept[:n]

    def over(self):
        return self.until is not None and time.time() > self.until

    def start(self, config, how="every PC one chat at a time, requests shared out as usual"):
        """the settings that all others are compared with, twice: how much two equal runs differ is what a gain has to beat"""
        say("start   : %s. Twice" % how)
        got = self.runs(config, 2)
        if "error" in got[-1]:
            die("the pool does not run as it is: %s" % got[-1]["error"])
        self.noise = min(max(abs(got[0][k] - got[1][k]) / max(got[0][k], got[1][k]) for k in ("mean", "total")), 0.15)
        self.best, self.result = config, mean(got)
        say("          %s\n          two equal runs differ by %.0f %%" % (told(self.result), 100 * self.noise))

    def go(self, label, waits=False, **change):
        """one setting more; kept if it is a gain twice"""
        config = dict(self.best, **change)
        if config == self.best or self.over():
            return False
        self.count += 1
        say("try %-4d: %s" % (self.count, label))
        got = self.runs(config, 1)
        if "error" in got[-1]:
            say("          failed: %s" % got[-1]["error"])
            return False
        gain = better(got[0], self.result, self.noise, waits)
        if gain:  # chance does not come twice
            got = self.runs(config, 2)
            gain = "error" not in got[-1] and better(got[1], self.result, self.noise, waits)
            if "error" in got[-1]:
                got = got[:1]
        now = mean(got)
        say("          %s: %s" % ("kept" if gain else "no gain", told(now)))
        if gain:
            self.best, self.result = config, now
            keep_best(self)
        return gain


def keep_best(t, done=False):
    with open(STATE + "/best.json", "w") as f:
        json.dump(dict({"finished": done, "settings": t.best, "result": t.result, "speeds": t.saved.data["speeds"]}, **getattr(t, "extra", {})), f, indent=1)


def tries(t, pcs, cluster):
    """everything that is tried with all PCs together, the fastest PC first"""
    pcs = sorted(pcs, key=lambda p: -t.saved.data["speeds"].get(p.name, [0, 0])[1])
    left = "requests go where they will be done first, counted with what each PC still has to read"
    rule = t.go(left, rule="left")
    more = {p.name: t.go("%s (%s) takes 2 chats at once" % (p.name, p.has["card"]), chats=dict(t.best["chats"], **{p.name: 2})) for p in pcs}
    for p in pcs:
        if more[p.name]:
            t.go("%s takes 4 chats at once" % p.name, chats=dict(t.best["chats"], **{p.name: 4}))
    if any(more.values()) and not rule:
        t.go(left + ", now with several chats at once", rule="left")
    if len(pcs) > 1:
        t.go("%s is kept free for short questions" % pcs[-1].name, waits=True, short=pcs[-1].name)
    if cluster:
        for p in [p for p in pcs if p.to and not p.has["card"].endswith("3060")] or [p for p in pcs if p.to]:
            t.go("this PC and %s as one model" % p.name, pair=p.name, rule="usual")


def without_slowest(t, pcs):
    """--allow-drop: what the pool would do without its slowest PC. Only said: a result that leaves a PC out never goes into the pool file (#134)"""
    slow = min(pcs, key=lambda p: t.saved.data["speeds"].get(p.name, [0, 0])[1])
    if not t.a.allow_drop or len(pcs) < 2 or t.over():
        return
    say("drop    : the same work without %s, the slowest (not for the pool file)" % slow.name)
    config = dict(t.best, without=[slow.name], short=None)
    got = t.runs(config, 1)
    if "error" not in got[-1] and better(got[0], t.result, t.noise):
        got = t.runs(config, 2)
    if "error" in got[-1]:
        return say("          failed: %s" % got[-1]["error"])
    gain = len(got) == 2 and better(got[1], t.result, t.noise)
    say("          %s: %s. Not written into the pool file: every PC stays" % ("faster" if gain else "no gain", told(mean(got))))


def one_pc(t, pcs):
    """the same work on the fastest PC only: without this figure nobody knows what the others add"""
    best = max(pcs, key=lambda p: t.saved.data["speeds"].get(p.name, [0, 0])[1])
    if t.over():
        return
    say("one PC  : the same work on %s only, the fastest" % best.name)
    got = t.runs(dict(t.best, rule="usual", pair=None, without=[p.name for p in pcs if p is not best]), 1)[-1]
    if "error" in got:
        return say("          failed: %s" % got["error"])
    say("          %s" % told(got))
    t.extra = {"one_pc": dict(got, pc=best.name)}


def tune_alone(pcs):
    """ "rusting tune --quick" on every PC that needs it, all at the same time"""
    pcs = [p for p in pcs if p.to_tune()]
    if not pcs:
        return
    say("alone   : %s: \"rusting tune --quick\" on each, at the same time. About 45 minutes. It goes on where it was stopped" % ", ".join(p.name for p in pcs))
    running = []

    def one(p):
        proc = subprocess.Popen(p.command("exec bin/bun-engine rusting tune --quick --no-report" + (" --lossy" if p.lossy else "")), cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", start_new_session=True)
        running.append(proc)
        for line in proc.stdout:
            say("[%s] %s" % (p.name, line.rstrip()))
        if proc.wait():
            say("note    : tuning %s alone did not finish; it goes on with what is there" % p.name)

    try:
        at_once(one, pcs)
    except KeyboardInterrupt:
        for proc in running:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT if proc.args[0] == "bash" else signal.SIGTERM)
        for proc in running:
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        raise
    at_once(lambda p: p.has.update(p.ask()), pcs)


def local_model(cfg):
    """the name of this PC's Qwen4 in the pool file, or None"""
    return next((n for n, m in cfg["pools"].items() if m.get("engine") == "rusting" and not m.get("off") and "--muse" not in m.get("args", [])), None)


def read_pools(path):
    try:
        with open(path) as f:
            cfg = json.load(f)
        return cfg if isinstance(cfg.get("pools"), dict) else None
    except (OSError, ValueError, AttributeError):
        return None


def for_this_pc(cfg, name, chats):
    """this PC's model takes so many chats at once; nothing to do for one, which is what the pool does by itself"""
    m = cfg["pools"][name]
    if m.get("engine") == "rusting":
        m["chats"] = max(chats, 1)  # the pool would take its own number otherwise (pools_chats.py)
    marks = "" if Pc.lossy else m.get("env", {}).pop(LOSSY, "")
    if marks:  # written here by an earlier "cluster tune --lossy": those go, what else stands there stays
        m["args"] = without(m.get("args", []), marks.split("; "))
    if chats < 2 or m.get("args"):
        return ""
    env, config = here.settings(chats, here.usual_card(), Pc.lossy)
    config["args"] = {k: v for k, v in config["args"].items() if k not in ("--main", "--cards", "--split")}  # the pool says where
    m["args"] = here.T.command(config)
    if env:
        m["env"] = dict(env, **m.get("env", {}))
    return ""


def write_pools(a, t, pcs):
    """the result into the pool file, as far as it knows these PCs; says what is left to do by hand"""
    cfg, best = read_pools(a.file), t.best
    names = list(best["chats"])
    unknown = [p for p in pcs if not cfg or p.name not in cfg["pools"]]
    if best.get("pair"):
        other = next(p for p in pcs if p.name == best["pair"])
        say("start it: bin/bun-engine cluster --rusting %s --users 2   (the pool file is unchanged: it does not know two PCs as one model)" % other.to)
        return
    if unknown:
        say("note    : the pool file does not know %s yet, so nothing was written into it. Add them, then this command again (it measures nothing twice):" % ", ".join(p.name for p in unknown))
        for p in unknown:
            say("          bin/bun-engine cluster add %s %s" % (p.name, "--url http://%s:8080" % p.to.split("@")[-1] if p.to else "--engine rusting"))
        say("          bin/bun-engine cluster add all --among %s   (if there is no such name yet)" % ",".join(names))
        return
    cfg["spread"] = {"rule": best["rule"], "chats": {n: c for n, c in best["chats"].items() if c > 1}}
    if best.get("short"):
        cfg["spread"]["short"] = best["short"]
    group = next((n for n, m in cfg["pools"].items() if set(m.get("among", [])) & set(best["chats"])), None)
    notes = [for_this_pc(cfg, p.name, best["chats"][p.name]) for p in pcs if not p.to]
    pools.plan(cfg, *pools.this_pc())  # dies if it does not fit, before anything is written
    shutil.copyfile(a.file, a.file + ".bak")
    with open(a.file + ".new", "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.replace(a.file + ".new", a.file)
    if a.speeds:
        os.makedirs(os.path.dirname(a.speeds), exist_ok=True)
        with open(a.speeds, "w") as f:
            json.dump({n: s for n, s in t.saved.data["speeds"].items()}, f)
    say("written : %s (before: %s.bak)%s" % (a.file, os.path.basename(a.file), "" if group else "\nnote    : no name stands for several PCs yet: bin/bun-engine cluster add all --among %s" % ",".join(names)))
    for n in notes:
        if n:
            say(n)


def finish(a, t, pcs, start):
    if a.lossy:
        t.extra = dict(getattr(t, "extra", {}), differs={p.name: p.has.get("differs", []) for p in pcs})
    keep_best(t, done=not t.over())
    if t.over():
        say("time    : the %g minutes are used up. The same command goes on from here" % a.minutes)
    say("\nbest    : %s\n          at the start: %s" % (told(t.result), told(start)))
    one = getattr(t, "extra", {}).get("one_pc")
    if one:
        say("          %s alone: %s\n          all together write %.2f times as much, and an answer is complete %.2f times as soon" % (
            one["pc"], told(one), t.result["total"] / one["total"], one["mean"] / t.result["mean"]))
    for p in pcs:
        n = t.best["chats"][p.name]
        say("          %-8s %-28s %s" % (p.name, p.has["card"], "one chat at a time" if n == 1 else "%d chats at once" % n))
    say("          requests: %s%s" % ("as usual" if t.best["rule"] == "usual" else "by what each PC still has to do",
                                    ", %s is kept free for short questions" % t.best["short"] if t.best.get("short") else ""))
    write_pools(a, t, pcs)
    for name, marks in getattr(t, "extra", {}).get("differs", {}).items():
        say("answers : %s: %s" % (name, "can differ from the usual ones with " + "; ".join(marks) if marks else "nothing that changes them was faster there"))
    if not t.best.get("pair"):
        for p in pcs:
            if p.to:
                many = " --users %d" % t.best["chats"][p.name] if t.best["chats"][p.name] > 1 else ""
                say("on %-6s: start its server as before%s" % (p.name, ", with%s   (bin/bun-engine start rusting%s)" % (many, many) if many else ""))
        say("then    : bin/bun-engine start pool")


def options(argv):
    ap = argparse.ArgumentParser(prog="bin/bun-engine cluster tune", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("pcs", nargs="*")
    ap.add_argument("--people", type=int)
    ap.add_argument("--fill", type=int, default=6000)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--repo", default="bun-engine")
    ap.add_argument("--docker", action="append", default=[], metavar="USER@PC=CONTAINER:/REPO")
    ap.add_argument("--free-mib", action="append", default=[], metavar="PC=MIB")
    for flag in ("--copies", "--no-alone", "--cluster", "--compare", "--allow-drop", "--keep-all", "--not-here", "--fresh", "--dry-run", "--lossy"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--file", default=ROOT + "/runs/pools.json", help=argparse.SUPPRESS)
    ap.add_argument("--speeds", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.fill < 16 or a.people is not None and a.people < 1:
        die("--fill is 16 or more, --people 1 or more")
    return a


def the_docker(a):
    """the PCs that run the engine in a Docker container: USER@PC=CONTAINER:/REPO of the command line and of POOL_TUNE_DOCKER, or those of the last time"""
    file, given = STATE + "/docker.json", {}
    for word in [w for x in a.docker + [os.environ.get("POOL_TUNE_DOCKER", "")] for w in x.split(",") if w]:
        to, eq, rest = word.partition("=")
        box, colon, repo = rest.partition(":")
        if not (eq and to and colon and box and repo.startswith("/")) or to in given:
            die("a PC in a Docker container is USER@ADDRESS=CONTAINER:/REPOSITORY, such as me@192.168.1.20=engine:/work/repo, and every PC counts once: not \"%s\"" % word)
        given[to] = [box, repo]
    if given:
        with open(file, "w") as f:
            json.dump(given, f)
    else:
        try:
            with open(file) as f:
                given = json.load(f)
        except (OSError, ValueError):
            given = {}
    DOCKER.clear()
    DOCKER.update({to: tuple(box) for to, box in given.items()})


def the_pcs(a):
    """the PCs of the command line, or those of the last time"""
    the_docker(a)
    for word in a.free_mib:
        name, _, mib = word.partition("=")
        mib.isdigit() or die("--free-mib is PC=MIB, such as 3060=9000")
        FREE_MIB[name] = int(mib)
    file, given = STATE + "/pcs.json", {}
    for word in a.pcs:
        name, eq, to = word.partition("=")
        if not eq or not good_name(name) or not to or to.startswith("-") or name in given:
            die("a PC is NAME=USER@ADDRESS, such as laptop=me@192.168.1.20, and every name counts once: not \"%s\"" % word)
        given[name] = to
    if given:
        with open(file, "w") as f:
            json.dump(given, f)
    else:
        try:
            with open(file) as f:
                given = json.load(f)
        except (OSError, ValueError):
            die("which PCs? bin/bun-engine cluster tune laptop=me@192.168.1.20 gaming=me@192.168.1.30   (this PC takes part by itself)")
    mine = local_model(read_pools(a.file) or {"pools": {}}) or "qwen"
    if mine in given and not a.not_here:
        die("%s is the name of this PC's own model" % mine)
    boxes = [to for to in given.values() if to in DOCKER]
    if boxes and a.cluster:
        die("--cluster reads the model over the network and does not go into a Docker container (%s)" % boxes[0])
    return ([] if a.not_here else [Pc(mine, None, None)]) + [Pc(n, to, a.repo) for n, to in given.items()]


def looked_at(pcs, dry=False):
    """asks every PC what it has, says it, and returns those that can take part. dry (--dry-run): also those whose card is only in use just now"""
    at_once(lambda p: p.has.update(p.ask()), pcs)
    out = []
    for p in pcs:
        why = p.problem(card=not dry)
        say("%-8s: %s" % (p.name, "LEFT OUT: " + why if why else "%s, %s GiB of RAM, %s" % (p.has["card"], p.has["ram"], "tuned alone" if not p.to_tune() else
            "never tuned" if not p.has["tuned"] else
            "tuned before the newest patches" if p.has["patches"] < p.has["newest"] else "tuned without --lossy")))
        out += [] if why else [p]
        if dry and not why and p.busy():
            say("          not free now, the tune would leave it out: %s" % p.busy())
    if len({p.has["newest"] for p in out}) > 1:
        say("warning : the PCs have different versions of this repository: \"git pull\" and \"rusting build\" on all of them")
    if len(out) < 2:
        die("this is for two PCs or more. For one alone: bin/bun-engine rusting tune")
    return out


def main(argv):
    a = options(argv)
    os.makedirs(STATE, exist_ok=True)
    if not a.copies and not a.pcs:  # one model over all PCs ("cluster pcs")
        import pool_tune_rpc  # it imports this file as "pool_tune"
        cfg = read_pools(a.file)
        name = pool_tune_rpc.split_model(cfg)
        if name:
            return pool_tune_rpc.run(a, cfg, name)
    if a.compare:
        die("--compare is for one model over all PCs (\"cluster pcs\"); copies are compared with the fastest PC alone without it")
    Pc.lossy = a.lossy
    pcs = looked_at(the_pcs(a), a.dry_run)
    a.people = a.people or len(pcs) + 1
    if a.dry_run:
        alone = [p.name for p in pcs if p.to_tune() and not a.no_alone]
        say("would   : %sthen all together, about %d tries of about 5 minutes with %d long chats at once" % ("tune %s alone, " % ", ".join(alone) if alone else "", 5 + len(pcs), a.people))
        if any(p.busy() for p in pcs):
            say("note    : before the tune itself, stop what holds the cards named above (also the service of a pool). --dry-run changes nothing and needs no stop")
        return
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    fleet = Fleet(pcs)
    try:
        if not a.no_alone:
            tune_alone(pcs)
        about = [[p.name, p.to, p.has["card"], p.has["settings"], p.has["newest"]] for p in pcs] + [a.people, a.fill] + (["lossy"] if a.lossy else [])
        t = Tuner(a, fleet, Saved(about, a.fresh))
        say("together: %d long chats and %d short questions in every try" % (a.people, len(load.SHORT_AT)))
        t.start({"rule": "usual", "chats": {p.name: 1 for p in pcs}, "without": [], "pair": None})
        start = t.result
        tries(t, pcs, a.cluster and any(not p.to for p in pcs))
        without_slowest(t, pcs)
        one_pc(t, pcs)
        fleet.stop()
        finish(a, t, pcs, start)
    except KeyboardInterrupt:
        say("\nstopped. The same command goes on from here; the best so far is in %s/best.json" % STATE)
        sys.exit(130)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        fleet.stop()


if __name__ == "__main__":
    main(sys.argv[1:])

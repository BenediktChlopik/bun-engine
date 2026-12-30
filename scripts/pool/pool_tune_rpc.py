"""The fastest settings for one model that all PCs compute together (RPC, "cluster pcs"). A part of pool_tune.py: "bin/bun-engine cluster tune" without PCs.

Every try starts the cluster as the pool would (pools_plan.py), gives it the work of pool_tune_load.py through an address of its own and stops it again, which
ends the engines on all PCs. Tried are settings that change neither the answers nor the window of a chat: how many chats at once, the cluster without a helper,
how many tokens of a prompt are read at once, and how the layers are divided. The best stand in the model's entry of the pool file as "over_pcs" and hold while
"pcs" names the same PCs. What was typed by hand ("chats", --split, --chunk in "args") is not tried. A try in which a helper was left out is no measurement."""

import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

import pool_tune as P
import pool_tune_load as load
import pools
import pools_chats
import pools_plan
import share
from rusting_options import RPC_CHUNK
from rusting_tune_tries import newest_patch

START = {"users": None, "split": None, "chunk": None, "without": []}  # None: as the pool does it by itself
STEP = 8  # percent of the layers that one try moves from one PC to another
LEAST_SHARE = 5  # no PC is left with fewer
PAUSE = 10  # seconds between two tries: the other PCs have to let go of their cards and ports
MOST_CHATS = 8
LEFT = re.compile(r"warning : without |game    : |\[[^\]]+\] busy: ")  # what rusting_cluster.py says when a helper does not take part


class Away(Exception):
    """a helper did not take part"""


def split_model(cfg):
    """the name of the loaded model that the pool computes over all PCs, or None"""
    if not cfg or not cfg.get("pcs"):
        return None
    pools_plan.check_pcs(cfg)
    return next((n for n, m in cfg["pools"].items() if not m.get("off") and "like" not in m and pools_plan.split(cfg, m)), None)


def may_try(cfg, name):
    """({"chats", "split", "chunk"} that may be tried, what to say about the others)"""
    entry, args = cfg["pools"][name], cfg["pools"][name].get("args", [])
    flags = {x.split("=")[0] for x in args[:args.index("--") if "--" in args else len(args)]}
    fixed = {"chats": bool(entry.get("chats") or cfg.get("chats") or flags & {"--users", "--parallel"}), "split": "--split" in flags, "chunk": "--chunk" in flags}
    words = {"chats": "how many chats at once (\"chats\", --users)", "split": "how the layers are divided, and no helper is left out (--split)",
             "chunk": "the pieces of a prompt (--chunk)"}
    return {k for k, v in fixed.items() if not v}, ["fixed by the pool file, not tried: " + words[k] for k, v in fixed.items() if v]


def entry_with(pcs, entry, config):
    """the model's entry with these settings as "over_pcs"; without any of them: without it"""
    found = {k: v for k, v in config.items() if v}
    out = {k: v for k, v in entry.items() if k != "over_pcs"}
    if found:
        out["over_pcs"] = dict(pcs=[pcs["files"], *pcs.get("helpers", [])], **found)
    return out


class Cluster(P.Server):
    """the engines on all PCs for one try, started as the pool starts them"""

    def __init__(self, job):
        self.port, self.file, self.stop_with = pools.users.free_port(), P.STATE + "/rpc.log", signal.SIGINT  # SIGINT: all PCs end in order
        fill = str(self.port)
        env = dict(os.environ, **{k: v.replace("{port}", fill) for k, v in job["env"].items()})
        cmd = ["taskset", "-c", job["cpus"]] + [x.replace("{port}", fill) for x in job["cmd"]]

        def first():
            signal.signal(signal.SIGINT, signal.SIG_DFL)  # also for a tuner that was started in the background, where Ctrl-C is ignored
            share.with_us()  # the cluster ends if this script is killed

        with open(self.file, "w") as log:
            self.proc = subprocess.Popen(cmd, cwd=P.ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, preexec_fn=first)

    def said(self):
        with open(self.file, errors="replace") as f:
            return f.read().splitlines()

    def without_a_helper(self):
        """the line that says a helper does not take part, or None"""
        return next((x for x in self.said() if LEFT.match(x)), None)

    def watch(self, up, name):
        """takes the model out of UP when the cluster ends or goes on without a helper: the pool would have its requests wait for it for many minutes"""
        while up[name] and self.proc.poll() is None and not self.without_a_helper():
            time.sleep(0.5)
        up[name] = False


def whole(cluster):
    """raises Away if the cluster ran without a helper"""
    why = cluster.without_a_helper()
    if why:
        raise Away(why)


def end(cluster):
    """stops the cluster; a Ctrl-C meanwhile is heard afterwards, so that nothing is left running"""
    hit = []
    was = [(s, signal.signal(s, lambda *_: hit.append(1))) for s in (signal.SIGINT, signal.SIGTERM)]
    try:
        cluster.stop()
    finally:
        for s, handler in was:
            signal.signal(s, handler)
    if hit:
        raise KeyboardInterrupt
    time.sleep(PAUSE * load.PACE)


class Tuner(P.Tuner):
    """P.Tuner for one split model: a try is a start of the whole cluster"""

    def __init__(self, a, cfg, name):
        super().__init__(a, None, None)
        self.cfg, self.name, self.pcs = cfg, name, cfg["pcs"]
        self.helpers = self.pcs.get("helpers", [])
        self.extra = {"model": name}  # beside the rest in best.json
        self.cut, self.first, self.warned = False, None, set()

    def job(self, config):
        """the model's server with these settings, as the pool would start it"""
        cfg = dict(self.cfg, pools=dict(self.cfg["pools"], **{self.name: entry_with(self.pcs, self.cfg["pools"][self.name], config)}))
        return next(j for j in pools.plan(cfg, *pools.this_pc())[0] if j["name"] == self.name)

    def once(self, config):
        """the work once with these settings: the cluster is started for it and ends after it"""
        job = self.job(config)
        cluster = Cluster(job)
        try:
            why = cluster.ready()
            whole(cluster)
            if why:
                return {"error": why}
            self.heard(cluster, config)
            got = self.work(cluster, job)
            if "error" in got:
                time.sleep(PAUSE * load.PACE)  # what ended it may not have been said yet
            whole(cluster)
            if cluster.proc.poll() is not None:
                return {"error": "the cluster ended in the middle   (%s)" % cluster.file}
            return got
        finally:
            end(cluster)

    def work(self, cluster, job):
        """the load, through an address that hands it on as the pool does"""
        up = {self.name: True}
        door = pools.gate(("127.0.0.1", 0), {self.name: cluster.port}, up, True, ready={self.name}, among={"all": [self.name]})
        desk = door.RequestHandlerClass.desk
        desk.places.follow(self.name, job["chats"], pools_chats.window(job["cmd"]))
        desk.split.add(self.name)
        desk.book.say = desk.places.say = lambda *_, **__: None  # no line for every request between those of the tuner
        threading.Thread(target=door.serve_forever, daemon=True).start()
        threading.Thread(target=cluster.watch, args=(up, self.name), daemon=True).start()
        try:
            return load.day(door.server_address[1], "%x" % time.time_ns(), self.a.people, self.a.fill)
        finally:
            up[self.name] = False
            door.shutdown()
            door.server_close()

    def heard(self, cluster, config):
        """passes the cluster's warnings on, and keeps how the launcher divides the layers when nothing says otherwise: the tries move from there"""
        said = cluster.said()
        for line in said:
            if line.startswith("warning : ") and line not in self.warned:
                self.warned.add(line)
                P.say(line)
        if config["split"]:
            return
        line = next((x for x in reversed(said) if x.startswith("layers  : ")), "")
        got = [int(x) for x in re.findall(r"(\d+) % ", line)]
        there = len(self.helpers) - len(config["without"]) + 2
        if len(got) == 1 and there == 2:
            got.append(100 - got[0])
        if len(got) == there:
            self.saved.data.setdefault("layers", {})[" ".join(config["without"])] = got

    def layers(self, config):
        """[percent for this PC, each helper, the PC with the files], or None"""
        if config["split"]:
            return [int(x) for x in config["split"].split(",")]
        return self.saved.data.get("layers", {}).get(" ".join(config["without"]))

    def runs(self, config, n):
        """as P.Tuner.runs; a setting that failed twice is not started again (the start is: nothing goes without it)"""
        key = json.dumps(config, sort_keys=True)
        kept = self.saved.data["tries"].setdefault(key, [])
        failed = self.saved.data.setdefault("failed", {})
        while len(kept) < n:
            if config != self.first and failed.get(key, [0])[0] >= 2:
                return kept + [{"error": "%s (twice: not tried again)" % failed[key][1]}]
            got = self.once(config)
            if "error" in got:
                failed[key] = [failed.get(key, [0])[0] + 1, got["error"]]
                self.saved.write()
                return kept + [got]
            kept.append(got)
            self.saved.write()
        return kept[:n]

    def start(self, config):
        self.first = config
        super().start(config, "the cluster as the pool starts it by itself, without an earlier result")

    def go(self, label, **change):
        """as P.Tuner.go. What was measured before costs no time, and a second run belongs to its try"""
        config = dict(self.best, **change)
        if config == self.best:
            return False
        if self.over() and not self.saved.data["tries"].get(json.dumps(config, sort_keys=True)):
            self.cut = True
            return False
        until, self.until = self.until, None
        try:
            return super().go(label, **change)
        finally:
            self.until = until


def tries(t, may, chats):
    """one setting after the other, on top of what was kept. may: what may be tried; chats: how many the pool answers at once now"""
    if "chats" in may:
        if chats != 1:
            t.go("one chat at a time: it drafts, the others wait", users=1)
        if t.go("%d chats at once" % (chats + 1), users=chats + 1) and chats + 2 <= MOST_CHATS:
            t.go("%d chats at once" % (chats + 2), users=chats + 2)
    if "split" in may:
        for pc in t.helpers:
            if pc not in t.best["without"]:
                t.go("without %s: it may hold up more than it helps" % pc, without=sorted(t.best["without"] + [pc]), split=None)
    if "chunk" in may:
        if t.go("a prompt is read in pieces of %d tokens" % (2 * RPC_CHUNK), chunk=2 * RPC_CHUNK):
            t.go("... of %d tokens" % (4 * RPC_CHUNK), chunk=4 * RPC_CHUNK)
        else:
            t.go("a prompt is read in pieces of %d tokens" % (RPC_CHUNK // 2), chunk=RPC_CHUNK // 2)
    if "split" in may:
        divide(t)


def divide(t):
    """moves layers from one PC to another, again and again in one direction as long as that is a gain"""
    names = ["this PC"] + [h for h in t.helpers if h not in t.best["without"]] + [t.pcs["files"]]
    if not t.layers(t.best):
        P.say("note    : how the layers are divided by itself is not known (a card that the launcher has no speed for): not tried")
        return
    for i, j in itertools.permutations(range(len(names)), 2):
        while t.layers(t.best)[i] - STEP >= LEAST_SHARE:
            new = list(t.layers(t.best))
            new[i], new[j] = new[i] - STEP, new[j] + STEP
            usual = t.saved.data.get("layers", {}).get(" ".join(t.best["without"]))
            split = None if new == usual else ",".join(map(str, new))  # the usual division is the setting that was measured without one
            if not t.go("layers %s: %s takes %d %% from %s" % (",".join(map(str, new)), names[j], STEP, names[i]), split=split):
                break


def words(t, config, chats):
    """these settings, for a person"""
    layers = t.layers(config)
    return "%d chat(s) at once, prompts in pieces of %d tokens, layers %s%s" % (
        config["users"] or chats, config["chunk"] or RPC_CHUNK, ",".join(map(str, layers)) if layers else "by the speed of the cards",
        ", without %s" % " and ".join(config["without"]) if config["without"] else "")


def write(a, name, pcs, best, done):
    """the best settings into the model's entry of the pool file (the file before: .bak). Nothing found yet and not all tried: an earlier result stays"""
    cfg = P.read_pools(a.file)
    entry = (cfg or {}).get("pools", {}).get(name)
    if entry is None or cfg.get("pcs") != pcs:
        return P.say("note    : the pool file changed meanwhile: nothing written into it. The result is in %s/best.json" % P.STATE)
    new = entry_with(pcs, entry, best)
    if new == entry or not done and not any(best.values()):
        return P.say("written : nothing, %s stays as it is" % a.file)
    cfg["pools"][name] = new
    pools.plan(cfg, *pools.this_pc())  # dies if it does not fit, before anything is written
    shutil.copyfile(a.file, a.file + ".bak")
    with open(a.file + ".new", "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.replace(a.file + ".new", a.file)
    P.say("written : %s, \"over_pcs\" of %s (before: %s.bak)" % (a.file, name, os.path.basename(a.file)))


def finish(a, t, chats, away):
    """what came of this run: best.json, the pool file, and what to do now"""
    done = not t.cut and not away
    P.keep_best(t, done)
    if away:
        P.say("\nnot measured: a helper did not take part (%s).\n          Nothing of this try counts. The same command goes on from here once every PC of \"cluster pcs\" is free" % away)
    elif t.cut:
        P.say("time    : the %g minutes are used up. The same command goes on from here" % a.minutes)
    if not t.best:
        return
    at_start = P.mean(t.saved.data["tries"][json.dumps(START, sort_keys=True)][:2])
    P.say("\n%s: %s\n          %s\n          at the start: %s" % ("best    " if done else "so far  ", P.told(t.result), words(t, t.best, chats), P.told(at_start)))
    write(a, t.name, t.pcs, t.best, done)
    if done:
        P.say("then    : bin/bun-engine start cluster")


def prepared(a, cfg, name):
    """(the tuner, what it may try, the job of the start), after what it says about all that"""
    others = [f for f, v in (("--no-alone", a.no_alone), ("--cluster", a.cluster), ("--not-here", a.not_here), ("--docker", a.docker), ("--repo", a.repo != "bun-engine")) if v]
    if others:
        P.die("%s: for copies, each PC with its own model: add --copies. The PCs of the one model are those of \"cluster pcs\"" % ", ".join(others))
    pcs = cfg["pcs"]
    a.people = a.people or len(pcs.get("helpers", [])) + 3  # one more than there are PCs, as for copies
    t = Tuner(a, cfg, name)
    may, notes = may_try(cfg, name)
    job = t.job(START)
    P.say("cluster : %s as one model over this PC, %s%s (model files)" % (name, "".join(x + " (helper), " for x in t.helpers), pcs["files"]))
    for note in notes:
        P.say("note    : " + note)
    return t, may, job


def run(a, cfg, name):
    """ "cluster tune" for the split model NAME of the pool file CFG"""
    t, may, job = prepared(a, cfg, name)
    if a.dry_run:
        what = [x for k, x in (("chats", "chats at once"), ("split", "without each helper" if t.helpers else ""), ("chunk", "pieces of a prompt"),
                               ("split", "the division of the layers")) if k in may and x]
        P.say("would   : start the cluster as below, twice, then try one after the other, a start each, with %d long chats and %d short questions: %s" % (
            a.people, len(load.SHORT_AT), ", ".join(what) or "nothing is left to try"))
        return pools_plan.show([job], [])
    gpus = pools.this_pc()[0]
    about = [name, {k: v for k, v in cfg["pools"][name].items() if k != "over_pcs"}, cfg["pcs"], cfg.get("chats"), [[g, m] for g, m in sorted((gpus or {}).items())],
             newest_patch(), a.people, a.fill]
    t.saved = P.Saved(about, a.fresh, "rpc-state.json")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    away = None
    try:
        P.keep_best(t)  # "finished" of an earlier run is over
        if may:
            t.start(dict(START))
            tries(t, may, job["chats"])
    except Away as e:
        away = str(e)
    except KeyboardInterrupt:
        P.say("\nstopped. The same command goes on from here; the best so far is in %s/best.json" % P.STATE)
        sys.exit(130)
    if not may:
        P.keep_best(t, True)
        return P.say("nothing : everything is set by hand in the pool file")
    finish(a, t, job["chats"], away)

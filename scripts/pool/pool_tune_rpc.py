"""The fastest settings for one model that all PCs compute together (RPC, "cluster pcs"). A part of pool_tune.py: "bin/bun-engine cluster tune" without PCs.

Every try starts the cluster as the pool would (pools_plan.py), gives it the work of pool_tune_load.py through an address of its own and stops it again, which
ends the engines on all PCs. Tried are settings that change neither the answers nor the window of a chat: first, right after the start, what worked with three
PCs (KNOWN) and three stages ("--stages": a step or a piece of a prompt goes on from PC to PC while the others work on others), also with STRATA_RPC_STAGES=2;
then which PC computes the first layers (only that one computes while the others do), the layers by the speed and memory of the cards, how many chats at once
(up to 8), how many tokens of a prompt are read at once, the layers by how many experts each card was seen to hold (the engines say it as they load) and moving
layers from one PC to another. Each is measured several times and taken only if its runs do not overlap those of the best so far (pool_tune_runs.py). The best
stand in the model's entry of the pool file as "over_pcs" and hold while "pcs" names the same PCs. What was typed by hand ("chats", --split, --first, --chunk
in "args") is not tried. A try in which a helper was left out is no measurement.
A --hand-over try on which that PC has too little RAM free is no measurement either, and the same command tries it again.
What was best without it is kept beside it, for a start on which the RAM is short.
No PC is left out (#134). With --allow-drop it is also measured without one, and said; a result that leaves a PC out never goes into the pool file, and one
that stands there is taken out.
With --compare also every PC alone is measured, and it says which way is the fastest (pool_tune_alone.py).
With --lossy also the settings with which answers can differ, one after the other on all PCs (SPLIT_LOSSY in rusting_tune_tables.py); those kept stand
in "over_pcs" as "lossy", and the result and every start say which they are. Without it none is tried, taken from a PC's own tuning, or kept from before.
Each try also says how fast one chat writes alone and what each PC used under the load: the card's watts (nvidia-smi says 100 % busy also while it waits), the processor, RAM, disks and network."""

import http.client
import itertools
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

import pool_tune as P
import pool_tune_alone
import pool_tune_load as load
import pool_tune_runs as stat
import pool_tune_use
import pools
import pools_chats
import pools_plan
import rusting_handover
import share
from rusting_cluster import PORT
from rusting_options import CLUSTER_CHATS, RPC_CHUNK
from rusting_tune_tables import SPLIT_LOSSY
from rusting_tune_tries import newest_patch
from rusting_tuned import SAME, written

START = {"users": None, "split": None, "chunk": None, "without": [], "first": None}  # None: as the pool does it by itself
STAGE_CHATS = 3  # with "stages" every PC has its own chats: one for each at least
KNOWN = {"users": 6, "split": "28,33,39", "stages": True}  # 25.1 tok/s with an RTX 2060, a GTX 1660 and an RTX 3060 in this order (#129): where three PCs begin
STEP = 8  # percent of the layers that one try moves from one PC to another
LEAST_SHARE = 5  # no PC is left with fewer
PAUSE = 10  # seconds between two tries: the other PCs have to let go of their cards and ports
MOST_CHATS = 8  # two steps of 4 chats are on the way at once
PEOPLE = 6  # long chats of the test load, at least: with the short questions enough for MOST_CHATS (a number of chats typed by hand: so many)
ALONE = 128  # tokens that one chat writes while nobody else does
DRAFT_FLAGS = {"--mtp", "--mtp-model", "--spec", "--spec-type", "--dflash", "--draft-model"}
# how one chat drafts over several PCs: the engine's options
DRAFTS = [("no drafts", {"--mtp": "0"})] + [("drafts: up to %d at once" % n, {"--mtp": str(n)}) for n in (1, 2, 3)] + [
    ("drafts: from the text alone, up to %d at once" % n, {"--mtp": "0", "--spec-type": "ngram-mod", "--spec-draft-n-max": str(n)}) for n in (3, 6)]
MARGIN = 256  # MB of a card kept free in place of the engine's 512: more experts on it
LEFT = re.compile(r"warning : without |game    : |\[[^\]]+\] busy: ")  # what rusting_cluster.py says when a helper does not take part
NO_ROOM = "hand-over: off for this start"  # what rusting_handover.py says: the try would measure what is measured already
# what an engine says as it loads; in front of it, for a worker, the PC ("[here ]", "[me@gaming]") and the time of the day
ROOM = re.compile(r"^(?:\[(?!\d\d:\d\d:\d\d\])([^\]]*?) *\] )?.*GPU memory: .*; plus (\d+) of (\d+) experts on the GPU in (\d+) MB")
COLOUR = re.compile(r"\x1b\[[0-9;]*m")
CARD_KEPT = 512  # MB of a card that the engine leaves free by itself (--vram-margin): no room for experts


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
    every = {x.split("=")[0] for x in args}  # also what follows "--" goes to the engine
    fixed = {"drafts": bool(every & DRAFT_FLAGS),
             "chats": bool(entry.get("chats") or cfg.get("chats") or flags & {"--users", "--parallel"}), "split": "--split" in flags,
             "threads": "--threads" in every, "margin": "--vram-margin" in every,
             "first": bool(flags & {"--split", "--first"}), "chunk": "--chunk" in flags,
             "handover": bool(every & {"--hand-over", "--hand-over-always", "--endless"}),
             "stages": bool(every & {"--stages", "--endless", "--hand-over", "--hand-over-always"}) or not cfg["pcs"].get("helpers")}
    words = {"drafts": "how a chat drafts (--mtp, --spec, --dflash, --draft-model)", "threads": "the CPU threads (--threads)", "margin": "the room for experts on the cards (--vram-margin)", "chats": "how many chats at once (\"chats\", --users)", "split": "how the layers are divided, and no helper is left out (--split)",
             "first": "which PC computes the first layers (--split, --first)", "chunk": "the pieces of a prompt (--chunk)",
             "handover": "one PC writing alone (--hand-over, --endless)", "stages": "three stages (--stages, --endless or --hand-over typed, or only two PCs)"}
    return {k for k, v in fixed.items() if not v}, ["fixed by the pool file, not tried: " + words[k] for k, v in fixed.items() if v]


def entry_with(pcs, entry, config):
    """the model's entry with these settings as "over_pcs"; without any of them: without it"""
    found = {k: v for k, v in config.items() if v and k != "without"}  # a PC less is only ever measured, never written down
    out = {k: v for k, v in entry.items() if k != "over_pcs"}
    if found:
        out["over_pcs"] = dict(pcs=[pcs["files"], *pcs.get("helpers", [])], **found)
    return out


def kind(config):
    """settings that give the same layers when nothing names them: which PCs, in which order, divided which way"""
    return " ".join([*config["without"], "|", config["first"] or "", config["split"] or "", *(["alone"] if config.get("handover") else [])])


class Cluster(P.Server):
    """the engines on all PCs for one try, started as the pool starts them"""

    def __init__(self, job):
        self.port, self.file, self.stop_with = pools.users.free_port(), P.STATE + "/rpc.log", signal.SIGINT  # SIGINT: all PCs end in order
        fill, self.ran = str(self.port), shlex.join(job["cmd"])
        env = dict(os.environ, **{k: v.replace("{port}", fill) for k, v in job["env"].items()})
        cmd = ["taskset", "-c", job["cpus"]] + [x.replace("{port}", fill) for x in job["cmd"]]

        def first():
            signal.signal(signal.SIGINT, signal.SIG_DFL)  # also for a tuner that was started in the background, where Ctrl-C is ignored
            share.with_us()  # the cluster ends if this script is killed

        with open(self.file, "w") as log:
            self.proc = subprocess.Popen(cmd, cwd=P.ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, preexec_fn=first)

    def stop(self):
        super().stop()
        self.keep_times()

    def said(self):
        with open(self.file, errors="replace") as f:
            return f.read().splitlines()

    def keep_times(self):
        """the engine's "rpc-times:" lines (patch 71, STRATA_RPC_TIMES) stay: rpc.log is written anew at every try"""
        lines = [x for x in self.said() if "rpc-times:" in x]
        if lines:
            with open(P.STATE + "/rpc-times.log", "a") as log:
                log.write("\n".join(["== %s  %s" % (time.strftime("%Y-%m-%d %H:%M"), self.ran), *lines, ""]))

    def no_room(self):
        """what rusting_handover.py said if it left --hand-over off, because its PC cannot hold the model just now: how much stays in RAM and is free; else None"""
        line = next((x for x in self.said() if x.startswith(NO_ROOM)), None)
        return line and line.partition("cannot hold the model: ")[2].partition(". Writing goes")[0]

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
        self.kept, self.prompts = None, "tune"  # the runs of the best setting so far

    def used(self, config):
        """{name: (SSH address, card)} of the PCs that take part with these settings"""
        others = [h for h in self.helpers if h not in config["without"]] + [self.pcs["files"]]
        return dict({"this PC": (None, self.cfg["pools"][self.name]["gpus"][0])}, **{pc: (pc, 0) for pc in others})

    def job(self, config):
        """the model's server with these settings, as the pool would start it; "without" (--allow-drop): with fewer PCs"""
        pcs = dict(self.pcs, helpers=[h for h in self.helpers if h not in config.get("without", [])])
        cfg = dict(self.cfg, pcs=pcs, pools=dict(self.cfg["pools"], **{self.name: entry_with(pcs, self.cfg["pools"][self.name], config)}))
        return next(j for j in pools.plan(cfg, *pools.this_pc())[0] if j["name"] == self.name)

    def once(self, config):
        """the work once with these settings: the cluster is started for it and ends after it"""
        if config.get("alone"):  # --compare: one PC by itself
            return pool_tune_alone.once(self, config, end)
        job = self.job(config)
        if not self.a.lossy:  # also not what a PC's own "rusting tune --lossy" found
            job["env"] = dict(job["env"], **{SAME: "1"})
        cluster, failed = Cluster(job), True
        try:
            got = self.tried(cluster, job, config)
            failed = "error" in got and not got.get("later")
        except Away:
            P.say("log     : of this try: %s" % stat.keep_log(cluster.file))
            failed = False
            raise
        finally:
            end(cluster)
        if failed:
            got["error"] += "   (log of this try: %s)" % stat.keep_log(cluster.file)
        return got

    def tried(self, cluster, job, config):
        """once(), while the cluster runs"""
        why = cluster.ready()
        whole(cluster)
        if why:
            return {"error": why}
        why = config.get("handover") and cluster.no_room()
        if why:
            return {"error": "%s has too little RAM free for --hand-over just now: not measured, the same command tries it again (%s)" % (self.pcs["files"], why), "later": True}
        self.heard(cluster, config)
        got = self.work(cluster, job, config)
        if "error" in got:
            time.sleep(PAUSE * load.PACE)  # what ended it may not have been said yet
        whole(cluster)
        if cluster.proc.poll() is not None:
            return {"error": "the cluster ended in the middle   (%s)" % cluster.file}
        return got

    def work(self, cluster, job, config):
        """the load, through an address that hands it on as the pool does"""
        up = {self.name: True}
        door = pools.gate(("127.0.0.1", 0), {self.name: cluster.port}, up, True, ready={self.name}, among={"all": [self.name]})
        desk = door.RequestHandlerClass.desk
        desk.places.follow(self.name, job["chats"], pools_chats.window(job["cmd"]))
        desk.split.add(self.name)
        desk.book.say = desk.places.say = lambda *_, **__: None  # no line for every request between those of the tuner
        threading.Thread(target=door.serve_forever, daemon=True).start()
        threading.Thread(target=cluster.watch, args=(up, self.name), daemon=True).start()
        meter, port = None, door.server_address[1]
        try:
            try:
                stat.warm_up(port, self.a.fill)
                ask = [{"role": "user", "content": "Alone %s. Count the stations of a railway line." % self.prompts}]
                alone, undrafted = load.ask(port, ask, ALONE), load.ask(port, ask, ALONE, extra=stat.NO_DRAFTS)
            except (OSError, RuntimeError, ValueError, http.client.HTTPException) as e:
                return {"error": "%s: %s" % (type(e).__name__, e)}
            meter, heard = pool_tune_use.Meter(self.used(config)), len(cluster.said())
            got = load.day(port, self.prompts, self.a.people, self.a.fill)
            if "error" not in got:
                self.seen(config, alone, undrafted, meter.stop())
                meter = None
                self.per_token(cluster.said()[heard:], config)
            return got
        finally:
            if meter:
                meter.stop()
            up[self.name] = False
            door.shutdown()
            door.server_close()

    def seen(self, config, alone, undrafted, use):
        """says and keeps what is not part of the verdict: one chat alone, and what each PC used under the load"""
        speed = lambda x: round(x["tokens"] / max(x["end"] - x["first"], 1e-3), 1)
        watts = {name: u["watts"] for name, u in use.items() if "watts" in u}
        kept = self.saved.data.setdefault("seen", {}).setdefault(self.key(config), {})
        kept.update(alone=kept.get("alone", []) + [speed(alone)], undrafted=kept.get("undrafted", []) + [speed(undrafted)], watts=watts, use=use)
        P.say("          one chat alone writes %.1f tok/s, %.1f without drafting; watts under load: %s" % (
            speed(alone), speed(undrafted), ", ".join("%s %d" % x for x in watts.items()) or "no card says any"))
        room = self.saved.data.get("room", {}).get(self.key(config), {})
        for name, u in use.items():
            P.say("          %-10s %s%s" % (name, pool_tune_use.words(u), " | experts on its card: %d of %d" % tuple(room[name][:2]) if name in room else ""))

    def per_token(self, said, config):
        """where the time of a written token went on each PC, in short; only with STRATA_RPC_TIMES=1 (at night)"""
        there = [h for h in self.helpers if h not in config.get("without", [])]  # this PC's worker listens on the first port, each helper's on the next
        names = {"127.0.0.1:%d" % (PORT + i): name for i, name in enumerate(["this PC", *there])}
        for line in pool_tune_use.token_times(said, names, self.pcs["files"]):
            P.say("          " + line)

    def key(self, config):
        return json.dumps(config, sort_keys=True)

    def heard(self, cluster, config):
        """passes the cluster's warnings on, and keeps how the launcher divides the layers when nothing says otherwise: the tries move from there"""
        said = cluster.said()
        room = {}
        for found in filter(None, (ROOM.match(COLOUR.sub("", line)) for line in said)):
            pc = {None: self.pcs["files"], "here": "this PC"}.get(found[1], found[1])
            room[pc] = [int(x) for x in found.group(2, 3, 4)]  # experts on the card, of those of its layers, their MB
        if room:
            self.saved.data.setdefault("room", {})[json.dumps(config, sort_keys=True)] = room
        for line in said:
            if line.startswith("warning : ") and line not in self.warned:
                self.warned.add(line)
                P.say(line)
            fit = re.search(r"--parallel (\d+): the state of (\d+) slots fits", line)
            if fit:
                P.say("note    : %s chats asked for, the cards hold the state of %s: the others wait" % fit.groups())
        if config["split"] not in (None, "lanes", "memory"):
            return
        line = next((x for x in reversed(said) if x.startswith("layers  : ")), "")
        got = [int(x) for x in re.findall(r"(\d+) % ", line)]
        there = len(self.helpers) - len(config["without"]) + 2
        if len(got) == 1 and there == 2:
            got.append(100 - got[0])
        if len(got) == there:
            self.saved.data.setdefault("layers", {})[kind(config)] = got

    def layers(self, config):
        """[percent for each PC, in the order of names()], or None"""
        if config["split"] not in (None, "lanes", "memory"):
            return [int(x) for x in config["split"].split(",")]
        return self.saved.data.get("layers", {}).get(kind(config))

    def cores(self, name):
        """the logical CPUs of a PC, as its counters showed them under a load; 0 if not known"""
        return next((x["use"][name]["cpus"] for x in self.saved.data.get("seen", {}).values() if x.get("use", {}).get(name, {}).get("cpus")), 0)

    def names(self, config):
        """the PCs in the order of their layers"""
        got = ["this PC"] + [h for h in self.helpers if h not in config["without"]] + [self.pcs["files"]]
        if config.get("handover"):  # the order of reading: the helpers first, this PC next to last (rusting_handover.reading_order)
            return [got[i] for i in rusting_handover.reading_order(sorted(range(len(got)), key=lambda i: got[i] != config["first"]))]
        return sorted(got, key=lambda x: x != config["first"]) if config["first"] else got

    def room(self, config):
        """([experts each card holds, in the order of names()], experts of the model), seen with these settings; None if a PC did not say"""
        key = json.dumps(config, sort_keys=True)
        said, use = self.saved.data.get("room", {}).get(key, {}), self.saved.data.get("seen", {}).get(key, {}).get("use", {})
        names = self.names(config)
        if any(n not in said for n in names):
            return None
        holds = []
        for name in names:
            on, of, mb = said[name]
            spare = use.get(name, {}).get("free", 0) - CARD_KEPT
            more = spare * on / mb if on == of and mb and spare > 0 else 0  # all of its experts are on the card, and there is room for others
            holds.append(int(on + more))
        return holds, sum(said[name][1] for name in names)

    def runs(self, config, n):
        """n runs of a setting, also those of an earlier call; the last one may be {"error"}. Fewer when the time is up, after one of this call at least.
        A setting that failed twice is not started again (the start is: nothing goes without it)"""
        key, new = self.key(config), 0
        kept = self.saved.data["tries"].setdefault(key, [])
        failed = self.saved.data.setdefault("failed", {})
        while len(kept) < n:
            if config != self.first and failed.get(key, [0])[0] >= 2:
                return kept + [{"error": "%s (twice: not tried again)" % failed[key][1]}]
            if config != self.first and new and self.over():
                break
            got = self.once(config)
            if got.get("later"):
                return kept + [got]
            if "error" in got:
                failed[key] = [failed.get(key, [0])[0] + 1, got["error"]]
                self.saved.write()
                return kept + [got]
            kept.append(got)
            new += 1
            self.saved.write()
        return kept[:n]

    def start(self, config):
        """the setting that all others are compared with"""
        self.first = config
        P.say("start   : the cluster as the pool starts it by itself, without an earlier result. %d times" % stat.RUNS)
        got = self.runs(config, stat.RUNS)
        if "error" in got[-1]:
            P.die("the pool does not run as it is: %s" % got[-1]["error"])
        self.best, self.result, self.kept = config, stat.median(got), got
        P.say("          %s" % stat.told(got))

    def measure(self, label, config):
        """all runs of a setting, or None: it failed, or the time is up before all are there"""
        if len(self.saved.data["tries"].get(self.key(config), [])) < stat.RUNS and self.over():
            self.cut = True
            return None
        self.count += 1
        P.say("try %-4d: %s" % (self.count, label))
        got = self.runs(config, stat.RUNS)
        if "error" in got[-1]:
            P.say("          failed: %s" % got[-1]["error"])
            return None
        if len(got) < stat.RUNS:
            self.cut = True
            P.say("          %d of %d runs, the time is up: not judged yet, the same command goes on" % (len(got), stat.RUNS))
            return None
        words = stat.alone_words(self.saved.data.get("seen", {}).get(self.key(config), {}))
        if words:
            P.say("          " + words)
        return got

    def go(self, label, **change):
        """one setting more; taken if all its runs are better than those of the best (#135)"""
        config = dict(self.best, **change)
        got = config != self.best and self.measure(label, config)
        if not got:
            return False
        gain = stat.clearly(got, self.kept)
        P.say("          %s: %s" % ("kept" if gain else "no gain", stat.told(got)))
        if gain:
            self.best, self.result, self.kept = config, stat.median(got), got
            P.keep_best(self)
        if self.count % stat.AGAIN == 0:
            stat.drift(self)
        return gain


def tries(t, may, chats):
    """one setting after the other, on top of what was kept. may: what may be tried; chats: how many the pool answers at once now"""
    if len(t.helpers) == 1 and {"split", "chats", "stages"} <= may:  # three PCs
        t.go("%d chats, layers %s, three stages: what worked with three PCs (#129)" % (KNOWN["users"], KNOWN["split"]), **KNOWN)
    if "stages" in may and len(t.names(t.best)) > 2:
        stages(t, may, chats)
    if "split" in may:
        t.go("layers by the speed and memory of the cards: the first PC computes while all others do", split="lanes")
        t.go("layers by the speed of the cards, none more than it holds with their experts", split="memory")
    if "first" in may:
        for pc in t.helpers:
            t.go("%s computes the first layers, beside the others" % pc, first=pc, split=None)
            if "split" in may:
                t.go("%s first, layers by the speed and memory of the cards" % pc, first=pc, split="lanes")
    if "chats" in may:
        if chats != 1:
            t.go("one chat at a time: it drafts, the others wait", users=1)
        for n in sorted({2, 3, min(chats + 1, MOST_CHATS), 4, 6, MOST_CHATS}):
            if n != chats:
                t.go("%d chats at once" % n, users=n)
    if "chunk" in may:
        if t.go("a prompt is read in pieces of %d tokens" % (2 * RPC_CHUNK), chunk=2 * RPC_CHUNK):
            t.go("... of %d tokens" % (4 * RPC_CHUNK), chunk=4 * RPC_CHUNK)
        else:
            t.go("a prompt is read in pieces of %d tokens" % (RPC_CHUNK // 2), chunk=RPC_CHUNK // 2)
    if "split" in may:
        by_room(t)
        divide(t)
    each_pc(t, may)
    if "stages" in may and len(t.names(t.best)) > 2 and stages(t, may, chats):  # once more, on top of the rest
        if "chats" in may:
            for n in (4, 6, MOST_CHATS):
                t.go("... with %d chats at once" % n, users=n)
        if "split" in may:
            by_room(t)
            divide(t)
    if "drafts" in may:
        drafts(t, chats)
    if t.a.lossy:
        lossy_tries(t, chats)
    if "handover" in may:  # last, so that what was found before stays whole for a start on which that PC's RAM is short
        off = {"stages": False} if t.best.get("stages") else {}  # one PC writing alone has no stages
        t.go("%s writes alone, all PCs read a long prompt (--hand-over)" % t.pcs["files"], handover=True, split=None, other_split=t.best.get("other_split") or t.best["split"], **off)
    if t.a.allow_drop and "split" in may:  # a typed --split has a number for every PC
        dropped(t)


def dropped(t):
    """--allow-drop: what a PC less would do. Only said and kept in best.json: a result that leaves a PC out never goes into the pool file (#134)"""
    sets = [[pc] for pc in t.helpers] + ([sorted(t.helpers)] if t.a.compare and len(t.helpers) > 1 else [])  # also both: alone neither may be a gain
    for out in sets:
        config = dict(t.best, without=out, split=None, handover=False, first=None if t.best["first"] in out else t.best["first"])
        if len(t.helpers) + 2 - len(out) < 3:
            config.pop("stages", None)  # stages need three PCs
        got = t.measure("without %s (not for the pool file)" % " and ".join(out), config)
        if got:
            t.extra.setdefault("dropped", {})[" and ".join(out)] = dict(stat.median(got), faster=stat.clearly(got, t.kept))


def drafts(t, chats):
    """how the one chat that is answered drafts. With more chats than one the engine does not draft over several PCs"""
    if (t.best["users"] or chats) != 1:
        return P.say("note    : drafts are tried only with one chat at a time (\"cluster chats 1\"): over several PCs more chats have none")
    for label, flags in DRAFTS:
        t.go(label, drafts=flags)


def lossy_tries(t, chats):
    """--lossy: on top of the rest, the settings with which answers can differ. What was typed in the pool file is not tried"""
    typed = set(re.findall(r"STRATA_\w+|--[\w-]+", " ".join(t.cfg["pools"][t.name].get("args", []))))
    for label, change in SPLIT_LOSSY:
        name = next(iter(change))
        if name not in typed and not (name == "--tail-skip" and (t.best["users"] or chats) > 1):  # the engine does not take that one with --parallel
            t.go(label, lossy=dict(t.best.get("lossy") or {}, **change))


def differing(config):
    """the settings of these with which answers can differ, as text; "" without"""
    return "; ".join(written(*x) for x in (config.get("lossy") or {}).items())


def stages(t, may, chats):
    """every PC works on its own chats, which needs three chats; then the same with steps that are passed on early (patch 73). True if it is new"""
    now = t.best["users"] or chats
    more = {"users": STAGE_CHATS} if now < STAGE_CHATS and "chats" in may else {}
    if now < STAGE_CHATS and not more:
        P.say("note    : three stages need %d chats at once, and \"chats\" is set to %d: not tried" % (STAGE_CHATS, now))
        return False
    had = bool(t.best.get("stages"))
    if not had:
        t.go("three stages: every PC computes a step, or a piece of a prompt, of its own", stages=True, **more)
    if t.best.get("stages") != 2:
        t.go("three stages that pass steps on before this PC computes (STRATA_RPC_STAGES=2, patch 73)", stages=2, **more)
    return not had and bool(t.best.get("stages"))


def each_pc(t, may):
    """the CPU threads and the room for experts on the card, for one PC after the other"""
    for name in t.names(t.best):
        cpus = t.cores(name)
        if "threads" in may and cpus >= 4:  # by itself the engine takes one for each physical core
            for n in (cpus, cpus // 2 - 1):
                t.go("%s computes experts with %d CPU threads" % (name, n), threads=dict(t.best.get("threads") or {}, **{name: n}))
        if "margin" in may:
            t.go("%s keeps %d MB of its card free: more experts on it" % (name, MARGIN), margin=dict(t.best.get("margin") or {}, **{name: MARGIN}))


def capped(speeds, caps):
    """percent for each PC: by SPEEDS, but none above its CAP; what one cannot take goes to the others, again by speed. The caps add up to 100 or more"""
    got, left, free = [0.0] * len(caps), 100.0, set(range(len(caps)))
    while free:
        share = {i: left * speeds[i] / sum(speeds[j] for j in free) for i in free}
        full = [i for i in free if share[i] > caps[i]]
        for i in full or list(free):
            got[i] = caps[i] if full else share[i]
            left -= got[i]
            free.remove(i)
    return got


def by_room(t):
    """the layers by how many experts each card holds, as the engines said it: by speed as far as they fit, and every card equally full"""
    seen = t.room(t.best)
    if not seen:
        return P.say("note    : not every PC said how many experts its card holds: the layers are not set by it")
    holds, experts = seen
    P.say("note    : room for experts on the cards: %s; the model has %d" % (", ".join("%s %d" % x for x in zip(t.names(t.best), holds)), experts))
    ways = [("every card equally full", [100.0 * h / sum(holds) for h in holds])]
    usual = t.saved.data.get("layers", {}).get(kind(dict(t.best, split=None)))  # by the speed of the cards
    if usual and len(usual) == len(holds) and sum(holds) >= experts:
        ways.insert(0, ("by speed, none above its room", capped(usual, [100.0 * h / experts for h in holds])))
    for what, shares in ways:
        parts = [round(x) for x in shares[:-1]]
        parts.append(100 - sum(parts))
        if min(parts) >= LEAST_SHARE and parts != t.layers(t.best):
            split = None if parts == usual else ",".join(map(str, parts))
            t.go("layers %s: what each card was seen to hold, %s" % (",".join(map(str, parts)), what), split=split)


def divide(t):
    """moves layers from one PC to another, again and again in one direction as long as that is a gain"""
    names = t.names(t.best)
    if not t.layers(t.best):
        P.say("note    : how the layers are divided by itself is not known (a card that the launcher has no speed for): not tried")
        return
    for i, j in itertools.permutations(range(len(names)), 2):
        while t.layers(t.best)[i] - STEP >= LEAST_SHARE:
            new = list(t.layers(t.best))
            new[i], new[j] = new[i] - STEP, new[j] + STEP
            usual = t.saved.data.get("layers", {}).get(kind(dict(t.best, split=None)))
            split = None if new == usual else ",".join(map(str, new))  # the usual division is the setting that was measured without one
            if not t.go("layers %s: %s takes %d %% from %s" % (",".join(map(str, new)), names[j], STEP, names[i]), split=split):
                break


def words(t, config, chats):
    """these settings, for a person"""
    layers = t.layers(config)
    each = ["%s %s" % (name, what % n) for key, what in (("threads", "%d threads"), ("margin", "%d MB free")) for name, n in (config.get(key) or {}).items()]
    each += ["three stages" + (" (STRATA_RPC_STAGES=2)" if config["stages"] == 2 else "")] if config.get("stages") else []
    each += [" ".join(w for pair in config["drafts"].items() for w in pair)] if config.get("drafts") else []
    alone = ""
    if config.get("handover"):
        alone = ", %s writes alone (with too little RAM free there: as without that, layers %s)" % (t.pcs["files"], config.get("other_split") or "by the speed of the cards")
    return "%d chat(s) at once, prompts in pieces of %d tokens, layers %s%s%s%s" % (
        config["users"] or chats, config["chunk"] or RPC_CHUNK,
        ", ".join("%d %% %s" % x for x in zip(layers, t.names(config))) if layers else "by the speed of the cards",
        ", %s first" % config["first"] if config["first"] else "", ", without %s" % " and ".join(config["without"]) if config["without"] else "",
        ", " + ", ".join(each) if each else "") + alone + ("; answers can differ: %s" % differing(config) if differing(config) else "")


def save(path, cfg):
    """the pool file anew; the one before: .bak"""
    shutil.copyfile(path, path + ".bak")
    with open(path + ".new", "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.replace(path + ".new", path)


def discard(a, cfg, name):
    """an "over_pcs" of an earlier tuning that leaves a PC out goes, before anything is measured (#134). The pool already starts without it (pools_plan.py)"""
    if not cfg["pools"][name].get("over_pcs", {}).get("without"):
        return
    gone = " and ".join(cfg["pools"][name]["over_pcs"]["without"])
    if a.dry_run:
        return P.say("note    : the result in %s leaves out %s: it is not used, and a run without --dry-run takes it out" % (a.file, gone))
    del cfg["pools"][name]["over_pcs"]
    on_disk = P.read_pools(a.file)
    on_disk["pools"][name].pop("over_pcs", None)
    save(a.file, on_disk)
    P.say("written : %s without the earlier result of %s, which left out %s (before: %s.bak)" % (a.file, name, gone, os.path.basename(a.file)))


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
    save(a.file, cfg)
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
    at_start = stat.median(t.saved.data["tries"][t.key(START)][:stat.RUNS])
    P.say("\n%s: %s\n          %s\n          at the start: %s" % ("best    " if done else "so far  ", P.told(t.result), words(t, t.best, chats), P.told(at_start)))
    write(a, t.name, t.pcs, t.best, done)
    for out, got in t.extra.get("dropped", {}).items():
        P.say("advice  : without %s it is %s: %s. Not written into the pool file: every PC stays" % (out, "faster" if got["faster"] else "not clearly faster", P.told(got)))
    if a.compare:
        pool_tune_alone.advice(t)
    if differing(t.best):
        P.say("warning : answers can differ from the usual ones with: %s. Every start says so; \"cluster tune\" without --lossy leaves them out" % differing(t.best))
    elif a.lossy:
        P.say("answers : as without --lossy: nothing that changes them was faster%s" % ("" if done else " so far"))
    if done:
        P.say("then    : bin/bun-engine start cluster")


def prepared(a, cfg, name):
    """(the tuner, what it may try, the job of the start), after what it says about all that"""
    others = [f for f, v in (("--no-alone", a.no_alone), ("--cluster", a.cluster), ("--not-here", a.not_here), ("--docker", a.docker), ("--repo", a.repo != "bun-engine")) if v]
    if others:
        P.die("%s: for copies, each PC with its own model: add --copies. The PCs of the one model are those of \"cluster pcs\"" % ", ".join(others))
    pcs = cfg["pcs"]
    t = Tuner(a, cfg, name)
    may, notes = may_try(cfg, name)
    job = t.job(START)
    # with the number typed ("cluster chats 4") the settings are chosen for that many at work, not for a crowd that waits for a place
    a.people = a.people or (max(len(pcs.get("helpers", [])) + 3, PEOPLE) if "chats" in may else job["chats"])
    P.say("cluster : %s as one model over this PC, %s%s (model files)" % (name, "".join(x + " (helper), " for x in t.helpers), pcs["files"]))
    for note in notes:
        P.say("note    : " + note)
    return t, may, job


def would(a, t, may, job):
    """--dry-run: what would be tried"""
    known = len(t.helpers) == 1 and {"split", "chats", "stages"} <= may
    what = [x for k, x in (("stages", "%d chats with layers %s in three stages" % (KNOWN["users"], KNOWN["split"]) if known else ""),
                           ("stages", "three stages, every PC its own chats, also with STRATA_RPC_STAGES=2"), ("split", "the layers by speed and memory of the cards"),
                           ("first", "each helper as the first PC" if t.helpers else ""),
                           ("handover", "the PC with the files writing alone (--hand-over)"), ("chats", "chats at once, up to %d" % MOST_CHATS),
                           ("chunk", "pieces of a prompt"), ("split", "the layers by the experts each card was seen to hold"), ("split", "moving layers from PC to PC"),
                           ("threads", "the CPU threads of each PC"), ("margin", "the room for experts on each card"),
                           ("drafts", "ways to draft, if one chat at a time is kept"),
                           ("split", "without each helper, only said (--allow-drop)" if t.helpers and a.allow_drop else "")) if k in may and x]
    what += ["%d settings with which answers can differ (--lossy)" % len(SPLIT_LOSSY)] if a.lossy else []
    what = ["each PC that has the model files alone (--compare)"] + what if a.compare else what
    P.say("note    : the tune itself needs the cards of all PCs: first bin/bun-engine stop (or stop the service that runs the pool), and no model server on the others")
    P.say("would   : start the cluster as below, %d times, then try one after the other, %d starts each, with %d long chats and %d short questions: %s" % (
        stat.RUNS, stat.RUNS, a.people, len(load.SHORT_AT), ", ".join(what) or "nothing is left to try"))
    pools_plan.show([job], [])


def run(a, cfg, name):
    """ "cluster tune" for the split model NAME of the pool file CFG"""
    discard(a, cfg, name)
    t, may, job = prepared(a, cfg, name)
    if a.dry_run:
        return would(a, t, may, job)
    gpus = pools.this_pc()[0]
    about = [name, {k: v for k, v in cfg["pools"][name].items() if k != "over_pcs"}, cfg["pcs"], cfg.get("chats"), [[g, m] for g, m in sorted((gpus or {}).items())],
             newest_patch(), a.people, a.fill, CLUSTER_CHATS, "median of %d" % stat.RUNS]  # what an older way measured does not count
    t.prompts = stat.prompts(cfg["pools"][name].get("args", []))
    t.saved = P.Saved(about, a.fresh, "rpc-state.json")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    away = None
    try:
        P.keep_best(t)  # "finished" of an earlier run is over
        if may or a.lossy or a.compare:
            t.start(dict(START))
            if a.compare:
                pool_tune_alone.compare(t, job)  # first: with --minutes it is measured before the many settings
            tries(t, may, job["chats"])
            if not t.cut:
                stat.drift(t, "end")
    except Away as e:
        away = str(e)
    except KeyboardInterrupt:
        P.say("\nstopped. The same command goes on from here; the best so far is in %s/best.json" % P.STATE)
        sys.exit(130)
    if not may and not a.lossy and not a.compare:
        P.keep_best(t, True)
        return P.say("nothing : everything is set by hand in the pool file")
    finish(a, t, job["chats"], away)

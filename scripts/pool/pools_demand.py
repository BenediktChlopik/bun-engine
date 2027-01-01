"""The pool, models on request ("auto" in the pool file, "pool auto on"): a request for a model that does not run waits, and the pool starts the model as soon
as there is room, beside the others if they all fit. If a model that nobody has asked for a while is in the way, it makes room.
A part of pools.py, which is the file to start and to import.

What counts as room: the cards (as in the pool file: two models share a card only if both have a "vram"), the boards, what other programs hold on those cards
(a game), and an estimate of the RAM. An answer that runs is never cut off for another model, and a model with "keep" never makes room.
"off" with "wanted" ("pool load NAME --when-free"): started as soon as there is room, but nobody makes room for it."""

import collections
import os
import subprocess
import threading
import time

from pools_plan import embed_bytes, is_muse, plan, ram_gib, small, split, this_pc

IDLE, WAIT = 60, 600  # seconds without a question after which a model makes room; that a request waits at most
SHORT = 3  # seconds: so long a model is left alone after its last answer in any case
BUSY = 1024  # MiB of a card that other programs hold: from here on it counts as in use, as in free_cards() of rusting_options.py
PAUSE = 60  # seconds: a model that did not start is not tried again so soon
SYSTEM = 1.5  # GiB of RAM for the system itself
CARD_REST = 1.8  # GiB of a card that hold no weights (rusting_options.py)
WEIGHTS = {"muse": 10.9, "fpga": 21.9, "board": 21.9, "ternary": 9}  # GiB of the usual files; every other big model is Qwen4 in 3 bits
QWEN4 = 16.0


def settings(cfg):
    """{"idle", "wait"} of a pool that starts models on request, or None"""
    auto = cfg.get("auto")
    return {"idle": IDLE, "wait": WAIT, **auto} if isinstance(auto, dict) else {"idle": IDLE, "wait": WAIT} if auto else None


class Demand:
    """who waits for which model. The address (pools_server.py) asks, the pool's own loop answers"""

    def __init__(self, cfg):
        self.lock, self.waiting, self.failed, self.last = threading.Lock(), collections.OrderedDict(), {}, {}
        self.broken = set()  # models whose last start did not work: /v1/models does not offer them (pools_server.py)
        self.follow(cfg)

    def follow(self, cfg):
        """the pool file, now or after a change"""
        self.auto, pools = settings(cfg), cfg["pools"]
        self.like = {n: p["like"] for n, p in pools.items() if "like" in p}
        self.mine = [n for n, p in pools.items() if "url" not in p and "among" not in p]  # what this PC can start
        self.groups = {n: p["among"] for n, p in pools.items() if "among" in p and not p.get("off")}
        with self.lock:
            for n in [n for n, w in self.waiting.items() if n not in self.mine]:
                del self.waiting[n]
            for n, w in list(self.waiting.items()):
                w["wish"] = False
                if not w["asked"]:
                    del self.waiting[n]
            for n in self.mine:
                if pools[n].get("off") and pools[n].get("wanted"):
                    self.waiting.setdefault(n, self.entry())["wish"] = True
            self.failed.clear()
            self.broken.clear()

    def wish(self, name):
        with self.lock:
            self.waiting.setdefault(name, self.entry())["wish"] = True

    def unwish(self, name):
        with self.lock:
            w = self.waiting.get(name)
            if w:
                w["wish"] = False
                if not w["asked"]:
                    del self.waiting[name]

    @staticmethod
    def entry():
        return {"since": time.monotonic(), "asked": 0, "wish": False, "why": ""}

    def model_for(self, name):
        """the model that has to run for this name, or None: nothing that is started here"""
        if not self.auto:
            return None
        if not name and len(self.mine) == 1:
            name = self.mine[0]
        if name in self.groups:
            return next((n for n in self.groups[name] if n in self.mine), None)
        return name if name in self.mine else None

    def idle(self):
        return (self.auto or {"idle": IDLE})["idle"]

    def ask(self, name):
        with self.lock:
            self.waiting.setdefault(name, self.entry())["asked"] += 1

    def leave(self, name):
        """a request does not wait any more: its model is there, or it gave up"""
        self.used(name)
        with self.lock:
            w = self.waiting.get(name)
            if w:
                w["asked"] -= 1
                if w["asked"] <= 0 and not w["wish"]:
                    del self.waiting[name]

    def done(self, name):
        """it is there: a wish is fulfilled, for itself and its copies. Requests take themselves off the list"""
        with self.lock:
            self.broken.discard(self.like.get(name, name))
            for n in [n for n in self.waiting if self.like.get(n, n) == name or n == name]:
                self.waiting[n].update(wish=False, why="")
                if not self.waiting[n]["asked"]:
                    del self.waiting[n]

    def used(self, name):
        self.last[self.like.get(name, name)] = time.monotonic()

    def quiet(self, name):
        """seconds since somebody asked this model for something"""
        return time.monotonic() - self.last.get(name, 0)

    def why(self, name):
        with self.lock:
            return self.waiting.get(name, {}).get("why", "")

    def say(self, name, why):
        """the reason why it still waits; printed when it is another one"""
        with self.lock:
            w = self.waiting.get(name)
            if not w or w["why"] == why:
                return
            w["why"] = why
        print("waiting : %s, %s" % (name, why), flush=True)

    def fail(self, name, why, broken=True):
        """it cannot be started: those who wait for it are told, and for a while nobody tries again. broken False: the user took it back, nothing is wrong"""
        with self.lock:
            if broken:
                self.broken.add(self.like.get(name, name))
            w = self.waiting.get(name)
            self.failed[name] = time.monotonic() + PAUSE, why
            if w:
                w.update(why=why, wish=False)
                if not w["asked"]:
                    del self.waiting[name]

    def no(self, name):
        """why this model is not started just now, "" if it may be"""
        until, why = self.failed.get(name, (0, ""))
        return why if time.monotonic() < until else ""

    def turn(self):
        """[(name, does a request wait for it?, seconds that it waits)], requests first, each the oldest first"""
        with self.lock:
            now = time.monotonic()
            return sorted(((n, w["asked"] > 0, now - w["since"]) for n, w in self.waiting.items() if not self.no(n)), key=lambda x: (not x[1], -x[2]))

    def shown(self):
        """for the state that "status" and the web page read"""
        with self.lock:
            now = time.time() - time.monotonic()
            return {n: {"why": w["why"], "asked": w["asked"], "wish": w["wish"], "since": round(now + w["since"])} for n, w in self.waiting.items()}


# ---- is there room?

def held():
    """{card: (MiB in use, MiB in all)}; {} if nvidia-smi does not say"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return {}
    rows = [[y.strip() for y in x.split(",")] for x in r.stdout.splitlines()]
    return {int(a): (int(b), int(c)) for a, b, c in (x for x in rows if len(x) == 3 and all(y.isdigit() for y in x))}


def cards_of(cfg, name):
    g = cfg["pools"][name].get("gpus", [])
    return set(cfg.get("gpu_pools", {}).get(g, {}).get("gpus", []) if isinstance(g, str) else g)


def vram_of(cfg, name):
    p = cfg["pools"][name]
    return p.get("vram") or (cfg.get("gpu_pools", {}).get(p["gpus"], {}).get("vram") if isinstance(p.get("gpus"), str) else None)


def needs_ram(cfg, name, gpus):
    """GiB of RAM that a model keeps in use, an estimate: what of its file does not fit its cards, and 1 GiB for its window and the rest"""
    p = cfg["pools"][name]
    if small(p):
        return 1
    weights = WEIGHTS["muse"] if is_muse(p) else WEIGHTS.get(p.get("engine"), QWEN4)
    if p.get("engine") == "embed":  # a large embedding model: as large as its files
        weights = embed_bytes(p) / 2**30
    if p.get("model") and os.path.isfile(p["model"]):
        weights = os.path.getsize(p["model"]) / 2**30
    if split(cfg, p):  # this PC holds only its layers
        weights /= 2 + len(cfg["pcs"].get("helpers", []))
    cards = sum(((vram_of(cfg, name) or gpus.get(g, 0)) / 1024 for g in cards_of(cfg, name)), 0) if gpus else 0
    return max(weights - max(cards - CARD_REST, 0), 0) + 1


def too_much(cfg, gpus):
    """what is short of RAM if all loaded models of this file run, or "". One big model alone may always run: then the SSD helps out"""
    on = [n for n, p in cfg["pools"].items() if not p.get("off") and not {"url", "among", "like"} & set(p)]
    if sum(not small(cfg["pools"][n]) for n in on) < 2 or not ram_gib():
        return ""
    need, have = sum(needs_ram(cfg, n, gpus) for n in on), ram_gib() - SYSTEM
    return "" if need <= have else "together they need about %.0f GB of RAM, and there are %.0f" % (need, have)


def in_the_way(run, cfg, base, leave, ram):
    """the next model that would have to make room: on the same card first, then the one that was not asked for the longest"""
    others = [n for n in run.models if n != base and n not in leave and not cfg["pools"].get(n, {"off": True}).get("off")]
    others += [n for n, p in cfg["pools"].items() if n not in run.models and n not in (base, *leave) and not p.get("off") and not {"url", "among", "like"} & set(p)]  # loaded in the file, but it ended
    if ram:
        others = [n for n in others if not small(cfg["pools"][n])]
    mine = cards_of(cfg, base)
    one = split(cfg, cfg["pools"][base])  # one model at a time runs over all PCs
    return min(others, key=lambda n: (not (one and split(cfg, cfg["pools"][n])), not mine & cards_of(cfg, n), -run.demand.quiet(n)), default=None)


def holds(run, name, wish, waited):
    """why this model does not make room now, "" if it does"""
    if name not in run.models or not run.alive.get(name):
        return ""
    if wish:
        return "%s runs there" % name
    if run.file["pools"].get(name, {}).get("keep"):
        return "%s runs there and is set to stay (\"keep\")" % name
    if name not in run.ready:
        return "%s is still loading" % name
    if run.desk.running.get(name) or run.demand.waiting.get(name):
        return "%s is answering" % name
    quiet, enough = run.demand.quiet(name), max(run.demand.idle() - waited, SHORT)
    return "" if quiet >= enough else "%s was asked just now and makes room after %d s without a question" % (name, run.demand.idle())


def decide(run, name, wish, waited):
    """what is to be done for a model that somebody waits for: ("load", its job), ("name", its job: it runs, only this name is new), ("leave", the models
    that make room), ("wait", why) or ("never", why)"""
    base, pc, leave, why, jobs = run.demand.like.get(name, name), this_pc(), [], "", []
    while True:
        cfg, ram = run.with_names({name, base}, leave), False
        try:
            jobs, _ = plan(cfg, *pc)
            why = too_much(cfg, pc[0])
            ram = bool(why)
        except SystemExit as e:
            why = str(e).removeprefix("pools: ")
        if not why:
            break
        other = in_the_way(run, cfg, base, leave, ram)
        if other is None:
            return "never", why
        leave.append(other)
        stays = holds(run, other, wish, waited)
        if stays:
            return "wait", "%s%s" % (stays, ": " + why if ram else "")
    job = next(j for j in jobs if j["name"] == base)
    if base in run.models and run.alive.get(base):
        if run.models[base]["job"]["spec"] == job["spec"]:
            return "name", job
        stays = holds(run, base, wish, waited)
        return ("wait", stays) if stays else ("leave", [base])  # one more copy, and its engine has to start again for that
    if leave:
        return "leave", leave
    full = foreign(run, cfg, job, base)
    return ("wait", full) if full else ("load", job)


def foreign(run, cfg, job, base):
    """is a card of this model in use by something that is not in the pool?"""
    now = held()
    for g in job["gpus"]:
        used, size = now.get(g, (0, 0))
        beside = any(g in m["job"]["gpus"] for n, m in run.models.items() if n != base and run.alive.get(n))
        if beside and size and size - used < (vram_of(cfg, base) or 0) or not beside and used >= BUSY:
            return "GPU %d is in use by another program (%s of %s MiB)" % (g, format(used, ","), format(size, ","))
    return ""

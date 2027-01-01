"""What "strata tune" and "rusting tune" share: results that outlive a stop, a count of the tries, a second look at every gain (issues #30, #34)"""
import json
import os
import re
import shutil
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
from engine_choice import TURN

# the figures of a result that two measurements of one setting are averaged in; from "all" on: those with several chats at once
FIGURES = ("gen", "prompt", "filled", "read", "both", "all", "wait", "busy", "again", "quick", "share")
GOAL = (30, 300)  # tok/s, writing and reading: what this project wants from Qwen4 with 256K on a 6 GB card
COLD = -1  # for measure(again=...): the first start of all, which reads the model from the disk


def stamp(path):
    """changes when the file does; None without one"""
    try:
        s = os.stat(path)
        return [path, s.st_size, int(s.st_mtime)]
    except (OSError, TypeError):
        return None


def mean(a, b):
    """both measurements of one setting as one"""
    out = dict(a, **{k: (a[k] + b[k]) / 2 for k in FIGURES if k in a and k in b})
    if a.get("long_read") and b.get("long_read"):
        out["long_read"] = [a["long_read"][0], (a["long_read"][1] + b["long_read"][1]) / 2]
    return out


def turn(r):
    """tok/s over one turn of an agent (4000 tokens read, 500 written): one figure for reading and writing together"""
    return sum(TURN) / (TURN[0] / r["prompt"] + TURN[1] / r["gen"])


def reached(r):
    """the line about the goal; r: a result with "gen" and "prompt" or "read" """
    gen, read = min(r["gen"], r.get("filled", r["gen"])), r.get("read", r["prompt"])
    missing = ["%.0f tok/s in %s" % (want - got, how) for got, want, how in ((gen, GOAL[0], "writing"), (read, GOAL[1], "reading")) if got < want - 0.5]
    return "goal    : %d tok/s writing and %d reading: %s" % (GOAL + ("missing " + " and ".join(missing) if missing else "reached",))


def machine(card=None):
    """what limits an engine on this PC whatever its settings are, as lines to print (scripts/tools/hardware.py); nothing is changed here.
    card: as nvidia-smi counts it ("0,1": several); what other cards hold of their memory is then left out"""
    try:
        import hardware
        found = hardware.collect()
        if card is not None:
            found["gpus"] = [g for g in found["gpus"] if g.get("index") in str(card).split(",")]
        return hardware.limits(found, speed=True)
    except Exception:  # a report: never a reason not to tune
        return []


def conditions(folder, card=None):
    """what makes measurements on this PC jump or holds them down, as lines to print"""
    try:
        with open("/proc/meminfo") as f:
            kb = {k: int(v) for k, v in re.findall(r"^(\w+):\s+(\d+)", f.read(), re.M)}
        swap = (kb.get("SwapTotal", 0) - kb.get("SwapFree", 0)) / 2**20
        if swap > 2:
            yield "%.1f GiB of swap are in use: speeds will jump. Close other programs, or empty it (sudo swapoff -a && sudo swapon -a)" % swap
    except (OSError, ValueError):
        pass
    disk = shutil.disk_usage(folder)
    if disk.free < 0.05 * disk.total:
        yield "the disk of %s is %.0f %% full: an SSD gets slower then" % (folder, 100 - 100 * disk.free / disk.total)
    yield from machine(card)


class Saved:
    """The tries of one tuning. Every result is written at once, so the same command goes on where a stopped one was.
    about: what must be the same for an old result to count (engine, model, card, options).   way: "quick" or "full"; a full run also
    uses what a finished quick one measured"""

    def __init__(self, path, about, fresh=False, total=0, way="full"):
        self.path, self.about, self.total, self.way = path, json.loads(json.dumps(about)), total, way
        self.n, self.new, self.times, self.reused = 0, 0, [], 0
        self.warm = None  # the cold start of the run before, to be made once more (run)
        try:
            with open(path) as f:
                got = json.load(f)
        except (OSError, ValueError):
            got = {}
        over = got.get("done") and not (way == "full" and got.get("way") == "quick")
        self.kept = got["tries"] if not fresh and got.get("about") == self.about and not over and isinstance(got.get("tries"), dict) else {}
        self.kept = {k: r for k, r in self.kept.items() if "error" not in r}  # what failed may work now
        self.found = len(self.kept)

    def begin(self, label, width):
        """the start of a try's line: which one of how many, and how long the rest may take"""
        self.n += 1
        left = max(self.total - self.n + 1, 1)
        minutes = " about %d min left" % (left * sum(self.times) / len(self.times) / 60 + 1) if self.times else ""
        print("[%d/%d%s] %-*s " % (self.n, max(self.total, self.n), "," + minutes if minutes else "", width, label), end="", flush=True)

    def run(self, key, start, cold=False):
        """the kept result of `key`, else start().   cold: the start that only fills the file cache, whose figure counts nowhere. A run that goes on
        makes it once more before its first new try: the cache is cold by then, and what that try is compared with was measured warm"""
        name = json.dumps(key, sort_keys=True)
        if name in self.kept:
            self.reused += 1
            if cold:
                self.warm = start
            return dict(self.kept[name])
        if self.warm:
            warm, self.warm = self.warm, None
            print("(one start first, to fill the file cache again) ", end="", flush=True)
            warm()
        began = time.time()
        r = start()
        self.times.append(time.time() - began)
        self.kept[name] = r
        self.write()
        return dict(r)

    def write(self, done=False):
        with open(self.path + ".tmp", "w") as f:
            json.dump({"about": self.about, "way": self.way, "done": done, "tries": self.kept}, f)
        os.replace(self.path + ".tmp", self.path)


def stoppable(what, words):
    """runs what(). Ctrl-C and "kill" end the engine as well (not only this program) and say how to go on"""
    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        return what()
    except KeyboardInterrupt:
        print("\nstopped : the results so far are kept. The same command goes on from here: %s   (--fresh starts over)" % words, flush=True)
        raise SystemExit(130)

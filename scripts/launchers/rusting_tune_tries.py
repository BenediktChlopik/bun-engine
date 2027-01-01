"""rusting tune: the settings a run starts from, the start files it writes, and Tries, which measures one setting after the other and keeps the best.
A part of rusting_tune.py, which is the file to import."""

import json
import os
import re
import shlex
import shutil
import time

import rusting as R
from rusting import say
from tries import COLD, conditions, mean, turn
from tune import free_port, run_once
from rusting_tuned import LOSSY, marks_of, written
from rusting_tune_tables import FAR, GROUP, HOLD, KEEP, LAUNCH, LITTLE, LOT, notably, PARTS, SO_FAR, ssd_waits, START, START_USERS, THRIFT, TIMES


def command(c, port=None):
    """run options of one try"""
    out = []
    for k, v in c["args"].items():
        out += [] if v is None or v is False else [k] if v is True else [k, str(v)]
    for k, v in c["set"].items():
        out += ["--set", "%s=%s" % (k, v)]
    return out + (["--port", str(port)] if port else []) + (["--"] + c["extra"] if c["extra"] else [])


def start_config(argv):
    """the options of the command line: (parsed, {args, set, extra})"""
    ap = R.run_parser("tune")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--fill", type=int)
    ap.add_argument("--far", type=int, default=FAR)
    ap.add_argument("--goal", type=float, default=0)
    ap.add_argument("--prompt", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--each", action="store_true")
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--no-jepa", action="store_true")
    ap.add_argument("--no-math", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--lossy", action="store_true")
    cut = argv.index("--") if "--" in argv else len(argv)
    a, plain = ap.parse_args(argv[:cut]), vars(ap.parse_args([]))
    R.use_model(a.model)  # every try gets --model too; here for the file that the saved results belong to
    own = ("set", "port", "dry_run", "tokens", "fill", "far", "goal", "prompt", "quick", "fresh", "each", "minutes", "no_jepa", "no_math", "no_report", "lossy")
    args = {"--" + k.replace("_", "-"): v for k, v in vars(a).items() if k not in own and v != plain[k]}
    return a, {"args": args, "set": R.settings(a), "extra": argv[cut + 1:]}


CARD = []  # the name of the card this run tunes for, once it is known
# --lossy: the changes with which answers can differ, as written() writes them. A start file names those among its settings
DIFFER = set()
TRIED = []  # ["--lossy"] in a run with it: the note of its start files says so ("cluster tune --lossy" tunes a PC again without that)


def as_written(args, env):
    return [written(*x) for x in env.items() if x[1] is not None] + [written(k, None if v is True else str(v)) for k, v in args.items() if v is not None and v is not False]


def differing(config):
    """the settings of these with which answers can differ"""
    return sorted(DIFFER & set(as_written(config["args"], config["set"])))


def file_for(name, start=START):
    """the settings found for one card, beside start-tuned.sh, which holds those of the last tuning"""
    return start[:-len(".sh")] + "-" + re.sub(r"[^a-z0-9]+", "-", name.lower().replace("nvidia", "").replace("geforce", "")).strip("-") + ".sh"


def tuned_for(names, start=START):
    """the start file that was tuned on these cards, or None: another card needs other settings. An older file does not say its card and counts for every one"""
    name = " + ".join(names)
    if os.path.isfile(file_for(name, start)):
        return file_for(name, start)
    try:
        with open(start) as f:
            card = re.search(r"\(card: ([^)]*)\)", f.read().splitlines()[1])
    except (OSError, IndexError):
        return None
    return start if not card or card[1] == name else None


def tuned_options(path=START):
    """the run options in start-tuned.sh, [] without one"""
    try:
        with open(path) as f:
            words = shlex.split(f.read().splitlines()[2])[:-1]  # without "$@"
        return words[words.index("run") + 1:]
    except (OSError, IndexError, ValueError):
        return []


def set_aside(path=START):
    """before a run writes its best so far: the file of a finished run stays as .before, in case the new run is given up"""
    try:
        with open(path) as f:
            finished = SO_FAR not in f.read().splitlines()[1]
    except (OSError, IndexError):
        return
    if finished:
        os.replace(path, path + ".before")


def newest_patch():
    return max((int(f.split("-")[0]) for f in os.listdir(R.ROOT + "/patches/rustingstrata") if re.match(r"\d+-.*\.patch$", f)), default=0)


def write_start(config, note, path=START):
    env = ["%s=%s" % (k, shlex.quote(os.environ[k])) for k in KEEP if k in os.environ]
    note += "".join("   (%s)" % x for x in TRIED)
    marks = differing(config)
    if marks:
        note += "   (answers can differ: %s)" % "; ".join(marks)
        env.append("%s=%s" % (LOSSY, shlex.quote("; ".join(marks))))
    elif path == START and not TRIED and marks_of(START_USERS):  # a tuning without --lossy: the one for several chats from before must not stay in force
        os.replace(START_USERS, START_USERS + ".before")
        say("note    : the settings for several chats came from \"tune --lossy\": set aside (%s.before)" % START_USERS)
    note += "".join("   (card: %s)" % name for name in CARD) + "   (patches up to %d)" % newest_patch()  # "bun-engine start" says when there are newer ones
    for file in [path] + [file_for(name) for name in CARD if path == START]:
        with open(file, "w") as f:
            f.write("#!/usr/bin/env bash\n# written by bin/bun-engine rusting tune: %s\n%s exec %s \"$@\"\n"
                    % (note, " ".join(env), " ".join(map(shlex.quote, LAUNCH + command(config)))))
        os.chmod(file, 0o755)
    return path


def own_lists():
    """The environment of a try. The engine keeps a list of the experts it needed most and starts with those. A tuning's few test texts would overwrite the
    list that days of real chats made, and one try would leave the next another start: so the tries get a copy of it in a folder of their own"""
    env = dict(os.environ)
    usual = (env.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")) + "/rusting_strata"
    mine = R.STATE + "/tune-cache/rusting_strata"
    os.makedirs(mine, exist_ok=True)
    for name in os.listdir(mine):  # what the try before wrote
        if name.endswith(".f32"):
            os.remove(mine + "/" + name)
    for name in os.listdir(usual) if os.path.isdir(usual) else ():
        if os.path.isfile(usual + "/" + name) and os.path.getsize(usual + "/" + name) < 2**24 and not (name.endswith(".tmp") or os.path.exists(mine + "/" + name)):
            shutil.copy2(usual + "/" + name, mine)
    env.setdefault("STRATA_CUBIN_CACHE_DIR", usual)  # the compiled kernels: from the usual place, or every try would compile them
    return dict(env, XDG_CACHE_HOME=os.path.dirname(mine), TUNE_WARM=env.get("TUNE_WARM", "1"))


def cores():
    """(physical, logical) CPU cores"""
    try:
        with open("/proc/cpuinfo") as f:
            text = f.read()
        pairs = set(zip(re.findall(r"^physical id\s*: (\d+)", text, re.M), re.findall(r"^core id\s*: (\d+)", text, re.M)))
    except OSError:
        pairs = ()
    logical = os.cpu_count() or 1
    return len(pairs) or logical, logical


def kernels(log):
    """[(share in %, kernel)] of the card's time, from the table that STRATA_KPROF=1 prints when the engine ends"""
    total = {}
    for name, ms in re.findall(r"^kprof: (\S+) g\d+x\d+z\d+ b\d+\s+([\d.]+)\s+\d+\s", log, re.M):
        total[name] = total.get(name, 0) + float(ms)
    everything = sum(total.values())
    return sorted(((100 * ms / everything, name) for name, ms in total.items()), reverse=True) if everything else []


def parts(log):
    """[(share in %, part)] of the time that reading takes, from the lines that STRATA_PF_PROF=1 prints for every piece of a prompt"""
    total = {}
    for line in re.findall(r"pf_prof part \S+ pos \d+ t \d+ total [\d.]+(.*)", log):
        inside, _, outside = line.partition("|")
        got = dict(re.findall(r"([a-z_]+) ([\d.]+)", inside), **{k: v for k, v in re.findall(r"([a-z_]+) ([\d.]+)", outside) if k == "gap"})
        for name, keys in PARTS:
            total[name] = total.get(name, 0) + sum(float(got.get(k, 0)) for k in keys)
    everything = sum(total.values())
    return sorted(((100 * ms / everything, name) for name, ms in total.items()), reverse=True) if everything else []


def reading(found):
    """two lines about parts(): the shares, and what they mean for the user"""
    share = lambda *names: sum(p for p, n in found if n in names)
    copies, computes = share("experts are copied to the card"), share("the card computes experts", "attention", "the search of the window", "the recurrent layers")
    out = "  reading    : " + ", ".join("%s %.0f %%" % (n, p) for p, n in found if p >= 0.5)
    if copies >= 30:
        out += ("\n  in a line  : copying experts to the card takes %.0f %% of it. That is RAM, SSD and PCIe, not the card's speed: more free RAM, a smaller\n"
                "               model file or bigger pieces help here, kernel switches hardly" % copies)
    elif computes >= 70:
        out += ("\n  in a line  : the card's own computing takes %.0f %% of it. Settings change little now; a faster card reads faster\n"
                "               (another PC's: bin/bun-engine cluster remote qwen URL)" % computes)
    return out


class Tries:
    """starts the engine with one setting after the other; `best` is the fastest one so far"""

    def __init__(self, a, first, name, then=None, saved=None, counting=False, tag=None):
        """then(url, config): asks the server more.   saved: where every result goes, for a run that is stopped.   counting: starts nothing,
        only counts the tries.   tag: keeps these results apart from others in `saved`"""
        self.a, self.first, self.file, self.then, self.tag = a, first, "%s/%s.json" % (R.STATE, name), then, tag
        self.results, self.best, self.high, self.noise = [], None, {}, 1.0
        self.start = None  # the setting to start from as steady() measured it: the mean of its two starts
        self.saved, self.counting, self.count, self.ended = saved, counting, 0, []
        # deadline: --minutes, as time.time(); cut: it has passed and tries were left out.   kept_now(r): called for every gain that is kept
        self.deadline, self.cut, self.kept_now, self.proven = None, False, None, False  # proven: the settings ran behind a long prompt
        self.pairs = {}  # {figure: [how far two runs of one setting were apart, as a share]}
        os.makedirs(R.STATE, exist_ok=True)

    def say(self, *text):
        if not self.counting:
            say(*text)

    def measure(self, label, c, fill=0, tokens=None, again=0, log=None, then=None):
        """again: the same setting once more (or COLD).   log(text of the engine's output), then(url): more for the result"""
        if self.counting:
            self.count += again < 1
            r = dict({k: 1.0 for k in ("gen", "prompt")}, **({k: 1.0 for k in ("filled", "read", "all", "quick", "share")} if fill or self.then else {}), label=label, config=c, fill=fill)
            self.results.append(r)
            return dict(r, turn=1.0)
        if self.saved and again != 1:
            self.saved.begin(label, 46)

        def start():
            port, since = free_port(), {}
            r = run_once(LAUNCH + command(c, port), own_lists(), R.STATE + "/tune.log", port, tokens or self.a.tokens, fill, then=then or self.then and (lambda url: self.then(url, c)),
                         ready=lambda: since.update(waits=ssd_waits()))  # from the moment the model is loaded
            now = ssd_waits()
            if "error" not in r and now is not None and since.get("waits") is not None:
                r["waits"] = max(0, now - since["waits"])
            if r.get("long_read"):
                r["read"] = r["long_read"][1]
            if log and "error" not in r:
                with open(R.STATE + "/tune.log", errors="replace") as f:
                    r["log"] = log(f.read())
            return r

        r = self.saved.run([c, fill, tokens or self.a.tokens, again, bool(log)] + ([then.__name__] if then else []) + ([self.tag] if self.tag else []), start, cold=again == COLD) if self.saved else start()
        r = dict(r, label=label, config=c, fill=fill)
        if "error" not in r:
            r["turn"] = turn(r)
        if again == COLD:
            return r
        self.results.append(r)
        with open(self.file, "w") as f:
            json.dump(self.results, f, indent=1)
        return r

    def keep(self, r, anew=False):
        """r is the best setting now; anew: forget what the ones before it reached"""
        self.best = r
        self.high = {k: max(r[k], 0 if anew else self.high.get(k, 0)) for k in HOLD if k in r} | ({} if anew else {k: v for k, v in self.high.items() if k not in r})

    def twice(self, a, b):
        """notes for every figure how far two runs of one setting are apart"""
        for k in set(HOLD) | {"turn"}:
            if k in a and k in b and max(a[k], b[k]) > 0:
                self.pairs.setdefault(k, []).append(abs(a[k] - b[k]) / max(a[k], b[k]))

    def spread(self, k):
        """the factor by which two runs of one setting differ in this figure on this PC: the mean of the pairs seen so far, 25 % at most; before the first
        pair, the noise of the first two starts. A gain has to be bigger than that, and so has a loss elsewhere (issue #48: on a laptop with 4 GiB of swap
        in use the short prompt was read at 151 to 384 tok/s whatever was set, and a fixed 3 % or 10 % threw out what read a long prompt 28 % faster)"""
        got = self.pairs.get(k)
        return 1 + min(sum(got) / len(got), 0.25) if got else self.noise

    def begin(self, key, card=None):
        """the first starts: one that only brings the model from the disk into the file cache, then twice as set up. How far those two are apart
        is what a gain must beat (issue #30: the same settings wrote 22 tok/s after a cold start and 32 later)"""
        if self.saved.found:
            say("going on: %d results of the run before are used again" % self.saved.found)
        for line in list(conditions(R.STATE, card and card[0])) + ([ram_line(self.a, card)] if card else []):
            if line:
                say("note    : " + line)
        r = self.measure("as set up, to fill the file cache", self.first, again=COLD)
        say("failed: %s" % r["error"] if "error" in r else "%s tok/s, not counted" % TIMES["gen"] % r["gen"])
        self.steady("as set up", key)

    def steady(self, label, key):
        """the setting to start from, twice"""
        self.go(label)
        self.start = self.best
        if self.best:
            again = self.measure(label, self.first, again=1)
            if "error" not in again:
                a, b = self.best[key], again[key]
                self.noise = 1 + min(abs(a - b) / max(a, b), 0.1)
                self.twice(self.best, again)
                self.start = self.both(self.best, again)
                self.keep(self.start, anew=True)
                self.say("noise   : the same setting twice differs by %.1f %%; smaller gains do not count" % (100 * (self.noise - 1)))
                if self.noise > 1.05 and not self.counting:  # issue #45: 6 to 8 % with 4 GiB of swap in use; most patches bring less than that
                    self.say("warning : that hides what most patches bring. Close other programs, empty the swap (sudo swapoff -a && sudo swapon -a) and start again with --fresh")

    @staticmethod
    def both(a, b):
        r = mean(a, b)
        return dict(r, turn=turn(r), **({"waits": (a["waits"] + b["waits"]) / 2} if "waits" in a and "waits" in b else {}))

    def on(self, option):
        return self.best["config"]["args"].get(option)

    def set(self, name):
        return self.best["config"]["set"].get(name)

    def go(self, label, args=None, env=None, key="turn", margin=1.01, offer="", fill=0, free=()):
        """tries a change of the best setting and keeps it if `key` gets better by the margin, twice, and nothing else suffers (HOLD). Both count only
        beyond what two runs of one setting differ by (spread).   key "turn": reading and writing together, over one turn of an agent.
        offer: why it is only told, never kept; with --lossy, one that says "answers" is no reason any more.   free: figures that this change cannot
        touch, so they do not speak against it"""
        differs = "answers" in offer and self.a.lossy
        if differs:  # what it needs beside a switch (--mtp for drafts) changes no answer
            DIFFER.update(as_written({} if env else args, env or {}))
            offer = ""
        c = self.changed(args, env)
        # Tried already, behind a prompt of the same length (one of 22500 tokens says nothing about the search of a window of 120000)? A lot is no
        # try of its own: once its first half is kept, the lot is the second half on top of it, and that result is read again here, not skipped
        if any(r["config"] == c and r.get("fill", 0) == fill and (key in r or "error" in r) and not r["label"].startswith(LOT[:6]) for r in self.results) or self.over():
            return False
        r, best = self.measure(label, c, fill), self.best
        if "error" in r:
            self.ended.append((label, "failed"))
            self.say("failed: %s" % r["error"])
            return False
        gains = lambda r: not best or key not in best or r[key] > best[key] * max(margin, self.spread(key))
        suffers = lambda r: [k for k in HOLD if k in r and k not in free and r[k] < self.high.get(k, 0) * HOLD[k] / self.spread(k)]
        # as fast as the best, within what two runs differ by, and the PC waits notably less often for the SSD with it
        thrifty = lambda r: bool(best) and key in best and key in r and r[key] * self.spread(key) >= best[key] and notably(best, r)
        if best and (gains(r) or thrifty(r)) and not self.counting:  # one lucky start is not a gain, and one unlucky figure beside it is not a loss
            again = self.measure(label, c, fill, again=1)
            if "error" not in again:
                self.twice(r, again)
                r = self.both(r, again)
        faster, worse = gains(r), suffers(r)
        # RAM: a small gain that costs room is none, and the same speed with more room is one
        costly = bool(best) and faster and key in best and r[key] < best[key] * max(margin, self.spread(key)) * LITTLE and notably(r, best)
        spares = not faster and thrifty(r) and not worse and not offer
        waits = ", waits for the SSD %d times" % r["waits"] if r.get("waits", 0) >= THRIFT[1] / 2 else ""
        said = ("   <- best: as fast, and the PC waits for the SSD %d times instead of %d (more RAM left)" % (r["waits"], best["waits"]) if spares else
                "" if not faster else "   (not kept: slower elsewhere)" if worse else
                "   (not kept: faster by little, and the PC waits for the SSD %d times instead of %d: RAM is short with it)" % (r["waits"], best["waits"]) if costly else
                "   (faster, but %s: your choice)" % offer if offer else "   <- best" + (", answers can differ" if differs else ""))
        self.say("%s tok/s%s%s" % (", ".join(TIMES[k] % r[k] for k in TIMES if k in r), waits, said))
        self.ended.append((label, "kept" if spares else "no gain" if not faster else "slower elsewhere" if worse or costly else "faster, your choice" if offer else "kept"))
        if spares or (faster and not worse and not costly and not offer):
            self.keep(r)
            if self.kept_now and best and not self.counting:  # not the start itself: nothing was gained yet
                self.kept_now(r)
            return True
        return False

    def changed(self, args=None, env=None):
        """the best setting with these changes"""
        old = self.best["config"] if self.best else self.first
        c = {"args": dict(old["args"], **(args or {})), "set": dict(old["set"], **(env or {})), "extra": old["extra"]}
        return dict(c, args={k: v for k, v in c["args"].items() if v is not None and v is not False}, set={k: v for k, v in c["set"].items() if v is not None})

    def over(self):
        """--minutes: is the time used up? Then no further setting starts; the best so far is written, and the same command goes on another time"""
        if self.deadline and not self.counting and time.time() > self.deadline:
            self.cut = True
        return self.cut

    def many(self, items, **how):
        """settings that have nothing to do with each other, up to GROUP of them in one start. A lot that changes nothing ends them all; only a lot
        that is faster or slower is taken apart, down to the single setting, which is then judged as by go(). items: [(label, args, env)];
        how: as for go(). --each: every one alone"""
        lots = []
        for item in items:
            names = set(item[1] or ()) | set(item[2] or ())  # no two of a lot change the same option
            lot = None if self.a.each else next((x for x in lots if len(x) < GROUP and not any(names & (set(i[1] or ()) | set(i[2] or ())) for i in x)), None)
            if lot is None:
                lots.append([item])
            else:
                lot.append(item)
        for lot in lots:
            self.lot(lot, **how)

    def lot(self, lot, key="turn", margin=1.01, offer="", fill=0, free=()):
        if len(lot) == 1:
            return self.go(lot[0][0], lot[0][1], lot[0][2], key=key, margin=margin, offer=offer, fill=fill, free=free)
        args, env = {}, {}
        for _, a, e in lot:
            args.update(a or {})
            env.update(e or {})
        c, label = self.changed(args, env), LOT % len(lot)
        if self.over():
            return
        for name, _, _ in lot:
            self.say("          + " + name)
        r, best, band = self.measure(label, c, fill), self.best, max(margin, self.spread(key))
        apart = lambda r: key in best and not best[key] / band <= r[key] <= best[key] * band
        if "error" not in r and apart(r) and not self.counting:  # one odd start is not a difference
            again = self.measure(label, c, fill, again=1)
            if "error" not in again:
                self.twice(r, again)
                r = self.both(r, again)
        same = "error" not in r and not apart(r)
        self.say("failed: %s   (now in two halves)" % r["error"] if "error" in r else "%s tok/s   (%s)" % (
            ", ".join(TIMES[k] % r[k] for k in TIMES if k in r), "no difference: none of them is tried alone" if same else "a difference: now in two halves"))
        if same:
            self.ended += [(name, "no gain") for name, _, _ in lot]
            return
        half = (len(lot) + 1) // 2
        for part in (lot[:half], lot[half:]):
            self.lot(part, key=key, margin=margin, offer=offer, fill=fill, free=free)


def by_patch(ended):
    """{what became of it: [patch numbers]} from the (label, end) of every try; of a patch's tries the best one counts"""
    order = ("turned on", "turned off", "stays on", "faster, your choice", "slower elsewhere", "no gain", "failed", "always on", "only for \"pool talk\"", "only with --boards", "only with --loops", "only for DeepSeek", "only on two PCs", "only with --shelf", "only with --jlens", "not tried here")
    found = {13: "always on", 52: "always on", 17: "only for \"pool talk\"", 18: "always on", 50: "always on", 51: "always on", 25: "only with --boards", 26: "only for DeepSeek", 27: "only with --loops", 28: "only for DeepSeek", 29: "only on two PCs", 55: "only on two PCs", 70: "only on two PCs", 71: "only on two PCs", 31: "always on", 34: "always on", 37: "only with --shelf", 39: "always on", 41: "always on", 43: "always on", 44: "always on", 68: "only with --jlens", 69: "only with --jlens", 72: "always on"}
    for label, end in ended:
        named = re.search(r"patch(?:es)? ([\d, ]+?)(?: instead of ([\d, ]+))?\)", label)
        without = "turned off" if end == "kept" else "stays on"
        for numbers, what in ((named[1], without if label.startswith("without ") else "turned on" if end == "kept" else end), (named[2], without)) if named else ():
            for n in map(int, re.findall(r"\d+", numbers or "")):
                found[n] = min(found.get(n, "not tried here"), what, key=order.index)
    numbers = sorted(int(f.split("-")[0]) for f in os.listdir(R.ROOT + "/patches/rustingstrata") if re.match(r"\d+-.*\.patch$", f))
    return {what: got for what in order if (got := [n for n in numbers if found.get(n, "not tried here") == what])}


def usual_options(a, card):
    """what "rusting run" adds by itself for this card and window: {option: value}"""
    return dict(R.long_window(a.ctx * max(a.parallel or 1, 1), card[2], a.plain))


def ram_line(a, card):
    """what "rusting run" would say about the RAM at every start (its own lines go to tune.log)"""
    usual = usual_options(a, card)
    need, spare = R.ram_plan(R.model(), card[2], a.ctx * max(a.parallel or 1, 1), a.kv or usual.get("--kv"), (a.kv_host or usual.get("--kv-host") or "none") != "none")
    return "" if a.plain else R.ram_words(need, spare)

"""scripts/launchers/strata.py tune and check: find the fastest settings of Strata on this PC, and see that they leave the answers unchanged"""
import glob
import json
import os
import re
import shlex
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import strata as S

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/benchmarks")
from bench_tps import ask, lines  # noqa: E402
from strata import die, say  # noqa: E402
from rusting_tuned import LOSSY, marks_of, without, written  # noqa: E402
from tries import COLD, Saved, conditions, mean, reached, stamp, stoppable, turn  # noqa: E402
from tune import free_port, run_once  # noqa: E402

LAUNCH = shlex.split(os.environ.get("STRATA_LAUNCH", "")) or [S.ROOT + "/bin/bun-engine", "strata", "run"]  # the tests replace it
SMALL_CARD = S.SMALL_CARD
QUICK = ("experts: decoded in one go", "cache: new experts one step later")  # the switches that gained on a GTX 1660 (issue #30)
KEEP = ("QUANT_NAME", "Q4_MODELS", "Q4_HOST", "STRATA_DIR", "THREADS")


def tune_dir():
    """where "tune" writes what it found; STRATA_TUNE_DIR keeps a test's results apart from yours ("cardtest")"""
    return os.environ.get("STRATA_TUNE_DIR") or S.STATE


# ---- tune

def command(c, port=None):
    """run options of one try"""
    cmd = []
    for k, v in c["args"].items():
        cmd += [] if v is None or v is False else [k] if v is True else [k, str(v)]
    for k, v in c["set"].items():
        cmd += ["--set", "%s=%s" % (k, v)]
    return cmd + (["--port", str(port)] if port else []) + (["--"] + c["extra"] if c["extra"] else [])


def start_config(argv):
    """the run options of the command line as {args, set, extra}; a.lossy: "--lossy" stood among them (an option of the tuning, not of "run")"""
    cut = argv.index("--") if "--" in argv else len(argv)
    a = S.parse([x for i, x in enumerate(argv) if x != "--lossy" or i > cut])
    given, defaults = dict(vars(a)), vars(S.options().parse_args([]))
    a.lossy = "--lossy" in argv[:cut]
    args = {"--" + k.replace("_", "-"): v for k, v in given.items() if k not in ("set", "extra", "tokens", "fill", "port", "dry_run", "dflash2", "prompt", "goal", "quick", "fresh") and v != defaults[k]}
    return a, {"args": args, "set": dict(x.split("=", 1) for x in a.set), "extra": a.extra}


def tuned_options():
    """the run options in start-tuned.sh, [] without one"""
    try:
        words = shlex.split(open(tune_dir() + "/start-tuned.sh").read().splitlines()[2])[:-1]  # without "$@"
        return words[words.index("run") + 1:]
    except (OSError, IndexError, ValueError):
        return []


def joined(options, argv):
    """both option lists as one: what stands behind "--" in either goes behind the "--" of the result"""
    front, back = [], []
    for x in (options, argv):
        n = x.index("--") if "--" in x else len(x)
        front, back = front + x[:n], back + x[n + 1:]
    return front + (["--"] + back if back else [])


def differing(config):
    """the settings of these that change answers, as written: what "tune --lossy" is about"""
    changes = {x for _, env, *_ in S.GTX16_OFFERS + S.OWN_GTX16_OFFERS + S.LOSSY_SWITCHES + S.LOSSY_GTX16 + S.PROMPT_RTX20_OFFERS for x in env.items()}
    got = [written(*x) for x in config["set"].items() if x in changes]
    lookup = " ".join(S.LOOKUP_OFFER[1])  # an engine option, behind "--"
    got += [lookup] if lookup in " ".join(config["extra"]) else []
    return sorted(got + (["--kv q4_0"] if config["args"].get("--kv") == "q4_0" else []))


def left_out(words, marks):
    """the run options WORDS without the marked ones, also without a marked engine option behind \"--\""""
    words = without(words, marks)
    for i in range(len(words) - 1):
        if " ".join(words[i:i + 2]) in marks:
            return words[:i] + words[i + 2:]
    return words


def write_start(config, note, lossy=False, card=""):
    """lossy: the file names the settings with which answers can differ, and every start of it says so. card: the one tuned on, "start" looks at it"""
    path = tune_dir() + "/start-tuned.sh"
    env = ["%s=%s" % (k, shlex.quote(os.environ[k])) for k in KEEP if k in os.environ]
    marks = differing(config) if lossy else []
    if marks:
        note += "   (answers can differ: %s)" % "; ".join(marks)
        env.append("%s=%s" % (LOSSY, shlex.quote("; ".join(marks))))
        say("answers : can differ from the usual ones with: %s. Every start says so; a tuning without --lossy leaves them out" % "; ".join(marks))
    elif lossy:
        say("answers : as without --lossy: nothing that changes them was faster")
    note += "   (card: %s)" % card if card else ""
    with open(path, "w") as f:
        f.write("#!/usr/bin/env bash\n# written by bin/bun-engine strata tune: %s\n%s exec %s \"$@\"\n"
                % (note, " ".join(env), " ".join(map(shlex.quote, LAUNCH + command(config)))))
    os.chmod(path, 0o755)
    return path


def phases(texts):
    """[(ms per 1000 tokens, part)] of the longest prompt in the engine's STRATA_PREFILL_TIMING lines, the slowest part first"""
    found = re.findall(r"strata prefill timing(?: \(layer-major\))?: (\d+) tokens, GPU timeline [^\n]*? ms:((?: [^\n(]+? \d+ \([\d.]+%\))+)", "\n".join(texts))
    if not found:
        return []
    tokens, parts = max(found, key=lambda x: int(x[0]))
    return sorted(((1000 * int(ms) / max(int(tokens), 1), name.strip()) for name, ms in re.findall(r" ([^\n(]+?) (\d+) \([\d.]+%\)", parts)), reverse=True)


class PromptSearch:
    """the tries of "strata tune --prompt": what was measured with unseen prompts, and the best settings so far"""

    def __init__(self, argv):
        marks = marks_of(tune_dir() + "/start-tuned.sh")
        self.known = tuned_options() if "--lossy" in argv else left_out(tuned_options(), marks)
        a, first = start_config(joined(self.known, argv))
        if "--fill" not in argv:
            a.fill = 8000
        a.fill = min(a.fill, a.ctx - 1024)
        gpus = S.cards()
        if not gpus:
            die("nvidia-smi finds no card")
        if a.fill < 512:
            die("--prompt wants a prompt of at least 512 tokens (--fill)")
        main, _, _ = S.helpers(a, gpus)
        self.name, self.small = next((g[1], g[2] <= S.SMALL_CARD) for g in gpus if g[0] == main)
        self.gtx16, self.rtx20 = S.gtx16(self.name), S.rtx20(self.name)
        self.own = os.path.isfile(S.STATE + "/own/build/strata")
        self.results, self.best = [], None
        about = ["strata --prompt", stamp(S.base_config(a.label).get("exe")), stamp(S.STATE + "/own/build/strata"), S.quant(), [g[:3] for g in gpus], first, a.tokens, a.fill]
        self.saved = Saved(tune_dir() + "/tune-prompt-state.json", about, a.fresh, 5 + self.own + self.small + len(S.PROMPT_CHUNKS) + (len(S.PROMPT_GTX16) if self.gtx16 else 0) + (len(S.PROMPT_RTX20_OFFERS) if self.rtx20 else 0))
        self.a, self.first, self.gpus, self.main = a, first, gpus, main

    def read(self, url):
        """cold prompts: every one starts differently, so nothing of it is in the prompt cache. The first one only warms up"""
        per_line = ask(url, "Warm-up.\n" + lines(100), 1)["prompt_n"] / 100
        speeds = []
        for i in range(3):
            t = ask(url, "Report %d of this run.\n%sSay OK." % (i + 1, lines(int(self.a.fill / per_line))), 1)
            speeds.append(t["prompt_per_second"])
        return {"read": sum(speeds[1:]) / 2, "read_n": t["prompt_n"]}

    def logs(self):
        """what the engine wrote: Strata's server sends it to the log named in the run config"""
        paths = [tune_dir() + "/tune.log"]
        try:
            paths.append(json.load(open(S.STATE + "/run.json")).get("log") or "")
        except (OSError, ValueError):
            pass
        return [open(p, errors="replace").read() for p in paths if os.path.isfile(p)]

    def measure(self, label, c, again=0, timing=False):
        if again < 1:
            self.saved.begin(label, 40)

        def start():
            port = free_port()
            r = run_once(LAUNCH + command(c, port), dict(os.environ), tune_dir() + "/tune.log", port, min(self.a.tokens, 128), then=self.read)
            return dict(r, phases=phases(self.logs())) if timing and "error" not in r else r

        r = dict(self.saved.run([c, self.a.fill, again, timing], start), label=label, config=c)
        if again == COLD:
            return r
        self.results.append(r)
        with open(tune_dir() + "/tune-prompt.json", "w") as f:
            json.dump(self.results, f, indent=1)
        return r

    def go(self, label, args=None, env=None, offer=False):
        """keeps a change that reads at least 2 % faster and writes answers at most 3 % slower. offer: only tells, never keeps"""
        if self.best and self.best["read"] >= self.a.goal:
            return
        old = self.best["config"] if self.best else self.first
        c = {"args": dict(old["args"], **(args or {})), "set": dict(old["set"], **(env or {})), "extra": old["extra"]}
        c["set"] = {k: v for k, v in c["set"].items() if v is not None}
        if any(r["config"] == c for r in self.results):
            return
        r = self.measure(label, c)
        if "error" in r:
            return say("failed: %s" % r["error"])
        if self.best and r["read"] > self.best["read"] * 1.02:  # one lucky start is not a gain
            again = self.measure(label, c, again=1)
            r = mean(r, again) if "error" not in again else r
        faster = not self.best or r["read"] > self.best["read"] * 1.02
        slow = bool(self.best) and r["gen"] < self.best["gen"] * 0.97
        better = faster and not slow
        note = "   (not kept: writes slower)" if faster and slow else "" if not better else "   (faster, but changes the answers a little: your choice)" if offer else "   <- best"
        say("reads %5.0f tok/s, writes %5.1f%s" % (r["read"], r["gen"], note))
        if better and offer:
            say("  not taken. To take it: bin/bun-engine strata tune --prompt %s" % " ".join("--set %s=%s" % x for x in env.items()))
        elif better:
            self.best = r

    def where(self, c):
        """the parts of the prompt's time, measured in a run of its own: the timer costs a little"""
        r = self.measure("where the time goes", dict(c, set=dict(c["set"], STRATA_PREFILL_TIMING="1")), timing=True)
        parts = r.get("phases") or []
        say("" if parts else "nothing in the log")
        if parts:
            total = sum(ms for ms, _ in parts)
            say("  time on the card, ms per 1000 tokens (%.0f in all): %s" % (total, ", ".join("%s %.0f" % (name, ms) for ms, name in parts[:8])))
        return parts


def tune_prompt(argv):
    """tune --prompt: what reads long, unseen prompts fastest"""
    s = PromptSearch(argv)
    a, gpus, main = s.a, s.gpus, s.main
    say("goal    : %.0f tok/s for unseen prompts of about %d tokens. Every try loads the model again: up to %d minutes. Ctrl-C stops, the same command goes on" % (a.goal, a.fill, 60 if s.gtx16 else 25))
    if s.known:
        say("from    : the settings of start-tuned.sh")
    if s.gtx16 and not s.own:
        say("note    : no engine of \"bin/bun-engine strata build\" yet, so the tries that need it are left out")
    if s.saved.found:
        say("going on: %d results of the run that was stopped are used again" % s.saved.found)
    for line in conditions(S.STATE):
        say("note    : " + line)
    cold = s.measure("as set up, to fill the file cache", s.first, again=COLD)
    say("reads %.0f tok/s, not counted" % cold["read"] if "read" in cold else "failed: %s" % cold["error"])
    s.go("as set up")
    if not s.best:
        die("it does not start; see %s/tune.log" % tune_dir())
    start = s.best
    s.where(s.best["config"])
    if s.own:
        s.go("the engine of \"strata build\"", {"--own": True})
    if s.small:  # first: a user's GTX 1660 read at half the speed layer by layer (issue #48), and the tries below build on the faster way
        label, env = S.other_reading(s.name)
        s.go(label, env=env)
    for label, env, needs_own in S.PROMPT_GTX16 if s.gtx16 else []:
        if not needs_own or s.best["config"]["args"].get("--own"):
            s.go(label, env=env)
    for label, env, key in S.LOSSY_SWITCHES + (S.LOSSY_GTX16 if s.gtx16 else []) if a.lossy else []:
        if key == "prompt" and ("STRATA_BF16_F32" not in env or s.best["config"]["args"].get("--own")):
            s.go(label, env=env)
    for n in S.PROMPT_CHUNKS:
        if n < a.ctx:
            s.go("%d tokens at once" % n, {"--prefill": str(n)})
    s.go("small-card way of reading off", env={"STRATA_PF_SMALL": "0"})
    if a.ctx >= S.LONG and (s.best["config"]["args"].get("--kv-resident") or S.resident(a, gpus, main)) > 8192:
        s.go("8192 tokens of the window on the card", {"--kv-resident": 8192})
    for label, env in S.PROMPT_RTX20_OFFERS if s.rtx20 else []:  # last: against the best of the above
        s.go(label, env=env, offer=not a.lossy)
    if s.best is not start:
        s.where(s.best["config"])
    done = s.best["read"] >= a.goal
    s.saved.write(done=True)
    path = write_start(s.best["config"], "reads %.0f tok/s, writes %.1f" % (s.best["read"], s.best["gen"]), a.lossy, s.name)
    say("best    : reads %.0f tok/s (as set up: %.0f), writes %.1f (%.1f)\n%s\nstart it: %s\nall     : %s/tune-prompt.json"
        % (s.best["read"], start["read"], s.best["gen"], start["gen"], "goal    : reached" if done else
           "goal    : NOT reached, %.0f tok/s are missing. The slowest parts above say what to work on next" % (a.goal - s.best["read"]), path, S.STATE))


def tune(argv):
    return stoppable((lambda: tune_prompt(argv)) if "--prompt" in argv else lambda: tries(argv, tries(argv)), " ".join(["bin/bun-engine strata tune"] + argv))


def split_at(n, pipe=True):
    """the first n layers on the other card; pipe: both cards compute at the same time"""
    return {"--split": n, "--pipeline": pipe, "--experts": None}


class Search:
    """the tries of "strata tune": what was measured, and the best settings so far. counting: nothing is started, the tries are only counted, as if none were faster"""

    def __init__(self, argv, total):
        self.total, self.counting, self.count = total, total is None, 0
        self.tell = (lambda *_: None) if self.counting else say
        a, first = start_config(argv)
        gpus = S.cards()
        if not gpus:
            die("nvidia-smi finds no card")
        base = S.base_config(a.label)
        main, rest, _ = S.helpers(a, gpus)
        self.long = a.ctx >= S.LONG and a.fill
        a.fill = min(a.fill, max(a.ctx - 8192, 0))  # the long prompt must fit the window beside the answers
        self.results, self.best, self.noise = [], None, 1.0
        self.small = next((g[2] for g in gpus if g[0] == main), 0) <= SMALL_CARD
        about = ["strata", stamp(base.get("exe")), stamp(S.STATE + "/own/build/strata"), S.quant(), [g[:3] for g in gpus], first, a.tokens, a.fill, a.quick]
        self.saved = None if self.counting else Saved(tune_dir() + "/tune-state.json", about, a.fresh, total)
        self.a, self.first, self.gpus, self.base, self.main, self.rest = a, first, gpus, base, main, rest

    def on(self, k):
        return self.best["config"]["args"].get(k)

    def measure(self, label, c, fill, tokens=None, again=0):
        """again: the same setting once more"""
        if self.counting:
            self.count += again < 1
            r = dict({"gen": 1.0, "prompt": 1.0}, **({"filled": 1.0, "both": 1.0} if fill else {}), label=label, config=c)
            self.results.append(r)
            return r
        if again < 1:
            self.saved.begin(label, 40)

        def start():
            port = free_port()
            return run_once(LAUNCH + command(c, port), dict(os.environ), tune_dir() + "/tune.log", port, tokens or self.a.tokens, fill)

        r = dict(self.saved.run([c, fill, tokens or self.a.tokens, again], start), label=label, config=c)
        if "filled" in r:  # reading and writing behind the long prompt in one figure
            r["both"] = turn({"gen": r["filled"], "prompt": r["long_read"][1]}) if r.get("long_read") else r["filled"]
        if again != COLD:
            self.results.append(r)
        with open(tune_dir() + "/tune.json", "w") as f:
            json.dump(self.results, f, indent=1)
        return r

    def go(self, label, args=None, env=None, key="gen", margin=1.015, offer=False, reading=False, extra=()):
        """tries a change of the best config; keeps it if `key` gets better by the margin. offer: only tells, never keeps (True, "it changes the
        answers": not with --lossy)
        reading: an exact switch, also kept when it reads prompts clearly faster and the answers do not get slower. extra: more engine options"""
        offer = False if offer is True and self.a.lossy else offer
        old = self.best["config"] if self.best else self.first
        c = {"args": dict(old["args"], **(args or {})), "set": dict(old["set"], **(env or {})), "extra": old["extra"] + list(extra)}
        c["args"] = {k: v for k, v in c["args"].items() if v is not None and v is not False}
        if any(r["config"] == c and (key in r or "error" in r) for r in self.results):
            return False
        fill = self.a.fill if key in ("filled", "both") else 0
        r = self.measure(label, c, fill)
        if "error" in r:
            self.tell("failed: %s" % r["error"])
            return False

        def judge(r):
            """(better?, only in reading prompts?)"""
            better = not self.best or key not in self.best or r[key] > self.best[key] * max(margin, self.noise)
            prompts = bool(self.best) and reading and not better and r["gen"] >= self.best["gen"] * 0.99 and r["prompt"] > self.best["prompt"] * 1.1
            return better or prompts, prompts

        better, prompts = judge(r)
        if better and self.best and not self.counting:  # one lucky start is not a gain
            again = self.measure(label, c, fill, again=1)
            if "error" not in again:
                r = mean(r, again)
                better, prompts = judge(r)
        text = "%6.1f tok/s, prompt %5.0f tok/s" % (r["gen"], r["prompt"]) + (", behind %d tokens %6.1f tok/s" % (self.a.fill, r["filled"]) if "filled" in r else "") \
            + (", which it read at %.0f" % r["long_read"][1] if r.get("long_read") else "")
        self.tell("%s%s" % (text, "" if not better else "   (faster, but %s: your choice)" % (offer if isinstance(offer, str) else "changes the answers a little") if offer else "   <- best" + " (reads prompts faster)" * prompts))
        if better and not offer:
            self.best = r
        return better


def first_tries(s):
    """as set up: once to fill the file cache, then twice, which also shows how much the same setting differs on this PC"""
    s.tell("tries   : about %d, each loads the model again; a gain is measured twice. Ctrl-C stops, the same command goes on" % (s.total or 0))
    if s.saved and s.saved.found:
        s.tell("going on: %d results of the run that was stopped are used again" % s.saved.found)
    for line in [] if s.counting else conditions(S.STATE):
        s.tell("note    : " + line)
    if not s.counting:
        cold = s.measure("as set up, to fill the file cache", s.first, 0, again=COLD)  # it reads the model from the disk: not a speed to compare with
        s.tell("%.1f tok/s, not counted" % cold["gen"] if "gen" in cold else "failed: %s" % cold["error"])
    s.go("as set up")
    if s.best and not s.counting:
        twice = s.measure("as set up", s.first, 0, again=1)
        if "error" not in twice:
            s.noise = 1 + min(abs(s.best["gen"] - twice["gen"]) / max(s.best["gen"], twice["gen"]), 0.1)
            s.best = mean(s.best, twice)
            s.tell("noise   : the same setting twice differs by %.1f %%: smaller gains do not count" % (100 * (s.noise - 1)))


def card_tries(s):
    """several cards: without the others, a card that also computes for prompts, fewer experts on the slower one, layers on it"""
    a, rest = s.a, s.rest
    if rest and not a.split and not a.quick and not a.helpers.startswith("peer:"):
        s.go("without the other cards", {"--helpers": "none"})
        s.go("card %d also computes for prompts" % rest[0], {"--helpers": "peer:%d" % rest[0], "--experts": None})
        if s.on("--helpers") is None:
            for n in (3000, 2200, 1500):  # fewer experts on the slower card: the CPU computes more of them beside it
                if not s.go("%d experts on card %d" % (n, rest[0]), {"--experts": n}) and n < 3000:
                    break
        if s.on("--helpers") is None:
            s.go("card %d: the first 12 layers" % rest[0], split_at(12, False))
            if s.go("the same, both cards at the same time", split_at(12)) or s.on("--split"):
                pipe = bool(s.on("--pipeline"))
                s.go("card %d: the first 8 layers" % rest[0], split_at(8, pipe)) or s.go("card %d: the first 16 layers" % rest[0], split_at(16, pipe))
                if pipe:
                    s.go("the draft layer on the main card", env={"STRATA_MTP_STAGE0": "0"})


def draft_tries(s):
    """the ways to draft"""
    a = s.a
    if not s.on("--draft"):
        s.go("drafts: up to 2 tokens at once", {"--draft": "mtp:2"})
        if not a.quick:
            s.go("drafts: up to 4 tokens at once", {"--draft": "mtp:4"})
        if not a.quick and glob.glob(S.STATE + "/data/dflash2/*wen4*.pack") and not s.on("--pipeline"):
            s.go("drafts: DFlash2", {"--draft": "dflash2"})
    if not a.quick and not str(s.on("--draft") or "").startswith(("off", "dflash2")):
        if os.path.exists(S.small_draft_dir(s.base) + "/dense.bin"):
            s.go("drafts: the smaller draft layer", {"--small-draft": True})
        s.go("drafts: word table in 4 bits", {"--draft-q4": True})


def copy_tries(s):
    """a longer prompt-lookup window, where Strata takes one (not for a layer split, several chats or DFlash2) and nothing was said about it"""
    label, extra = S.LOOKUP_OFFER
    best = s.best["config"]
    said = extra[0] in best["extra"] or "STRATA_LOOKUP_MAX_T" in best["set"]
    if said or s.a.quick or s.on("--split") or int(s.on("--parallel") or 1) > 1 or str(s.on("--draft") or "").startswith("dflash2"):
        return
    if s.go(label, offer=True, extra=extra) and not s.a.lossy:
        s.tell("  not taken. To take it: bin/bun-engine strata tune -- %s" % " ".join(extra))


def switch_tries(s):
    """the experts in RAM and the engine's switches, one by one. Gives (the name of the main card, what is only offered for it)"""
    a, gpus, main = s.a, s.gpus, s.main
    if not s.on("--ram") and not a.quick:  # with 16 GB Strata itself then copies only the most used ones, as many as leave 4 GiB free
        s.go("the experts copied into RAM (--ram all)", {"--ram": "all"}, margin=1.03, offer="takes up to %d GB of RAM for itself" % S.EXPERTS_GIB)
    name = next(g[1] for g in gpus if g[0] == main)
    gtx16 = S.gtx16(name)
    forks = S.FORK_SWITCHES if a.own and "RTX 30" in name.upper() else []
    switches = [x for x in S.SWITCHES if x[0] in QUICK] if a.quick else S.SWITCHES
    for label, env in switches + (S.GTX16_SWITCHES if gtx16 else []) + forks + (S.OWN_SWITCHES if a.own else []):
        s.go(label, env=env, margin=1.01, reading=True)
    offers = S.GTX16_OFFERS + (S.OWN_GTX16_OFFERS if a.own else []) if gtx16 else []
    for label, env in [] if s.long else offers:
        s.go(label, env=env, key="prompt", margin=1.1, offer=True)
    return name, offers


def long_tries(s, name, offers):
    """behind a long prompt: the switches for it, the way to read it, how much of the window stays on the card"""
    a, gpus, main, rest = s.a, s.gpus, s.main, s.rest
    windows = lambda sizes: [n for n in sizes if n < a.ctx and n != (s.on("--kv-resident") or S.resident(a, gpus, main))]
    s.tell("now behind a long prompt")
    c = s.best["config"]
    r = s.measure("the best so far", c, a.fill)
    if "error" in r:  # perhaps the window on the card: the tries below change it
        s.tell("failed: %s" % r["error"])
    else:
        s.best = r
        s.tell("%6.1f tok/s, behind %d tokens %6.1f tok/s" % (r["gen"], a.fill, r["filled"]) + (", which it read at %.0f" % r["long_read"][1] if r.get("long_read") else ""))
        for label, env in S.LONG_SWITCHES:
            s.go(label, env=env, key="filled", margin=1.01)
        if s.small:  # the long prompt has more than two pieces, so it shows which way reads faster here (issue #48); reading and writing count together
            label, env = S.other_reading(name)
            s.go(label, env=env, key="both")
        for label, env in offers:
            s.go(label, env=env, key="filled", margin=1.01, offer=True)
        if rest and s.on("--helpers") is None and not s.on("--split") and str(s.on("--draft") or "mtp").startswith("mtp"):
            s.go("card %d: the first 12 layers" % rest[0], split_at(12), key="filled")  # it then also keeps the window of these layers
    # less of the window on the card is more room for experts. It changes reading as much as writing (issue #31), so both count
    for n in windows((16384, 8192, 4096) if s.small else (16384, 65536, 131072)):
        s.go("%d tokens of the window on the card" % n, {"--kv-resident": n}, key="both")
    if a.kv == "int8":
        s.go("the window in 4 bits (--kv q4_0)", {"--kv": "q4_0"}, key="filled", margin=1.03, offer=True)
    if "filled" not in s.best:
        s.tell("warning : nothing ran behind the long prompt; see %s/tune.log" % tune_dir())


def lossy_tries(s, name):
    """--lossy: Strata's switches that change answers, one by one; where there is a long prompt, behind it, reading and writing together"""
    for label, env, key in S.LOSSY_SWITCHES + (S.LOSSY_GTX16 if S.gtx16(name) else []):
        if "STRATA_BF16_F32" not in env or s.a.own:
            s.go(label, env=env, key="both" if s.long else key, margin=1.02)
    if s.a.kv == "int8" and not s.long:  # behind a long prompt: long_tries
        s.go("the window in 4 bits (--kv q4_0)", {"--kv": "q4_0"}, margin=1.03)


def tries(argv, total=None):
    """total: how many tries there will be about. Without it nothing is started: they are only counted, as if none were faster"""
    s = Search(argv, total)
    first_tries(s)
    a, gpus, main = s.a, s.gpus, s.main
    if not s.best and a.ctx >= S.LONG:  # the usual window on the card may be what does not fit
        n = 8192 if S.resident(a, gpus, main) > 8192 else 4096
        s.go("again, %d tokens of the window on the card" % n, {"--kv-resident": n})
    if not s.best:
        die("it does not start; see %s/tune.log" % tune_dir())
    card_tries(s)
    draft_tries(s)
    name, offers = switch_tries(s)
    copy_tries(s)
    if s.long:
        long_tries(s, name, offers)
    if a.lossy:
        lossy_tries(s, name)
    if s.counting:
        return s.count + 1  # and the first start
    s.saved.write(done=True)
    path = write_start(s.best["config"], "%.1f tok/s" % s.best["gen"], a.lossy, next(g[1] for g in s.gpus if g[0] == s.main))
    start = next(r for r in s.results if "gen" in r)
    if s.best.get("long_read"):
        s.best["read"] = s.best["long_read"][1]
    s.tell("best    : %.1f tok/s (as set up: %.1f)\n%s\nstart it: %s\nthen    : bin/bun-engine strata check" % (s.best["gen"], start["gen"], reached(s.best), path))


# ---- check

TEXTS = ("Write a short story about a lighthouse keeper in winter.", "Write a Python function that parses an ISO 8601 date without libraries, with tests.",
         "Erkläre in zehn Sätzen, wie ein Kühlschrank funktioniert.")


def answers(url, model):
    """the greedy answers to the three texts"""
    out = []
    for text in TEXTS:
        body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 256, "temperature": 0}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        out.append(json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]["content"])
    return out


def check(argv):
    """three starts in the engine's repeatable mode: twice without the speed switches (is the mode repeatable here?), once with them"""
    if not os.path.exists(tune_dir() + "/start-tuned.sh"):
        die("no start-tuned.sh yet: bin/bun-engine strata tune")
    tuned = tuned_options()
    marks = marks_of(tune_dir() + "/start-tuned.sh")
    if marks:
        say("note    : left out here, answers can differ with them (\"tune --lossy\"): %s" % "; ".join(marks))
        tuned = left_out(tuned, marks)
    a, c = start_config(joined(tuned, argv))
    ours = {k for _, env in S.SWITCHES + S.LONG_SWITCHES + S.GTX16_SWITCHES + S.GTX16_OFFERS + S.OWN_GTX16_OFFERS + S.FORK_SWITCHES + S.OWN_SWITCHES for k in env} | {k for _, env, _ in S.PROMPT_GTX16 for k in env}
    unseen = [k for _, env in S.PROMPT_RTX20_OFFERS for k in env if k in c["set"]]
    unseen += [x for x in c["extra"] if x == S.LOOKUP_OFFER[1][0]]
    if unseen:  # STRATA_DETERMINISTIC=1 below turns the CPU's prompt share off and cuts lookup windows to 8 tokens
        say("note    : %s not compared: the repeatable mode of \"check\" switches that off or cuts it down. It can change answers a little" % ", ".join(unseen))
    if not ours & set(c["set"]):
        say("start-tuned.sh uses no speed switch: nothing to check")
        return
    plain = dict(c, set={k: v for k, v in c["set"].items() if k not in ours})
    got = []
    for label, conf in (("without switches", plain), ("the same again", plain), ("with switches", c)):
        conf = dict(conf, set=dict(conf["set"], STRATA_DETERMINISTIC="1"))
        texts = {}

        def ask(url, *_, **__):
            model = json.load(urllib.request.urlopen(url + "/v1/models", timeout=30))["data"][0]["id"]
            texts["out"] = answers(url, model)
            return 0.0, 0.0

        import tune as T
        old, T.measure = T.measure, ask
        port = free_port()
        r = run_once(LAUNCH + command(conf, port), dict(os.environ), tune_dir() + "/check.log", port, 0)
        T.measure = old
        if "error" in r:
            die("%s: %s (see %s/check.log)" % (label, r["error"], tune_dir()))
        got.append(texts["out"])
        say("%-18s %s" % (label, "answers kept" if len(got) == 1 else "%d of %d answers are the same" % (sum(x == y for x, y in zip(got[0], got[-1])), len(TEXTS))))
    if got[0] != got[1]:
        say("result  : cannot tell, this PC does not repeat its answers even without the switches")
    elif got[0] == got[2]:
        say("result  : same answers, the switches only save time")
    else:
        say("result  : DIFFERENT answers. Leave the switches out one by one (--set NAME=... in runs/strata/start-tuned.sh) and check again")
        raise SystemExit(1)

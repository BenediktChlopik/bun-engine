"""scripts/rusting.py tune and check: the tuning of Strata (strata_tune.py) for RustingStrata, with the settings that this engine has"""
import json
import os
import re
import shlex
import sys
import urllib.request

import rusting as R

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/benchmarks")
from bench_tps import ask, lines  # noqa: E402
from rusting import die, say  # noqa: E402
from strata_tune import TEXTS, joined  # noqa: E402
from tries import COLD, Saved, conditions, mean, reached, stamp, stoppable, turn  # noqa: E402
from tune import free_port, run_once  # noqa: E402

LAUNCH = [R.ROOT + "/bin/bun-engine", "rusting", "run"]
KEEP = ("QUANT_NAME", "Q4_MODELS", "Q4_HOST", "RUSTING_DIR", "RUSTING_BIN", "RUSTING_MODEL")
START = R.STATE + "/start-tuned.sh"
CHUNKS = ("1024", "2048", "4096", "dynamic")  # tokens of a prompt read at once: bigger loads the experts less often and leaves them less video memory
# Switches that change when something is copied, read or searched, not what is computed. The first group is the engine's own (docs/USAGE.md
# and src/gpu_model.rs there; its server changes 16 experts every 16 tokens), the second comes from patches/rustingstrata.
SWITCHES = [("experts: hint the next layer's to the card's cache", {"STRATA_MOE_PREFETCH": "1"}),
            ("experts: change places four times as often", {"STRATA_ADAPT_EVERY": "4"}),
            ("experts: change places half as often", {"STRATA_ADAPT_EVERY": "32"}),
            ("experts: more of them at once", {"STRATA_ADAPT_SWAPS": "128"}),
            ("experts: those on the card stay in the file cache", {"STRATA_COLD_KEEP": "1", "STRATA_NO_PAGEOUT": "1"})]
# The numbers in the labels are the patches: "patches :" at the end sums them up by them.
OURS = [("SSD: a reader outside the pinned CPU threads (patch 04)", {"STRATA_CPU_PREFETCH": "1"}),
        ("SSD: compute the experts in RAM while others load (patch 05)", {"STRATA_EXPERT_TIERING": "1"}),
        ("SSD: all rows of the n-gram table at once (patch 11)", {"STRATA_PLE_WILLNEED": "1"}),
        ("experts: change places beside the next token (patch 11)", {"STRATA_SWAP_DEFER": "1"})]
# "rusting run" sets these on a small card: tried without where they are on, with them where they are not. (label, name, on, off, why off is only told)
SET = [("the experts' rows fetched ahead (patch 12)", "STRATA_ROW_PF", "1568", "0", ""),
       ("the faster way to unpack IQ3 (patch 12)", "STRATA_IQ3_FAST", "1", "0", ""),
       ("the saved copy of the state in RAM (patch 02)", "STRATA_SAVED_HOST", "1", "0", ""),
       ("a window that takes its RAM bit by bit (patch 14)", "STRATA_KV_STEPS", "1", "0", "takes the RAM for the whole window at the start"),
       ("a draft head that keeps 32768 tokens (patch 15)", "STRATA_MTP_WINDOW", "32768", "0", "")]
LEND = ("experts: use the prompt buffer between prompts (patch 03)", {"STRATA_LEND_PREFILL": "1"})
GROW = ("window in RAM: its buffers on the card grow with the chat (patch 10)", {"STRATA_CARD_KV_GROW": "1"})
BORROW = ("prompts: pieces as big as needed, in room lent by the experts (patch 16)", {"--chunk": "dynamic"}, {"STRATA_PF_LEND": "1", "STRATA_PF_PARK_MB": "0"})
OWN_DRAFTS = ("drafts: by the experts on the card alone (patch 08)", {"STRATA_CACHE_DRAFT": "2"})
# How much of the window belongs on a 6 GB card: with Strata on a GTX 1660 8192 tokens were fastest, 4096 wrote slower behind a long prompt, and from
# 16384 on everything was slower (issue #39). Here that is a cache for the picked parts; 8192 tokens take 85 MB with --kv q8
BLOCKS = [("window in RAM: %s MB of it on the card (patch 09)" % n, {"STRATA_KV_BLOCK_CACHE": n}) for n in ("85", "43", "170")]
# These change the answers: only told, never kept
LOSSY = [("weak experts of a check left out (LuckySpec, patch 07)", {"STRATA_COPRUNE": "1"}, True), ("experts on the card preferred (CECAR, PSR, patch 08)", {"STRATA_ROUTE_NEAR": "1.5"}, False)]
# Both read prompts in integers, as the engine itself does on a GTX 16 and from RTX 30 on; only an RTX 20 gets fp16 from it. So the faster one is kept.
RTX20 = [("prompts on int8 tensor cores (patch 06)", {"STRATA_TURING_I8": "1"}), ("prompts with integers, without tensor cores", {"STRATA_GEMM_FMA": "1", "STRATA_TURING_I8": None})]
# rounds differently, so it is only told
INDEX = ("experts: more of them, the window search in half floats (patch 15)", {"STRATA_QSA_F16": "1"})
ROUNDS = "changes the answers a little"
LATER = OURS[-1]  # Strata's counterpart (ADAPT_LAG) brought 28.4 -> 31.7 tok/s on a GTX 1660 (issue #39), so --quick tries it too
# what Strata did there as a running server, tuned (issue #39): (tokens read, tok/s reading, tok/s writing), unseen and with most of it in the cache
STRATA_1660 = ((16023, 154, 28.3), (2830, 310, 33.1))
GATHER = ("window search: only the chosen cells", {"STRATA_CUDA_QSA_GATHER": "auto"})  # the engine calls it experimental: "check" compares the answers
CHECKED = {k for _, env in SWITCHES + OURS + BLOCKS + [GATHER, LEND, GROW] for k in env} | {x[1] for x in SET}
HOLD = {"gen": 0.97, "prompt": 0.9, "filled": 0.97, "read": 0.95}  # what gains elsewhere may cost, of the best value kept so far (not try by try)
TIMES = {"gen": "writes %.1f", "prompt": "reads %.0f", "filled": "writes %.1f behind the long prompt", "read": "reads the long prompt at %.0f"}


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
    ap.add_argument("--goal", type=float, default=0)
    ap.add_argument("--prompt", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    cut = argv.index("--") if "--" in argv else len(argv)
    a, plain = ap.parse_args(argv[:cut]), vars(ap.parse_args([]))
    own = ("set", "port", "dry_run", "tokens", "fill", "goal", "prompt", "quick", "fresh")
    args = {"--" + k.replace("_", "-"): v for k, v in vars(a).items() if k not in own and v != plain[k]}
    return a, {"args": args, "set": R.settings(a), "extra": argv[cut + 1:]}


def tuned_options():
    """the run options in start-tuned.sh, [] without one"""
    try:
        with open(START) as f:
            words = shlex.split(f.read().splitlines()[2])[:-1]  # without "$@"
        return words[words.index("run") + 1:]
    except (OSError, IndexError, ValueError):
        return []


def write_start(config, note):
    with open(START, "w") as f:
        f.write("#!/usr/bin/env bash\n# written by bin/bun-engine rusting tune: %s\n%s exec %s \"$@\"\n"
                % (note, " ".join("%s=%s" % (k, shlex.quote(os.environ[k])) for k in KEEP if k in os.environ), " ".join(map(shlex.quote, LAUNCH + command(config)))))
    os.chmod(START, 0o755)
    return START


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


class Tries:
    """starts the engine with one setting after the other; `best` is the fastest one so far"""

    def __init__(self, a, first, name, then=None, saved=None, counting=False):
        """saved: where every result goes, for a run that is stopped.   counting: starts nothing, only counts the tries"""
        self.a, self.first, self.file, self.then = a, first, "%s/%s.json" % (R.STATE, name), then
        self.results, self.best, self.high, self.noise = [], None, {}, 1.0
        self.saved, self.counting, self.count, self.ended = saved, counting, 0, []
        os.makedirs(R.STATE, exist_ok=True)

    def say(self, *text):
        if not self.counting:
            say(*text)

    def measure(self, label, c, fill=0, tokens=None, again=0, log=None, then=None):
        """again: the same setting once more (or COLD).   log(text of the engine's output), then(url): more for the result"""
        if self.counting:
            self.count += again < 1
            r = dict({k: 1.0 for k in ("gen", "prompt")}, **({k: 1.0 for k in ("filled", "read")} if fill or self.then else {}), label=label, config=c)
            self.results.append(r)
            return dict(r, turn=1.0)
        if self.saved and again < 1:
            self.saved.begin(label, 46)

        def start():
            port = free_port()
            r = run_once(LAUNCH + command(c, port), dict(os.environ), R.STATE + "/tune.log", port, tokens or self.a.tokens, fill, then=then or self.then)
            if r.get("long_read"):
                r["read"] = r["long_read"][1]
            if log and "error" not in r:
                with open(R.STATE + "/tune.log", errors="replace") as f:
                    r["log"] = log(f.read())
            return r

        r = self.saved.run([c, fill, tokens or self.a.tokens, again, bool(log)] + ([then.__name__] if then else []), start) if self.saved else start()
        r = dict(r, label=label, config=c)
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

    def begin(self, key):
        """the first starts: one that only brings the model from the disk into the file cache, then twice as set up. How far those two are apart
        is what a gain must beat (issue #30: the same settings wrote 22 tok/s after a cold start and 32 later)"""
        if self.saved.found:
            say("going on: %d results of the run before are used again" % self.saved.found)
        for line in conditions(R.STATE):
            say("note    : " + line)
        r = self.measure("as set up, to fill the file cache", self.first, again=COLD)
        say("failed: %s" % r["error"] if "error" in r else "%s tok/s, not counted" % TIMES["gen"] % r["gen"])
        self.go("as set up")
        if self.best:
            again = self.measure("as set up", self.first, again=1)
            if "error" not in again:
                a, b = self.best[key], again[key]
                self.noise = 1 + min(abs(a - b) / max(a, b), 0.1)
                self.keep(self.both(self.best, again), anew=True)
                say("noise   : the same setting twice differs by %.1f %%; smaller gains do not count" % (100 * (self.noise - 1)))

    @staticmethod
    def both(a, b):
        r = mean(a, b)
        return dict(r, turn=turn(r))

    def on(self, option):
        return self.best["config"]["args"].get(option)

    def set(self, name):
        return self.best["config"]["set"].get(name)

    def go(self, label, args=None, env=None, key="turn", margin=1.01, offer="", fill=0):
        """tries a change of the best setting and keeps it if `key` gets better by the margin, twice, and nothing else suffers (HOLD).
        key "turn": reading and writing together, over one turn of an agent.   offer: why it is only told, never kept"""
        old = self.best["config"] if self.best else self.first
        c = {"args": dict(old["args"], **(args or {})), "set": dict(old["set"], **(env or {})), "extra": old["extra"]}
        c = dict(c, args={k: v for k, v in c["args"].items() if v is not None and v is not False}, set={k: v for k, v in c["set"].items() if v is not None})
        if any(r["config"] == c and (key in r or "error" in r) for r in self.results):
            return False
        r, best = self.measure(label, c, fill), self.best
        if "error" in r:
            self.ended.append((label, "failed"))
            self.say("failed: %s" % r["error"])
            return False
        gains = lambda r: not best or key not in best or r[key] > best[key] * max(margin, self.noise)
        suffers = lambda r: [k for k in HOLD if k in r and r[k] < self.high.get(k, 0) * HOLD[k]]
        if best and gains(r) and not suffers(r) and not self.counting:  # one lucky start is not a gain
            again = self.measure(label, c, fill, again=1)
            r = r if "error" in again else self.both(r, again)
        faster, worse = gains(r), suffers(r)
        said = "" if not faster else "   (not kept: slower elsewhere)" if worse else "   (faster, but %s: your choice)" % offer if offer else "   <- best"
        self.say("%s tok/s%s" % (", ".join(TIMES[k] % r[k] for k in TIMES if k in r), said))
        self.ended.append((label, "no gain" if not faster else "slower elsewhere" if worse else "faster, your choice" if offer else "kept"))
        if faster and not worse and not offer:
            self.keep(r)
            return True
        return False


def by_patch(ended):
    """{what became of it: [patch numbers]} from the (label, end) of every try; of a patch's tries the best one counts"""
    order = ("turned on", "turned off", "stays on", "faster, your choice", "slower elsewhere", "no gain", "failed", "always on", "only for \"pool talk\"", "not tried here")
    found = {13: "always on", 17: "only for \"pool talk\"", 18: "always on"}
    for label, end in ended:
        named = re.search(r"patch(?:es)? ([\d, ]+?)(?: instead of ([\d, ]+))?\)", label)
        without = "turned off" if end == "kept" else "stays on"
        for numbers, what in ((named[1], without if label.startswith("without ") else "turned on" if end == "kept" else end), (named[2], without)) if named else ():
            for n in map(int, re.findall(r"\d+", numbers or "")):
                found[n] = min(found.get(n, "not tried here"), what, key=order.index)
    numbers = [int(f[:2]) for f in sorted(os.listdir(R.ROOT + "/patches/rustingstrata")) if re.match(r"\d\d-.*\.patch$", f)]
    return {what: got for what in order if (got := [n for n in numbers if found.get(n, "not tried here") == what])}


def opening(a, first):
    """what both ways of tuning ask first: (number, name, MiB) of the card; of several ("0,1", "name + name", the least MiB)"""
    use = R.picked(a, R.cards()) or die("nvidia-smi finds no card")
    card = use[0] if len(use) == 1 else (",".join(str(c[0]) for c in use), " + ".join(c[1] for c in use), min(c[2] for c in use))
    if a.dry_run:
        say("the first of the tries:\nbin/bun-engine rusting run %s" % shlex.join(command(first)))
        raise SystemExit(0)
    R.ready_to_run()
    return card


def chunks(t, card, **how):
    """other sizes of the pieces in which a prompt is read"""
    usual = dict(R.small_card(t.a.ctx, card[2], t.a.plain)).get("--chunk")
    if usual == "dynamic":  # a prompt borrows the experts' room (patch 16), at most for so many tokens
        size = {} if t.on("--chunk") in (None, "dynamic") else {"--chunk": "dynamic"}  # from another start: go to dynamic too
        if size:
            t.go("prompts: pieces as big as each prompt needs", {"--chunk": "dynamic"}, **how)
        for n in lent(t):
            t.go("prompts: up to %s tokens at once" % n, size, {"STRATA_CHUNK_MAX": n}, **how)
        return t.go(*FIXED, **how)
    for n in CHUNKS[:2] if t.a.quick else CHUNKS:
        if n != usual and (not n.isdigit() or int(n) < t.a.ctx) and not (n == "dynamic" and (t.a.parallel or 1) > 1):
            t.go("prompts: %s" % ("pieces as big as each prompt needs" if n == "dynamic" else "%s tokens at once" % n), {"--chunk": n}, **how)
            if n == "dynamic":
                t.go(*BORROW, **how)


# the other way round (patches 03 and 10): the prompts' room is small and holds experts between prompts
FIXED = ("prompts: 512 tokens at once, in a buffer of their own (patches 03, 10 instead of 16)", {"--chunk": "512"}, dict({"STRATA_PF_LEND": "0", "STRATA_CHUNK_MAX": None}, **LEND[1], **GROW[1]))


def lent(t):
    return ("4096",) if t.a.quick else ("1024", "4096")


def tune(argv):
    return stoppable(lambda: (tune_prompt if "--prompt" in argv else tune_all)(argv), " ".join(["bin/bun-engine rusting tune"] + argv))


def talk(url, chat, n):
    """one request of a chat: its timings, the answer as "text" """
    body = {"model": "qwen4", "messages": chat, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=7200))
    return dict(r["timings"], text=r["choices"][0]["message"].get("content") or "")


def live(tokens, more=2800):
    """what issue #39 did with a running server: an unseen prompt, then the next turn of the same chat, which only adds a few lines.
    Fast reading with most of the chat in the cache says nothing about new prompts, so the two are kept apart"""
    def ask_twice(url):
        per_line = ask(url, "Count these lines.\n" + lines(200), 1)["prompt_n"] / 200
        chat = [{"role": "user", "content": "Station reports.\n%sWrite a story about these stations." % lines(int(tokens / per_line))}]
        first = talk(url, chat, 256)
        chat += [{"role": "assistant", "content": first["text"]}, {"role": "user", "content": "New reports.\n%sGo on with the story." % lines(int(more / per_line))}]
        return {"live": [[r["prompt_n"], r.get("cache_n", 0), r["prompt_per_second"], r["predicted_per_second"], r["prompt_ms"] / 1000] for r in (first, talk(url, chat, 256))]}

    return ask_twice


def running(t, card):
    """the best setting as a server in use"""
    size = min(16000, t.a.ctx - 8192)
    if size < 2048:
        return
    r = t.measure("the best as a running server: a new prompt, then the next turn", t.best["config"], again=0, then=live(size))
    if t.counting:
        return
    if "error" in r:
        return say("failed: %s" % r["error"])
    (n, _, read, wrote, wait), (n2, cached, read2, wrote2, wait2) = r["live"]
    say("done\n  new prompt : %d tokens read at %.0f tok/s, first word after %.0f s, then %.1f tok/s" % (n, read, wait, wrote))
    say("  next turn  : %d new tokens read at %.0f tok/s, %d came from the cache, first word after %.0f s, then %.1f tok/s" % (n2, read2, cached, wait2, wrote2))
    if "GTX 16" in card[1].upper():
        say("  to compare : Strata, tuned, on a user's GTX 1660 (issue #39): %d new tokens at %d and %.1f tok/s; next turn %d at %d and %.1f" % (STRATA_1660[0] + STRATA_1660[1]))


def about(a, first, card, fill):
    """results of an earlier run count only if all of this is the same"""
    return ["rusting", stamp(R.BIN), stamp(R.model()), card, first, a.tokens, fill]


# where "tune" starts on a small card with a long window: the best values gredo11dev measured on a GTX 1660 (issue #23: 1.9.0, q8 window
# in RAM, 512 tokens at once). --kv and --kv-host are what "rusting run" sets there anyway. Only the start: everything is still tried
GREDO = {"--chunk": "512"}


def tune_all(argv):
    a, first = start_config(argv)
    card = opening(a, first)
    if dict(R.small_card(a.ctx, card[2], a.plain)) and not a.chunk and not any(x == "--chunk" or x.startswith("--chunk=") for x in first["extra"]):
        if os.environ.get("TUNE_START") != "engine":  # the tests: their stand-in's speeds are made for the engine's usual start
            first["args"].update(GREDO)
    fill = min(22500 if a.fill is None else a.fill, max(a.ctx - 8192, 0))
    planned = tries(Tries(a, first, "tune", counting=True), card, fill).count + 1
    t = Tries(a, first, "tune", saved=Saved(R.STATE + "/tune-state.json", about(a, first, card, fill), a.fresh, planned, "quick" if a.quick else "full"))
    say("card    : %s (%s)" % card[:2])
    say("tries   : about %d, each loads the model again; a gain is measured twice. Ctrl-C stops, the same command goes on" % planned)
    t.begin("turn")
    tries(t, card, fill)
    t.saved.write(done=True)
    best, start = t.best, next(r for r in t.results if "gen" in r)
    path = write_start(best["config"], ", ".join(TIMES[k] % best[k] for k in TIMES if k in best) + " tok/s")
    say("patches : " + "; ".join("%s: %s" % (what, " ".join("%02d" % n for n in got)) for what, got in by_patch(t.ended).items()) + "   (patches/rustingstrata)")
    say("best    : %s tok/s (as set up: %s)\n%s\nstart it: bin/bun-engine start rusting   (%s)\nthen    : bin/bun-engine rusting check\nall     : %s"
        % (", ".join(TIMES[k] % best[k] for k in TIMES if k in best), ", ".join(TIMES[k] % start[k] for k in ("gen", "prompt")), reached(best), path, t.file))


def tries(t, card, fill):
    """one setting after the other. a.quick: only those that mattered in the reports from a GTX 1660 (issues #30, #31 and #39)"""
    a, small, alone, several = t.a, card[2] <= R.SMALL, (t.a.parallel or 1) == 1, "," in str(card[0])
    if t.counting:
        t.go("as set up")
    if not t.best and not a.kv:
        t.go("again, the window in 4 bits", {"--kv": "q4"})
    if not t.best:
        die("it does not start; see %s/tune.log" % R.STATE)
    if several and not a.split and str(card[0]).count(",") == 1:  # without: by the free memory of each card
        for share in ("40,60", "60,40"):
            t.go("layers: %s %% on the two cards" % share.replace(",", " and "), {"--split": share})
    if not a.chunk:  # first what reading depends on: it also decides how much room the experts have
        chunks(t, card)
    usual = dict(R.small_card(a.ctx, card[2], a.plain))
    in_ram = (t.on("--kv-host") or usual.get("--kv-host") or "none") != "none"
    if alone and (t.on("--chunk") or usual.get("--chunk")) != "dynamic":  # that one lends the buffer by itself
        t.go(LEND[0], env=LEND[1])
        if in_ram and a.ctx > 32768:
            t.go(GROW[0], env=GROW[1])
    if small and a.vram_margin is None:
        t.go("experts: 256 instead of 512 MB kept free", {"--vram-margin": 256})
    if alone and a.mtp is None and not (a.fast or a.bridge or a.specfit):
        for n in (1, 2) if a.quick else (1, 2, 3):
            if not t.go("drafts: up to %d at once" % n, {"--mtp": n}) and n > 1:
                break
        if not a.quick:
            t.go("drafts: from the text too", {"--spec": "ngram-mod"}, {"STRATA_SNAP_DRAFTS": "8"})
        t.go("drafts: from the text too (DraftBridge, patch 01)", {"--bridge": True, "--spec": None}, {"STRATA_SNAP_DRAFTS": None})
        if not a.quick:
            t.go("drafts: only as many as pay off (SpecFit, patches 01, 08)", {"--specfit": True, "--mtp": 4})
            if not several:  # the engine does that on one card only
                t.go(OWN_DRAFTS[0], {"--mtp": 0, "--bridge": None, "--specfit": None, "--spec": None}, OWN_DRAFTS[1])
    if a.quick:
        t.go(LATER[0], env=LATER[1])
    else:
        if a.threads is None:
            physical, logical = cores()
            for n in sorted({max(physical - 1, 1), logical} - {physical}):
                t.go("CPU: %d threads" % n, {"--threads": n})
        t.go("CPU: threads pinned to cores", {"--pin": True})
        if not a.ple_rows:
            t.go("the n-gram table always from the SSD", {"--ple-rows": "disk"})
        for label, env in SWITCHES + OURS:
            t.go(label, env=env)
        drafts = t.on("--mtp") or t.on("--bridge") or t.on("--specfit")
        ours = dict(R.SMALL_ENV, **(R.LONG_ENV if in_ram else {})) if small and not a.plain else {}  # what "rusting run" sets by itself
        for label, name, on, off, why in SET:
            if (in_ram or name != "STRATA_KV_STEPS") and (drafts and a.ctx > 32768 or t.counting or name != "STRATA_MTP_WINDOW"):
                now = t.set(name) or ours.get(name)
                t.go(("without " if now == on else "with ") + label, env={name: off if now == on else on}, offer=why if now == on else "")
        if "RTX 20" in card[1]:
            for label, env in RTX20:
                t.go(label, env=env)
        for label, env, checks in LOSSY:
            t.go(label, {"--mtp": 2} if checks and not drafts else None, env, margin=1.03, offer="changes the answers")
        if a.tail_skip is None:
            t.go("CPU experts of rank 6 and lower left out (--tail-skip)", {"--tail-skip": 6}, margin=1.03, offer="changes the answers")
        if R.ram_gib() >= 24:  # the engine wants 6 GiB to spare beside the model
            t.go("the weights copied into RAM (--arena)", {"--arena": True}, margin=1.03, offer="takes about 17 GB of RAM for itself")
    if fill >= 2048:
        t.say("now behind a prompt of about %d tokens" % fill)
        best = t.best
        r = t.measure("the best so far", best["config"], fill)
        if "error" in r and t.on("--vram-margin"):  # a long prompt may need the room that the experts took
            t.say("failed: %s" % r["error"])
            args = {k: v for k, v in best["config"]["args"].items() if k != "--vram-margin"}
            r = t.measure("again, with the usual 512 MB kept free", dict(best["config"], args=args), fill)
        if "error" in r:
            t.say("failed: %s\nwarning : nothing ran behind the long prompt; see %s/tune.log" % (r["error"], R.STATE))
        else:
            t.keep(r, anew=True)
            t.say("%s tok/s" % ", ".join(TIMES[k] % r[k] for k in TIMES if k in r))
            t.go(GATHER[0], env=GATHER[1], key="read", margin=1.02, fill=fill)
            if not a.chunk:
                chunks(t, card, key="read", margin=1.05, fill=fill)
            if in_ram:
                for label, env in BLOCKS[:1] if a.quick else BLOCKS:  # the first is the size that was best in issue #39
                    t.go(label, env=env, key="filled", margin=1.02, fill=fill)
            if not a.plain and in_ram:
                t.go(INDEX[0], env=INDEX[1], key="filled", margin=1.02, fill=fill, offer=ROUNDS)
            if not a.quick:
                t.go("prompts: some experts on the CPU (--prefill-cpu)", {"--prefill-cpu": True}, key="read", margin=1.05, fill=fill, offer=ROUNDS)
                if not a.kv and not a.fast and a.ctx >= R.LONG and t.on("--kv") != "q4":
                    t.go("the window in 4 bits (--kv q4)", {"--kv": "q4"}, key="filled", margin=1.03, fill=fill, offer=ROUNDS)
    running(t, card)
    return t


def tune_prompt(argv):
    """tune --prompt: what reads long, unseen prompts fastest"""
    known = tuned_options()
    a, first = start_config(joined(known, argv))
    card = opening(a, first)
    a.tokens, fill = min(a.tokens, 128), min(8000 if a.fill is None else a.fill, a.ctx - 1024)
    if fill < 512:
        die("--prompt wants a prompt of at least 512 tokens (--fill)")

    def read(url):
        """cold prompts: every one starts differently, so nothing of it is in the prompt cache. The first one only warms up"""
        per_line = ask(url, "Warm-up.\n" + lines(100), 1)["prompt_n"] / 100
        speeds = []
        for i in range(3):
            got = ask(url, "Report %d of this run.\n%sSay OK." % (i + 1, lines(int(fill / per_line))), 1)
            speeds.append(got["prompt_per_second"])
        return {"read": sum(speeds[1:]) / 2, "read_n": got["prompt_n"]}

    usual = dict(R.small_card(a.ctx, card[2], a.plain)).get("--chunk")
    t = Tries(a, first, "tune-prompt", then=read, saved=Saved(R.STATE + "/tune-prompt-state.json", about(a, first, card, fill), a.fresh, 11 + (card[2] <= R.SMALL) + 2 * ("RTX 20" in card[1])))

    def go(label, args=None, env=None, offer=""):
        if not t.best or not a.goal or t.best["read"] < a.goal:
            t.go(label, args, env, key="read", margin=1.02, offer=offer)

    def where(c):
        """the kernels that take the card's time, in a run of its own: the engine waits after each of them then"""
        parts = t.measure("where the time goes", dict(c, set=dict(c["set"], STRATA_KPROF="1")), tokens=1, log=kernels).get("log")
        say("" if parts else "nothing in the log")
        if parts:
            say("  the card's time by kernel (copies from the RAM and the CPU's work are not in it): %s" % ", ".join("%s %.0f %%" % (n, p) for p, n in parts[:8]))

    say("goal    : %s for unseen prompts of about %d tokens. Each try loads the model again. Ctrl-C stops, the same command goes on" % ("%.0f tok/s" % a.goal if a.goal else "as fast as it gets", fill))
    if known:
        say("from    : the settings of start-tuned.sh")
    t.begin("read")
    if not t.best:
        die("it does not start; see %s/tune.log" % R.STATE)
    start = t.best
    where(start["config"])
    go(GATHER[0], env=GATHER[1])
    if usual == "dynamic" and not t.on("--chunk"):
        for n in lent(t):
            go("up to %s tokens at once" % n, env={"STRATA_CHUNK_MAX": n})
        go(*FIXED)
    for n in ("512",) + CHUNKS if usual != "dynamic" else ():
        if n != (t.on("--chunk") or usual) and (not n.isdigit() or int(n) < a.ctx):
            go("pieces as big as each prompt needs" if n == "dynamic" else "%s tokens at once" % n, {"--chunk": n})
    if card[2] <= R.SMALL and not t.on("--vram-margin"):
        go("256 instead of 512 MB kept free", {"--vram-margin": 256})
    if "RTX 20" in card[1]:
        for label, env in RTX20:
            go(label, env=env)
    go("some experts on the CPU (--prefill-cpu)", {"--prefill-cpu": True}, offer=ROUNDS)
    best = t.best
    if best is not start:
        where(best["config"])
    t.saved.write(done=True)
    path = write_start(best["config"], "reads %.0f tok/s, writes %.1f" % (best["read"], best["gen"]))
    goal = "" if not a.goal else "goal    : reached\n" if best["read"] >= a.goal else "goal    : NOT reached, %.0f tok/s are missing\n" % (a.goal - best["read"])
    say("best    : reads %.0f tok/s (as set up: %.0f), writes %.1f (%.1f)\n%sstart it: bin/bun-engine start rusting   (%s)\nall     : %s"
        % (best["read"], start["read"], best["gen"], start["gen"], goal, path, t.file))


# ---- check

def answers(url):
    """the greedy answers to the three texts, with what the model thought"""
    out = []
    for text in TEXTS:
        body = {"model": "qwen4", "messages": [{"role": "user", "content": text}], "max_tokens": 256, "temperature": 0, "cache_prompt": False}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        m = json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]
        out.append((m.get("reasoning_content") or "") + "\0" + (m.get("content") or ""))
    return {"answers": out}


DRAFTS = ("--mtp", "--spec", "--bridge", "--specfit", "--fast")


def check(argv):
    """up to four starts with the experts held in place: twice as set up (does this PC repeat its answers?), with the tuned settings
    but without drafts, and with the drafts as well"""
    tuned = tuned_options() or die("no start-tuned.sh yet: bin/bun-engine rusting tune")
    a, c = start_config(joined(tuned, argv))
    opening(a, c)
    same = ("--ctx", "--main", "--cards", "--split", "--kv", "--kv-host")
    drafts = any(k in c["args"] for k in DRAFTS) or "STRATA_CACHE_DRAFT" in c["set"]
    always = dict({"--mtp": 0}, **({"--kv": "q4"} if a.fast and not a.kv else {}))  # --fast also means the window in 4 bits
    env = {k: v for k, v in c["set"].items() if k not in ("STRATA_SNAP_DRAFTS", "STRATA_CACHE_DRAFT")}
    plain = {"args": {k: v for k, v in c["args"].items() if k in same} | always, "set": {k: v for k, v in env.items() if k not in CHECKED}, "extra": c["extra"]}
    quiet = {"args": {k: v for k, v in c["args"].items() if k not in DRAFTS} | always, "set": env, "extra": c["extra"]}
    runs = [("as set up", plain), ("the same again", plain)] + ([("tuned, without drafts", quiet)] if quiet != plain else []) + ([("tuned", c)] if drafts else [])
    t, got = Tries(a, c, "check", then=answers), {}
    for label, conf in runs:  # the number of experts on the card follows the free video memory: fixed, so that every start computes the same ones there
        r = t.measure(label, dict(conf, set=dict(conf["set"], STRATA_FIXED_EXPERTS="1", STRATA_EXPERT_MB="512")), tokens=1)
        if "error" in r:
            die("%s: %s (see %s/tune.log)" % (label, r["error"], R.STATE))
        got[label] = r["answers"]
        first = got["as set up"]
        say("%-22s %s" % (label, "answers kept" if len(got) == 1 else "%d of %d answers are the same" % (sum(x == y for x, y in zip(first, r["answers"])), len(TEXTS))))
    first = got["as set up"]
    if got["the same again"] != first:
        return say("result  : cannot tell, this PC does not repeat its answers even as set up")
    if got.get("tuned, without drafts", first) != first:
        say("result  : DIFFERENT answers from the settings. Leave them out one by one in %s and check again" % START)
        raise SystemExit(1)
    if got.get("tuned", first) != first:
        return say("result  : the settings leave the answers unchanged; with drafts some differ. The engine's documentation allows that where two words are\n"
                   "          about equally likely; read them in %s" % t.file)
    say("result  : same answers, the settings only save time")

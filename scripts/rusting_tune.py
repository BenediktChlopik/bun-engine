"""scripts/rusting.py tune and check: the tuning of Strata (strata_tune.py) for RustingStrata, with the settings that this engine has"""
import json
import os
import re
import shlex
import urllib.request

import rusting as R
from bench_tps import ask, lines
from rusting import die, say
from strata_tune import TEXTS, joined
from tune import free_port, run_once

LAUNCH = [R.ROOT + "/bin/bun-engine", "rusting", "run"]
KEEP = ("QUANT_NAME", "Q4_MODELS", "Q4_HOST", "RUSTING_DIR", "RUSTING_BIN", "RUSTING_MODEL")
START = R.STATE + "/start-tuned.sh"
CHUNKS = ("1024", "2048", "4096", "dynamic")  # tokens of a prompt read at once: bigger loads the experts less often and leaves them less video memory
# Switches that change when something is copied or searched, not what is computed (docs/USAGE.md and src/gpu_model.rs of the engine)
SWITCHES = [("experts: hint the next layer's to the card's cache", {"STRATA_MOE_PREFETCH": "1"}),
            ("experts: change places twice as often", {"STRATA_ADAPT_EVERY": "4"}),
            ("experts: change places half as often", {"STRATA_ADAPT_EVERY": "16"}),
            ("experts: more of them at once", {"STRATA_ADAPT_SWAPS": "128"})]
GATHER = ("window search: only the chosen cells", {"STRATA_CUDA_QSA_GATHER": "auto"})  # the engine calls it experimental: "check" compares the answers
CHECKED = {k for _, env in SWITCHES + [GATHER] for k in env}
HOLD = {"gen": 0.97, "prompt": 0.9, "filled": 0.97, "read": 0.95}  # what gains elsewhere may cost, of the best value kept so far (not try by try)
TIMES = {"gen": "writes %.1f", "prompt": "reads %.0f", "filled": "writes %.1f behind the long prompt", "read": "reads the long prompt at %.0f"}


def command(c, port=None):
    """run options of one try"""
    out = []
    for k, v in c["args"].items():
        out += [] if v in (None, False) else [k] if v is True else [k, str(v)]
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
    cut = argv.index("--") if "--" in argv else len(argv)
    a, plain = ap.parse_args(argv[:cut]), vars(ap.parse_args([]))
    own = ("set", "port", "dry_run", "tokens", "fill", "goal", "prompt")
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

    def __init__(self, a, first, name, then=None):
        self.a, self.first, self.file, self.then = a, first, "%s/%s.json" % (R.STATE, name), then
        self.results, self.best, self.high = [], None, {}
        os.makedirs(R.STATE, exist_ok=True)

    def measure(self, label, c, fill=0, tokens=None):
        port = free_port()
        r = dict(run_once(LAUNCH + command(c, port), dict(os.environ), R.STATE + "/tune.log", port, tokens or self.a.tokens, fill, then=self.then), label=label, config=c)
        if r.get("long_read"):
            r["read"] = r["long_read"][1]
        self.results.append(r)
        with open(self.file, "w") as f:
            json.dump(self.results, f, indent=1)
        return r

    def keep(self, r, anew=False):
        """r is the best setting now; anew: forget what the ones before it reached"""
        self.best = r
        self.high = {k: max(r[k], 0 if anew else self.high.get(k, 0)) for k in HOLD if k in r} | ({} if anew else {k: v for k, v in self.high.items() if k not in r})

    def on(self, option):
        return self.best["config"]["args"].get(option)

    def go(self, label, args=None, env=None, key="gen", margin=1.015, offer="", reading=False, fill=0):
        """tries a change of the best setting and keeps it if `key` gets better by the margin and nothing else suffers (HOLD).
        offer: why it is only told, never kept.   reading: also kept when it reads prompts 10 % faster"""
        old = self.best["config"] if self.best else self.first
        c = {"args": dict(old["args"], **(args or {})), "set": dict(old["set"], **(env or {})), "extra": old["extra"]}
        c = dict(c, args={k: v for k, v in c["args"].items() if v not in (None, False)}, set={k: v for k, v in c["set"].items() if v is not None})
        if any(r["config"] == c and (key in r or "error" in r) for r in self.results):
            return False
        r, best = self.measure(label, c, fill), self.best
        if "error" in r:
            say("%-50s failed: %s" % (label, r["error"]))
            return False
        faster = not best or key not in best or r[key] > best[key] * margin
        faster = faster or reading and r["prompt"] > best["prompt"] * 1.1
        worse = [k for k in HOLD if k in r and r[k] < self.high.get(k, 0) * HOLD[k]]
        said = "" if not faster else "   (not kept: slower elsewhere)" if worse else "   (faster, but %s: your choice)" % offer if offer else "   <- best"
        say("%-50s %s tok/s%s" % (label, ", ".join(TIMES[k] % r[k] for k in TIMES if k in r), said))
        if faster and not worse and not offer:
            self.keep(r)
            return True
        return False


def opening(a, first):
    """what both ways of tuning ask first: (name, MiB) of the card"""
    found = R.cards()
    if not found:
        die("nvidia-smi finds no card")
    main = a.main if a.main is not None else R.usual_card(found)
    card = next((c for c in found if c[0] == main), None) or die("no card %d" % main)
    if a.dry_run:
        say("the first of the tries:\nbin/bun-engine rusting run %s" % shlex.join(command(first)))
        raise SystemExit(0)
    R.ready_to_run()
    return card


def chunks(t, card, **how):
    """other sizes of the pieces in which a prompt is read"""
    usual = dict(R.small_card(t.a.ctx, card[2])).get("--chunk")
    for n in CHUNKS:
        if n != usual and (not n.isdigit() or int(n) < t.a.ctx) and not (n == "dynamic" and (t.a.parallel or 1) > 1):
            t.go("prompts: %s" % ("pieces as big as each prompt needs" if n == "dynamic" else "%s tokens at once" % n), {"--chunk": n}, **how)


def tune(argv):
    if "--prompt" in argv:
        return tune_prompt(argv)
    a, first = start_config(argv)
    card = opening(a, first)
    fill = min(22500 if a.fill is None else a.fill, max(a.ctx - 8192, 0))
    t = Tries(a, first, "tune")
    small, alone = card[2] <= R.SMALL, (a.parallel or 1) == 1
    say("card    : %d (%s). Up to about 25 tries, each loads the model again: plan one to two hours, with other programs closed" % card[:2])
    t.go("as set up")
    if not t.best and not a.kv:
        t.go("again, the window in 4 bits", {"--kv": "q4"})
    if not t.best:
        die("it does not start; see %s/tune.log" % R.STATE)
    start = t.best
    if alone and a.mtp is None and not (a.fast or a.bridge or a.specfit):
        for n in (1, 2, 3):
            if not t.go("drafts: up to %d at once" % n, {"--mtp": n}) and n > 1:
                break
        t.go("drafts: from the text too", {"--spec": "ngram-mod"}, {"STRATA_SNAP_DRAFTS": "8"})
        t.go("drafts: from the text too (DraftBridge)", {"--bridge": True, "--spec": None}, {"STRATA_SNAP_DRAFTS": None})
        t.go("drafts: only as many as pay off (SpecFit)", {"--specfit": True, "--mtp": 4})
    if not a.chunk:
        chunks(t, card, reading=True)
    if small and a.vram_margin is None:
        t.go("experts: 256 instead of 512 MB kept free", {"--vram-margin": 256})
    if a.threads is None:
        physical, logical = cores()
        for n in sorted({max(physical - 1, 1), logical} - {physical}):
            t.go("CPU: %d threads" % n, {"--threads": n})
    t.go("CPU: threads pinned to cores", {"--pin": True}, margin=1.01)
    if not a.ple_rows:
        t.go("the n-gram table always from the SSD", {"--ple-rows": "disk"}, margin=1.01)
    for label, env in SWITCHES:
        t.go(label, env=env, margin=1.01)
    t.go("CPU: faster 8-bit way (--fast-cpu)", {"--fast-cpu": True}, margin=1.03, offer="changes the answers a little")
    if R.ram_gib() >= 24:  # the engine wants 6 GiB to spare beside the model
        t.go("the weights copied into RAM (--arena)", {"--arena": True}, margin=1.03, offer="takes about 17 GB of RAM for itself")
    if fill >= 2048:
        say("now behind a prompt of about %d tokens" % fill)
        best = t.best
        r = t.measure("the best so far", best["config"], fill)
        if "error" in r and t.on("--vram-margin"):  # a long prompt may need the room that the experts took
            say("%-50s failed: %s" % (r["label"], r["error"]))
            args = {k: v for k, v in best["config"]["args"].items() if k != "--vram-margin"}
            r = t.measure("again, with the usual 512 MB kept free", dict(best["config"], args=args), fill)
        if "error" in r:
            say("%-50s failed: %s\nwarning : nothing ran behind the long prompt; see %s/tune.log" % (r["label"], r["error"], R.STATE))
        else:
            t.keep(r, anew=True)
            say("%-50s %s tok/s" % (r["label"], ", ".join(TIMES[k] % r[k] for k in TIMES if k in r)))
            t.go(GATHER[0], env=GATHER[1], key="read", margin=1.02, fill=fill)
            if not a.chunk:
                chunks(t, card, key="read", margin=1.05, fill=fill)
            t.go("prompts: some experts on the CPU (--prefill-cpu)", {"--prefill-cpu": True}, key="read", margin=1.05, fill=fill, offer="changes the answers a little")
            if not a.kv and not a.fast and a.ctx >= R.LONG and t.on("--kv") != "q4":
                t.go("the window in 4 bits (--kv q4)", {"--kv": "q4"}, key="filled", margin=1.03, fill=fill, offer="changes the answers a little")
    best = t.best
    path = write_start(best["config"], ", ".join(TIMES[k] % best[k] for k in TIMES if k in best) + " tok/s")
    say("best    : %s tok/s (as set up: %s)\nstart it: bin/bun-engine start rusting   (%s)\nthen    : bin/bun-engine rusting check\nall     : %s"
        % (", ".join(TIMES[k] % best[k] for k in TIMES if k in best), ", ".join(TIMES[k] % start[k] for k in ("gen", "prompt")), path, t.file))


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

    t = Tries(a, first, "tune-prompt", then=read)

    def go(label, args=None, env=None, offer=""):
        if not t.best or not a.goal or t.best["read"] < a.goal:
            t.go(label, args, env, key="read", margin=1.02, offer=offer)

    def where(c):
        """the kernels that take the card's time, in a run of its own: the engine waits after each of them then"""
        r = t.measure("where the time goes", dict(c, set=dict(c["set"], STRATA_KPROF="1")), tokens=1)
        with open(R.STATE + "/tune.log", errors="replace") as f:
            parts = kernels(f.read()) if "error" not in r else []
        if parts:
            say("  the card's time by kernel (copies from the RAM and the CPU's work are not in it): %s" % ", ".join("%s %.0f %%" % (n, p) for p, n in parts[:8]))

    say("goal    : %s for unseen prompts of about %d tokens. Up to about 10 tries, each loads the model again" % ("%.0f tok/s" % a.goal if a.goal else "as fast as it gets", fill))
    if known:
        say("from    : the settings of start-tuned.sh")
    go("as set up")
    if not t.best:
        die("it does not start; see %s/tune.log" % R.STATE)
    start = t.best
    where(start["config"])
    go(GATHER[0], env=GATHER[1])
    usual = dict(R.small_card(a.ctx, card[2])).get("--chunk")
    for n in ("512",) + CHUNKS:
        if n != (t.on("--chunk") or usual) and (not n.isdigit() or int(n) < a.ctx):
            go("pieces as big as each prompt needs" if n == "dynamic" else "%s tokens at once" % n, {"--chunk": n})
    if card[2] <= R.SMALL and not t.on("--vram-margin"):
        go("256 instead of 512 MB kept free", {"--vram-margin": 256})
    go("some experts on the CPU (--prefill-cpu)", {"--prefill-cpu": True}, offer="changes the answers a little")
    best = t.best
    if best is not start:
        where(best["config"])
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
    same = ("--ctx", "--main", "--kv", "--kv-host")
    drafts = any(k in c["args"] for k in DRAFTS)
    always = dict({"--mtp": 0}, **({"--kv": "q4"} if a.fast and not a.kv else {}))  # --fast also means the window in 4 bits
    env = {k: v for k, v in c["set"].items() if k != "STRATA_SNAP_DRAFTS"}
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

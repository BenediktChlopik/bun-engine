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
from tries import COLD, Saved, conditions, mean, reached, stamp, stoppable, turn  # noqa: E402
from tune import free_port, run_once  # noqa: E402

LAUNCH = shlex.split(os.environ.get("STRATA_LAUNCH", "")) or [S.ROOT + "/bin/bun-engine", "strata", "run"]  # the tests replace it
SMALL_CARD = S.SMALL_CARD
QUICK = ("experts: decoded in one go", "cache: new experts one step later")  # the switches that gained on a GTX 1660 (issue #30)
KEEP = ("QUANT_NAME", "Q4_MODELS", "Q4_HOST", "STRATA_DIR", "THREADS")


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
    """the run options of the command line as {args, set, extra}"""
    a = S.parse(argv)
    given, defaults = vars(a), vars(S.options().parse_args([]))
    args = {"--" + k.replace("_", "-"): v for k, v in given.items() if k not in ("set", "extra", "tokens", "fill", "port", "dry_run", "dflash2", "prompt", "goal", "quick", "fresh") and v != defaults[k]}
    return a, {"args": args, "set": dict(x.split("=", 1) for x in a.set), "extra": a.extra}


def tuned_options():
    """the run options in start-tuned.sh, [] without one"""
    try:
        words = shlex.split(open(S.STATE + "/start-tuned.sh").read().splitlines()[2])[:-1]  # without "$@"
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


def write_start(config, note):
    path = S.STATE + "/start-tuned.sh"
    with open(path, "w") as f:
        f.write("#!/usr/bin/env bash\n# written by bin/bun-engine strata tune: %s\n%s exec %s \"$@\"\n"
                % (note, " ".join("%s=%s" % (k, shlex.quote(os.environ[k])) for k in KEEP if k in os.environ), " ".join(map(shlex.quote, LAUNCH + command(config)))))
    os.chmod(path, 0o755)
    return path


def phases(texts):
    """[(ms per 1000 tokens, part)] of the longest prompt in the engine's STRATA_PREFILL_TIMING lines, the slowest part first"""
    found = re.findall(r"strata prefill timing(?: \(layer-major\))?: (\d+) tokens, GPU timeline [^\n]*? ms:((?: [^\n(]+? \d+ \([\d.]+%\))+)", "\n".join(texts))
    if not found:
        return []
    tokens, parts = max(found, key=lambda x: int(x[0]))
    return sorted(((1000 * int(ms) / max(int(tokens), 1), name.strip()) for name, ms in re.findall(r" ([^\n(]+?) (\d+) \([\d.]+%\)", parts)), reverse=True)


def tune_prompt(argv):
    """tune --prompt: what reads long, unseen prompts fastest"""
    known = tuned_options()
    a, first = start_config(joined(known, argv))
    if "--fill" not in argv:
        a.fill = 8000
    a.fill = min(a.fill, a.ctx - 1024)
    gpus = S.cards()
    if not gpus:
        die("nvidia-smi finds no card")
    if a.fill < 512:
        die("--prompt wants a prompt of at least 512 tokens (--fill)")
    main, _, _ = S.helpers(a, gpus)
    name, small = next((g[1], g[2] <= S.SMALL_CARD) for g in gpus if g[0] == main)
    gtx16 = S.gtx16(name)
    own = os.path.isfile(S.STATE + "/own/build/strata")
    results, best = [], None

    def read(url):
        """cold prompts: every one starts differently, so nothing of it is in the prompt cache. The first one only warms up"""
        per_line = ask(url, "Warm-up.\n" + lines(100), 1)["prompt_n"] / 100
        speeds = []
        for i in range(3):
            t = ask(url, "Report %d of this run.\n%sSay OK." % (i + 1, lines(int(a.fill / per_line))), 1)
            speeds.append(t["prompt_per_second"])
        return {"read": sum(speeds[1:]) / 2, "read_n": t["prompt_n"]}

    def logs():
        """what the engine wrote: Strata's server sends it to the log named in the run config"""
        paths = [S.STATE + "/tune.log"]
        try:
            paths.append(json.load(open(S.STATE + "/run.json")).get("log") or "")
        except (OSError, ValueError):
            pass
        return [open(p, errors="replace").read() for p in paths if os.path.isfile(p)]

    about = ["strata --prompt", stamp(S.base_config(a.label).get("exe")), stamp(S.STATE + "/own/build/strata"), S.quant(), [g[:3] for g in gpus], first, a.tokens, a.fill]
    saved = Saved(S.STATE + "/tune-prompt-state.json", about, a.fresh, 5 + own + small + len(S.PROMPT_CHUNKS) + (len(S.PROMPT_GTX16) if gtx16 else 0))

    def measure(label, c, again=0, timing=False):
        if again < 1:
            saved.begin(label, 40)

        def start():
            port = free_port()
            r = run_once(LAUNCH + command(c, port), dict(os.environ), S.STATE + "/tune.log", port, min(a.tokens, 128), then=read)
            return dict(r, phases=phases(logs())) if timing and "error" not in r else r

        r = dict(saved.run([c, a.fill, again, timing], start), label=label, config=c)
        if again == COLD:
            return r
        results.append(r)
        with open(S.STATE + "/tune-prompt.json", "w") as f:
            json.dump(results, f, indent=1)
        return r

    def go(label, args=None, env=None):
        """keeps a change that reads at least 2 % faster and writes answers at most 3 % slower"""
        nonlocal best
        if best and best["read"] >= a.goal:
            return
        old = best["config"] if best else first
        c = {"args": dict(old["args"], **(args or {})), "set": dict(old["set"], **(env or {})), "extra": old["extra"]}
        c["set"] = {k: v for k, v in c["set"].items() if v is not None}
        if any(r["config"] == c for r in results):
            return
        r = measure(label, c)
        if "error" in r:
            return say("failed: %s" % r["error"])
        if best and r["read"] > best["read"] * 1.02:  # one lucky start is not a gain
            again = measure(label, c, again=1)
            r = mean(r, again) if "error" not in again else r
        faster = not best or r["read"] > best["read"] * 1.02
        slow = bool(best) and r["gen"] < best["gen"] * 0.97
        say("reads %5.0f tok/s, writes %5.1f%s" % (r["read"], r["gen"], "   (not kept: writes slower)" if faster and slow else "   <- best" if faster else ""))
        if faster and not slow:
            best = r

    def where(c):
        """the parts of the prompt's time, measured in a run of its own: the timer costs a little"""
        r = measure("where the time goes", dict(c, set=dict(c["set"], STRATA_PREFILL_TIMING="1")), timing=True)
        parts = r.get("phases") or []
        say("" if parts else "nothing in the log")
        if parts:
            total = sum(ms for ms, _ in parts)
            say("  time on the card, ms per 1000 tokens (%.0f in all): %s" % (total, ", ".join("%s %.0f" % (name, ms) for ms, name in parts[:8])))
        return parts

    say("goal    : %.0f tok/s for unseen prompts of about %d tokens. Every try loads the model again: up to %d minutes. Ctrl-C stops, the same command goes on" % (a.goal, a.fill, 60 if gtx16 else 25))
    if known:
        say("from    : the settings of start-tuned.sh")
    if gtx16 and not own:
        say("note    : no engine of \"bin/bun-engine strata build\" yet, so the tries that need it are left out")
    if saved.found:
        say("going on: %d results of the run that was stopped are used again" % saved.found)
    for line in conditions(S.STATE):
        say("note    : " + line)
    cold = measure("as set up, to fill the file cache", first, again=COLD)
    say("reads %.0f tok/s, not counted" % cold["read"] if "read" in cold else "failed: %s" % cold["error"])
    go("as set up")
    if not best:
        die("it does not start; see %s/tune.log" % S.STATE)
    start = best
    where(best["config"])
    if own:
        go("the engine of \"strata build\"", {"--own": True})
    if small:  # first: a user's GTX 1660 read at half the speed layer by layer (issue #48), and the tries below build on the faster way
        label, env = S.other_reading(name)
        go(label, env=env)
    for label, env, needs_own in S.PROMPT_GTX16 if gtx16 else []:
        if not needs_own or best["config"]["args"].get("--own"):
            go(label, env=env)
    for n in S.PROMPT_CHUNKS:
        if n < a.ctx:
            go("%d tokens at once" % n, {"--prefill": str(n)})
    go("small-card way of reading off", env={"STRATA_PF_SMALL": "0"})
    if a.ctx >= S.LONG and (best["config"]["args"].get("--kv-resident") or S.resident(a, gpus, main)) > 8192:
        go("8192 tokens of the window on the card", {"--kv-resident": 8192})
    if best is not start:
        where(best["config"])
    done = best["read"] >= a.goal
    saved.write(done=True)
    path = write_start(best["config"], "reads %.0f tok/s, writes %.1f" % (best["read"], best["gen"]))
    say("best    : reads %.0f tok/s (as set up: %.0f), writes %.1f (%.1f)\n%s\nstart it: %s\nall     : %s/tune-prompt.json"
        % (best["read"], start["read"], best["gen"], start["gen"], "goal    : reached" if done else
           "goal    : NOT reached, %.0f tok/s are missing. The slowest parts above say what to work on next" % (a.goal - best["read"]), path, S.STATE))


def tune(argv):
    return stoppable((lambda: tune_prompt(argv)) if "--prompt" in argv else lambda: tries(argv, tries(argv)), " ".join(["bin/bun-engine strata tune"] + argv))


def tries(argv, total=None):
    """total: how many tries there will be about. Without it nothing is started: they are only counted, as if none were faster"""
    counting, count = total is None, 0
    tell = (lambda *_: None) if counting else say
    a, first = start_config(argv)
    gpus = S.cards()
    if not gpus:
        die("nvidia-smi finds no card")
    base = S.base_config(a.label)
    main, rest, _ = S.helpers(a, gpus)
    long = a.ctx >= S.LONG and a.fill
    a.fill = min(a.fill, max(a.ctx - 8192, 0))  # the long prompt must fit the window beside the answers
    results, best = [], None
    on = lambda k: best["config"]["args"].get(k)
    small = next((g[2] for g in gpus if g[0] == main), 0) <= SMALL_CARD

    about = ["strata", stamp(base.get("exe")), stamp(S.STATE + "/own/build/strata"), S.quant(), [g[:3] for g in gpus], first, a.tokens, a.fill, a.quick]
    saved = None if counting else Saved(S.STATE + "/tune-state.json", about, a.fresh, total)

    def measure(label, c, fill, tokens=None, again=0):
        """again: the same setting once more"""
        nonlocal count
        if counting:
            count += again < 1
            r = dict({"gen": 1.0, "prompt": 1.0}, **({"filled": 1.0, "both": 1.0} if fill else {}), label=label, config=c)
            results.append(r)
            return r
        if again < 1:
            saved.begin(label, 40)

        def start():
            port = free_port()
            return run_once(LAUNCH + command(c, port), dict(os.environ), S.STATE + "/tune.log", port, tokens or a.tokens, fill)

        r = dict(saved.run([c, fill, tokens or a.tokens, again], start), label=label, config=c)
        if "filled" in r:  # reading and writing behind the long prompt in one figure
            r["both"] = turn({"gen": r["filled"], "prompt": r["long_read"][1]}) if r.get("long_read") else r["filled"]
        if again != COLD:
            results.append(r)
        with open(S.STATE + "/tune.json", "w") as f:
            json.dump(results, f, indent=1)
        return r

    def go(label, args=None, env=None, key="gen", margin=1.015, offer=False, reading=False):
        """tries a change of the best config; keeps it if `key` gets better by the margin. offer: only tells, never keeps
        reading: an exact switch, also kept when it reads prompts clearly faster and the answers do not get slower"""
        nonlocal best
        old = best["config"] if best else first
        c = {"args": dict(old["args"], **(args or {})), "set": dict(old["set"], **(env or {})), "extra": old["extra"]}
        c["args"] = {k: v for k, v in c["args"].items() if v is not None and v is not False}
        if any(r["config"] == c and (key in r or "error" in r) for r in results):
            return False
        fill = a.fill if key in ("filled", "both") else 0
        r = measure(label, c, fill)
        if "error" in r:
            tell("failed: %s" % r["error"])
            return False

        def judge(r):
            """(better?, only in reading prompts?)"""
            better = not best or key not in best or r[key] > best[key] * max(margin, noise)
            prompts = bool(best) and reading and not better and r["gen"] >= best["gen"] * 0.99 and r["prompt"] > best["prompt"] * 1.1
            return better or prompts, prompts

        better, prompts = judge(r)
        if better and best and not counting:  # one lucky start is not a gain
            again = measure(label, c, fill, again=1)
            if "error" not in again:
                r = mean(r, again)
                better, prompts = judge(r)
        text = "%6.1f tok/s, prompt %5.0f tok/s" % (r["gen"], r["prompt"]) + (", behind %d tokens %6.1f tok/s" % (a.fill, r["filled"]) if "filled" in r else "") \
            + (", which it read at %.0f" % r["long_read"][1] if r.get("long_read") else "")
        tell("%s%s" % (text, "" if not better else "   (faster, but %s: your choice)" % (offer if isinstance(offer, str) else "changes the answers a little") if offer else "   <- best" + " (reads prompts faster)" * prompts))
        if better and not offer:
            best = r
        return better

    noise = 1.0
    tell("tries   : about %d, each loads the model again; a gain is measured twice. Ctrl-C stops, the same command goes on" % (total or 0))
    if saved and saved.found:
        tell("going on: %d results of the run that was stopped are used again" % saved.found)
    for line in [] if counting else conditions(S.STATE):
        tell("note    : " + line)
    windows = lambda sizes: [n for n in sizes if n < a.ctx and n != (on("--kv-resident") or S.resident(a, gpus, main))]
    if not counting:
        cold = measure("as set up, to fill the file cache", first, 0, again=COLD)  # it reads the model from the disk: not a speed to compare with
        tell("%.1f tok/s, not counted" % cold["gen"] if "gen" in cold else "failed: %s" % cold["error"])
    go("as set up")
    if best and not counting:
        twice = measure("as set up", first, 0, again=1)
        if "error" not in twice:
            noise = 1 + min(abs(best["gen"] - twice["gen"]) / max(best["gen"], twice["gen"]), 0.1)
            best = mean(best, twice)
            tell("noise   : the same setting twice differs by %.1f %%: smaller gains do not count" % (100 * (noise - 1)))
    if not best and a.ctx >= S.LONG:  # the usual window on the card may be what does not fit
        n = 8192 if S.resident(a, gpus, main) > 8192 else 4096
        go("again, %d tokens of the window on the card" % n, {"--kv-resident": n})
    if not best:
        die("it does not start; see %s/tune.log" % S.STATE)
    split = lambda n, pipe=True: {"--split": n, "--pipeline": pipe, "--experts": None}
    if rest and not a.split and not a.quick and not a.helpers.startswith("peer:"):
        go("without the other cards", {"--helpers": "none"})
        go("card %d also computes for prompts" % rest[0], {"--helpers": "peer:%d" % rest[0], "--experts": None})
        if on("--helpers") is None:
            for n in (3000, 2200, 1500):  # fewer experts on the slower card: the CPU computes more of them beside it
                if not go("%d experts on card %d" % (n, rest[0]), {"--experts": n}) and n < 3000:
                    break
        if on("--helpers") is None:
            go("card %d: the first 12 layers" % rest[0], split(12, False))
            if go("the same, both cards at the same time", split(12)) or on("--split"):
                pipe = bool(on("--pipeline"))
                go("card %d: the first 8 layers" % rest[0], split(8, pipe)) or go("card %d: the first 16 layers" % rest[0], split(16, pipe))
                if pipe:
                    go("the draft layer on the main card", env={"STRATA_MTP_STAGE0": "0"})
    if not on("--draft"):
        go("drafts: up to 2 tokens at once", {"--draft": "mtp:2"})
        if not a.quick:
            go("drafts: up to 4 tokens at once", {"--draft": "mtp:4"})
        if not a.quick and glob.glob(S.STATE + "/data/dflash2/*wen4*.pack") and not on("--pipeline"):
            go("drafts: DFlash2", {"--draft": "dflash2"})
    if not a.quick and not str(on("--draft") or "").startswith(("off", "dflash2")):
        if os.path.exists(S.small_draft_dir(base) + "/dense.bin"):
            go("drafts: the smaller draft layer", {"--small-draft": True})
        go("drafts: word table in 4 bits", {"--draft-q4": True})
    if not on("--ram") and not a.quick:  # with 16 GB Strata itself then copies only the most used ones, as many as leave 4 GiB free
        go("the experts copied into RAM (--ram all)", {"--ram": "all"}, margin=1.03, offer="takes up to %d GB of RAM for itself" % S.EXPERTS_GIB)
    name = next(g[1] for g in gpus if g[0] == main)
    gtx16 = S.gtx16(name)
    forks = S.FORK_SWITCHES if a.own and "RTX 30" in name.upper() else []
    switches = [x for x in S.SWITCHES if x[0] in QUICK] if a.quick else S.SWITCHES
    for label, env in switches + (S.GTX16_SWITCHES if gtx16 else []) + forks + (S.OWN_SWITCHES if a.own else []):
        go(label, env=env, margin=1.01, reading=True)
    offers = S.GTX16_OFFERS + (S.OWN_GTX16_OFFERS if a.own else []) if gtx16 else []
    for label, env in [] if long else offers:
        go(label, env=env, key="prompt", margin=1.1, offer=True)
    if long:
        tell("now behind a long prompt")
        c = best["config"]
        r = measure("the best so far", c, a.fill)
        if "error" in r:  # perhaps the window on the card: the tries below change it
            tell("failed: %s" % r["error"])
        else:
            best = r
            tell("%6.1f tok/s, behind %d tokens %6.1f tok/s" % (r["gen"], a.fill, r["filled"]) + (", which it read at %.0f" % r["long_read"][1] if r.get("long_read") else ""))
            for label, env in S.LONG_SWITCHES:
                go(label, env=env, key="filled", margin=1.01)
            if small:  # the long prompt has more than two pieces, so it shows which way reads faster here (issue #48); reading and writing count together
                label, env = S.other_reading(name)
                go(label, env=env, key="both")
            for label, env in offers:
                go(label, env=env, key="filled", margin=1.01, offer=True)
            if rest and on("--helpers") is None and not on("--split") and str(on("--draft") or "mtp").startswith("mtp"):
                go("card %d: the first 12 layers" % rest[0], split(12), key="filled")  # it then also keeps the window of these layers
        # less of the window on the card is more room for experts. It changes reading as much as writing (issue #31), so both count
        for n in windows((16384, 8192, 4096) if small else (16384, 65536, 131072)):
            go("%d tokens of the window on the card" % n, {"--kv-resident": n}, key="both")
        if a.kv == "int8":
            go("the window in 4 bits (--kv q4_0)", {"--kv": "q4_0"}, key="filled", margin=1.03, offer=True)
        if "filled" not in best:
            tell("warning : nothing ran behind the long prompt; see %s/tune.log" % S.STATE)
    if counting:
        return count + 1  # and the first start
    saved.write(done=True)
    path = write_start(best["config"], "%.1f tok/s" % best["gen"])
    start = next(r for r in results if "gen" in r)
    if best.get("long_read"):
        best["read"] = best["long_read"][1]
    tell("best    : %.1f tok/s (as set up: %.1f)\n%s\nstart it: %s\nthen    : bin/bun-engine strata check" % (best["gen"], start["gen"], reached(best), path))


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
    if not os.path.exists(S.STATE + "/start-tuned.sh"):
        die("no start-tuned.sh yet: bin/bun-engine strata tune")
    tuned = tuned_options()
    a, c = start_config(joined(tuned, argv))
    ours = {k for _, env in S.SWITCHES + S.LONG_SWITCHES + S.GTX16_SWITCHES + S.GTX16_OFFERS + S.OWN_GTX16_OFFERS + S.FORK_SWITCHES + S.OWN_SWITCHES for k in env} | {k for _, env, _ in S.PROMPT_GTX16 for k in env}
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
        r = run_once(LAUNCH + command(conf, port), dict(os.environ), S.STATE + "/check.log", port, 0)
        T.measure = old
        if "error" in r:
            die("%s: %s (see %s/check.log)" % (label, r["error"], S.STATE))
        got.append(texts["out"])
        say("%-18s %s" % (label, "answers kept" if len(got) == 1 else "%d of %d answers are the same" % (sum(x == y for x, y in zip(got[0], got[-1])), len(TEXTS))))
    if got[0] != got[1]:
        say("result  : cannot tell, this PC does not repeat its answers even without the switches")
    elif got[0] == got[2]:
        say("result  : same answers, the switches only save time")
    else:
        say("result  : DIFFERENT answers. Leave the switches out one by one (--set NAME=... in runs/strata/start-tuned.sh) and check again")
        raise SystemExit(1)

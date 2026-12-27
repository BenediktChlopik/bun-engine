"""scripts/strata.py tune and check: find the fastest settings of Strata on this PC, and see that they leave the answers unchanged"""
import glob
import json
import os
import re
import shlex
import urllib.request

import strata as S
from bench_tps import ask, lines
from strata import die, say
from tune import free_port, run_once

LAUNCH = shlex.split(os.environ.get("STRATA_LAUNCH", "")) or [S.ROOT + "/bin/bun-engine", "strata", "run"]  # the tests replace it
SMALL_CARD = 8192  # MiB: an RTX 2060 or GTX 1660 has 6144
KEEP = ("QUANT_NAME", "Q4_MODELS", "Q4_HOST", "STRATA_DIR", "THREADS")


# ---- tune

def command(c, port=None):
    """run options of one try"""
    cmd = []
    for k, v in c["args"].items():
        cmd += [] if v in (None, False) else [k] if v is True else [k, str(v)]
    for k, v in c["set"].items():
        cmd += ["--set", "%s=%s" % (k, v)]
    return cmd + (["--port", str(port)] if port else []) + (["--"] + c["extra"] if c["extra"] else [])


def start_config(argv):
    """the run options of the command line as {args, set, extra}"""
    a = S.parse(argv)
    given, defaults = vars(a), vars(S.options().parse_args([]))
    args = {"--" + k.replace("_", "-"): v for k, v in given.items() if k not in ("set", "extra", "tokens", "fill", "port", "dry_run", "dflash2", "prompt", "goal") and v != defaults[k]}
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
    gtx16 = S.gtx16(next(g[1] for g in gpus if g[0] == main))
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

    def measure(label, c):
        port = free_port()
        r = dict(run_once(LAUNCH + command(c, port), dict(os.environ), S.STATE + "/tune.log", port, min(a.tokens, 128), then=read), label=label, config=c)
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
            return say("%-40s failed: %s" % (label, r["error"]))
        faster = not best or r["read"] > best["read"] * 1.02
        slow = bool(best) and r["gen"] < best["gen"] * 0.97
        say("%-40s reads %5.0f tok/s, writes %5.1f%s" % (label, r["read"], r["gen"], "   (not kept: writes slower)" if faster and slow else "   <- best" if faster else ""))
        if faster and not slow:
            best = r

    def where(c):
        """the parts of the prompt's time, measured in a run of its own: the timer costs a little"""
        r = measure("where the time goes", dict(c, set=dict(c["set"], STRATA_PREFILL_TIMING="1")))
        parts = phases(logs()) if "error" not in r else []
        if parts:
            total = sum(ms for ms, _ in parts)
            say("  time on the card, ms per 1000 tokens (%.0f in all): %s" % (total, ", ".join("%s %.0f" % (name, ms) for ms, name in parts[:8])))
        return parts

    say("goal    : %.0f tok/s for unseen prompts of about %d tokens. Every try loads the model again: up to %d minutes" % (a.goal, a.fill, 60 if gtx16 else 25))
    if known:
        say("from    : the settings of start-tuned.sh")
    if gtx16 and not own:
        say("note    : no engine of \"bin/bun-engine strata build\" yet, so the tries that need it are left out")
    go("as set up")
    if not best:
        die("it does not start; see %s/tune.log" % S.STATE)
    start = best
    where(best["config"])
    if own:
        go("the engine of \"strata build\"", {"--own": True})
    for label, env, needs_own in S.PROMPT_GTX16 if gtx16 else []:
        if not needs_own or best["config"]["args"].get("--own"):
            go(label, env=env)
    for n in S.PROMPT_CHUNKS:
        if n < a.ctx:
            go("%d tokens at once" % n, {"--prefill": str(n)})
    go("small-card way of reading off", env={"STRATA_PF_SMALL": "0"})
    if a.ctx >= S.LONG and a.kv_resident > 8192:
        go("8192 tokens of the window on the card", {"--kv-resident": 8192})
    if best is not start:
        where(best["config"])
    done = best["read"] >= a.goal
    path = write_start(best["config"], "reads %.0f tok/s, writes %.1f" % (best["read"], best["gen"]))
    say("best    : reads %.0f tok/s (as set up: %.0f), writes %.1f (%.1f)\n%s\nstart it: %s\nall     : %s/tune-prompt.json"
        % (best["read"], start["read"], best["gen"], start["gen"], "goal    : reached" if done else
           "goal    : NOT reached, %.0f tok/s are missing. The slowest parts above say what to work on next" % (a.goal - best["read"]), path, S.STATE))


def tune(argv):
    if "--prompt" in argv:
        return tune_prompt(argv)
    a, first = start_config(argv)
    gpus = S.cards()
    if not gpus:
        die("nvidia-smi finds no card")
    base = S.base_config(a.label)
    main, rest, _ = S.helpers(a, gpus)
    long = a.ctx >= S.LONG and a.fill
    a.fill = min(a.fill, max(a.ctx - 8192, 0))  # the long prompt must fit the window beside the answers
    results, best = [], None
    small = next((g[2] for g in gpus if g[0] == main), 0) <= SMALL_CARD

    def measure(label, c, fill, tokens=None):
        port = free_port()
        r = dict(run_once(LAUNCH + command(c, port), dict(os.environ), S.STATE + "/tune.log", port, tokens or a.tokens, fill), label=label, config=c)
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
        c["args"] = {k: v for k, v in c["args"].items() if v not in (None, False)}
        if any(r["config"] == c and (key in r or "error" in r) for r in results):
            return False
        r = measure(label, c, a.fill if key == "filled" else 0)
        if "error" in r:
            say("%-40s failed: %s" % (label, r["error"]))
            return False
        better = not best or key not in best or r[key] > best[key] * margin
        prompts = reading and not better and r["gen"] >= best["gen"] * 0.99 and r["prompt"] > best["prompt"] * 1.1
        better = better or prompts
        text = "%6.1f tok/s, prompt %5.0f tok/s" % (r["gen"], r["prompt"]) + (", behind %d tokens %6.1f tok/s" % (a.fill, r["filled"]) if "filled" in r else "")
        say("%-40s %s%s" % (label, text, "" if not better else "   (faster, but %s: your choice)" % (offer if isinstance(offer, str) else "changes the answers a little") if offer else "   <- best" + " (reads prompts faster)" * prompts))
        if better and not offer:
            best = r
        return better

    say("every try loads the model again: about %d minutes in all" % ((70 if small else 60) if long else 40))
    go("as set up")
    if not best and a.ctx >= S.LONG:  # on a 6 GB card the usual window on the card may be what does not fit
        go("again, 8192 tokens of the window on the card", {"--kv-resident": 8192})
    if not best:
        die("it does not start; see %s/tune.log" % S.STATE)
    on = lambda k: best["config"]["args"].get(k)
    split = lambda n, pipe=True: {"--split": n, "--pipeline": pipe, "--experts": None}
    if rest and not a.split and not a.helpers.startswith("peer:"):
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
        go("drafts: up to 4 tokens at once", {"--draft": "mtp:4"})
        if glob.glob(S.STATE + "/data/dflash2/*wen4*.pack") and not on("--pipeline"):
            go("drafts: DFlash2", {"--draft": "dflash2"})
    if not str(on("--draft") or "").startswith(("off", "dflash2")):
        if os.path.exists(S.small_draft_dir(base) + "/dense.bin"):
            go("drafts: the smaller draft layer", {"--small-draft": True})
        go("drafts: word table in 4 bits", {"--draft-q4": True})
    if not on("--ram"):  # with 16 GB Strata itself then copies only the most used ones, as many as leave 4 GiB free
        go("the experts copied into RAM (--ram all)", {"--ram": "all"}, margin=1.03, offer="takes up to %d GB of RAM for itself" % S.EXPERTS_GIB)
    name = next(g[1] for g in gpus if g[0] == main)
    gtx16 = S.gtx16(name)
    forks = S.FORK_SWITCHES if a.own and "RTX 30" in name.upper() else []
    for label, env in S.SWITCHES + (S.GTX16_SWITCHES if gtx16 else []) + forks + (S.OWN_SWITCHES if a.own else []):
        go(label, env=env, margin=1.01, reading=True)
    offers = S.GTX16_OFFERS + (S.OWN_GTX16_OFFERS if a.own else []) if gtx16 else []
    for label, env in [] if long else offers:
        go(label, env=env, key="prompt", margin=1.1, offer=True)
    if long:
        say("now behind a long prompt")
        c = best["config"]
        r = measure("the best so far", c, a.fill)
        if "error" in r:  # perhaps the window on the card: the tries below change it
            say("%-40s failed: %s" % (r["label"], r["error"]))
        else:
            best = r
            say("%-40s %6.1f tok/s, behind %d tokens %6.1f tok/s" % (r["label"], r["gen"], a.fill, r["filled"]))
            for label, env in S.LONG_SWITCHES:
                go(label, env=env, key="filled", margin=1.01)
            for label, env in offers:
                go(label, env=env, key="filled", margin=1.01, offer=True)
            if rest and on("--helpers") is None and not on("--split") and str(on("--draft") or "mtp").startswith("mtp"):
                go("card %d: the first 12 layers" % rest[0], split(12), key="filled")  # it then also keeps the window of these layers
        # a small card gains room for experts with less of the window on it: Strata's own setup keeps 8192 there
        for n in ((16384, 8192, 4096) if small else (16384,)) + (65536, 131072):
            if n < a.ctx:
                go("%d tokens of the window on the card" % n, {"--kv-resident": n}, key="filled")
        if a.kv == "int8":
            go("the window in 4 bits (--kv q4_0)", {"--kv": "q4_0"}, key="filled", margin=1.03, offer=True)
        if "filled" not in best:
            say("warning : nothing ran behind the long prompt; see %s/tune.log" % S.STATE)
    path = write_start(best["config"], "%.1f tok/s" % best["gen"])
    start = next(r for r in results if "gen" in r)
    say("best    : %.1f tok/s (as set up: %.1f)\nstart it: %s\nthen    : bin/bun-engine strata check" % (best["gen"], start["gen"], path))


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

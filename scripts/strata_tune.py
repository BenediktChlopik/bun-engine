"""scripts/strata.py tune and check: find the fastest settings of Strata on this PC, and see that they leave the answers unchanged"""
import glob
import json
import os
import shlex
import urllib.request

import strata as S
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
    args = {"--" + k.replace("_", "-"): v for k, v in given.items() if k not in ("set", "extra", "tokens", "fill", "port", "dry_run", "dflash2") and v != defaults[k]}
    return a, {"args": args, "set": dict(x.split("=", 1) for x in a.set), "extra": a.extra}


def tune(argv):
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
    path = S.STATE + "/start-tuned.sh"
    with open(path, "w") as f:
        f.write("#!/usr/bin/env bash\n# written by bin/bun-engine strata tune: %.1f tok/s\n%s exec %s \"$@\"\n"
                % (best["gen"], " ".join("%s=%s" % (k, shlex.quote(os.environ[k])) for k in KEEP if k in os.environ), " ".join(map(shlex.quote, LAUNCH + command(best["config"])))))
    os.chmod(path, 0o755)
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
    try:
        line = open(S.STATE + "/start-tuned.sh").read().splitlines()[2]
    except (OSError, IndexError):
        die("no start-tuned.sh yet: bin/bun-engine strata tune")
    words = shlex.split(line)[:-1]  # without "$@"
    tuned = words[words.index("run") + 1:]
    a, c = start_config(tuned + argv)
    ours = {k for _, env in S.SWITCHES + S.LONG_SWITCHES + S.GTX16_SWITCHES + S.GTX16_OFFERS + S.OWN_GTX16_OFFERS + S.FORK_SWITCHES + S.OWN_SWITCHES for k in env}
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

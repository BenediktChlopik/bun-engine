#!/usr/bin/env python3
"""bin/bun-engine switchbench [--list] [--only NAME,NAME] [--runs 3] [--ctx N] [--fresh] [-- options of "rusting run"]

Is a switch that was built and never measured faster on this PC? For each one: the server without it and with it, --runs times each in turn, the same
questions and the same long prompt. The verdict is "faster" only where every run with the switch beat every run without it, by 2 % or more in the middle;
else "no gain". Without means: the settings of "rusting tune" if it has run (the switch taken out of them), else as "rusting run" starts by itself.
A run during which swap was in use does not count: no verdict then, only what it would have been.

--list    the switches, the patch of each and what this PC lacks for it; starts nothing
--only    these, measured again also if there is a result
--fresh   all from the start. Otherwise the same command goes on where it was stopped
--runs N  of each side (3; at least 2)
--share   for "cardtest": a switch of night_switches.py takes the runs without from another one of this night whose side without is the same

About half an hour a switch (a guess), every one loads the model 7 times. Stop your servers first; close what else uses the card or much RAM.
The report is runs/switch-bench/REPORT.md. Nothing is downloaded or built, no default and no tuning file is written. The night shift runs the same
through "cardtest" (AB-..., and by itself NEW-... for the switches of night_switches.py). The measuring itself is that of "measure". Never run on a card.

The switches of night_switches.py also get a long question, and their answers have to be the same where their entry says so: exit 1 if not."""
import argparse
import glob
import json
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cardtest  # noqa: E402  what a PC lacks for a test
import fieldtest  # noqa: E402  which servers run, the commit, masking
import measure  # noqa: E402  starting, measuring, stopping (it also puts the folders of scripts/ on the import path)
import night_switches  # noqa: E402  the switches that the night measures by itself
from bench_tps import lines  # noqa: E402

ROOT = measure.ROOT
OUT = os.environ.get("MEASURE_DIR") or ROOT + "/runs/switch-bench"  # cardtest sets MEASURE_DIR
FILL, LONG_FILL, LLAMA_FILL, CTX, CLUSTER_CTX = 22500, 90000, 32000, 262144, 65536
# beside measure's short questions, for the switches of the night: a prompt that is read in pieces, the same text at every start
LONG_QUESTION = "Log of today.\n" + lines(600) + "Which station reports in line 431, and with how much wind? Then sum up lines 0 to 4."
GAIN = 0.02  # a smaller difference of the middle values is none, whatever the runs say
SWAP_USED, SWAP_GREW, SWAPPED_IN = 0.5, 0.25, 0.1  # GiB: in use before a start; more at the worst moment; brought back while it ran
METRICS = (("gen", "writes", "%.1f"), ("filled", "writes behind the long prompt", "%.1f"), ("read", "reads the long prompt", "%.0f"))


def row(name, patch, what, on=(), kind="rusting", needs="rusting model", both=(), drop=(), env=None, extra=(), changes=False, fill=FILL):
    """on: words added with the switch; both: words of both sides; drop: options of the tuned settings that go on the side with it; env: variables and
    extra: engine options of that side alone"""
    return {"name": name, "patch": patch, "what": what, "on": list(on), "kind": kind, "needs": needs.split(), "both": list(both), "drop": list(drop),
            "env": env or {}, "extra": list(extra), "changes": changes, "fill": fill}


def engine(name, patch, what, variable, value="1", **more):
    """a switch of the engine that is set by its variable"""
    return row(name, patch, what, ("--set", "%s=%s" % (variable, value)), **more)


RTX20 = "rtx20 rusting model"
MTP3 = ("--mtp", "3", "--set", "STRATA_MTP_ADAPT=0")  # both sides draft the same, so that only the switch differs
SWITCHES = (
    row("specfit", "01", "SpecFit: as many drafts as pay off", ("--specfit",), drop=("--mtp", "--draft-min-p")),
    row("bridge", "01", "DraftBridge: longer drafts from the text", ("--bridge",)),
    row("lookup", "-", "drafts from the text of the folder docs/ (AgSpec)", ("--lookup", ROOT + "/docs")),
    engine("cache-draft", "08", "drafts by the experts on the card alone", "STRATA_CACHE_DRAFT", "2"),
    engine("draft-cut", "81", "HybridSpec's question: drafts that miss experts not checked", "STRATA_DRAFT_CUT", "0.5", both=MTP3, drop=("--mtp", "--specfit", "--draft-min-p")),
    engine("draft-preload", "83", "H-OPT: 4 drafts more than checked, their experts loaded ahead", "STRATA_DRAFT_PRELOAD", "4", both=MTP3, drop=("--mtp", "--specfit", "--draft-min-p")),
    engine("tiering", "05", "Expert Tiering: experts in RAM computed while others load", "STRATA_EXPERT_TIERING"),
    engine("block-cache", "09", "85 MB of the window in RAM kept on the card", "STRATA_KV_BLOCK_CACHE", "85"),
    engine("lend", "03", "experts use the prompt buffer between prompts (pieces of 1,024)", "STRATA_LEND_PREFILL", both=("--chunk", "1024")),
    engine("ssd-reader", "04", "an SSD reader outside the pinned threads", "STRATA_CPU_PREFETCH"),
    engine("ple", "11", "all rows of the n-gram table at once", "STRATA_PLE_WILLNEED"),
    engine("swap-defer", "11", "experts change places beside the next token", "STRATA_SWAP_DEFER"),
    engine("short-cpu", "23", "Ostinato: short messages with the experts on the CPU", "STRATA_SHORT_CPU", "128"),
    engine("layered", "20", "Layered Prefill: 8,192 tokens layer by layer", "STRATA_PF_WAVE", "8192"),
    engine("index-fuse", "63", "the window search prepared in one launch (a long window)", "STRATA_QSA_INDEX_FUSE", fill=LONG_FILL),
    engine("coprune", "07", "LuckySpec: weak experts left out in a check", "STRATA_COPRUNE", changes=True),
    engine("route-near", "08", "CECAR, PSR: experts on the card preferred", "STRATA_ROUTE_NEAR", "1.5", changes=True),
    row("loops2", "27", "the middle layers twice (slower by design: how much)", ("--loops", "2"), needs="rusting model path:models/loops", changes=True),
    engine("qsa-tc", "32", "the window search on the tensor cores", "STRATA_QSA_TC", needs=RTX20),
    engine("gemm-fma", "-", "prompts in integers without tensor cores", "STRATA_GEMM_FMA", needs=RTX20),
    row("strata-gemm-fma", "-", "Strata: STRATA_GEMM_FMA", kind="strata", needs="rtx20 strata model", env={"STRATA_GEMM_FMA": "1"}),
    row("strata-cpu-share", "-", "Strata: more prompt experts on the CPU", kind="strata", needs="rtx20 strata model",
        env={"STRATA_PREFILL_CPU_SHARE_MAX": "6144", "STRATA_PREFILL_CPU_SHARE_NT": "32"}),
    row("strata-kernels", "01-03", "Strata: our build (RTX 30 kernels) against the shipped one", ("--own",), kind="strata", needs="strata strata-own model"),
    row("llama-batch", "-", "llama.cpp with -b 4096 -ub 4096", kind="llama", needs="llama model", extra=("--", "-b", "4096", "-ub", "4096"), fill=LLAMA_FILL),
    row("draft-alpha", "05 (llama.cpp)", "LibraSpec: Muse drafts while sure", ("--draft-alpha", "2.2"), kind="muse", needs="llama", fill=0),
)


def night_row(entry):
    """a row out of an entry of night_switches.py"""
    patch = re.search(r"patch ([\d-]+)", entry["source"])
    got = row(entry["name"], patch[1] if patch else "-", entry["what"], night_switches.words(entry), kind="cluster" if night_switches.over_pcs(entry) else "rusting",
              needs=night_switches.needs(entry), both=entry["both"], changes=entry["answers"] == "changes")
    return dict(got, night=entry)


SWITCHES += tuple(map(night_row, night_switches.SWITCHES))
BY_NAME = {s["name"]: s for s in SWITCHES}
# built, but nothing that two runs of this kind could tell
NOT_HERE = ("patches 19, 21, 22, 24, 33 (several chats at once): \"rusting tune\" measures them with --users by itself",
            "patches 37, 65 (chats on the SSD) and 17 (pool talk): no speed of writing or reading; \"featuretest --only shelf,talk\" tries them",
            "patch 43 (loop guard): what counts is false alarms; they are in the log (\"logs --day\")",
            "llama.cpp patch 03 and \"llama build --rtx20\": a build, no switch; --moe-cache-mib is set by the planner")


def without(words, flags):
    """words without these options and their values; "--set NAME=..." goes by NAME"""
    out, i = [], 0
    while i < len(words):
        value = i + 1 < len(words) and not words[i + 1].startswith("--")
        if words[i] == "--set" and value and words[i + 1].split("=")[0] in flags:
            i += 2
        elif words[i] in flags:
            i += 2 if value else 1
        else:
            out.append(words[i])
            i += 1
    return out


def own_flags(words):
    """what of `words` would stand twice beside them: option names, and NAME for --set"""
    return [words[i + 1].split("=")[0] if w == "--set" else w for i, w in enumerate(words) if w.startswith("--")]


def card_of(switch, found, extra):
    """an RTX 20's switch beside another card: the words that take the RTX 20, unless "--" named a card"""
    if "rtx20" not in switch["needs"] or len(found) < 2 or {"--main", "--cards"} & set(extra):
        return []
    n = next((i for i, (name, _) in enumerate(found) if re.search(r"RTX 20[678]0", name)), None)
    return [] if n is None else ["--main", str(n)] + (["--helpers", "none"] if switch["kind"] == "strata" else [])


def sides(switch, ctx, tuned, extra=(), card=()):
    """((what of measure, words, variables, engine options) without the switch, the same with it). tuned: the options of "rusting tune"; extra: the words
    behind "--" of switchbench, for rusting only; card: those of card_of()"""
    kind = switch["kind"]
    if kind == "cluster":  # each PC takes its own tuned settings; the switch goes behind "--" to the PCs' "rusting run"
        pcs = cardtest.cluster_pcs(int(switch["night"]["where"][0]))[0] or ["PC"]
        base = ["cluster", "--rusting", pcs[0], *(w for pc in pcs[1:] for w in ("--helper", pc)), "--users", "1", "--ctx", str(CLUSTER_CTX)]
        both = switch["both"]  # words of "rusting run": they go behind "--" too
        return ("cluster", base, {}, ["--", *both] if both else []), ("cluster", base, {}, ["--", *both, *switch["on"]])
    if kind == "rusting":
        extra = list(card) + list(extra)
        base = without(tuned, own_flags(switch["on"] + switch["both"]) + ["--ctx"]) + ["--ctx", str(ctx)] + switch["both"]
        return ("rusting", base, {}, extra), ("rusting", without(base, switch["drop"]) + switch["on"], switch["env"], extra)
    if kind == "muse":
        base = ["muse", "--fast", "--ctx", "16384"]
        return ("muse", base, {}, []), ("muse", base + switch["on"], {}, [])
    words = measure.engine_choice.ENGINES["qwen"]["llama.cpp"][1] if kind == "llama" else []
    return ("qwen", words, {}, list(card)), ("qwen", words + switch["on"], switch["env"], list(card) + switch["extra"])


def files_of(switch):
    if switch["kind"] == "muse":
        return [measure.FAST, measure.DRAFT]
    return []


def lacks(switch, found):
    """why this PC cannot measure it, or None"""
    why = cardtest.missing({"needs": switch["needs"]}, found, None)
    if why:
        return why
    if any(not os.path.isfile(f) for f in files_of(switch)):
        return "not there: the files of \"download muse-fast\""
    if switch["name"] == "strata-kernels":
        try:
            with open(measure.TUNED + "/start-tuned.sh") as f:
                if "--own" in f.read():
                    return "\"strata tune\" has taken our own build already, which both sides would start"
        except OSError:
            pass
    return None


def one_run(switch, side, label, ask):
    """one start, measured: what "measure" gives"""
    what, words, env, extra = side
    night = switch.get("night")
    r = measure.measure(what, ("%s %s" % (switch["name"], label), list(words), dict(env), switch["fill"], {}, 0), list(extra), ask, [LONG_QUESTION] if night else [])
    if night:
        try:
            with open(os.path.join(ROOT, r["log"]), errors="replace") as f:
                text = f.read().splitlines()
        except OSError:
            text = []
        if night["log"]:
            r["kept"] = [x.strip()[:300] for x in text if night["log"] in x][-5:]
        if gone := next((x.strip() for x in text if x.startswith(("warning : without ", "game    : "))), None):
            return {"error": "a PC was left out: " + gone[:200], "away": True}
    return r


def figures(r):
    """what of a run is compared, and whether the swap was in use"""
    before = r.get("before", (0, 0))[1]
    grew = r.get("swap", before) - before
    got = {"gen": r.get("gen"), "filled": r.get("filled"), "read": r["long_read"][1] if r.get("long_read") else None,
           "swapped": before > SWAP_USED or grew > SWAP_GREW or r.get("swapped", 0) > SWAPPED_IN, "swap_before": round(before, 2),
           "answers": [a["whole"] for a in r.get("answers", [])]}
    return dict(got, **{k: r[k] for k in ("command", "kept") if r.get(k)})


def judge(a, b):
    """("faster" | "slower" | "same", middle of b against middle of a in percent); a, b: the values without and with; None with less than 2 of each"""
    if len(a) < 2 or len(b) < 2:
        return None
    change = statistics.median(b) / statistics.median(a) - 1
    if min(b) > max(a) and change >= GAIN:
        return "faster", 100 * change
    if max(b) < min(a) and change <= -GAIN:
        return "slower", 100 * change
    return "same", 100 * change


def verdict(runs, changes, answers=True):
    """one line out of {"without": [figures], "with": [figures]}; it begins with "faster", "no gain" or "no verdict". answers False: nothing about them"""
    got = {}
    for key, label, _ in METRICS:
        values = [[x[key] for x in runs[side] if x.get(key)] for side in ("without", "with")]
        result = judge(*values)
        if result:
            got.setdefault(result[0], []).append("%s %+.0f %%" % (label, result[1]))
    if not got:
        return "no verdict: not enough runs with figures"
    if "faster" in got and "slower" in got:
        text = "no gain: faster (%s), but slower (%s)" % (", ".join(got["faster"]), ", ".join(got["slower"]))
    elif "faster" in got:
        text = "faster: " + ", ".join(got["faster"])
    elif "slower" in got:
        text = "no gain, slower: " + ", ".join(got["slower"])
    else:
        text = "no gain (within the spread of the runs)"
    swapped = sum(x["swapped"] for side in runs.values() for x in side)
    if swapped:
        return "no verdict, swap was in use in %d of %d runs; empty it and measure again (it would have been %s)" % (swapped, sum(map(len, runs.values())), text)
    first = [runs[side][0].get("answers") or [] for side in ("without", "with")]
    if not answers:
        return text
    if changes:
        return text + "; answers can differ: check them with \"bin/bun-engine quality\""
    if differ := sum(x != y for x, y in zip(*first)):
        return text + "; %d of %d answers differ from those without: look at them" % (differ, len(first[0]))
    return text


def alike(a, b):
    """two lists of answers, every request answered, word for word the same"""
    return bool(a) and None not in a and a == b


def held_still(side):
    """a side as "rusting check" starts it, so that two starts round alike: no CPU share of a prompt, the experts held in place. With several PCs: as it is"""
    what, words, env, extra = side
    if what != "rusting":
        return side
    flags = ["--no-prefill-cpu", "--prefill-cpu", "STRATA_FIXED_EXPERTS", "STRATA_EXPERT_MB"]
    cut = extra.index("--") if "--" in extra else len(extra)
    return what, without(words, flags) + ["--no-prefill-cpu", "--set", "STRATA_FIXED_EXPERTS=1", "--set", "STRATA_EXPERT_MB=512"], env, without(extra[:cut], flags) + extra[cut:]


def answers_of(switch, both, runs, run, say):
    """("same" | "differ" | "unknown" | "told", the words for it). The speed runs answered already; only where they differ, three more starts tell
    the switch from a PC that does not repeat its own answers"""
    entry = switch["night"]
    off, on = (runs[side][0]["answers"] for side in ("without", "with"))
    if alike(off, on):
        return "same", "answers: the same (%d of %d)" % (len(on), len(off))
    count = "%d of %d" % (sum(x != y for x, y in zip(off, on)), len(off))
    if entry["answers"] != "same":
        return "told", "answers: %s differ (%s)" % (count, "changed by design: bin/bun-engine quality" if switch["changes"] else "allowed with this switch")
    say("  %s: %s answers differ; three more starts to tell why" % (switch["name"], count))
    base, with_ = both if entry["cpu"] else map(held_still, both)
    got = []
    for label, side in (("check without", base), ("check without again", base), ("check with", with_)):
        r = run(switch, side, label, True)
        if "error" in r:
            if label == "check with" and not r.get("away"):
                return "differ", "answers: none with the switch: %s" % r["error"]
            return "unknown", "answers: not compared, %s" % r["error"]
        got.append(figures(r)["answers"])
    if not alike(got[0], got[1]):
        return "unknown", "answers: cannot tell, this PC does not repeat its answers even without the switch"
    if alike(got[0], got[2]):
        return "same", "answers: the same with the experts held still (%s differed while measuring)" % count
    return "differ", "answers: DIFFERENT, %d of %d" % (sum(x != y for x, y in zip(got[0], got[2])), len(got[0]))


def compare(switch, both, n, run=one_run, say=measure.say, base=None):
    """{"runs": {"without": [...], "with": [...]}, "verdict"} of one switch: one start that does not count, then n of each side in turn, who goes first
    changing every time. "error": the side without does not start. base: {"of", "runs"} of the same side without, measured for another switch"""
    night = switch.get("night")
    say("  %s: a first start that does not count (it fills the file cache)" % switch["name"])
    r = run(switch, both[0], "warm", False)
    if "error" in r:
        return {"error": True, "runs": {}, "away": r.get("away"), "verdict": "no verdict: it does not start even without the switch: %s" % r["error"]}
    runs = {"without": list(base["runs"]) if base else [], "with": []}
    for i in range(n):
        for which in (("with",) if base else ("without", "with") if i % 2 == 0 else ("with", "without")):
            r = run(switch, both[which == "with"], "%s %d" % (which, i + 1), i == 0)
            if "error" in r:  # a switch of the night that does not run is a fault to see, one that was only tried out is not
                return {"error": which == "without" or bool(night), "runs": runs, "away": r.get("away"), "verdict": "no verdict: %s the switch it does not run: %s" % (which, r["error"])}
            f = figures(r)
            runs[which].append(f)
            say("  %s: %-7s %d: writes %.1f%s%s" % (switch["name"], which, i + 1, f["gen"], ", reads %.0f" % f["read"] if f["read"] else "",
                                                   "   SWAP IN USE" if f["swapped"] else ""))
    if not night:
        return {"runs": runs, "verdict": verdict(runs, switch["changes"])}
    state, words = answers_of(switch, both, runs, run, say)
    seen = [x for r in runs["with"] for x in r.get("kept", [])]
    logged = bool(seen) or not night["log"]
    if night["log"]:
        words += "; log: %s" % (seen[-1] if seen else "no line with \"%s\"" % night["log"])
    if base:
        words += "; without: the runs of %s" % base["of"]
    return {"runs": runs, "answers": state, "logged": logged, "error": state == "differ", "verdict": "%s; %s" % (verdict(runs, switch["changes"], False), words)}


def read(name):
    try:
        with open("%s/%s.json" % (OUT, name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def kept(name, stamp):
    """the result of an earlier run that still counts: same commit and options, and a verdict of faster or no gain"""
    old = read(name)
    return old if old and old.get("stamp") == stamp and old.get("verdict", "").startswith(("faster", "no gain")) else None


def measured_for(switch, ctx, runs, extra, found):
    """what a result of the night holds for: the built engine, the cards, the model, the switch, the options, the tuned settings and STRATA_ variables.
    Not the commit: an update that changed none of these does not measure it again"""
    import binaries
    import rusting_files
    built = binaries.sha(rusting_files.BIN) if os.path.isfile(rusting_files.BIN) else None
    model = rusting_files.model()
    pcs = (cardtest.read(cardtest.POOLS) or {}).get("pcs") if switch["kind"] == "cluster" else None  # as set up; they are not asked here
    return json.loads(json.dumps([
        built, [list(x) for x in found], model, os.path.getsize(model) if os.path.isfile(model) else 0, switch["night"], ctx, runs,
        list(extra) if switch["kind"] == "rusting" else [], measure.rusting_tuned(), pcs,
        sorted("%s=%s" % (k, v) for k, v in os.environ.items() if k.startswith("STRATA_") and not k.endswith("_DIR") and k != "STRATA_RPC_TIMES")]))


def window(asked=None):
    return asked or measure.rusting_window() or CTX


def held(folder, name, options):
    """("measured", reason) for "cardtest" if a result under its folder still holds, else None: then it is measured again. The PCs of a cluster are not
    asked: what was measured over them counts while they, and engine, card and settings here, are the same"""
    switch = BY_NAME.get(name)
    if not switch:
        return None
    extra = options[options.index("--") + 1:] if "--" in options else []
    now = measured_for(switch, window(), night_switches.RUNS, extra, cardtest.cards())
    for file in glob.glob(glob.escape(folder) + "/*/%s.json" % name):
        try:
            with open(file) as f:
                old = json.load(f)
        except (OSError, ValueError):
            continue
        if old.get("for") == now and old.get("logged") and old.get("answers") in ("same", "told") and old.get("verdict", "").startswith(("faster", "no gain")):
            return "measured", "not measured again, same engine, card, model and settings. %s: %s" % (name, old["verdict"])
    return None


def shared(switch, both, ctx, runs, extra, found):
    """(key, the kept runs of this side without a switch from this night, or None): many switches are compared with the very same"""
    key = json.dumps([measured_for(dict(switch, night=None), ctx, runs, extra, found), both[0]])
    old = (cardtest.read(cardtest.OUT + "/base.json") or {}).get(key)
    return key, old if old and old["night"] == cardtest.night() else None


def share(key, name, got):
    """keeps the runs without for the other switches, unless swap was in use"""
    if len(got) < 2 or any(x["swapped"] for x in got):
        return
    os.makedirs(cardtest.OUT, exist_ok=True)
    old = {k: v for k, v in (cardtest.read(cardtest.OUT + "/base.json") or {}).items() if v["night"] == cardtest.night()}
    old[key] = {"night": cardtest.night(), "of": name, "runs": got}
    with open(cardtest.OUT + "/base.json", "w") as f:
        json.dump(old, f)


def measured(switch, both, a, ctx, extra, found, run):
    """compare(); with --share a switch of the night takes the runs without from an earlier one of the same side without"""
    if not (a.share and switch.get("night")):
        return compare(switch, both, a.runs, run)
    key, base = shared(switch, both, ctx, a.runs, extra, found)
    result = compare(switch, both, a.runs, run, base=base)
    if not base and not result.get("error") and not result.get("away"):
        share(key, switch["name"], result["runs"]["without"])
    return result


def history(switch, result, stamp):
    """one line for every measurement of the night, which no later one overwrites: runs/cardtest/switches.jsonl"""
    os.makedirs(cardtest.OUT, exist_ok=True)
    line = {"time": time.strftime("%Y-%m-%d %H:%M"), "commit": stamp["commit"], "switch": switch["name"], "sets": switch["night"]["sets"],
            "source": switch["night"]["source"], "answers": result.get("answers"), "verdict": result["verdict"], "for": result.get("for"),
            "runs": {side: [{k: x.get(k) for k in ("gen", "filled", "read", "swapped", "kept") if x.get(k) is not None} for x in got] for side, got in result["runs"].items()}}
    with open(cardtest.OUT + "/switches.jsonl", "a") as f:
        f.write(fieldtest.mask(json.dumps(line)) + "\n")


def middle(runs, side, key, form):
    values = [x[key] for x in runs.get(side, []) if x.get(key)]
    return form % statistics.median(values) if values else "-"


def report():
    """REPORT.md out of all results that are there"""
    lines = ["# Switches measured: without and with", "", "Middle value of the runs, tok/s. \"faster\": every run with the switch beat every run without it.", "",
             "| Switch | Patch | Verdict | " + " | ".join("%s: without / with" % label for _, label, _ in METRICS) + " |", "|---|---|---|" + "---|" * len(METRICS)]
    for s in SWITCHES:
        got = read(s["name"])
        if got:
            cells = ["%s / %s" % (middle(got["runs"], "without", key, form), middle(got["runs"], "with", key, form)) for key, _, form in METRICS]
            lines.append("| %s | %s | %s | %s |" % (s["name"], s["patch"], got["verdict"].replace("|", "\\|"), " | ".join(cells)))
    lines += ["", "Not measured here:", ""] + ["- " + x for x in NOT_HERE]
    with open(OUT + "/REPORT.md", "w") as f:
        f.write(fieldtest.mask("\n".join(lines) + "\n"))


def save(switch, result, stamp):
    with open("%s/%s.json.new" % (OUT, switch["name"]), "w") as f:
        json.dump(dict(result, switch=switch["name"], stamp=stamp), f, indent=1)
    os.replace("%s/%s.json.new" % (OUT, switch["name"]), "%s/%s.json" % (OUT, switch["name"]))
    report()


def swap_warning():
    now = measure.in_use()
    if now and now[1] > SWAP_USED:
        measure.say("switchbench: WARNING: %.1f GiB of swap are in use. Runs then do not count. Close what uses the RAM and empty the swap:\n"
                    "             sudo swapoff -a && sudo swapon -a" % now[1])


def arguments(argv):
    extra = []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser(prog="bun-engine switchbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", type=lambda x: x.split(","), default=[])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--share", action="store_true")  # "cardtest": see shared()
    a = ap.parse_args(argv)
    if unknown := set(a.only) - set(BY_NAME):
        ap.error("no switch %s; --list names them" % ", ".join(sorted(unknown)))
    if a.runs < 2:
        ap.error("--runs: 2 or more, one run says nothing about the spread")
    return a, extra


def main(argv, run=one_run):
    a, extra = arguments(argv)
    found = cardtest.cards()
    todo = [BY_NAME[n] for n in a.only] or list(SWITCHES)
    if a.list:
        for s in todo:
            measure.say("%-17s patch %-6s %s   [%s]" % (s["name"], s["patch"], s["what"], lacks(s, found) or "ready"))
        measure.say("\n".join(["", "Not measured here:"] + ["  " + x for x in NOT_HERE]))
        return
    reasons = {s["name"]: lacks(s, found) for s in todo}
    ready = [s for s in todo if not reasons[s["name"]]]
    for name, why in reasons.items():
        if why:
            measure.say("switchbench: %s is left out: %s" % (name, why))
    if not ready:
        sys.exit("switchbench: nothing to do: %s" % next(iter(reasons.values())))
    if busy := fieldtest.running():
        sys.exit("switchbench: %s runs and holds the card: stop it first" % " and ".join(busy))
    os.makedirs(OUT, exist_ok=True)
    measure.OUT = OUT
    ctx, tuned = window(a.ctx), measure.rusting_tuned()
    stamp = {"commit": fieldtest.commit(), "extra": extra, "runs": a.runs, "ctx": ctx, "tuned": tuned,
             "cards": [name for name, _ in found], "model": [os.environ.get(x) for x in ("QUANT_NAME", "RUSTING_MODEL")]}
    swap_warning()
    failed, away = [], []
    for s in ready:
        old = None if a.fresh or a.only else kept(s["name"], stamp)  # stamp: another card or model is measured anew
        result = old or measured(s, sides(s, ctx, tuned, extra, card_of(s, found, extra)), a, ctx, extra, found, run)
        if result.get("away"):  # a game on one of the PCs, or it did not answer: nothing was measured, nothing is wrong with the switch
            away.append("%s: %s" % (s["name"], result["verdict"]))
            continue
        if not old:
            if s.get("night"):
                result["for"] = measured_for(s, ctx, a.runs, extra, found)
                history(s, result, stamp)
            save(s, result, stamp)
        measure.say("%-17s %s" % (s["name"], result["verdict"]))
        if result.get("error"):
            failed.append("%s (%s)" % (s["name"], result["verdict"]) if s.get("night") else s["name"])
    report()
    measure.say("report  : %s/REPORT.md" % os.path.relpath(OUT, ROOT))
    if failed:
        sys.exit("switchbench: FAILED: %s" % ", ".join(failed))
    if away:
        sys.exit("switchbench: nothing to do: %s" % "; ".join(away))


if __name__ == "__main__":
    main(sys.argv[1:])

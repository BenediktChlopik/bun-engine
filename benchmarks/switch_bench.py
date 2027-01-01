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

About half an hour a switch (a guess), every one loads the model 7 times. Stop your servers first; close what else uses the card or much RAM.
The report is runs/switch-bench/REPORT.md. Nothing is downloaded or built, no default and no tuning file is written. The night shift runs the same
through "cardtest" (AB-...). The measuring itself is that of "measure". Never run on a card."""
import argparse
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cardtest  # noqa: E402  what a PC lacks for a test
import fieldtest  # noqa: E402  which servers run, the commit, masking
import measure  # noqa: E402  starting, measuring, stopping (it also puts the folders of scripts/ on the import path)

ROOT = measure.ROOT
OUT = os.environ.get("MEASURE_DIR") or ROOT + "/runs/switch-bench"  # cardtest sets MEASURE_DIR
FILL, LONG_FILL, LLAMA_FILL, CTX = 22500, 90000, 32000, 262144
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
    engine("turing-i8", "06", "prompts on the int8 tensor cores", "STRATA_TURING_I8", needs=RTX20),
    engine("qsa-tc", "32", "the window search on the tensor cores", "STRATA_QSA_TC", needs=RTX20),
    engine("gemm-fma", "-", "prompts in integers without tensor cores", "STRATA_GEMM_FMA", needs=RTX20),
    row("strata-gemm-fma", "-", "Strata: STRATA_GEMM_FMA", kind="strata", needs="rtx20 strata model", env={"STRATA_GEMM_FMA": "1"}),
    row("strata-cpu-share", "-", "Strata: more prompt experts on the CPU", kind="strata", needs="rtx20 strata model",
        env={"STRATA_PREFILL_CPU_SHARE_MAX": "6144", "STRATA_PREFILL_CPU_SHARE_NT": "32"}),
    row("strata-kernels", "01-03", "Strata: our build (RTX 30 kernels) against the shipped one", ("--own",), kind="strata", needs="strata strata-own model"),
    row("llama-batch", "-", "llama.cpp with -b 4096 -ub 4096", kind="llama", needs="llama model", extra=("--", "-b", "4096", "-ub", "4096"), fill=LLAMA_FILL),
    row("draft-alpha", "05 (llama.cpp)", "LibraSpec: Muse drafts while sure", ("--draft-alpha", "2.2"), kind="muse", needs="llama", fill=0),
)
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
    return measure.measure(what, ("%s %s" % (switch["name"], label), list(words), dict(env), switch["fill"], {}, 0), list(extra), ask)


def figures(r):
    """what of a run is compared, and whether the swap was in use"""
    before = r.get("before", (0, 0))[1]
    grew = r.get("swap", before) - before
    return {"gen": r.get("gen"), "filled": r.get("filled"), "read": r["long_read"][1] if r.get("long_read") else None,
            "swapped": before > SWAP_USED or grew > SWAP_GREW or r.get("swapped", 0) > SWAPPED_IN, "swap_before": round(before, 2),
            "answers": [a["whole"] for a in r.get("answers", [])]}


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


def verdict(runs, changes):
    """one line out of {"without": [figures], "with": [figures]}; it begins with "faster", "no gain" or "no verdict" """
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
    if changes:
        return text + "; answers can differ: check them with \"bin/bun-engine quality\""
    if differ := sum(x != y for x, y in zip(*first)):
        return text + "; %d of %d answers differ from those without: look at them" % (differ, len(first[0]))
    return text


def compare(switch, both, n, run=one_run, say=measure.say):
    """{"runs": {"without": [...], "with": [...]}, "verdict"} of one switch: one start that does not count, then n of each side in turn, who goes first
    changing every time. "error": the side without does not start"""
    say("  %s: a first start that does not count (it fills the file cache)" % switch["name"])
    r = run(switch, both[0], "warm", False)
    if "error" in r:
        return {"error": True, "runs": {}, "verdict": "no verdict: it does not start even without the switch: %s" % r["error"]}
    runs = {"without": [], "with": []}
    for i in range(n):
        for which in (("without", "with") if i % 2 == 0 else ("with", "without")):
            r = run(switch, both[which == "with"], "%s %d" % (which, i + 1), i == 0)
            if "error" in r:
                return {"error": which == "without", "runs": runs, "verdict": "no verdict: %s the switch it does not run: %s" % (which, r["error"])}
            f = figures(r)
            runs[which].append(f)
            say("  %s: %-7s %d: writes %.1f%s%s" % (switch["name"], which, i + 1, f["gen"], ", reads %.0f" % f["read"] if f["read"] else "",
                                                   "   SWAP IN USE" if f["swapped"] else ""))
    return {"runs": runs, "verdict": verdict(runs, switch["changes"])}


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
    ctx, tuned = a.ctx or measure.rusting_window() or CTX, measure.rusting_tuned()
    stamp = {"commit": fieldtest.commit(), "extra": extra, "runs": a.runs, "ctx": ctx, "tuned": tuned,
             "cards": [name for name, _ in found], "model": [os.environ.get(x) for x in ("QUANT_NAME", "RUSTING_MODEL")]}
    swap_warning()
    failed = []
    for s in ready:
        old = None if a.fresh or a.only else kept(s["name"], stamp)  # stamp: another card or model is measured anew
        result = old or compare(s, sides(s, ctx, tuned, extra, card_of(s, found, extra)), a.runs, run)
        if not old:
            save(s, result, stamp)
        measure.say("%-17s %s" % (s["name"], result["verdict"]))
        if result.get("error"):
            failed.append(s["name"])
    report()
    measure.say("report  : %s/REPORT.md" % os.path.relpath(OUT, ROOT))
    if failed:
        sys.exit("switchbench: FAILED: %s" % ", ".join(failed))


if __name__ == "__main__":
    main(sys.argv[1:])

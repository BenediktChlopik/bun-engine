#!/usr/bin/env python3
"""benchmarks/switch_bench.py without a server, model or card: the starts are made up in this process. The words of both sides, the verdict, the order of
the runs, what is kept, and the night's tests that call it."""
import contextlib
import io
import json
import os
import shlex
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
folder = tempfile.TemporaryDirectory()
os.environ["MEASURE_DIR"] = folder.name
sys.path.insert(0, ROOT + "/benchmarks")
import switch_bench as S  # noqa: E402
import cardtest  # noqa: E402
import cardtest_cases  # noqa: E402

failed = []


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  %r" % (got,)), flush=True)
    if not ok:
        failed.append(name)


# ---- the words of both sides
tuned = ["--ctx", "65536", "--mtp", "1", "--set", "STRATA_EXPERT_TIERING=1", "--set", "STRATA_ROW_PF=1568", "--specfit", "--chunk", "2048"]
base, on = S.sides(S.BY_NAME["tiering"], 262144, tuned, ["--main", "0"])
check("a switch that the tuning kept leaves the side without", "STRATA_EXPERT_TIERING=1" not in base[1] and "STRATA_ROW_PF=1568" in base[1], base)
check("the side with is the other one plus the switch", on[1] == base[1] + ["--set", "STRATA_EXPERT_TIERING=1"] and base[3] == on[3] == ["--main", "0"], (base, on))
check("one window, the asked one", base[1].count("--ctx") == 1 and base[1][base[1].index("--ctx") + 1] == "262144", base)
base, on = S.sides(S.BY_NAME["specfit"], 262144, tuned)
check("SpecFit: taken out without; with it the tuned number of drafts goes", "--specfit" not in base[1] and "--mtp" in base[1] and "--mtp" not in on[1] and on[1][-1] == "--specfit", (base, on))
base, on = S.sides(S.BY_NAME["lend"], 262144, tuned)
check("pieces of one size on both sides", base[1][-2:] == ["--chunk", "1024"] and base[1].count("--chunk") == 1 and on[1][:len(base[1])] == base[1], (base, on))
base, on = S.sides(S.BY_NAME["llama-batch"], 262144, tuned)
check("llama.cpp: the batch goes to the engine, behind the port", S.measure.command("qwen", on[1], on[3], ["--port", "1"])[-7:] == ["--port", "1", "--", "-b", "4096", "-ub", "4096"]
      and "--" not in S.measure.command("qwen", base[1], base[3], ["--port", "1"]), S.measure.command("qwen", on[1], on[3], ["--port", "1"]))
base, on = S.sides(S.BY_NAME["strata-gemm-fma"], 262144, tuned)
check("Strata: only the variable differs, no option of RustingStrata", base[1] == on[1] == [] and on[2] == {"STRATA_GEMM_FMA": "1"} and base[2] == {}, (base, on))

two = [("GTX 1660", 6144), ("NVIDIA GeForce RTX 2060", 6144)]
check("an RTX 20's switch beside a GTX 16 takes the RTX 20", S.card_of(S.BY_NAME["turing-i8"], two, []) == ["--main", "1"] and S.card_of(S.BY_NAME["ple"], two, []) == []
      and S.card_of(S.BY_NAME["turing-i8"], two, ["--main", "0"]) == [] and S.card_of(S.BY_NAME["strata-gemm-fma"], two, []) == ["--main", "1", "--helpers", "none"])

# ---- the verdict
check("faster only if every run with it beats every run without", S.judge([30, 31, 32], [33, 34, 35])[0] == "faster" and S.judge([30, 31, 34], [33, 35, 36])[0] == "same")
check("a gain below 2 % is none", S.judge([100, 100, 100], [101, 101, 101])[0] == "same")
check("slower the same way", S.judge([33, 34], [30, 31])[0] == "slower")
check("one run is no verdict", S.judge([30], [40]) is None)


def runs(without, with_, read=(None, None), swapped=False, answers=("a", "a")):
    return {side: [{"gen": g, "filled": None, "read": read[i], "swapped": swapped and n == 0, "answers": [answers[i]]} for n, g in enumerate(values)]
            for i, (side, values) in enumerate((("without", without), ("with", with_)))}


check("verdict: faster", S.verdict(runs([30, 31, 32], [35, 36, 37]), False).startswith("faster: writes +16 %"), S.verdict(runs([30, 31, 32], [35, 36, 37]), False))
check("verdict: no gain", S.verdict(runs([30, 31, 32], [31, 32, 33]), False).startswith("no gain"))
got = S.verdict(runs([30, 31, 32], [35, 36, 37], read=(400, 200)), False)
check("verdict: faster in one and slower in another is no gain", got.startswith("no gain: faster (writes"), got)
got = S.verdict(runs([30, 31, 32], [35, 36, 37], swapped=True), False)
check("verdict: none with swap in use", got.startswith("no verdict, swap") and "would have been faster" in got, got)
check("verdict: other answers are said", "1 of 1 answers differ" in S.verdict(runs([30, 31], [30, 31], answers=("a", "b")), False))
check("verdict: where answers may differ, the quality test is named", "quality" in S.verdict(runs([30, 31], [30, 31]), True))
check("swap: in use before, filled while it ran, brought back", all(S.figures(dict(gen=1, **x))["swapped"] for x in (
    {"before": (9, 2.0)}, {"before": (9, 0.0), "swap": 1.0}, {"before": (9, 0.0), "swapped": 0.5})) and not S.figures({"gen": 1, "before": (9, 0.1), "swap": 0.2})["swapped"])

# ---- a switch measured, and main
started = []


def fake(switch, side, label, ask, speed={"without": 30.0, "warm": 10.0, "with": 36.0}):
    started.append(label)
    which = label.split()[0]
    return {"gen": speed[which] + len(started) * 0.01, "before": (9, 0.0), "swap": 0.0, "answers": [{"whole": "x"}] if ask else []}


with contextlib.redirect_stdout(io.StringIO()):
    result = S.compare(S.BY_NAME["ple"], S.sides(S.BY_NAME["ple"], 262144, []), 3, fake)
check("a start that does not count, then both in turn, who goes first changing", started == ["warm", "without 1", "with 1", "with 2", "without 2", "without 3", "with 3"], started)
check("... three of each, and faster", [len(result["runs"][x]) for x in ("without", "with")] == [3, 3] and result["verdict"].startswith("faster"), result["verdict"])
broken = lambda switch, side, label, ask: {"error": "unknown"} if label.startswith("with ") else fake(switch, side, label, ask)
with contextlib.redirect_stdout(io.StringIO()):
    result = S.compare(S.BY_NAME["ple"], S.sides(S.BY_NAME["ple"], 262144, []), 2, broken)
check("a switch that does not start: no verdict, and no failure of the run", result["verdict"].startswith("no verdict: with") and not result["error"], result)

S.cardtest.cards, S.cardtest.missing, S.fieldtest.running = lambda: [("GTX 1660", 6144)], lambda *_: None, lambda: []
started.clear()
with contextlib.redirect_stdout(io.StringIO()):
    S.main(["--only", "ple", "--runs", "2"], fake)
check("main measures: a start for the file cache and two of each side", len(started) == 5, started)
S.SWITCHES, started[:] = (S.BY_NAME["ple"],), []
with contextlib.redirect_stdout(io.StringIO()):
    S.main(["--runs", "2"], fake)
check("without --only, what has a result is not measured again", started == [], started)
S.cardtest.cards = lambda: [("RTX 2060", 6144)]
with contextlib.redirect_stdout(io.StringIO()):
    S.main(["--runs", "2"], fake)
check("... with another card it is", len(started) == 5, started)
with open(folder.name + "/ple.json") as f:
    got = json.load(f)
with open(folder.name + "/REPORT.md") as f:
    report = f.read()
check("the result and the report are written", got["switch"] == "ple" and "| ple | 11 | faster" in report and "Not measured here" in report, report)

S.cardtest.missing = lambda *_: "needs an RTX 20"
try:
    with contextlib.redirect_stdout(io.StringIO()):
        S.main(["--only", "turing-i8"], fake)
    check("what this PC lacks: nothing to do", False)
except SystemExit as e:
    check("what this PC lacks: nothing to do, which cardtest takes as skipped", cardtest.LACKS.search(str(e)) and "RTX 20" in str(e), e)

# ---- the night's tests
cases = [c for c in cardtest_cases.CASES if c["id"].startswith("AB-")]
named = [shlex.split(x)[2] for c in cardtest_cases.CASES if c["id"].startswith(("AB-", "NEW-")) for x in c["commands"]]
check("every switch is in exactly one test of cardtest", sorted(named) == sorted(S.BY_NAME), set(named) ^ set(S.BY_NAME))
env, words, _ = cardtest.expand(cases[0]["commands"][0], {"run": ["--main", "1"], "engine": [], "port": "1", "url": "", "pc": ""})
check("a command of theirs is one that switchbench reads", words[0] == "switch_bench.py" and S.arguments(words[1:])[1] == ["--main", "1"], words)
os.makedirs(folder.name + "/case/0")
with open(folder.name + "/case/0/ple.json", "w") as f:
    json.dump({"switch": "ple", "verdict": "no gain"}, f)
check("cardtest's table shows the verdict", cardtest.figures(folder.name + "/case") == "ple: no gain", cardtest.figures(folder.name + "/case"))

# ---- they take many hours: "cardtest", which the night shift runs, takes them only when asked
rest = [c for c in cardtest.CASES if c not in cases]
out, cardtest.OUT = cardtest.OUT, folder.name + "/cardtest"
check("the AB tests are off, all others are on", not any(map(cardtest.wanted, cases)) and all(map(cardtest.wanted, rest)))
with contextlib.redirect_stdout(io.StringIO()):
    cardtest.main(["--switches", "on"])
check("... on after --switches on, which runs nothing", all(map(cardtest.wanted, cases)) and os.listdir(cardtest.OUT) == ["switches.on"], os.listdir(cardtest.OUT))
with contextlib.redirect_stdout(io.StringIO()):
    cardtest.main(["--switches", "off"])
check("... and off again", not any(map(cardtest.wanted, cases)) and not os.listdir(cardtest.OUT))
cardtest.OUT = out

folder.cleanup()
print("\n%d failed" % len(failed) if failed else "\nall ok")
sys.exit(1 if failed else 0)

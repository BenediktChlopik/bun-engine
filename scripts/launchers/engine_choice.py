#!/usr/bin/env python3
"""The engines behind "bun-engine start qwen" and "start muse", the usual one first: RustingStrata. What "bun-engine bench qwen --report" measured is
kept in runs/engines.json; if another engine was faster on these cards, "start qwen" says so, and "start muse --fast" takes the faster of its two.

Only settings that give the same model and window compete. The score is the speed over one turn of an agent, TURN = tokens read and written,
because an engine that writes fast but reads slowly keeps you waiting too.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILE = os.environ.get("BUN_ENGINE_ENGINES") or ROOT + "/runs/engines.json"
TURN = (4000, 500)
FAST_MODEL = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
WINDOW = ["--ctx", "262144"]  # Strata's own default; llama.cpp has to be told
# what is started: {setting of benchmarks/measure.py: (short name, words for bin/bun-engine, variables)}; the first one is the usual engine
ENGINES = {
    "qwen": {"rustingstrata": ("rusting", ["rusting", "run"], {}),  # its own default is the same window
             "strata": ("strata", ["strata", "run"], {}),
             "strata, our build": ("strata-own", ["strata", "run", "--own"], {}),
             "llama.cpp": ("llama.cpp", ["cluster", "--llama", "--mtp", *WINDOW], {}),
             "llama.cpp, tandem": ("tandem", ["cluster", "--llama", "--mtp", *WINDOW], {"LLAMA_TANDEM": "1"})},
    "muse": {"rustingstrata": ("rusting", ["rusting", "run", "--muse"], {}),
             "llama.cpp": ("llama.cpp", ["muse"], {})},
    "muse --fast": {"3-bit fast": ("llama.cpp", ["muse", "--fast"], {}),
                    "3-bit in Strata": ("strata", ["muse", "--strata"], {"MUSE_MODEL": ROOT + "/models/muse-glimmer-1.5/" + FAST_MODEL})},
}


def score(result):
    """tok/s over one turn: TURN[0] tokens read, TURN[1] written"""
    if result.get("error") or not result.get("gen") or not result.get("prompt"):
        return None
    return sum(TURN) / (TURN[0] / result["prompt"] + TURN[1] / result["gen"])


def names(cards):
    """nvidia-smi's rows "index, name, ..." without what changes from minute to minute"""
    return [", ".join(x.strip() for x in row.split(",")[:2]) for row in cards]


def read():
    try:
        with open(FILE) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def keep(what, results, cards, extra, time):
    """after a measurement: note the fastest engine; returns the entry, or None if fewer than two engines were measured"""
    rows = [(s, r["name"], r) for r in results if r["name"] in ENGINES[what] and (s := score(r))]
    if len(rows) < 2:
        return None
    best = max(rows, key=lambda x: x[0])
    entry = {"setting": best[1], "engine": ENGINES[what][best[1]][0], "cards": names(cards), "gpu": single(extra), "time": time,
             "measured": {n: {"score": round(s, 1), "gen": round(r["gen"], 1), "prompt": round(r["prompt"], 1)} for s, n, r in rows}}
    everything = dict(read(), **{what: entry})
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    with open(FILE + ".tmp", "w") as f:
        json.dump(everything, f, indent=1)
    os.replace(FILE + ".tmp", FILE)
    return entry


def single(extra):
    """N of "--main N --helpers none", the options of one card alone; else None"""
    given = dict(zip(extra[::2], extra[1::2]))
    return given["--main"] if given.get("--helpers") == "none" and given.get("--main", "").isdigit() else None


def for_llama(extra):
    """Strata's words for one card, as llama.cpp's launcher takes them: (options, variables)"""
    gpu = single(extra)
    if gpu is None:
        return extra, {}
    rest = [w for i in range(0, len(extra), 2) if extra[i] not in ("--main", "--helpers") for w in extra[i:i + 2]]
    return rest, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu}


def for_rusting(extra):
    """Strata's words for one card, as RustingStrata's launcher takes them"""
    gpu = single(extra)
    if gpu is None:
        return extra
    return [w for i in range(0, len(extra), 2) if extra[i] not in ("--main", "--helpers") for w in extra[i:i + 2]] + ["--main", gpu]


def foreign(words, muse=False):
    """those options (before "--") that RustingStrata's launcher does not know: they are meant for the engine that this model had before"""
    import rusting
    known = {s for a in rusting.run_parser("run")._actions for s in a.option_strings} | {"--no-wait", "--foreground"}
    known -= set(rusting.QWEN_ONLY) if muse else set()
    out = []
    for i, w in enumerate(words):
        flag, _, value = w.partition("=")
        if flag.startswith("-") and (flag not in known or flag == "--kv" and "_" in (value or "".join(words[i + 1:i + 2]))):  # q4_0 and q8_0: Strata's and llama.cpp's names
            out.append(flag)
    return out


def by_engine(what, engine):
    """(words, variables) of an engine named by hand, or None"""
    return next(((words, env) for short, words, env in ENGINES[what].values() if short == engine), None)


def chosen(what, cards, gpu=None):
    """the entry that holds for these cards ("index, name" rows) and --gpu, or None"""
    entry = read().get(what)
    if not entry or entry.get("setting") not in ENGINES[what] or entry.get("cards") != names(cards):
        return None
    one = len(entry["cards"]) == 1
    return entry if one or gpu == entry.get("gpu") else None

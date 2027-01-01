"""The file of recommended tuning values (configs/tuned-values.json, issue #126): what it may hold, which entry fits this PC, and how one is made from
telemetry packages. It holds values only, never commands: every option is in ALLOWED below with its range, and an entry with anything else is refused
whole. Nothing here changes answers by itself ("tune --lossy" settings are not in the list); "tuneupdate" compares the answers on top of that.

{"format": 1, "entries": [{"card": "...", "vram_mib": [lo, hi], "ram_gib": [lo, hi], "model": "UD-IQ3_XXS", "engine": "12 hex", "patches": N,
                           "options": {"--chunk": "1024", "STRATA_MOE_PREFETCH": "1"}, "pcs": 3}]}

python3 scripts/tools/tune_values.py telemetry-*.tar.gz   prints the file that these packages give; look at it before it goes into configs/."""
import collections
import json
import os
import re
import sys
import tarfile

FORMAT = 1
FILE = "configs/tuned-values.json"
MIN_PCS = 3  # so many PCs of one class have to report a value before it is recommended


SWITCH = (os.environ.get("RUSTING_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/runs/rusting") + "/tuneupdate.json"


def notes():
    """of "tuneupdate": the switch, what was tried, what "back" restores"""
    try:
        with open(SWITCH) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def keep(**changes):
    os.makedirs(os.path.dirname(SWITCH), exist_ok=True)
    with open(SWITCH + ".new", "w") as f:
        json.dump(dict(notes(), **changes), f)
    os.replace(SWITCH + ".new", SWITCH)


def info():
    """for "status" and the page; off unless you say on"""
    got = notes()
    return {"on": got.get("on") is True, "note": str(got.get("note", ""))}


def one_of(*values):
    return lambda v: v in values


def number(lo, hi):
    return lambda v: bool(re.fullmatch("[0-9]{1,6}", v)) and lo <= int(v) <= hi


ALLOWED = {
    "--chunk": one_of("512", "1024", "2048", "4096", "dynamic"), "--vram-margin": number(128, 4096), "--threads": number(1, 64),
    "--short": number(1, 4096), "--mtp": number(0, 4),
    "STRATA_MOE_PREFETCH": one_of("1"), "STRATA_ADAPT_EVERY": one_of("4", "32"), "STRATA_ADAPT_SWAPS": one_of("128"), "STRATA_COLD_KEEP": one_of("1"),
    "STRATA_NO_PAGEOUT": one_of("1"), "STRATA_CPU_PREFETCH": one_of("1"), "STRATA_EXPERT_TIERING": one_of("1"), "STRATA_PLE_WILLNEED": one_of("1"),
    "STRATA_ADAPT_TOKENS": one_of("1"), "STRATA_ROWS_IQ3": one_of("1"), "STRATA_MOE_SWIGLU": one_of("1"), "STRATA_SSD_ASK": one_of("0", "1"),
    "STRATA_ROW_PF": one_of("0", "1568"), "STRATA_IQ3_FAST": one_of("0", "1"), "STRATA_HC_FUSE": one_of("0", "1"), "STRATA_PF_HC": one_of("1"),
    "STRATA_PLE_RAW": one_of("1"), "STRATA_GEMV_LOADW": one_of("1"), "STRATA_GEMV_BLOCK": one_of("512"), "STRATA_RPW_MOE": one_of("4"),
    "STRATA_RPW_DENSE": one_of("2"), "STRATA_GEMM_BK": one_of("32"), "STRATA_ATT_GQA_MIN": one_of("0", "8192"),
    "STRATA_CUDA_WAIT": one_of("blocking", "adaptive"),
}
QUANT = re.compile(r"(UD-)?(I?Q\d(_[A-Z0-9]{1,4}){0,3}|BF16|F16|TQ1_0)")  # the model as Unsloth names its files


def allowed(name, value):
    return name in ALLOWED and isinstance(value, str) and bool(ALLOWED[name](value))


def span(x):
    return isinstance(x, list) and len(x) == 2 and all(type(v) is int for v in x) and x[0] <= x[1]


def wrong(entry):
    """why an entry is refused; "": it is fine"""
    if not isinstance(entry, dict):
        return "not an entry"
    if set(entry) - {"card", "vram_mib", "ram_gib", "model", "engine", "patches", "options", "pcs"}:
        return "has fields that are not known"
    if not (isinstance(entry.get("card"), str) and span(entry.get("vram_mib")) and span(entry.get("ram_gib"))):
        return "does not say for which hardware it is"
    if not (isinstance(entry.get("model"), str) and QUANT.fullmatch(entry["model"]) and re.fullmatch(r"[0-9a-f]{12}", str(entry.get("engine")))
            and type(entry.get("patches")) is int):
        return "does not say for which model and engine it is"
    if type(entry.get("pcs", 0)) is not int:
        return "does not say how many PCs are behind it"
    options = entry.get("options")
    if not isinstance(options, dict) or not options:
        return "has no options"
    bad = sorted(str(k)[:40] for k, v in options.items() if not allowed(k, v))
    return "has options that are unknown or out of range: %s" % ", ".join(bad) if bad else ""


def load(text):
    """(the entries that are fine, [why one was refused])"""
    try:
        data = json.loads(text)
        entries = data["entries"] if data["format"] == FORMAT else None
    except (ValueError, KeyError, TypeError):
        entries = None
    if not isinstance(entries, list):
        return [], ["the file is not a values file of format %d" % FORMAT]
    return [e for e in entries if not wrong(e)], [why for why in map(wrong, entries) if why]


def fits(entry, pc):
    """pc: {"card", "vram_mib", "ram_gib", "model", "engine", "patches"} of this PC"""
    return (entry["card"] == pc["card"] and entry["model"] == pc["model"] and entry["engine"] == pc["engine"] and entry["patches"] == pc["patches"]
            and all(entry[k][0] <= pc[k] <= entry[k][1] for k in ("vram_mib", "ram_gib")))


def match(entries, pc):
    """the entry for this PC with the most PCs behind it, or None"""
    return max((e for e in entries if fits(e, pc)), key=lambda e: e.get("pcs", 0), default=None)


# ---- from telemetry packages to entries

def classes(reports):
    """{(card, vram MiB, RAM in steps of 8 GiB, model, engine, patches): {installation id: tuned options}}"""
    out = collections.defaultdict(dict)
    for r in reports:
        try:
            gpu, state = r["hardware"]["gpus"][0], r["state"]
            key = (gpu["name"], int(gpu["mib"]), int(r["hardware"]["ram_gib"] + 4) // 8 * 8, state["model"], state["engine"], state["patches"])
            if state["tuned"] and re.fullmatch(r"[0-9a-f]{32}", r["id"]):
                out[key][r["id"]] = {k: v for k, v in state["tuned"].items() if allowed(k, v)}
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    return out


def generate(reports, least=MIN_PCS):
    """entries from telemetry: a value counts if at least LEAST PCs of one class have it and they are more than half of that class; others are outliers"""
    entries = []
    for (card, mib, ram, model, engine, patches), pcs in sorted(classes(reports).items(), key=str):
        if len(pcs) < least:
            continue
        votes = collections.Counter(x for tuned in pcs.values() for x in tuned.items())
        options = {k: v for (k, v), n in sorted(votes.items()) if n >= least and 2 * n > len(pcs)}
        entry = {"card": card, "vram_mib": [mib - 256, mib + 256], "ram_gib": [ram - 4, ram + 3], "model": model, "engine": engine, "patches": patches,
                 "options": options, "pcs": len(pcs)}
        if not wrong(entry):
            entries.append(entry)
    return {"format": FORMAT, "entries": entries}


def report(package):
    """the metrics of a telemetry package; {} if it has none. Only that one member is read, nothing is unpacked"""
    try:
        with tarfile.open(package) as tar:
            member = tar.getmember("telemetry/metrics.json")
            got = json.load(tar.extractfile(member)) if member.isfile() and member.size < 8 << 20 else {}
        return got if isinstance(got, dict) else {}
    except (OSError, KeyError, ValueError, tarfile.TarError):
        return {}


if __name__ == "__main__":
    print(json.dumps(generate([report(p) for p in sys.argv[1:]]), indent=1))

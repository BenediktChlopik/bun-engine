#!/usr/bin/env python3
"""What "rusting tune" found on each PC, for "cluster --rusting" (#116): every PC keeps the settings of its own card that work when several PCs share a
model, and the start says which are on and which are not. Run on another PC by the cluster, it prints that PC's: tuned=[...], or nothing."""
import json
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)

# in a start file, and in the environment of a start: the settings of a "tune --lossy" with which answers can differ, "; " between two ("STRATA_SK=4; --tail-skip 6")
LOSSY = "BUN_ENGINE_LOSSY"
SAME = "BUN_ENGINE_SAME_ANSWERS"  # set by a "cluster tune" without --lossy for its starts: what a PC's own "tune --lossy" brought is not taken then

# How a card or a CPU computes, and which experts it holds: each PC for itself, whatever the others do. Not here: what was never looked at with --rpc
EVERY = {"STRATA_" + x for x in (
    "MOE_PREFETCH ADAPT_EVERY ADAPT_SWAPS ADAPT_TOKENS COLD_KEEP NO_PAGEOUT CPU_PREFETCH EXPERT_TIERING ROW_PF IQ3_FAST SSD_ASK HC_FUSE HC_BF16 ROWS_IQ3 ROWS_DENSE "
    "MOE_SWIGLU PF_HC PREFILL_PROTECT STAGE_EARLY STAGE_EARLY_SCALE PLE_WILLNEED PLE_RANDOM HUGEPAGE PRELOAD CUDA_WAIT GEMV_LOADW GEMV_BLOCK RPW_MOE RPW_DENSE GEMM_BK "
    "GEMM_MIN_BLOCKS GEMM_FMA TURING_I8 ATT_GQA_MIN SK SPLITK MMQ HA_MAILBOX HA_NO_STAGE HA_Q8_FAST QSA_SCORE_ROWS QSA_PAR QSA_TC QSA_INDEX_FUSE CUDA_QSA_GATHER").split()}
# only on the PC that writes the answers, and only for one chat at a time: drafts, and room on the card that a second chat would need
ONE = {"--mtp", "STRATA_MTP_ADAPT", "STRATA_MTP_FULL_VOCAB", "STRATA_LEND_PREFILL", "STRATA_CARD_KV_GROW"}
NEVER = {"--boards", "--loops", "--fast", "--bridge", "--specfit", "--shelf", "--draft-min-p", "--draft-skip", "--dflash", "STRATA_DRAFT_SKIP"}  # "rusting run" refuses them with --rpc
PIECES = {"--chunk", "STRATA_PF_LEND", "STRATA_PF_PARK_MB", "STRATA_CHUNK_MAX", "STRATA_CHUNK_MIN"}
WINDOW = {"--ctx", "--kv", "--kv-host", "--parallel", "STRATA_KV_STEPS", "STRATA_MTP_WINDOW"}


def settings_of(words):
    """the run options of a start file: {"--mtp": "2", "--bridge": None, "STRATA_X": "1"}"""
    out, words = {}, list(words[:words.index("--")] if "--" in words else words)
    while words:
        flag, _, value = words.pop(0).partition("=")
        value = value or (words.pop(0) if words and not words[0].startswith("--") else None)
        if flag == "--set" and value:
            flag, _, value = value.partition("=")
        out[flag] = value
    return out


def why_not(name, writes, users):
    """why the cluster leaves a setting out on a PC, "" if it takes it. WRITES: it is the PC that writes the answers"""
    if name in EVERY:
        return ""
    if name in PIECES:
        return "all PCs read pieces of one size, --chunk"
    if name in WINDOW:
        return "one window for all PCs: --ctx, --kv, --users"
    if name in NEVER:
        return "does not work with several PCs"
    if name in ONE:
        if not writes:
            return "only on the PC that writes the answers"
        return "only with --users 1" if users > 1 else ""
    return "never checked with several PCs"


def sort_out(words, writes, users):
    """({setting: value} that the cluster takes, {reason: [setting]} for the others)"""
    taken, left = {}, {}
    for name, value in settings_of(words).items():
        why = why_not(name, writes, users)
        if why:
            left.setdefault(why, []).append(written(name, value))
        else:
            taken[name] = value
    return taken, left


def written(name, value):
    return name if value is None else name + (" " if name.startswith("--") else "=") + value


def plan(a, names, found):
    """for each PC of NAMES (the last one writes the answers) what it takes of FOUND, its start file's options (None: not tuned): [{setting: value}]. Says all of it"""
    if a.dry_run or a.tuned == "off":
        return [{} for _ in names]
    out = []
    for i, (name, words) in enumerate(zip(names, found)):
        taken, left = sort_out(words or [], i == len(names) - 1, a.users)
        out.append(taken)
        if words is None:
            print("tuned   : %s: nothing found for its card (\"bin/bun-engine rusting tune\" there)" % name, flush=True)
            continue
        print("tuned   : %s: %s" % (name, " ".join(written(*x) for x in taken.items()) or "nothing that the cluster can use"), flush=True)
        for why, which in left.items():
            print("          not %s: %s" % (" ".join(which), why), flush=True)
    return out


def switches(taken):
    """the variables among them; what is set on this PC by hand counts more"""
    return {k: os.environ.get(k, v) for k, v in taken.items() if k.startswith("STRATA_")}


def options(taken):
    """as options of "rusting run" """
    return [x for k, v in taken.items() for x in (["--set", "%s=%s" % (k, v)] if k.startswith("STRATA_") else [k] if v is None else [k, v])]


def marks_of(path):
    """the settings of a start file with which answers can differ, [] without"""
    try:
        with open(path) as f:
            words = shlex.split(f.read().splitlines()[2])
    except (OSError, TypeError, IndexError, ValueError):
        return []
    return next((w.partition("=")[2].split("; ") for w in words if w.startswith(LOSSY + "=")), [])


def without(words, marks):
    """the run options WORDS without the marked ones"""
    out, words = [], list(words)
    while words and words[0] != "--":
        one = [words.pop(0)]
        if words and not words[0].startswith("--"):
            one.append(words.pop(0))
        if " ".join(one[1:] if one[0] == "--set" else one) not in marks:
            out += one
    return out + words


def of_card(card, marks=False):
    """the options that "rusting tune" found on this PC for CARD (its name), or None. marks: instead, those with which answers can differ"""
    import rusting_tune_tries
    file = rusting_tune_tries.tuned_for([card])
    if marks:
        return marks_of(file)
    return rusting_tune_tries.tuned_options(file) if file else None


def settle(a, names, card, others):
    """plan() for a cluster with what "tune --lossy" brought. card: this PC's; others: what each other PC said (ask()). a.lossy_set: NAME=VALUE for every
    PC ("cluster tune --lossy" found it). Gives ([{setting: value}] of each PC, [the settings with which answers can differ])"""
    found = [of_card(card)] + [answer(t.get("tuned", "")) for t in others]
    marked = [of_card(card, True)] + [answer(t.get("lossy", "")) or [] for t in others]
    if os.environ.get(SAME):
        found = [w if w is None else without(w, m) for w, m in zip(found, marked)]
    forced = dict(x.split("=", 1) for x in a.lossy_set)
    taken = [dict(t, **forced) for t in plan(a, names, found)]
    differ = set(a.lossy_set) | set(filter(None, os.environ.get(LOSSY, "").split("; ")))
    differ |= {written(*x) for t, m in zip(taken, marked) for x in t.items() if written(*x) in m}
    return taken, sorted(differ)


def told(differ):
    """warns where answers can differ, and gives the word for the environment of the run that writes, so that it says so as well"""
    if not differ:
        return []
    print("warning : answers can differ from the usual ones (found with --lossy): %s" % "; ".join(differ), flush=True)
    return [LOSSY + "=" + "; ".join(differ)]


def answer(text):
    """what of_card() said on another PC"""
    try:
        return json.loads(text)
    except ValueError:
        return None


if __name__ == "__main__":
    import rusting  # here only: pools_plan.py takes names from this file, and "rusting" takes some from there
    use = rusting.cards()
    words = of_card(use[0][1]) if use else None
    if words is not None:
        print("tuned=" + json.dumps(words))
        marks = of_card(use[0][1], True)
        if marks:
            print("lossy=" + json.dumps(marks))

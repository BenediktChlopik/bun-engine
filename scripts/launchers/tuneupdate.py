"""bin/bun-engine tuneupdate (issue #126): recommended tuning values come by themselves, off until you say "tuneupdate on".

The values are the file configs/tuned-values.json of this repository's origin/main (tools/tune_values.py says what it may hold): no new program is needed.
An entry that fits this card, RAM, model, engine and patches is first tried: the current settings and the new ones answer the same three texts (the current
ones twice), and each is measured twice. Only the same answers and a gain beyond what two runs differ by, without a loss elsewhere, are taken. They go into
start-tuned.sh as "rusting tune" writes it, so your own options behind a start still win. "tuneupdate back" restores what was there before.
Checked with stand-ins only (tests/checks/tuneupdate_check.py): never run on a card."""
import json
import os
import shlex
import shutil
import subprocess
import time

import rusting as R
import telemetry
import tune_values
from rusting import say
from rusting_tune import answers
from rusting_tune_tables import KEEP, START, START_USERS
from rusting_tune_tries import CARD, DIFFER, file_for, newest_patch, start_config, Tries, tuned_for, tuned_options, write_start
from rusting_tuned import LOSSY, marks_of

BEFORE = ".before-tuneupdate"
FIXED = {"STRATA_FIXED_EXPERTS": "1", "STRATA_EXPERT_MB": "512"}  # for the answers: the same experts on the card in every start, as "rusting check" does
FIGURES = ("gen", "prompt", "read")


class Held(Exception):
    """something else needs the card now"""


def fetch():
    """the values file of origin/main: only this repository is asked"""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for args in (("fetch", "-q", "origin", "main"), ("show", "origin/main:" + tune_values.FILE)):
        r = subprocess.run(["git", "-C", R.ROOT, *args], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        if r.returncode:
            raise OSError("git %s did not work" % args[0])
    return r.stdout


def current():
    """(the one card, its start file or None, the run options and the settings as a config); None instead of the card: not exactly one"""
    cards = R.cards()
    if len(cards) != 1:
        return None, None, None
    path = tuned_for([cards[0][1]])
    if path:  # the variables the file sets in front of its command count for the model and for what is written again
        try:
            with open(path) as f:
                words = shlex.split(f.read().splitlines()[2])
        except (OSError, IndexError, ValueError):
            words = []
        for name, _, value in (w.partition("=") for w in words[:words.index("exec") if "exec" in words else 0]):
            if name in KEEP or name == LOSSY:
                os.environ.setdefault(name, value)
    return cards[0], path, start_config(tuned_options(path) if path else [])


def this_pc(card):
    return {"card": card[1], "vram_mib": card[2], "ram_gib": int(R.ram_gib()), "model": telemetry.model_name(R.model()),
            "engine": telemetry.engine_commit(), "patches": newest_patch()}


def candidate(config, options):
    """the config with the recommended values; a STRATA_ variable that you set yourself stays yours"""
    out = {"args": dict(config["args"]), "set": dict(config["set"]), "extra": config["extra"]}
    for name, value in options.items():
        if name.startswith("--"):
            out["args"][name] = value
        elif name not in os.environ:
            out["set"][name] = value
    return out


def same(a, b):
    text = lambda c: ({k: str(v) for k, v in c["args"].items()}, {k: str(v) for k, v in c["set"].items()})
    return text(a) == text(b)


def measure(a, label, config, ask=False, fill=0):
    """one start of the engine: {"answers": ...} with ask, else {"gen", "prompt", ...}; {"error": ...}"""
    t = Tries(a, config, "tuneupdate", then=answers if ask else None)
    return t.measure(label, config, fill=fill, tokens=1 if ask else None)


def same_answers(a, old, new, held):
    """"" if the new settings answer as the old ones do, else why they are not taken"""
    got = []
    for label, config in (("as now", old), ("as now, again", old), ("with the new values", new)):
        fixed = {"args": dict(config["args"], **{"--no-prefill-cpu": True}), "set": dict(config["set"], **FIXED), "extra": config["extra"]}
        held()
        r = measure(a, label, fixed, ask=True)
        if "error" in r:
            return "%s does not start: %s" % (label, r["error"])
        got.append(r["answers"])
    if got[0] != got[1]:
        return "this PC does not repeat its answers as set up now, so they cannot be compared"
    return "" if got[2] == got[0] else "the answers differ with the new values"


def faster(a, old, new, fill, held):
    """("", what got faster) or (why not, "")"""
    runs = {"old": [], "new": []}
    for which, config in (("old", old), ("new", new)) * 2:
        held()
        r = measure(a, "speed, %s values" % which, config, fill=fill)
        if "error" in r:
            return "the %s values do not start: %s" % (which, r["error"]), ""
        runs[which].append(r)
    gained, lost = [], []
    for k in FIGURES:
        pairs = [[r[k] for r in runs[w] if isinstance(r.get(k), (int, float))] for w in ("old", "new")]
        if any(len(p) != 2 or max(p) <= 0 for p in pairs):
            continue
        noise = max([0.02] + [abs(p[0] - p[1]) / max(p) for p in pairs])
        change = sum(pairs[1]) / sum(pairs[0]) - 1
        if abs(change) > noise:
            (gained if change > 0 else lost).append("%s %+.0f %%" % (k, 100 * change))
    if lost:
        return "slower in %s" % ", ".join(lost), ""
    return ("", ", ".join(gained)) if gained else ("not faster beyond what two runs differ by", "")


def apply(card, path, config, note):
    """writes the start files and notes what "back" has to restore"""
    files = [START, file_for(card[1]), START_USERS]
    backup = {f: os.path.isfile(f) for f in files}
    for file, there in backup.items():
        if there:
            shutil.copy2(file, file + BEFORE)
    DIFFER.update(marks_of(path) if path else ())  # what you took with "tune --lossy" stays named
    CARD[:] = [card[1]]
    tune_values.keep(backup=backup)
    write_start(config, note)


def back():
    backup = tune_values.notes().get("backup")
    if not backup:
        return say("tuneupdate: nothing to take back")
    for file, there in backup.items():
        if there:
            if os.path.isfile(file + BEFORE):
                os.replace(file + BEFORE, file)
        elif os.path.isfile(file):
            os.remove(file)  # it came with the new values
    tune_values.keep(backup=None, note="taken back on %s" % time.strftime("%Y-%m-%d"))
    say("tuneupdate: the settings from before are back. These values are not tried again by themselves")


def done(text, **more):
    tune_values.keep(note=text, **more)
    say("tuneupdate: " + text)


def run(forced=False, held=lambda: ""):
    """one look: fetch, match, test, take or not. forced ("now"): also values that were tried before. held(): why the card is needed now"""
    def stop_if_held():
        why = held()
        if why:
            raise Held(why)

    try:
        stop_if_held()
        entries, refused = tune_values.load(fetch())
        for why in refused:
            say("note    : an entry of the values file is left out: %s" % why)
        card, path, got = current()
        if not card:
            return done("only for a PC with one graphics card")
        a, old = got
        entry = tune_values.match(entries, this_pc(card))
        if not entry:
            return done("no recommended values for this PC, model and engine")
        key = json.dumps([entry["engine"], entry["patches"], entry["model"], entry["card"], entry["options"]], sort_keys=True)
        tried = tune_values.notes().get("tried", [])
        if key in tried and not forced:
            return done("the recommended values were tried already")
        new = candidate(old, entry["options"])
        if same(old, new):
            return done("the settings here have the recommended values already")
        fill = max(min(22500, a.ctx - 8192), 0)
        why = same_answers(a, old, new, stop_if_held)
        why, gain = (why, "") if why else faster(a, old, new, fill, stop_if_held)
        tried = (tried + [key])[-50:]
        if why:
            return done("not taken: %s" % why, tried=tried)
        apply(card, path, new, "recommended values (tuneupdate), %s" % gain)
        done("taken on %s: %s (bin/bun-engine tuneupdate back)" % (time.strftime("%Y-%m-%d"), gain), tried=tried)
    except Held as e:
        done("stopped, %s; it is tried again later" % e)
    except (OSError, subprocess.SubprocessError) as e:
        done("did not work: %s" % str(e)[:200])


def show():
    got = tune_values.info()
    say("tuneupdate: %s%s" % ("on" if got["on"] else "off", ", " + got["note"] if got["note"] else ""))
    entries, _ = tune_values.load(telemetry.tail(R.ROOT + "/" + tune_values.FILE))
    card, _, got = current()
    mine = card and tune_values.match(entries, this_pc(card))
    say("values    : %d entries in this checkout; for this PC: %s" % (len(entries), json.dumps(mine["options"]) if mine else "none"))

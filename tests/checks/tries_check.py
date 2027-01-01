#!/usr/bin/env python3
"""scripts/launchers/tries.py and the steps of "rusting tune" that no stand-in engine is needed for: how two measurements become one, a run that goes on,
and what the tuner tries after what has won. No engine, no GPU, no model."""
import atexit
import contextlib
import io
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path

STATE = tempfile.mkdtemp(prefix="tries-check-")
atexit.register(shutil.rmtree, STATE, ignore_errors=True)
os.environ.update(RUSTING_DIR=STATE, RUSTING_RAM_GIB="32", TUNE_VMSTAT=STATE + "/no-vmstat")
import rusting_tune as T  # noqa: E402
import rusting_tune_steps as steps  # noqa: E402
from tries import COLD, Saved, mean  # noqa: E402

GTX = (0, "NVIDIA GeForce GTX 1660", 6144)
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def fake(speeds, argv=()):
    """a Tries whose measure() asks speeds(config, fill) and starts nothing; t.asked: (label, config, fill) of every try"""
    a, first = T.start_config(list(argv))
    t = T.Tries(a, first, "check")
    t.asked = []

    def measure(label, c, fill=0, tokens=None, again=0, log=None, then=None):
        r = dict(speeds(c, fill), label=label, config=c, fill=fill)
        r["turn"] = T.turn(r)
        if again != COLD:
            t.asked.append((label, c, fill))
            t.results.append(r)
        return dict(r)

    t.measure, t.say = measure, lambda *_: None
    return t


def flat(c, fill):
    return dict({"gen": 30.0, "prompt": 400.0}, **({"filled": 30.0, "read": 400.0} if fill else {}))


def mean_of_two():
    a = {"gen": 30.0, "prompt": 400.0, "all": 40.0, "wait": 2.0, "busy": 100.0, "again": 1.0, "quick": 0.5, "share": 1.0}
    b = {"gen": 40.0, "prompt": 500.0, "all": 60.0, "wait": 4.0, "busy": 300.0, "again": 3.0, "quick": 0.25, "share": 0.5}
    got = mean(a, b)
    check("two runs of one setting: the figures with several chats are averaged too, not taken from the first", got == {k: (a[k] + b[k]) / 2 for k in a}, got)


def goes_on():
    ran = []
    start = lambda name: lambda: ran.append(name) or {"gen": 1.0}
    path = STATE + "/saved.json"
    for first in (True, False):
        ran.clear()
        s = Saved(path, ["x"])
        with contextlib.redirect_stdout(io.StringIO()):
            s.run(["cold"], start("cold"), cold=True)
            s.run(["a"], start("a"))
            if first:
                check("a new run: the cold start, then the tries", ran == ["cold", "a"], ran)
                continue
            check("a run that goes on and starts nothing new: no start at all", ran == [], ran)
            s.run(["b"], start("b"))
            s.run(["c"], start("c"))
        check("a run that goes on fills the file cache once more before its first new try", ran == ["cold", "b", "c"] and s.kept.keys() == {'["a"]', '["b"]', '["c"]', '["cold"]'},
              (ran, list(s.kept)))


def base_figure():
    got = iter([{"gen": 53.2, "prompt": 616.0}, {"gen": 50.0, "prompt": 430.0}])
    t = fake(lambda c, fill: next(got))
    t.steady("as set up", "turn")
    check("\"as set up\" is the mean of its two starts, as the best is when nothing beat it", t.start is t.best and round(t.start["gen"], 1) == 51.6 and t.start["prompt"] == 523, t.start)


def lending_back():
    t = fake(flat)
    t.go("as set up")
    t.keep(dict(t.best, config=t.changed(*steps.fixed("512")[1:])))
    steps.chunks(t, GTX)
    borrowed = [c for _, c, _ in t.asked[1:] if c["args"].get("--chunk") == "dynamic"]
    left = [k for c in borrowed for k in ("STRATA_PF_LEND", "STRATA_LEND_PREFILL", "STRATA_CARD_KV_GROW") if k in c["set"]]
    check("after a fixed size has won, the pieces that borrow run with lending on again (patch 16)", len(borrowed) > 2 and not left, [c["set"] for c in borrowed])


def drafts_after_none():
    def speeds(c, fill):  # no drafts reads faster and writes the same; every other way writes 10 % more and reads 30 % less
        mtp = c["args"].get("--mtp")
        if mtp == 0:
            return {"gen": 30.0, "prompt": 600.0}
        return {"gen": 30.0, "prompt": 400.0} if mtp is None and len(c["args"]) == 0 else {"gen": 33.0, "prompt": 420.0}

    t = fake(speeds)
    t.go("as set up")
    T.draft_tries(t, GTX, False)
    check("where \"drafts: none\" has won, a way to draft that reads much slower is not kept for a little more writing", t.best["config"]["args"].get("--mtp") == 0, t.best["config"])
    t = fake(lambda c, fill: {"gen": 30.0 + 3 * (c["args"].get("--mtp") == 2), "prompt": 400.0 - 100 * (c["args"].get("--mtp") == 2)})
    t.go("as set up")
    T.draft_tries(t, GTX, False)
    check("where the draft head is on the card, more drafts are judged by writing alone", t.best["config"]["args"].get("--mtp") == 2, t.best["config"])


def several_chats():
    t = fake(flat, ["--draft-skip", "20-35"])
    best = {"args": dict(t.first["args"], **{"--cards": "0,1", "--split": "40,60"}), "set": {}, "extra": []}
    one = T.for_several(best, 4)["args"]
    check("for several chats: no option that is for one chat only", "--draft-skip" not in one and one["--parallel"] == 4, one)
    t.a.joined, t.keep_args = [(0, "a"), (1, "b")], None
    t.best, seen = {"config": best, "gen": 30.0, "prompt": 400.0}, []
    plain, T.Tries = T.Tries, lambda a, first, *x, **kw: seen.append(first) or Stop()
    try:
        T.chats_at_once(t, GTX, 0)
    finally:
        T.Tries = plain
    args = seen[0]["args"]
    check("cards that joined by themselves leave several chats, and the share of layers for them too", "--cards" not in args and "--split" not in args, args)


class Stop:
    """in place of the tries with several chats: its time is up, so nothing is started"""
    def over(self):
        return True

    def say(self, *_):
        pass


def long_prompt():
    t = fake(flat)
    t.go("as set up")
    with contextlib.redirect_stdout(io.StringIO()):
        T.filled_tries(t, GTX, 22500, True, True, {"--chunk": "dynamic"})
    late = {k for _, c, fill in t.asked if fill for k in c["set"]}
    check("switches that change how a prompt is read are tried behind the long one too", {"STRATA_PF_HC", "STRATA_STAGE_EARLY", "STRATA_GEMM_BK"} <= late, sorted(late))


for step in (mean_of_two, goes_on, base_figure, lending_back, drafts_after_none, several_chats, long_prompt):
    step()
sys.exit("tries_check: %d failed" % len(failed) if failed else 0)

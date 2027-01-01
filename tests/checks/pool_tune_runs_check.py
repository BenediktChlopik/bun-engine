#!/usr/bin/env python3
"""How "cluster tune" measures one model over all PCs (pool_tune_runs.py, issue #135): every setting several times, the median and the spread, a gain only
without overlap, the start measured again, logs of failed tries kept, and what the engine says about the time of a token. No engine, no GPU, no network."""
import glob
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import pool_tune as P  # noqa: E402
import pool_tune_rpc as R  # noqa: E402
import pool_tune_runs as stat  # noqa: E402
import pool_tune_use  # noqa: E402

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def runs(*totals, mean=50.0, wait=5.0):
    return [{"mean": mean, "total": t, "wait": wait} for t in totals]


def figures():
    check("by itself every setting is measured 3 times", stat.RUNS == 3, stat.RUNS)
    got = runs(10, 30, 12)
    check("the median and the spread are said", stat.median(got)["total"] == 12 and "median of 3" in stat.told(got) and "12.0 tok/s together (10.0 to 30.0)" in stat.told(got), stat.told(got))
    old = runs(20, 21, 22)
    check("a gain: every run is better than every run of the best", stat.clearly(runs(25, 26, 27), old))
    check("... none while the runs overlap, also with a much better median", not stat.clearly(runs(21, 30, 31), old))
    check("... none within chance, nor where something else gets notably worse", not stat.clearly(runs(22.1, 22.2, 22.3), runs(22, 22, 22))
          and not stat.clearly(runs(30, 31, 32, mean=60.0), old) and not stat.clearly(runs(30, 31, 32, wait=9.0), old))
    check("... also by the time for an answer alone", stat.clearly(runs(20, 21, 22, mean=40.0), old))
    check("the prompts are the same in every run, but not where chats stay on the SSD", stat.prompts(["--split", "1,2"]) == "tune" and stat.prompts(["--shelf", "8"]) != "tune")


class Fake(R.Tuner):
    """R.Tuner with made-up figures in place of the cluster"""

    def __init__(self, minutes=0, made=None):
        a = type("A", (), {"minutes": minutes, "lossy": False, "allow_drop": False})
        super().__init__(a, {"pcs": {"files": "me@files", "helpers": ["me@help"]}}, "qwen")
        self.made, self.ran = made or {}, []

    def once(self, config):
        self.ran.append(config["users"])
        got = self.made.get(config["users"], [20.0])
        total = got[self.ran.count(config["users"]) % len(got)]
        return {"error": "it broke"} if total is None else {"mean": 50.0, "total": total, "wait": 5.0}


def search(d):
    made = {None: [20.0, 21.0, 22.0], 2: [21.0, 40.0, 41.0], 3: [30.0, 31.0, 32.0], 5: [None]}
    t = Fake(made=made)
    t.saved = P.Saved("about", True, "state.json")
    t.start(dict(R.START))
    check("the start is measured 3 times", t.ran == [None] * 3 and t.result["total"] == 21.0, t.ran)
    check("a setting with overlapping runs is measured 3 times and not taken", not t.go("two chats", users=2) and t.ran.count(2) == 3 and t.best["users"] is None, t.ran)
    check("... one without overlap is", t.go("three chats", users=3) and t.best["users"] == 3 and t.result["total"] == 31.0, t.best)
    check("a setting that does not start is not taken", not t.go("five chats", users=5) and t.ran.count(5) == 1, t.ran)
    before = len(t.ran)
    t.go("four chats", users=4)
    t.go("six chats", users=6)
    check("after 5 tries the start is measured once more", t.ran[before:].count(None) == 1 and t.extra["again"], t.ran)
    t.until, n = 1, len(t.ran)  # the time is up
    check("after the time is up no new try begins", not t.go("seven chats", users=7) and t.cut and len(t.ran) == n, t.ran[n:])
    u = Fake(made=made)
    u.saved = P.Saved("about", True, "state.json")
    u.start(dict(R.START))
    u.over = lambda: bool(u.ran.count(3))
    check("time that runs out between the runs of a try: not judged", not u.go("three chats", users=3) and u.cut and u.ran.count(3) == 1 and u.best["users"] is None, u.ran)
    v = Fake(made=made)
    v.saved = P.Saved("about", False, "state.json")
    v.start(dict(R.START))
    check("... and the next call measures only what is missing", v.go("three chats", users=3) and v.ran == [3, 3], v.ran)


def logs(d):
    file = d + "/rpc.log"
    for i in range(stat.KEPT_LOGS + 3):
        with open(file, "w") as f:
            f.write("try %d" % i)
        path = stat.keep_log(file)
    kept = glob.glob(d + "/rpc-failed-*.log")
    with open(path) as f:
        last = f.read()
    check("the logs of the last failed tries are kept", len(kept) == stat.KEPT_LOGS and path in kept and last == "try %d" % (stat.KEPT_LOGS + 2), kept)


def per_token():
    head = "[10:00:00] rpc-times: %d tokens written, %s ms each (9.0 tok/s). Per token:"
    worker = "[10:00:00] rpc-times:   worker 127.0.0.1:50053: computes 10.0 ms, %s, does nothing for %s ms; CPU experts ? ms; drive: ? ms stalled, ? MB read; ? pages swapped in"
    mine = "[10:00:00] rpc-times:   this PC: %s ms without waiting for a worker; CPU experts 1.0 ms; drive: 0.0 ms stalled, 0.00 MB read; 4 pages swapped in"
    said = [head % (64, "100.0"), mine % "30.0", worker % ("network 6.0 ms", "90.0"), "other", head % (192, "200.0"), mine % "10.0",
            worker % ("partly beside this PC (it waited 3.0 ms; the network does not show)", "70.0")]
    got = pool_tune_use.token_times(said, {"127.0.0.1:50053": "me@help"}, "me@files")
    check("the engine's times: one line for each PC, weighed by the tokens, unknown counters left out", len(got) == 3 and got[0].startswith("per token: 175.0 ms over 256")
          and "me@files" in got[1] and "itself 15.0" in got[1] and "pages swapped in 4.0" in got[1]
          and got[2].split() == "me@help computes 10.0, does nothing 75.0, network 6.0".split(), got)
    check("... and nothing without such lines", pool_tune_use.token_times(["ready"], {}, "x") == [])


def clocks():
    look = lambda mhz, temp, state: pool_tune_use.read(["gpu: 50.0, 40, 100, 6144, %s, %s, %s" % (mhz, temp, state)])
    got = pool_tune_use.told([look(1900, 60, "P0"), look(300, 81, "P8")])
    check("each card's clock, temperature and power state", got["mhz"] == 1100 and got["low"] == 300 and got["temp"] == 81 and got["pstate"] == "P0/P8"
          and "1100 MHz (lowest 300), 81 C, P0/P8" in pool_tune_use.words(got), got)
    got = pool_tune_use.told([look("[N/A]", "[N/A]", "[N/A]")])
    check("... a card that does not say is left out", "mhz" not in got and "pstate" not in got and got["watts"] == 50, got)


with tempfile.TemporaryDirectory() as d:
    P.STATE = d
    figures()
    search(d)
    logs(d)
    per_token()
    clocks()
print("%d failed" % len(failed))
sys.exit(bool(failed))

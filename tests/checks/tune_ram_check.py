#!/usr/bin/env python3
"""rusting tune and the RAM: when is a setting kept, given how fast it is and how often the PC had to wait for the SSD with it. The tries are made
up; no engine starts."""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
tmp = tempfile.mkdtemp()
os.environ.update(RUSTING_DIR=tmp, TUNE_VMSTAT=tmp + "/vmstat")
import rusting_tune as T  # noqa: E402

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


check("no count where the system gives none", T.ssd_waits() is None)
with open(tmp + "/vmstat", "w") as f:
    f.write("pgfault 99\npgmajfault 4250\npswpin 7\n")
check("the count is the system's major page faults", T.ssd_waits() == 4250)
check("notably more: by half again and by 2000 at least", T.notably({"waits": 9000}, {"waits": 3000}) and not T.notably({"waits": 3900}, {"waits": 3000})
      and not T.notably({"waits": 1500}, {"waits": 10}) and not T.notably({"waits": 9000}, {}) and not T.notably({}, {"waits": 1}))


def tries(*runs, best=(30.0, 300.0, 10000), noise=1.0):
    """a tuner whose next measurements are `runs`, (gen, prompt, waits) each; returns (kept, what was said, the best)"""
    made = lambda gen, prompt, waits: dict({"gen": gen, "prompt": prompt, "config": {"args": {}, "set": {"X": str(gen)}, "extra": []}, "label": "x", "fill": 0},
                                           **({} if waits is None else {"waits": waits}))
    t, said, left = T.Tries(type("A", (), {"tokens": 8})(), {"args": {}, "set": {}, "extra": []}, "ram"), [], list(runs)
    t.noise = noise
    t.say = lambda *text: said.append(" ".join(map(str, text)))
    first = made(*best)
    t.keep(dict(first, turn=T.turn(first)))

    def measure(label, c, fill=0, again=0, **_):
        r = made(*left.pop(0))
        r = dict(r, turn=T.turn(r), config=c)
        t.results.append(r)
        return r

    t.measure = measure
    kept = t.go("a setting", env={"X": "1"})
    return kept, " | ".join(said), t.best


kept, said, best = tries((30.0, 300.0, 3000), (30.1, 299.0, 3200))
check("as fast and the PC waits far less often: kept, measured twice, and it says why", kept and "as fast" in said and "instead of 10000" in said and best["waits"] == 3100, said)
kept, said, _ = tries((30.0, 300.0, 9000))
check("as fast and only a little less waiting: no gain", not kept and "best" not in said, said)
kept, said, _ = tries((28.0, 280.0, 500))
check("slower is not kept for the RAM's sake", not kept, said)
kept, said, _ = tries((30.6, 306.0, 30000), (30.6, 306.0, 30000))
check("faster by little, but the PC waits three times as often: not kept, and it says so", not kept and "faster by little" in said and "RAM is short" in said, said)
kept, said, _ = tries((33.0, 330.0, 30000), (33.0, 330.0, 30000))
check("clearly faster wins, whatever the waiting", kept and "<- best" in said and "waits for the SSD 30000 times" in said, said)
kept, said, _ = tries((30.6, 306.0, 11000), (30.6, 306.0, 11000))
check("faster by little without more waiting: kept as before", kept, said)
kept, said, _ = tries((30.6, 306.0, None), (30.6, 306.0, None), best=(30.0, 300.0, None))
check("a system without the count: speed alone, as before", kept and "SSD" not in said, said)
kept, said, _ = tries((30.0, 300.0, 3000), noise=1.0, best=(30.0, 300.0, None))
check("... and nothing is kept for the RAM's sake there", not kept, said)
kept, said, _ = tries((28.6, 286.0, 3000), (31.0, 310.0, 3000), noise=1.08)
check("on a PC whose runs differ by 8 %, a little less speed is as fast", kept and "as fast" in said, said)
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

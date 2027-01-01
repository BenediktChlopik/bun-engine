#!/usr/bin/env python3
"""A game wins: guard() kills the cluster's engine at once, and taken_over() leaves the PC out. No card, model or second PC."""
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts")
import script_folders  # noqa: E402,F401
import rusting_cluster_guard as guarding  # noqa: E402

failed = 0


def check(what, ok):
    global failed
    failed += not ok
    print("%-4s %s" % ("ok" if ok else "FAIL", what))


with tempfile.TemporaryDirectory() as d:
    fake = d + "/rustingstrata"  # a process that looks like the engine
    engine = subprocess.Popen(["bash", "-c", 'exec -a %s bash -c "sleep 60; true" x --rpc' % fake])
    alone = subprocess.Popen(["bash", "-c", 'exec -a %s bash -c "sleep 60; true" x serve' % fake])
    time.sleep(0.5)
    check("the cluster's engine is found", engine.pid in guarding.ours_on_card())
    check("an engine of one PC alone is not", alone.pid not in guarding.ours_on_card())
    kill = os.kill  # only the process of this check: a real cluster may run on this PC
    os.kill = lambda pid, sig: pid == engine.pid and kill(pid, sig)
    guarding.end_now()
    os.kill = kill
    try:
        check("the engine is killed at once", engine.wait(2) == -9)
    except subprocess.TimeoutExpired:
        check("the engine is killed at once", False)
        engine.kill()
    check("the other one goes on", alone.poll() is None)
    alone.kill()


class Cluster:
    why = None

    def look_at(self, a, pc):
        return self.why


a = type("A", (), {"other": "me@there"})()
away = {}
check("no game, no answer lost: nothing is left out", not guarding.taken_over(Cluster(), a, away, {}, None) and not away)
check("a game on the engine's PC: it is left out", guarding.taken_over(Cluster(), a, away, {"me@there": "a Steam game"}, None) and away == {"me@there": "a Steam game"})
off, away = Cluster(), {}
off.why = "it does not answer"
check("the engine's PC is off: it is left out", guarding.taken_over(off, a, away, {}, None) and away == {"me@there": "it does not answer"})
print("%d failed" % failed)
sys.exit(1 if failed else 0)

#!/usr/bin/env python3
"""What each PC uses under the load of a tune: the counters of two looks become per cent, GB and MB/s, and the shell loop runs here with a stand-in nvidia-smi."""
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ["POOL_TUNE_PACE"] = "0.2"
import script_folders  # noqa: E402, F401
import pool_tune_use as use  # noqa: E402

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)[-4000:]))
    if not ok:
        failed.append(name)


def look(up, busy, core, read, received):
    ticks = 1000 * (1 + (up > 100))  # the counters of all time only grow
    return use.read(["up: %d 0" % up, "cpu  %d 0 0 %d 0 0 0 0 7 7" % (busy, ticks - busy), "cpu0 %d 0 0 %d 0 0 0 0" % (core, ticks - core), "cpu1 0 0 0 %d 0 0 0 0" % ticks,
                     "MemTotal:       16777216 kB", "MemAvailable:    4194304 kB", "SwapTotal: 2097152 kB", "SwapFree: 1048576 kB",
                     "net: lo 999999999 0 0 0 0 0 0 0 999999999 0", "net: enp5s0 %d 0 0 0 0 0 0 0 0 0" % received,
                     "disk: 8 0 sda 0 0 %d 0 0 0 0 0 0 0" % read, "disk: 8 1 sda1 0 0 999999 0 0 0 999999 0 0 0", "gpu: 120.0, [N/A], 5400"])


got = use.told([look(100, 0, 0, 0, 0), look(102, 250, 900, 3906250, 500000000)])
check("two looks: the card's watts, processor and busiest core, RAM, swap", [got.get(k) for k in ("watts", "cpu", "core", "ram", "of", "swap")] == [120, 25, 90, 12.0, 16.0, 1.0], got)
check("... whole disks only, and not what stays inside the PC", [got.get(k) for k in ("read", "wrote", "in", "out")] == [1000, 0, 250, 0], got)
check("... a card that does not say how busy it is is left out", "card" not in got, got)
check("one look says what it can", use.told([look(100, 0, 0, 0, 0)]).get("ram") == 12.0 and "cpu" not in use.told([look(100, 0, 0, 0, 0)]))
check("nothing read is said as that", use.words({}) == "nothing could be read")

tmp = tempfile.mkdtemp()
with open(os.path.join(tmp, "nvidia-smi"), "w") as f:
    f.write('#!/bin/sh\necho "88.0, 97, 5400"\n')
os.chmod(os.path.join(tmp, "nvidia-smi"), 0o755)
os.environ["PATH"] = tmp + os.pathsep + os.environ["PATH"]
meter = use.Meter({"here": (None, 0)})
time.sleep(1.5)
got = meter.stop().get("here", {})
check("the loop runs and ends", got.get("card") == 97 and got.get("of", 0) > 0 and "cpu" in got and all(p.poll() is not None for p in meter.procs), got)
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

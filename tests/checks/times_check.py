#!/usr/bin/env python3
"""Check of the times of each PC on the web page (scripts/cli/cli_times.py): what is read from the engine's "rpc-times:" lines (patch 71), that a
value that is not there stays empty, and which PC a line is about. Made-up lines; no engine, no card, no network."""
import os
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts")
import script_folders  # noqa: E402,F401

import cli_times as T  # noqa: E402

bad = 0
# the forms of report() in patch 71
REPORT = """rpc-times: 64 tokens written, 40.0 ms each (25.0 tok/s). Per token:
rpc-times:   this PC: 12.0 ms without waiting for a worker; CPU experts 1.0 ms; drive: 0.0 ms stalled, 0.00 MB read; 0 pages swapped in
rpc-times:   worker 127.0.0.1:50052: computes 10.0 ms, network 3.0 ms, does nothing for 30.0 ms; CPU experts 0.5 ms; drive: 6.0 ms stalled, 0.20 MB read; 2 pages swapped in
rpc-times:   worker 127.0.0.1:50053: computes 20.0 ms, partly beside this PC (it waited 8.0 ms; the network does not show), does nothing for 20.0 ms; CPU experts ? ms; drive: ? ms stalled, ? MB read; ? pages swapped in"""


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:900]))


def main():
    got = T.last_report(REPORT.splitlines())
    this, mine, third = got["pcs"]
    check("the speed of the report", (got["tok_s"], got["ms"]) == (25.0, 40.0), got)
    check("the PC that writes: busy, and waiting for the rest", (this["pc"], this["writes"], this["computes"], this["idle"], this["network"]) == ("PC with the model files", True, 12.0, 28.0, None), this)
    check("a worker", (mine["pc"], mine["computes"], mine["network"], mine["idle"], mine["cpu"], mine["drive"], mine["read_mb"], mine["swapped"]) == ("this PC", 10.0, 3.0, 30.0, 0.5, 6.0, 0.2, 2), mine)
    check("what a line does not say is empty", (third["pc"], third["network"], third["cpu"], third["drive"], third["swapped"], third["computes"]) == ("helper 1", None, None, None, None, 20.0), third)
    check("what took longest, and what else holds a PC up", got["most"] == "computing on helper 1, this PC swaps, the drive of this PC stalls it", got["most"])
    log = ["a line", "== 2027-01-01 03:00  bin/bun-engine cluster --rusting me@files --helper me@old -- --x", *REPORT.replace("25.0 tok", "20.0 tok").splitlines(),
           "== 2027-01-01 04:10  bin/bun-engine cluster --rusting me@files --helper me@third", *REPORT.splitlines()]
    got = T.last_report(log)
    check("the last report, with the time and the PCs of its line above", got["when"] == "2027-01-01 04:10" and got["tok_s"] == 25.0 and [p["pc"] for p in got["pcs"]] == ["me@files", "this PC", "me@third"], got)
    got = T.last_report(log[:-1])
    check("a report that is still being written: the PCs that are there", [p["pc"] for p in got["pcs"]] == ["me@files", "this PC"], got)
    check("nothing to report: none", T.last_report(["rpc-times: no answer"]) is None and T.last_report([]) is None and T.last_report(REPORT.splitlines()[:1]) is None)
    check("another address stays as it is", T.name_of("192.168.1.5:50053", []) == "192.168.1.5:50053")
    with tempfile.TemporaryDirectory() as d:
        with open(d + "/cluster.log", "w") as f:
            f.write("x\n" * T.TAIL + REPORT + "\n")
        got = T.info([("now", d + "/cluster.log", ["--rusting", "me@files"], ""), ("pool", d + "/cluster.log", [], "me@laptop"), ("gone", d + "/none.log", [], "")])
        check("from the end of a long log; a log that is not there is left out", [x["source"] for x in got] == ["now", "pool"]
              and [got[0]["pcs"][0]["pc"], got[1]["pcs"][0]["pc"]] == ["me@files", "me@laptop"], got)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

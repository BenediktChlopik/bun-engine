#!/usr/bin/env python3
"""scripts/servers/status_helper.py, the web page's process for "status --json": one process for many answers, a new one after a change of the code or
after it ended, and None (web.py then runs the tool) where it does not start"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts/servers")
import status_helper as H  # noqa: E402

ok = True


def check(name, good, note=""):
    global ok
    ok = ok and bool(good)
    print("%s %s%s" % ("ok  " if good else "FAIL", name, "" if good else "\n     " + str(note)))


with tempfile.TemporaryDirectory() as d:
    os.environ["BUN_ENGINE_STATE"] = d
    h = H.Helper()
    try:
        got = h.status()
        check("it answers as the tool does", got and got[0] == 0 and "services" in json.loads(got[1]), got)
        first = h.process.pid
        check("... with the same process the next time", h.status()[0] == 0 and h.process.pid == first)
        real = H.code_stamp
        H.code_stamp = lambda: ("changed",)
        check("a changed tool: a new process", h.status()[0] == 0 and h.process.pid != first)
        H.code_stamp = real
        h.status()
        h.process.kill()
        h.process.wait()
        check("one that ended: a new process", h.status()[0] == 0)
        h.stop()
        H.SELF = d + "/nothing.py"
        check("one that does not start: None, and not tried again at once", h.status() is None and h.status() is None and h.process is None)
    finally:
        h.stop()

print("[%s] status_helper" % ("PASS" if ok else "FAIL"))
raise SystemExit(not ok)

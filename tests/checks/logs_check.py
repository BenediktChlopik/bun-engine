#!/usr/bin/env python3
"""Check of "logs all" (scripts/cli/cli_logs.py), what the terminal on the web page shows: with made-up logs, no server. A second."""
import json
import os
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:700]))


def main():
    with tempfile.TemporaryDirectory() as d:
        os.environ["BUN_ENGINE_STATE"] = d
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")

        def write(name, text, how="a", ago=0):
            with open("%s/%s.log" % (d, name), how) as f:
                f.write(text)
            os.utime("%s/%s.log" % (d, name), (time.time() - ago,) * 2)

        def cli(*args):
            r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "logs", "all", *args], env=env, capture_output=True, text=True, timeout=30)
            return r.returncode, r.stdout + r.stderr

        def look(places="", *more):
            got = json.loads(cli("--json", *(["--from", places] if places else []), *more)[1])
            return [tuple(x) for x in got["lines"]], got["places"]

        check("nothing there: it says so", "no model has written" in cli()[1] and look() == ([], ""))
        write("qwen", "".join("line %d\n" % i for i in range(60)), ago=10)
        write("pool-muse", "\x1b[32mloading\x1b[0m\n 10 %\r 50 %\r100 %\n", ago=5)
        write("web", "the page\n")
        write("embed", "from last week\n", ago=8 * 86400)
        lines, places = look("", "-n", "3")
        check("the last lines of each, the one that wrote last at the end; not the page, not old logs", [n for n, _ in lines] == ["qwen"] * 3 + ["pool:muse"] * 2 and lines[2][1] == "line 59", lines)
        check("... without colors, and a line that was written over and over in its last form", [t for n, t in lines if n == "pool:muse"] == ["loading", "100 %"], lines)
        check("nothing new", look(places)[0] == [])
        write("qwen", "new\nhalf a li")
        lines, places = look(places)
        check("only what is new, and only whole lines", lines == [("qwen", "new")], lines)
        write("qwen", "ne\n")
        lines, places = look(places)
        check("... the rest of the line comes when it is whole", lines == [("qwen", "half a line")], lines)
        write("muse", "hello\n")
        lines, places = look(places)
        check("a model that joins", lines == [("muse", "hello")], lines)
        write("qwen", "started anew\n", "w")
        lines, places = look(places)
        check("a log that began anew is read from its first line", lines == [("qwen", "started anew")], lines)
        write("qwen", "x" * 5000 + "\n" + "y\n" * 100000)
        lines, places = look(places)
        check("much at once: the end of it", 1000 < len(lines) < 40000, len(lines))
        code, out = cli("-n", "1")
        check("in the terminal the name stands before the line", code == 0 and "pool:muse  100 %" in out, out[-300:])
        check("a place that cannot be is refused", cli("--json", "--from", "../../etc=1")[0] != 0)
    print("all passed" if not bad else "%d failed" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

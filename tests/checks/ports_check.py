#!/usr/bin/env python3
"""scripts/tools/ports.py is the only place where a standard port is written as a number: no two servers share one, and no script or the tool itself
names one of them again as a default."""
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import ports  # noqa: E402

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


check("no two servers have the same standard port", len(set(ports.ALL.values())) == len(ports.ALL) == 14, ports.ALL)
numbers = "|".join(str(p) for p in ports.ALL.values())
# a default written out: default=8080, "port": 8080, "--port": 8080 or "8080", PORT = 50052, .get("port", 8000)
again = re.compile(r"""(default=|"(?:--)?(?:[a-z]+-)?port":\s*"?|PORT\s*=\s*|get\("port",\s*|else\s+")(%s)\b""" % numbers)
found = []
for path in sorted(glob.glob(ROOT + "/scripts/*.py") + glob.glob(ROOT + "/scripts/*/*.py")) + [ROOT + "/bin/bun-engine"]:
    if path.endswith("/ports.py"):
        continue
    with open(path) as f:  # not the help texts: they have to show the numbers
        code = re.sub(r'''(?s)""".*?"""''', lambda m: "\n" * m[0].count("\n"), f.read())
    found += ["%s:%d: %s" % (os.path.relpath(path, ROOT), n, line.strip()[:120]) for n, line in enumerate(code.split("\n"), 1) if again.search(line)]
check("no script and not the tool write a standard port again", not found, "\n".join(found))
r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "help", "--json"], capture_output=True, text=True)
import json  # noqa: E402
servers = json.loads(r.stdout)["servers"] if r.returncode == 0 else {}
check("the tool's servers have the ports of the table", servers and servers["embed"]["port"] == ports.EMBED and servers["web"]["port"] == ports.WEB
      and servers["share"]["port"] == ports.SHARE and servers["diet"]["port"] == ports.DIET and servers["qwen"]["port"] == ports.ENGINE, r.stdout[:300] + r.stderr[:300])
r = subprocess.run([sys.executable, ROOT + "/scripts/servers/read_ahead.py", "--help"], capture_output=True, text=True)
check("rusting ahead: its port and the engine's come from the table", r.returncode == 0 and ":%d" % ports.ENGINE in r.stdout, r.stdout[-400:] + r.stderr[-300:])
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

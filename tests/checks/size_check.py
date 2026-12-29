#!/usr/bin/env python3
"""No function of scripts/, bin/ and benchmarks/ has more than 80 lines. A longer one is cut into named steps (AGENTS.md, Layout)."""
import ast
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIMIT = 80
files = [f for f in subprocess.run(["git", "-C", ROOT, "ls-files", "--cached", "--others", "--exclude-standard", "scripts", "bin/bun-engine", "benchmarks"],
                                   capture_output=True, text=True).stdout.split("\n") if f.endswith(".py") or f == "bin/bun-engine"]
long, count = [], 0
for f in files:
    if not os.path.isfile(ROOT + "/" + f):
        continue
    with open(ROOT + "/" + f) as source:
        tree = ast.parse(source.read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            count += 1
            size = node.end_lineno - node.lineno + 1
            if size > LIMIT:
                long.append((size, "%s:%d" % (f, node.lineno), node.name))
for size, where, name in sorted(long, reverse=True):
    print("FAIL %d lines: %s in %s" % (size, name, where))
print("%s %d functions, none above %d lines" % ("ok  ", count, LIMIT) if not long else "%d of %d functions are longer than %d lines" % (len(long), count, LIMIT))
sys.exit(1 if long else 0)

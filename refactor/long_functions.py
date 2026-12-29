#!/usr/bin/env python3
"""long_functions.py [LINES]: the functions of scripts/ and bin/ with more than LINES lines (80), longest first"""
import ast
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
limit = int(sys.argv[1]) if sys.argv[1:] else 80
files = [f for f in subprocess.run(["git", "-C", ROOT, "ls-files", "scripts", "bin/bun-engine", "benchmarks"], capture_output=True, text=True).stdout.split("\n")
         if f.endswith(".py") or f == "bin/bun-engine"]
found, count = [], 0
for f in files:
    for node in ast.walk(ast.parse(open(ROOT + "/" + f).read())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            count += 1
            size = node.end_lineno - node.lineno + 1
            if size > limit:
                found.append((size, "%s:%d" % (f, node.lineno), node.name))
for size, where, name in sorted(found, reverse=True):
    print("%4d  %-48s %s" % (size, where, name))
print("%d of %d functions have more than %d lines" % (len(found), count, limit))

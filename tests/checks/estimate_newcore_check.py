#!/usr/bin/env python3
"""benchmarks/estimate_newcore.py: the "What if?" share of different experts changes the experts' time only, and nothing unless it is asked for."""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmarks"))
import estimate_newcore as E

assert E.PAPER.keys() == E.DISTINCT.keys() and E.PAPER[4] == round(21.9 / 32, 2)
base, part = E.step(4, 8)
assert E.step(4, 8, share=E.DISTINCT) == (base, part)
new, other = E.step(4, 8, share=E.PAPER)
assert new < base and [k for k in part if part[k] != other[k]] == ["experts"]
assert abs(other["experts"] / part["experts"] - E.PAPER[8] / E.DISTINCT[8]) < 1e-9
print("estimate_newcore_check: ok")

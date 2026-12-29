#!/usr/bin/env python3
"""The proposing half of "bin/bun-engine math": Func-JEPA on the processor. It guesses formulas; scripts/tools/math_core.py checks every one.

A process of its own, started by scripts/tools/math_tool.py with the Python of runs/math/venv. It loads the weights once (about 480 MB), answers
one JSON line on stdout per JSON line on stdin, and ends by itself after ten minutes without a question, so that the RAM is free again.

  {"kind": "antiderivative", "windows": [{"shift": 0, "f": "x*exp(x)"}]}         f(x + shift): an antiderivative of it
  {"kind": "regress", "windows": [{"shift": 0, "scale": 1, "y": [64 numbers]}]}  a formula for values at the 64 points of math_core.nodes()
  {"kind": "fit", "x": [...], "y": [...]}                                        a formula for measured points
Answer: {"proposals": [{"formula": "...", "shift": 0, "scale": 1, "integral": true}]}

Func-JEPA: https://github.com/amorarc/Func-JEPA, MIT licence, (c) 2026 Alejandro Moreno Arcas (arXiv 2611.19542).
"""
import json
import math
import os
import select
import sys

IDLE = 600  # seconds


def threads():
    """half the cores: the engine wants the others"""
    return max(1, min(6, (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 2) // 2))


class Proposer:
    def __init__(self, folder):
        import torch
        torch.set_num_threads(threads())
        from fjepa import FuncJEPA
        self.model = FuncJEPA.from_pretrained(folder, device="cpu")

    def __call__(self, q):
        return {"antiderivative": self.antiderivative, "regress": self.regress, "fit": self.fit}[q["kind"]](q)

    def antiderivative(self, q):
        for w in q["windows"]:
            formula, sure = self.model.antiderivative(w["f"])
            if formula is not None:
                yield {"formula": str(formula), "shift": w["shift"], "integral": True}
            if sure:  # Func-JEPA's own check passed: math_core makes its own, but the other windows can rest
                return

    def regress(self, q):
        for w in q["windows"]:
            formula = self.formula(w["y"])
            if formula is not None:
                yield {"formula": str(formula), "shift": w["shift"], "scale": w["scale"]}

    def formula(self, values):
        """the values, brought to a size it was trained on, as a formula of x on [-pi, pi]"""
        import numpy as np
        y = np.asarray(values, float)
        top = float(np.abs(y).max())
        ten = 10.0 ** round(math.log10(top)) if top and not 0.1 <= top <= 500 else 1.0
        found = self.model.regress(y / ten)
        return found if found is None or ten == 1 else found * (int(ten) if ten > 1 else ten)

    def fit(self, q):
        import numpy as np
        import sympy as sp
        from scipy.interpolate import PchipInterpolator
        from scipy.optimize import least_squares
        from fjepa.tokenizer import X

        x, y = np.asarray(q["x"], float), np.asarray(q["y"], float)
        between, spots = PchipInterpolator(x, y), np.asarray(self.model.nodes, float)
        middle, scale = (x[0] + x[-1]) / 2, (x[-1] - x[0]) / (2 * math.pi)
        windows = ([(0.0, 1.0)] if x[0] <= spots[0] and x[-1] >= spots[-1] else []) + [(middle, scale)]
        for shift, stretch in windows:
            found = self.formula(between(np.clip(shift + stretch * spots, x[0], x[-1])))
            if found is None:
                continue
            found = sp.nfloat(found.subs(X, X / stretch - shift / stretch) if (shift, stretch) != (0, 1) else found, 15)
            numbers = sorted(found.atoms(sp.Float), key=str)
            names = sp.symbols("c0:%d" % len(numbers))
            run = sp.lambdify([X] + list(names), found.xreplace(dict(zip(numbers, names))), "numpy")

            def errors(c):
                e = np.broadcast_to(run(x, *c), x.shape) - y
                return np.where(np.isfinite(e), e, 1e6)

            start = np.array([float(n) for n in numbers])
            if 0 < len(start) <= len(x):  # the constants once more, on the real points instead of the interpolated ones
                better = least_squares(errors, start, max_nfev=400).x
                if (errors(better) ** 2).sum() < (errors(start) ** 2).sum():
                    found = found.xreplace({n: sp.Float(float(b), 12) for n, b in zip(numbers, better)})
            yield {"formula": str(found)}


def main():
    out = os.fdopen(os.dup(1), "w")  # the answers; whatever a library prints goes to stderr
    os.dup2(2, 1)
    propose = None
    while select.select([sys.stdin], [], [], IDLE)[0]:
        line = sys.stdin.readline()
        if not line:
            return
        done = []
        try:
            propose = propose or Proposer(sys.argv[1])
            q = json.loads(line)
            for p in propose(q):
                done.append(p)
            answer = {"proposals": done}
        except Exception as e:  # one question that fails does not end the others
            answer = {"proposals": done, "error": "%s: %s" % (type(e).__name__, str(e)[:300])}
        out.write(json.dumps(answer) + "\n")
        out.flush()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The calculating half of "bin/bun-engine math": reads formulas, lets SymPy work, checks every result. No model in here.

One request as JSON on stdin, one answer as JSON on stdout; scripts/tools/math_tool.py starts it once per question, with a limit on time and
memory, because SymPy can hang or fill the RAM. When SymPy gets no further, the answer holds "ask": what a proposer (Func-JEPA,
scripts/tools/math_jepa.py) could be asked. Its proposals come back in "proposals" and are read and checked here like anything else.

"proof" of an answer:
  proven    put back into the question (derivative, substitution) and simplified to exactly 0, and numbers agree too
  checked   only numbers agree, at the points or digits named in "why"
  unproven  nothing confirms it: an approximation, or SymPy's word alone
  wrong     (op check) the two sides differ
Formulas are read by the parser below. SymPy's own reader runs its input as Python, so no text ever gets to it.
"""
import json
import math
import random
import re
import signal
import sys
import time

import mpmath  # comes with SymPy
import sympy as sp

# ---- limits: what a request may contain, and how long a step may take

LENGTH, TOKENS, DEPTH = 4000, 800, 60
EXPONENT, BITS, FACTORIAL = 1000, 20000, 1000
POINTS = 5000


class Wrong(Exception):
    """what the asker has to change"""


class Late(BaseException):
    """a step took too long; not an Exception, or SymPy's own "except Exception" would swallow it"""


class Clock:
    def __init__(self, seconds):
        self.end = time.monotonic() + seconds

    def left(self):
        return self.end - time.monotonic()

    def run(self, seconds, work, otherwise=None):
        """work(), or `otherwise` when it takes longer than `seconds`, or fails"""
        seconds = min(seconds, self.left())
        if seconds <= 0.05:
            return otherwise

        def ring(*_):
            raise Late()

        before = signal.signal(signal.SIGALRM, ring)
        try:
            signal.setitimer(signal.ITIMER_REAL, seconds, 0.5)
            try:
                return work()
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        except (Late, RecursionError, MemoryError):
            return otherwise
        except Wrong:
            raise
        except Exception:  # SymPy raises nearly everything: "I cannot do this one"
            return otherwise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, before)


# ---- reading a formula

def _log(x, base=None):
    return sp.log(x) if base is None else sp.log(x) / sp.log(base)


def _whole(name, function, places=1):
    def run(*args):
        if any(a.is_number and (not a.is_finite or abs(a) > FACTORIAL) for a in args):
            raise Wrong("%s of a number over %d" % (name, FACTORIAL))
        return function(*args)
    run.places = (places,)
    return run


_log.places = (1, 2)
FUNCTIONS = {n: getattr(sp, n) for n in (
    "sin cos tan cot sec csc asin acos atan acot asec acsc sinh cosh tanh coth asinh acosh atanh exp sqrt cbrt sign floor ceiling erf erfc erfi "
    "Ei Si Ci li LambertW").split()}
FUNCTIONS.update({"arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan, "arsinh": sp.asinh, "arcosh": sp.acosh, "artanh": sp.atanh,
                  "abs": sp.Abs, "Abs": sp.Abs, "sgn": sp.sign, "ceil": sp.ceiling, "ln": _log, "log": _log, "W": sp.LambertW,
                  "factorial": _whole("factorial", sp.factorial), "gamma": _whole("gamma", sp.gamma),
                  "binomial": _whole("binomial", sp.binomial, 2)})
CONSTANTS = {"pi": sp.pi, "e": sp.E, "E": sp.E, "I": sp.I, "oo": sp.oo, "inf": sp.oo, "infinity": sp.oo}
SIGNS = str.maketrans({"−": "-", "–": "-", "·": "*", "×": "*", "⋅": "*", "÷": "/", "π": " pi ", "∞": " oo ", "√": " sqrt", "²": "^2",
                       "³": "^3", "’": "'", "′": "'", "″": "''", "[": "(", "]": ")", "{": "(", "}": ")"})
TOKEN = re.compile(r"\s*(?:(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>[^\W\d]\w*)(?P<primes>'*)|(?P<sign>\*\*|[-+*/^(),!]))")


def symbol(name, real=True):
    if len(name) > 24:
        raise Wrong("name too long: %s..." % name[:24])
    return sp.Symbol(name, real=True) if real else sp.Symbol(name)


def power(base, exponent):
    """base^exponent, unless writing the number out would never end"""
    if exponent.is_number and exponent.is_real and abs(exponent) > EXPONENT and not (base.is_number and exponent.is_infinite):
        raise Wrong("exponent over %d" % EXPONENT)
    if base.is_Rational and exponent.is_Rational and max(abs(base.p), base.q).bit_length() * abs(exponent) > BITS:
        raise Wrong("a number with more than %d digits" % (BITS * 0.3))
    return sp.Pow(base, exponent)


class Reader:
    """text -> SymPy. + - * / ^ ** ! ( ), 2x and 2(x+1) as products, the functions and constants above, every other name is a variable.
    unknown: ("y", "x") reads y, y', y'', y(x) as the function y of x and its derivatives."""

    def __init__(self, text, real=True, unknown=None):
        if not isinstance(text, str) or not text.strip():
            raise Wrong("a formula is missing")
        if len(text) > LENGTH:
            raise Wrong("a formula of more than %d characters" % LENGTH)
        text = text.translate(SIGNS)
        self.real, self.unknown, self.depth, self.at, self.tokens = real, unknown, 0, 0, []
        place = 0
        while text[place:].strip():
            m = TOKEN.match(text, place)
            if not m:
                raise Wrong("cannot read \"%s\"" % text[place:place + 20].strip())
            self.tokens.append((m.lastgroup if m.lastgroup != "primes" else "name", m["number"] or m["name"] or m["sign"], len(m["primes"] or "")))
            place = m.end()
        if len(self.tokens) > TOKENS:
            raise Wrong("a formula of more than %d parts" % TOKENS)

    def read(self):
        value = self.expression(0)
        if self.at < len(self.tokens):
            raise Wrong("cannot read on at \"%s\"" % self.tokens[self.at][1])
        if value.has(sp.nan, sp.zoo):
            raise Wrong("a division by zero")
        return value

    def peek(self):
        return self.tokens[self.at] if self.at < len(self.tokens) else ("end", "the end", 0)

    def take(self, sign=None):
        token = self.peek()
        if sign and token[1] != sign:
            raise Wrong("\"%s\" expected, not \"%s\"" % (sign, token[1]))
        self.at += 1
        return token

    def expression(self, bound):
        self.depth += 1
        if self.depth > DEPTH:
            raise Wrong("more than %d brackets inside each other" % DEPTH)
        left = self.first()
        while True:
            kind, sign, _ = self.peek()
            if sign in ("+", "-") and kind == "sign" and bound < 10:
                self.take()
                right = self.expression(10)
                left = left + right if sign == "+" else left - right
            elif sign in ("*", "/") and bound < 20:
                self.take()
                right = self.expression(20)
                if sign == "/" and right == 0:
                    raise Wrong("a division by zero")
                left = left * right if sign == "*" else left / right
            elif sign in ("^", "**") and bound < 30:
                self.take()
                left = power(left, self.expression(29))
            elif sign == "!":
                self.take()
                left = FUNCTIONS["factorial"](left)
            elif (kind in ("number", "name") or sign == "(") and bound < 20:  # 2x, 2(x+1), (x+1)(x-1)
                left = left * self.expression(20)
            else:
                self.depth -= 1
                return left

    def first(self):
        kind, text, primes = self.take()
        if kind == "number":
            if len(text) > 400 or re.search(r"[eE][+-]?\d{4}", text):
                raise Wrong("a number that is too long")
            return sp.Rational(text)
        if text in ("+", "-"):
            value = self.expression(20)
            return value if text == "+" else -value
        if text == "(":
            value = self.expression(0)
            self.take(")")
            return value
        if kind != "name":
            raise Wrong("a formula cannot go on with \"%s\"" % text)
        if self.unknown and text == self.unknown[0]:
            return self.function(primes)
        if primes:
            raise Wrong("%s' is only for differential equations" % text)
        if text in FUNCTIONS and self.peek()[1] == "(":
            return self.call(text)
        if text in CONSTANTS:
            return CONSTANTS[text]
        if text in FUNCTIONS and text != "W":
            raise Wrong("brackets are missing: %s(...)" % text)
        if self.peek()[1] == "(" and len(text) > 1:
            raise Wrong("unknown function %s" % text)
        return symbol(text, self.real)

    def call(self, name):
        self.take("(")
        args = [self.expression(0)]
        while self.peek()[1] == ",":
            self.take()
            args.append(self.expression(0))
        self.take(")")
        function = FUNCTIONS[name]
        if len(args) not in getattr(function, "places", (1,)):
            raise Wrong("%s with %d values" % (name, len(args)))
        return function(*args)

    def function(self, primes):
        name, variable = self.unknown[0], symbol(self.unknown[1])
        if self.peek()[1] == "(":
            self.take()
            if self.expression(0) != variable:
                raise Wrong("%s of something else than %s" % (name, variable))
            self.take(")")
        value = sp.Function(name, real=True)(variable)
        return value.diff(variable, primes) if primes else value


def read(text, **more):
    try:
        return Reader(text, **more).read()
    except (RecursionError, OverflowError, MemoryError):
        raise Wrong("a formula that is too large")


def sides(text, **more):
    """"a = b" as a - b; without a sign it counts as "= 0" """
    if not isinstance(text, str):
        raise Wrong("an equation is missing")
    parts = re.split(r"==|=", text)
    if len(parts) > 2:
        raise Wrong("more than one = in \"%s\"" % text)
    left = read(parts[0], **more)
    return left - read(parts[1], **more) if len(parts) == 2 else left


def the_variable(expression, name):
    """the variable meant: the named one, x if it is there, the only one there is"""
    if name:
        return symbol(name, True)
    names = sorted(s.name for s in expression.free_symbols)
    if not names or "x" in names:
        return symbol("x")
    if len(names) == 1:
        return symbol(names[0])
    raise Wrong("which variable? %s" % ", ".join(names))


# ---- is it zero? Numbers first, then symbols

def number(expression, digits=30):
    """its value as a complex number of mpmath, or None"""
    value = expression.evalf(digits)
    if not value.is_number or value.has(sp.nan, sp.zoo, sp.oo, -sp.oo) or value.atoms(sp.Integral, sp.Derivative):
        return None
    try:
        return sp.sympify(value)._to_mpmath(digits)
    except (AttributeError, TypeError, ValueError):
        return None


def points(symbols, count, seed=7):
    """values to try, one kind after another: all positive, all negative, mixed"""
    dice = random.Random(seed)
    for k in range(count):
        out = {}
        for s in symbols:
            value = sp.Rational(dice.randint(110, 2900), 1009)
            out[s] = -value if k % 3 == 1 or (k % 3 == 2 and dice.random() < 0.5) else value
        yield out


def zero_at(expression, values):
    """True, False, or None where it has no value"""
    size = 1
    for term in sp.Add.make_args(expression):
        v = number(term.subs(values))
        if v is None:
            return None
        size += abs(v)
    v = number(expression.subs(values))
    return None if v is None else abs(v) <= 1e-18 * size


STEPS = (lambda e: e, sp.expand, lambda e: sp.cancel(sp.together(e)), sp.simplify, lambda e: sp.trigsimp(sp.expand_trig(e)),
         lambda e: sp.simplify(e.rewrite(sp.exp)), lambda e: sp.simplify(sp.expand_log(sp.expand(e))))


def is_zero(expression, clock, where=None, seconds=8):
    """(verdict, why): "proven" | "checked" | "positive" (only for positive values) | "wrong" | "unknown".
    where: a formula; only points where it is real count"""
    if expression == 0:
        return "proven", "both sides are the same"
    symbols = sorted(expression.free_symbols, key=str)
    good, bad = [], []

    def look():
        for values in points(symbols, 48 if symbols else 1):
            if where is not None:
                v = number(where.subs(values), 15)
                if v is None or abs(v.imag) > 1e-12:
                    continue
            same = zero_at(expression, values)
            if same is not None:
                (good if same else bad).append(values)
            if len(good) + len(bad) >= 12:
                return

    clock.run(seconds / 2, look)
    if bad:
        only = bool(good) and all(all(v > 0 for v in b.values()) is False for b in bad) and any(all(v > 0 for v in g.values()) for g in good)
        shown = ", ".join("%s = %s" % (s, sp.N(v, 5)) for s, v in bad[0].items())
        if only and all(all(v > 0 for v in p.values()) is False or p in good for p in good + bad):
            return "positive", "right for positive values, not at %s" % shown
        return "wrong", "the difference is not 0" + (" at " + shown if shown else "")

    def symbols_say():
        for step in STEPS:
            if clock.run(seconds / 4, lambda: step(expression) == 0, False):
                return True
        return False

    if symbols_say():
        return ("proven", "simplified to exactly 0" + (", and %d points agree" % len(good) if symbols and good else "")) if good \
            else ("checked", "simplified to 0, but no point could be calculated")
    if good:
        return "checked", ("0 at %d points to 18 digits, not proven by symbols" % len(good)) if symbols else "0 to 18 digits, not proven by symbols"
    return "unknown", "no point could be calculated"


# ---- answers

def show(expression):
    return str(expression)


def answer(result, proof, why, by="SymPy", **more):
    out = {"result": result if isinstance(result, str) or result is None else show(result), "proof": proof, "why": why, "by": by}
    if isinstance(result, sp.Basic) and not result.has(sp.Integral):
        out["latex"] = sp.latex(result)
    out.update({k: v for k, v in more.items() if v not in (None, "", [])})
    return out


def numeric(v, digits=15):
    """a number as text; its last digits are noise, so whole numbers look whole"""
    return None if v is None else mpmath.nstr(v, digits)


def snapped(expression):
    """0.333333 -> 1/3, 1.570796 -> pi/2: the exact number a fitted one probably stands for"""
    def exact(r):
        near = sp.Rational(r).limit_denominator(64)
        if abs(near - r) <= 1e-5 * max(1, abs(r)):
            return near
        for unit in (sp.pi, sp.sqrt(2), sp.sqrt(3), sp.E, 1 / sp.pi):
            q = sp.Rational(str(sp.N(r / unit, 20))).limit_denominator(24)
            if q and abs(sp.N(q * unit - r)) <= 1e-6 * max(1, abs(r)):
                return q * unit
        return r
    return expression.replace(lambda e: e.is_Rational and e.q > 64, exact)


def proposed(proposals, variable):
    """the formulas of a proposer, in the variable of the question: (formula, as it came?); what cannot be read is left out"""
    for p in proposals or []:
        try:
            formula = read(str(p["formula"]))
        except (Wrong, KeyError, TypeError):
            continue
        shift, scale = sp.Rational(str(p.get("shift", 0))), sp.Rational(str(p.get("scale", 1)))
        back = {symbol("x"): (variable - shift) / scale}
        yield formula.xreplace(back) * (scale if p.get("integral") else 1)
        exact = snapped(formula)
        if exact != formula:
            yield exact.xreplace(back) * (scale if p.get("integral") else 1)


NODES = 64


def nodes():
    """the 64 Gauss-Legendre points on [-pi, pi], where Func-JEPA looks at a function (its FuncJEPA.nodes)"""
    out = []
    for k in range(NODES):
        x = math.cos(math.pi * (k + 0.75) / (NODES + 0.5))
        for _ in range(50):
            p, q = 1.0, 0.0
            for n in range(NODES):
                p, q = ((2 * n + 1) * x * p - n * q) / (n + 1), p
            step = p / (NODES * (x * p - q) / (x * x - 1))
            x -= step
            if abs(step) < 1e-15:
                break
        out.append(x * math.pi)
    return sorted(out)


VOCABULARY = (sp.Add, sp.Mul, sp.Pow, sp.exp, sp.log, sp.sin, sp.cos, sp.tan, sp.atan, sp.Rational, sp.Symbol, type(sp.E), type(sp.pi))


def for_jepa(f, variable):
    """f in the words Func-JEPA knows, with x as the variable; (None, why not) if there are none"""
    if f.free_symbols - {variable}:
        return None, "it only knows formulas of one variable, without letters for constants"
    for old, new in ((sp.sinh, sp.exp), (sp.cosh, sp.exp), (sp.tanh, sp.exp), (sp.coth, sp.exp), (sp.sec, sp.cos), (sp.csc, sp.sin)):
        f = f.rewrite(old, new)
    f = f.replace(sp.cot, lambda a: sp.cos(a) / sp.sin(a))
    if any(not isinstance(e, VOCABULARY) for e in sp.preorder_traversal(f)):
        return None, "it does not know a function in there"
    return f.xreplace({variable: symbol("x")}), None


def real_on(f, shift):
    """is f a real, finite number at all 64 points moved by `shift`?"""
    x = symbol("x")
    try:
        g = sp.lambdify(x, f.xreplace({x: x + shift}), "math")
        return all(abs(float(g(t))) < 1e5 for t in nodes())
    except Exception:  # log of a negative number, division by zero, a complex value, ...
        return False


# ---- what can be asked

def integrate(q, clock):
    f = read(q.get("expr"))
    x = the_variable(f, q.get("var"))
    low, high = q.get("from"), q.get("to")
    if (low is None) != (high is None):
        raise Wrong("a definite integral needs both ends")
    read_as = "Integral of %s d%s" % (show(f), x)
    if "proposals" not in q:
        found, note = antiderivative(f, x, clock)
        ask, reason = None, None
        if found is None and note != NONE_EXISTS:
            g, reason = for_jepa(f, x)
            if g is not None:
                shifts = [s for s in (0, 4, -4) if real_on(g, s)]
                ask = {"kind": "antiderivative", "windows": [{"shift": s, "f": show(g.xreplace({symbol("x"): symbol("x") + s}))} for s in shifts]}
                if not shifts:
                    ask, reason = None, "the function has no finite real values on a whole stretch it can look at"
        by = "SymPy"
    else:
        found, note = best_proposal(f, x, q["proposals"], clock)
        ask, reason, by = None, None, "Func-JEPA, checked with SymPy"
    if low is None:
        if found:
            out = answer(found[0], found[1], "its derivative minus the function: " + found[2], by, note="any constant may be added")
        else:
            out = answer(None, "unproven", note or "no antiderivative found")
    else:
        a, b = read(str(low)), read(str(high))
        read_as += " from %s to %s" % (show(a), show(b))
        out = definite(f, x, a, b, found, by, clock, "proposals" not in q)
        if out["result"] is not None:
            ask = None
        elif note == NONE_EXISTS:
            out["note"] = note
    out["read"] = read_as
    if ask:
        out["ask"] = ask
    elif reason and out["result"] is None:
        out["no_ask"] = reason
    return out


NONE_EXISTS = "Risch's algorithm (SymPy's version of it) says that no antiderivative out of elementary functions exists"


def antiderivative(f, x, clock):
    """((F, proof, why) or None, note) from SymPy alone"""
    from sympy.integrals.manualintegrate import manualintegrate
    from sympy.integrals.risch import NonElementaryIntegral, risch_integrate

    note, weak = None, None
    for seconds, way in ((9, lambda: sp.integrate(f, x)), (4, lambda: manualintegrate(f, x))):
        F = clock.run(seconds, way)
        if F is None or F.has(sp.Integral, sp.nan, sp.zoo, sp.oo):
            continue
        proof, why = is_zero(sp.diff(F, x) - f, clock, where=f)
        if proof == "proven":
            return (F, proof, why), None
        if proof in ("checked", "positive"):
            weak = weak or (F, "checked" if proof == "checked" else "unproven", why)
        elif proof == "wrong":
            note = "SymPy's own answer did not pass the check and was thrown away"
    if weak:
        return weak, None
    if isinstance(clock.run(4, lambda: risch_integrate(f, x)), NonElementaryIntegral):
        return None, NONE_EXISTS
    return None, note or "SymPy finds no antiderivative"


def best_proposal(f, x, proposals, clock):
    checked = None
    for F in proposed(proposals, x):
        proof, why = is_zero(sp.diff(F, x) - f, clock, where=f, seconds=5)
        if proof == "proven":
            return (F, proof, why), None
        if proof == "checked":
            checked = checked or (F, proof, why)
    return checked, "SymPy finds no antiderivative, and no proposal of Func-JEPA passed the check (%d looked at)" % len(proposals or [])


def area(f, x, a, b, clock):
    """the definite integral as a number: (value, error) or None"""
    def run():
        with mpmath.workdps(20):
            g = sp.lambdify(x, f, "mpmath")
            low, high = (mpmath.mpf(str(sp.N(v, 25))) if v.is_finite else (mpmath.inf if v > 0 else -mpmath.inf) for v in (a, b))
            if mpmath.isinf(low) or mpmath.isinf(high):
                ends = [low] + [m for m in (-10, 0, 10) if low < m < high] + [high]
            else:
                ends = [low + (high - low) * k / 7 for k in range(8)]
            value, error = mpmath.quad(g, ends, error=True)
            return (value, error) if mpmath.isfinite(value) and error < 1e-9 * (1 + abs(value)) else None
    return clock.run(8, run)


def definite(f, x, a, b, found, by, clock, first):
    if f.free_symbols - {x}:
        value = clock.run(9, lambda: sp.integrate(f, (x, a, b))) if first else None
        if value is None or value.has(sp.Integral):
            return answer(None, "unproven", "SymPy cannot do it, and with letters for constants there is no number to compare")
        return answer(value, "unproven", "SymPy's word; with letters for constants it was not compared with numbers", by)
    numbers = area(f, x, a, b, clock)
    exact = []
    if first:
        value = clock.run(9, lambda: sp.integrate(f, (x, a, b)))
        if value is not None and not value.has(sp.Integral):
            exact.append(value)
    if found:
        value = clock.run(5, lambda: sp.simplify(sp.limit(found[0], x, b, "-") - sp.limit(found[0], x, a, "+")))
        if value is not None and value.is_number:
            exact.append(value)
    for value in exact:
        if value.has(sp.oo, -sp.oo, sp.nan, sp.zoo):
            if numbers is None:
                return answer(value if not value.has(sp.nan, sp.zoo) else None, "unproven", "SymPy says it does not converge, and no number settles down", by)
            continue
        v = number(value)
        if v is not None and numbers and abs(v - numbers[0]) <= 1e-9 * (1 + abs(v)):
            return answer(value, "checked", "the integral calculated as a number is the same to 9 digits or more", by, value=numeric(numbers[0]))
    if numbers and not first or numbers and found:
        return answer(None, "checked", "no exact value found that agrees; the number is calculated to about 9 digits", "numbers alone", value=numeric(numbers[0]))
    if exact and not numbers:
        return answer(exact[0], "unproven", "SymPy's word; the integral as a number did not settle down", by)
    return answer(None, "checked" if numbers else "unproven", "no exact value found" + ("; the number is calculated to about 9 digits" if numbers else ""),
                  "numbers alone" if numbers else "SymPy", value=numeric(numbers[0]) if numbers else None)


def derive(q, clock):
    f = read(q.get("expr"))
    x = the_variable(f, q.get("var"))
    times = whole(q.get("times"), 1, 1, 20, "times")
    d = clock.run(10, lambda: sp.diff(f, x, times))
    if d is None:
        raise Wrong("that derivative takes too long")
    short = clock.run(5, lambda: sp.simplify(d))
    if short is not None and sp.count_ops(short) < sp.count_ops(d) and is_zero(short - d, clock)[0] == "proven":
        d = short
    return answer(d, "proven", "the rules of differentiation are exact", read="d^%d/d%s^%d of %s" % (times, x, times, show(f)) if times > 1 else "d/d%s of %s" % (x, show(f)))


def whole(value, usual, low, high, name):
    if value in (None, ""):
        return usual
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise Wrong("%s: a whole number" % name)
    if not low <= value <= high:
        raise Wrong("%s: %d to %d" % (name, low, high))
    return value


def roots(f, x, clock, low=-20, high=20, steps=400):
    """real zeros between low and high as numbers, where the sign changes"""
    g, out = sp.lambdify(x, f, "mpmath"), []

    def value(t):
        try:
            v = mpmath.mpmathify(g(t))
            return v.real if abs(v.imag) < 1e-12 and mpmath.isfinite(v) else None
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return None

    def run():
        before = None
        for k in range(steps + 1):
            t = low + (high - low) * (k + 0.0137) / steps
            now = value(t)
            if before and now is not None and before[1] * now < 0:
                root = mpmath.findroot(g, (before[0], t), solver="anderson", tol=1e-22, verify=False)
                near = value(root)
                if near is not None and abs(near) < 1e-9 * (1 + abs(now) + abs(before[1])):  # a pole changes the sign too
                    out.append(root)
            before = (t, now) if now is not None else None
    clock.run(6, run)
    return out


def solve(q, clock):
    texts = [t for t in re.split(r"[;\n]", q.get("expr") or "") if t.strip()]
    if not 1 <= len(texts) <= 8:
        raise Wrong("one to eight equations, separated by ;")
    equations = [sides(t, real=False) for t in texts]
    there = sorted(set().union(*(e.free_symbols for e in equations)), key=str)
    names = [n.strip() for n in (q.get("var") or "").split(",") if n.strip()]
    if not names:
        names = [s.name for s in there] if len(there) == len(equations) else ["x"] if len(equations) == 1 and any(s.name == "x" for s in there) else []
    if not names or any(n not in [s.name for s in there] for n in names):
        raise Wrong("solve for which variable? There are: %s" % (", ".join(map(str, there)) or "none"))
    unknown = [sp.Symbol(n) for n in names]
    found = clock.run(12, lambda: sp.solve(equations, unknown, dict=True))
    good, thrown, proofs = [], 0, []
    for s in (found or [])[:24]:
        verdicts = [is_zero(e.subs(s), clock, seconds=4) for e in equations]
        if any(v[0] in ("wrong", "positive") for v in verdicts):
            thrown += 1
            continue
        good.append(s)
        proofs.append("proven" if all(v[0] == "proven" for v in verdicts) else "checked" if all(v[0] in ("proven", "checked") for v in verdicts) else "unproven")
    out = {"read": "; ".join(show(e) + " = 0" for e in equations) + ", for " + ", ".join(names)}
    if thrown:
        out["note"] = "%d of SymPy's solutions did not pass the check and were thrown away" % thrown
    single = len(equations) == 1 and len(unknown) == 1 and there == unknown
    numbers = roots(equations[0], unknown[0], clock) if single else []
    if good:
        exact = [number(s[unknown[0]]) for s in good if unknown[0] in s] if single else []
        missing = [r for r in numbers if not any(v is not None and abs(v - r) < 1e-8 * (1 + abs(r)) for v in exact)]
        if missing:
            out["note"] = (out.get("note", "") + " Further real solutions, as numbers, between -20 and 20: " + ", ".join(numeric(r, 10) for r in missing[:12])).strip()
        proof = "proven" if set(proofs) == {"proven"} else "unproven" if "unproven" in proofs else "checked"
        text = "; or ".join(", ".join("%s = %s" % (k, show(v)) for k, v in s.items()) for s in good)
        return dict(answer(text, proof, "each solution put into the equation; whether these are all is SymPy's word"), values=[
            ", ".join("%s = %s" % (k, numeric(number(v), 12)) for k, v in s.items()) for s in good if all(number(v) is not None for v in s.values())], **out)
    if numbers:
        return dict(answer("; or ".join("%s = %s" % (names[0], numeric(r, 15)) for r in numbers[:24]), "checked",
                           "found as numbers where the sign changes between -20 and 20; there may be more, SymPy has no exact form", "numbers alone"), **out)
    if found == [] and not thrown:
        return dict(answer("no solution", "unproven", "SymPy finds none" + (", and no change of sign between -20 and 20" if single else "")), **out)
    return dict(answer(None, "unproven", "SymPy cannot solve it"), **out)


# ---- differential equations

START = r"\s*%s('*)\s*\(([^()=]+(?:\([^()]*\))?[^()=]*)\)\s*=(.+)"


def ode_parts(q):
    """(equation as a formula that is 0, y(x), x, {(order, place): value})"""
    text = (q.get("expr") or "").translate(SIGNS)
    text = re.sub(r"\bd\s*(?:\^|\*\*)?\s*2\s*([A-Za-z])\s*/\s*d\s*([A-Za-z])\s*(?:\^|\*\*)\s*2", r"\1''", text)
    text = re.sub(r"\bd([A-Za-z])\s*/\s*d([A-Za-z])\b", r"\1'", text)
    primed = re.search(r"([A-Za-z]\w*)\s*'", text)
    if not primed:
        raise Wrong("a differential equation needs y' or dy/dx")
    name = primed[1]
    inside = re.search(r"\b%s'*\(\s*([A-Za-z])\s*\)" % name, text)
    others = set(re.findall(r"[A-Za-z]\w*", text)) - {name} - set(FUNCTIONS) - set(CONSTANTS)
    variable = q.get("var") or (inside[1] if inside else "t" if name == "x" or ("t" in others and "x" not in others) else "x")
    if variable == name:
        raise Wrong("%s cannot be the function and the variable" % name)
    equation = sides(text, unknown=(name, variable))
    x = symbol(variable)
    start = {}
    for part in [p for p in re.split(r"[;,]", (q.get("at") or "").translate(SIGNS)) if p.strip()]:
        m = re.fullmatch(START % re.escape(name), part)
        if not m:
            raise Wrong("initial values look like %s(0)=1, %s'(0)=0" % (name, name))
        start[len(m[1]), read(m[2])] = read(m[3])
    y = sp.Function(name, real=True)(x)
    if not equation.has(sp.Derivative):
        raise Wrong("there is no derivative in the equation")
    return equation, y, x, start


def fits(equation, y, x, start, formula, clock):
    """does y = formula solve it, with the initial values? (verdict, why)"""
    verdict, why = is_zero(equation.subs(y, formula).doit(), clock, seconds=6)
    for (order, place), value in start.items():
        if verdict not in ("proven", "checked"):
            break
        there = sp.diff(formula, x, order) if order else formula
        v, _ = is_zero(there.subs(x, place) - value, clock, seconds=3)
        if v == "wrong" or v not in ("proven", "checked"):
            return v, "an initial value does not fit"
        verdict = "checked" if v == "checked" else verdict
    return verdict, "put into the equation%s: %s" % (" and the initial values" if start else "", why)


def ode(q, clock):
    equation, y, x, start = ode_parts(q)
    order = sp.ode_order(equation, y)
    read_as = show(equation) + " = 0"
    for n in range(order, 0, -1):
        read_as = read_as.replace(show(sp.Derivative(y, (x, n))), str(y.func) + "'" * n)
    read_as = read_as.replace(show(y), str(y.func))
    if start:
        read_as += ", " + ", ".join("%s%s(%s) = %s" % (y.func, "'" * n, show(p), show(v)) for (n, p), v in start.items())
    if "proposals" in q:
        out = ode_proposals(equation, y, x, order, start, q["proposals"], clock)
        out["read"] = read_as
        return out
    conditions = {(sp.diff(y, x, n).subs(x, p) if n else y.subs(x, p)): v for (n, p), v in start.items()}
    note = None
    solutions = clock.run(12, lambda: sp.dsolve(equation, y, ics=conditions or None))
    for s in solutions if isinstance(solutions, (list, tuple)) else [solutions]:
        if s is None or s.has(sp.Integral, sp.Order, sp.nan, sp.zoo):
            continue
        if s.lhs == y and not s.rhs.has(y):
            verdict, why = fits(equation, y, x, start, s.rhs, clock)
            if verdict in ("proven", "checked"):
                return answer(s.rhs, verdict, why, read=read_as, note="C1, C2, ... are free" if any(c.name.startswith("C") for c in s.rhs.free_symbols - equation.free_symbols) else None)
            note = "SymPy's own solution did not pass the check and was thrown away"
        elif not start:
            right = clock.run(8, lambda: sp.checkodesol(equation, s, y))
            if right and right[0] is True:
                return answer("%s = %s" % (show(s.lhs), show(s.rhs)), "proven", "put into the equation (SymPy's checkodesol); y is not isolated", read=read_as)
    out = answer(None, "unproven", note or "SymPy finds no closed solution", read=read_as)
    windows, table, why_not = ode_numbers(equation, y, x, order, start, clock)
    if windows:
        out.update(ask={"kind": "regress", "windows": windows}, table=table, proof="checked", by="numbers alone",
                   why=out["why"] + "; the table is calculated as numbers")
    else:
        out["no_ask"] = why_not
    return out


def ode_numbers(equation, y, x, order, start, clock):
    """the solution as numbers: (windows for the proposer, a small table, why not)"""
    if equation.free_symbols - {x}:
        return None, None, "with letters for constants there are no numbers to look at"
    if sorted(n for n, _ in start) != list(range(order)) or len({p for _, p in start}) != 1:
        return None, None, "for numbers it needs initial values at one place: y%s" % ", y'".join([""] + ["'" * k for k in range(order - 1)])
    try:
        from scipy.integrate import solve_ivp
    except ImportError:
        return None, None, "SciPy is not there (bin/bun-engine math setup)"
    highest = sp.Symbol("highest")
    parts = [sp.Symbol("y%d" % n) for n in range(order)]
    plain = equation.subs(sp.diff(y, x, order), highest)
    for n in range(order - 1, 0, -1):
        plain = plain.subs(sp.diff(y, x, n), parts[n])
    ways = clock.run(5, lambda: sp.solve(plain.subs(y, parts[0]), highest), [])
    if len(ways) != 1:
        return None, None, "the equation does not give one value for the highest derivative"
    g = sp.lambdify([x] + parts, ways[0], "math")
    place = float(next(iter(start))[1])
    first = [float(start[n, next(iter(start))[1]]) for n in range(order)]
    grid = nodes()

    def values(shift, scale):
        wanted = [shift + scale * t for t in grid]
        out = {}
        for side in ([t for t in wanted if t >= place], [t for t in wanted if t < place][::-1]):
            if side:
                run = solve_ivp(lambda t, v: list(v[1:]) + [g(t, *v)], (place, side[-1]), first, method="DOP853", t_eval=side, rtol=1e-11, atol=1e-12)
                if not run.success or len(run.t) != len(side):
                    return None
                out.update(zip(side, run.y[0]))
        ys = [float(out[t]) for t in wanted]
        return ys if all(abs(v) < 1e5 for v in ys) else None

    windows = []
    for shift, scale in ([(0, 1)] if abs(place) <= math.pi else []) + [(place + math.pi * 1.0001, 1), (place + 1.0001, 1 / math.pi)]:
        ys = clock.run(6, lambda: values(shift, scale))
        if ys:
            windows.append({"shift": shift, "scale": scale, "y": ys})
    if not windows:
        return None, None, "the solution runs away to infinity too soon"
    w = windows[0]
    return windows, [["%.4g" % (w["shift"] + w["scale"] * grid[k]), "%.8g" % w["y"][k]] for k in range(3, NODES, 8)], None


def ode_proposals(equation, y, x, order, start, proposals, clock):
    checked, near = None, None
    windows, table, _ = ode_numbers(equation, y, x, order, start, clock)
    for formula in proposed(proposals, x):
        verdict, why = fits(equation, y, x, start, formula, clock)
        if verdict == "proven":
            return answer(formula, verdict, why, "Func-JEPA, checked with SymPy")
        if verdict == "checked":
            checked = checked or (formula, why)
        for w in windows or []:
            try:
                g = sp.lambdify(x, formula, "math")
                ys = [float(g(w["shift"] + w["scale"] * t)) for t in nodes()]
            except Exception:  # not defined there
                continue
            off = max(abs(a - b) for a, b in zip(ys, w["y"])) / (max(abs(v) for v in w["y"]) or 1)
            if near is None or off < near[0]:
                near = (off, formula, w)
    if checked:
        return answer(checked[0], "checked", checked[1], "Func-JEPA, checked with SymPy")
    out = answer(None, "checked" if table else "unproven", "no proposal of Func-JEPA solves the equation (%d looked at)%s" % (
        len(proposals or []), "; the table is calculated as numbers" if table else ""), "numbers alone" if table else "SymPy", table=table)
    if near and near[0] < 0.01:
        w = near[2]
        out["approximation"] = "%s   (not a solution; off by at most %.2g %% between %.3g and %.3g)" % (
            show(sp.N(near[1], 8)), 100 * near[0], w["shift"] - w["scale"] * math.pi, w["shift"] + w["scale"] * math.pi)
    return out


# ---- short ones

def reshape(q, clock):
    f = read(q.get("expr"))
    way = {"simplify": sp.simplify, "expand": sp.expand, "factor": sp.factor}[q["op"]]
    g = clock.run(12, lambda: way(f))
    if g is None:
        return answer(None, "unproven", "it took too long", read=show(f))
    proof, why = is_zero(f - g, clock)
    if proof not in ("proven", "checked"):
        return answer(None, "unproven", "SymPy's result did not pass the check: " + why, read=show(f))
    return answer(g, proof, "the difference to the input: " + why, read=show(f))


def check(q, clock):
    if not q.get("with"):
        left, _, right = (q.get("expr") or "").partition("=")
    else:
        left, right = q["expr"], q["with"]
    a, b = read(left), read(right.lstrip("="))
    proof, why = is_zero(a - b, clock, seconds=16)
    result = {"proven": "equal", "checked": "equal as far as numbers show", "positive": "equal only for positive values", "wrong": "not equal", "unknown": None}[proof]
    return answer(result, {"positive": "wrong", "unknown": "unproven"}.get(proof, proof), why, read="%s  =  %s ?" % (show(a), show(b)))


def value(q, clock):
    f = read(q.get("expr"))
    if f.free_symbols:
        raise Wrong("there is a variable in it: %s" % ", ".join(sorted(map(str, f.free_symbols))))
    digits = whole(q.get("digits"), 30, 1, 200, "digits")
    short = clock.run(6, lambda: sp.simplify(f), f)
    if is_zero(f - short, clock)[0] not in ("proven", "checked"):
        short = f
    v = clock.run(10, lambda: sp.N(f, digits))
    if v is None or v.has(sp.nan, sp.zoo):
        raise Wrong("it has no value")
    whole_number = short.is_Integer
    return answer(short, "proven" if whole_number or short.is_Rational else "checked", "exact arithmetic" if short.is_Rational else "calculated to %d digits" % digits,
                  read=show(f), value=None if whole_number else str(v).rstrip("."))


def limit(q, clock):
    f = read(q.get("expr"))
    x = the_variable(f, q.get("var"))
    if q.get("to") is None:
        raise Wrong("the limit needs a place: to")
    place = read(str(q["to"]))
    side = q.get("side") or "both"
    if side not in ("+", "-", "both"):
        raise Wrong("side: + or -")
    ways = ["-"] if place == sp.oo else ["+"] if place == -sp.oo else ["-", "+"] if side == "both" else [side]
    found = [clock.run(8, lambda w=w: sp.limit(f, x, place, w)) for w in ways]
    read_as = "limit of %s for %s to %s%s" % (show(f), x, show(place), "" if side == "both" or place.is_infinite else side)
    if any(v is None or v.has(sp.Limit, sp.nan) for v in found):
        return answer(None, "unproven", "SymPy finds no limit", read=read_as)
    if len(found) == 2 and is_zero(found[0] - found[1], clock)[0] not in ("proven", "checked") and found[0] != found[1]:
        return answer("no limit: %s from the left, %s from the right" % tuple(map(show, found)), "unproven", "SymPy's word", read=read_as)
    result = found[0]
    if f.free_symbols - {x}:
        return answer(result, "unproven", "SymPy's word; with letters for constants it was not compared with numbers", read=read_as)

    def near(w):
        out = []
        for k in (2, 4, 6):
            h = sp.Float(10, 60) ** -k  # not a fraction: (1 + 1/x)^x would become one with a million digits
            out.append(number(f.subs(x, (1 / h if place == sp.oo else -1 / h) if place.is_infinite else sp.N(place, 60) + (h if w == "+" else -h)), 40))
        return out
    seen = [clock.run(5, lambda w=w: near(w)) for w in ways]
    if all(s and None not in s for s in seen):
        if result.is_infinite:
            sign = 1 if result == sp.oo else -1
            good = all(sign * s[0].real < sign * s[1].real < sign * s[2].real for s in seen)
        else:
            goal = number(result)
            good = goal is not None and all(abs(s[2] - goal) <= max(1e-15, abs(s[1] - goal) / 2, 0) and abs(s[2] - goal) < 0.2 * (1 + abs(goal)) for s in seen)
        if good:
            return answer(result, "checked", "values closer and closer to the place run towards it", read=read_as)
    return answer(result, "unproven", "SymPy's word; numbers close to the place do not confirm it", read=read_as)


def series(q, clock):
    f = read(q.get("expr"))
    x = the_variable(f, q.get("var"))
    place, terms = read(str(q.get("at") or "0")), whole(q.get("terms"), 6, 1, 30, "terms")
    s = clock.run(15, lambda: sp.series(f, x, place, terms))
    read_as = "series of %s at %s = %s" % (show(f), x, show(place))
    if s is None or place.is_infinite:
        return answer(None, "unproven", "SymPy finds no series", read=read_as)
    body = s.removeO()
    proof, why = "unproven", "SymPy's word"
    if not f.free_symbols - {x}:
        offs = []
        for k in (8, 16):
            v = clock.run(4, lambda: (number(f.subs(x, place + sp.Rational(1, k)), 60), number(body.subs(x, place + sp.Rational(1, k)), 60)))
            offs.append(abs(v[0] - v[1]) if v and None not in v else None)
        if None not in offs and (offs[1] < 1e-25 or offs[0] / offs[1] > 2 ** (terms - 0.7)):
            proof, why = "checked", "half as far from the place, the error falls as the order says"
    return answer(body, proof, why, read=read_as, note="plus terms from order %d on" % terms if s.has(sp.Order) else "exact, nothing follows")


def total(q, clock):
    f = read(q.get("expr"))
    n = the_variable(f, q.get("var"))
    if q.get("from") is None or q.get("to") is None:
        raise Wrong("a sum needs from and to")
    a, b = read(str(q["from"])), read(str(q["to"]))
    read_as = "sum of %s for %s = %s to %s" % (show(f), n, show(a), show(b))
    k = sp.Symbol(n.name, integer=True)
    s = clock.run(12, lambda: sp.summation(f.xreplace({n: k}), (k, a, b)))
    if s is None or s.has(sp.Sum, sp.nan):
        s = None
    if s is not None:
        s = clock.run(4, lambda: sp.simplify(s), s)
    letters = sorted((f.free_symbols - {n}) | a.free_symbols | b.free_symbols, key=str)
    numbers = None
    if not letters and a.is_Integer and (b == sp.oo or (b.is_Integer and b - a <= 20000)):
        numbers = clock.run(8, lambda: series_sum(f, n, a, b))
    elif letters and a.is_Integer and b.is_Symbol and letters == [b] and s is not None:  # a formula in the upper end: try some
        def try_them():
            return all(is_zero(s.subs(b, m) - sum(f.subs(n, i) for i in range(int(a), m + 1)), Clock(3))[0] in ("proven", "checked") for m in range(int(a), int(a) + 8))
        if clock.run(12, try_them):
            return answer(s, "checked", "added up term by term for 8 upper ends", read=read_as)
    if s is None:
        return answer(None, "checked" if numbers is not None else "unproven", "no closed form found" + ("; added up as a number" if numbers is not None else ""),
                      "numbers alone" if numbers is not None else "SymPy", read=read_as, value=numeric(numbers))
    v = number(s)
    if numbers is not None and v is not None and abs(v - numbers) <= 1e-9 * (1 + abs(v)):
        return answer(s, "checked", "added up as numbers it is the same to 9 digits or more", read=read_as, value=numeric(numbers))
    return answer(s, "unproven", "SymPy's word; numbers do not confirm it", read=read_as, value=numeric(numbers))


def series_sum(f, n, a, b):
    g = sp.lambdify(n, f, "mpmath")
    with mpmath.workdps(25):
        if b == sp.oo:
            return mpmath.nsum(lambda k: g(k), [int(a), mpmath.inf])
        return mpmath.fsum(g(mpmath.mpf(k)) for k in range(int(a), int(b) + 1))


# ---- a formula for measured points

def line(us, vs):
    """v = a + b u, least squares"""
    n, mu, mv = len(us), sum(us) / len(us), sum(vs) / len(vs)
    spread = sum((u - mu) ** 2 for u in us)
    b = sum((u - mu) * (v - mv) for u, v in zip(us, vs)) / spread if spread else 0
    return mv - b * mu, b


def plain_fits(xs, ys):
    """the usual suspects, without any model: a + b g(x), a power, an exponential"""
    x = symbol("x")

    def exact(v):
        return sp.Rational(repr(float("%.10g" % v)))

    yield exact(sum(ys) / len(ys)) + 0 * x
    for g, there in ((x, lambda v: True), (x ** 2, lambda v: True), (x ** 3, lambda v: True), (1 / x, lambda v: v != 0), (sp.log(x), lambda v: v > 0), (sp.sqrt(x), lambda v: v >= 0)):
        if all(there(v) for v in xs):
            run = sp.lambdify(x, g, "math")
            a, b = line([run(v) for v in xs], ys)
            yield exact(a) + exact(b) * g
    if all(v > 0 for v in ys) or all(v < 0 for v in ys):
        sign = 1 if ys[0] > 0 else -1
        logs = [math.log(abs(v)) for v in ys]
        a, b = line(xs, logs)
        yield sign * exact(math.exp(a)) * sp.exp(exact(b) * x)
        if all(v > 0 for v in xs):
            a, b = line([math.log(v) for v in xs], logs)
            yield sign * exact(math.exp(a)) * x ** exact(b)


def off(formula, xs, ys):
    """root mean square error as a share of the spread of ys; None where the formula has no real value"""
    try:
        g = sp.lambdify(symbol("x"), formula, "math")
        errors = [float(g(a)) - b for a, b in zip(xs, ys)]
    except Exception:  # log of a negative number, overflow, ...
        return None
    mean = sum(ys) / len(ys)
    spread = math.sqrt(sum((b - mean) ** 2 for b in ys) / len(ys)) or abs(mean) or 1
    error = math.sqrt(sum(e * e for e in errors) / len(errors)) / spread
    return error if math.isfinite(error) else None


def formula(q, clock):
    try:
        pairs = sorted({float(a): float(b) for a, b in q["points"]}.items())
    except (KeyError, TypeError, ValueError):
        raise Wrong("points: [[x, y], ...]")
    if not 8 <= len(pairs) <= POINTS or not all(math.isfinite(v) for p in pairs for v in p):
        raise Wrong("8 to %d points with different x, all of them numbers" % POINTS)
    kept = [p for k, p in enumerate(pairs) if k % 5 == 2]  # never shown to a fit
    shown = [p for k, p in enumerate(pairs) if k % 5 != 2]
    xs, ys = zip(*shown)
    tries = [(f, "least squares") for f in clock.run(6, lambda: list(plain_fits(xs, ys)), [])]
    x = symbol("x")
    for f in proposed(q.get("proposals"), x):
        tries.append((f, "Func-JEPA"))
    rated = []
    for f, by in tries:
        error = clock.run(3, lambda: off(f, *zip(*kept)))
        if error is not None:
            rated.append((error, sp.count_ops(f), f, by))
    read_as = "%d points, x from %.6g to %.6g; %d of them kept back for the check" % (len(pairs), pairs[0][0], pairs[-1][0], len(kept))
    out = None
    if rated:
        least = min(r[0] for r in rated)
        error, _, best, by = min((r for r in rated if r[0] <= max(1.1 * least, 1e-6)), key=lambda r: r[1])  # as good, but shorter
        out = answer(sp.N(best, 8) if best.atoms(sp.Rational) - best.atoms(sp.Integer) else best, "unproven",
                     "a fit, not a law: off by %.2g %% of the spread at the points kept back" % (100 * error), by, read=read_as)
        others = sorted((r for r in rated if r[2] != best), key=lambda r: r[0])[:2]
        out["others"] = ["%s   (%.2g %%, %s)" % (show(sp.N(r[2], 5)), 100 * r[0], r[3]) for r in others]
    out = out or answer(None, "unproven", "nothing fits", read=read_as)
    if "proposals" not in q and (not rated or min(r[0] for r in rated) > 1e-6):
        out["ask"] = {"kind": "fit", "x": list(xs), "y": list(ys)}
    return out


OPS = {"integrate": integrate, "derive": derive, "solve": solve, "ode": ode, "simplify": reshape, "expand": reshape, "factor": reshape,
       "check": check, "value": value, "limit": limit, "series": series, "sum": total, "formula": formula}


def run(q):
    """one request -> one answer; "error" says what the asker has to change"""
    try:
        if not isinstance(q, dict) or q.get("op") not in OPS:
            raise Wrong("op: one of %s" % ", ".join(OPS))
        out = OPS[q["op"]](q, Clock(float(q.get("seconds", 30))))
    except Wrong as e:
        return {"error": str(e)}
    except (Late, RecursionError, MemoryError):
        return {"error": "too large to calculate here"}
    except Exception as e:  # a hole in SymPy or in here: said, not hidden
        return {"error": "SymPy failed: %s: %s" % (type(e).__name__, str(e)[:200])}
    return dict(out, op=q["op"])


if __name__ == "__main__":
    sys.setrecursionlimit(5000)
    json.dump(run(json.load(sys.stdin)), sys.stdout)

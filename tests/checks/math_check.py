#!/usr/bin/env python3
"""scripts/tools/math_tool.py, math_core.py and math_jepa.py without Func-JEPA, its weights or a network.

SymPy is the real one. A small stand-in takes the place of Func-JEPA: it proposes right and wrong formulas on purpose. What is tested is that a
wrong one never counts as a solution, that no text is run as a program, and the messages of the tool server. How often the real Func-JEPA
is right is not tested here.
"""
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
sys.dont_write_bytecode = True
try:
    import sympy as sp
except ImportError:
    print("[SKIP] math_check: needs SymPy (pip install sympy)")
    sys.exit(0)
import math_core as core  # noqa: E402
import math_tool as tool  # noqa: E402

try:
    import scipy  # noqa: F401
    SCIPY = True
except ImportError:
    SCIPY = False
sys.setrecursionlimit(5000)
X = core.symbol("x")


def ask(op, expr=None, **more):
    return core.run(dict(more, op=op, expr=expr))


def same(a, b):
    assert sp.simplify(core.read(a) - core.read(b)) == 0, (a, b)


def refused(text, **more):
    try:
        core.read(text, **more)
    except core.Wrong:
        return
    raise AssertionError("read, but should be refused: %s" % text[:60])


def reading():
    for text, wanted in (("2x", "2*x"), ("2(x+1)", "2*x+2"), ("(x+1)(x-1)", "x^2-1"), ("-x^2", "0-x*x"), ("2^3^2", "512"), ("2^-1", "0.5"), ("1/2x", "x/2"), ("3!", "6"),
                         ("x²·π", "pi*x**2"), ("e^x", "exp(x)"), ("ln(x)", "log(x)"), ("log(8, 2)", "3"), ("0.1+0.2", "3/10"), ("√(x)", "sqrt(x)"), ("−1", "-1"), ("1.5e2", "150")):
        same(text, wanted)
    for text in ("", "x+", "(x", "x)", "sin x", "sin()", "foo(x)", "1/0", "0^-1", "x.real", "x[0]*;", "a=b", "lambda x: x", "__import__('os').system('x')", "\"a\"", "9^9^9", "10^100000",
                 "3000!", "1" * 500, "(" * 200 + "x" + ")" * 200, "x+" * 5000 + "x", "1e99999", "a" * 60, "y'", None, 5):
        refused(text)
    dice = random.Random(3)

    def make(depth):  # Python reads the same text; only text made here ever gets to eval
        if depth == 0:
            return dice.choice(["x", str(dice.randint(1, 9)), "%.1f" % (dice.random() * 5 + 0.1)])
        kind = dice.randrange(6)
        if kind == 0:
            return "%s(%s)" % (dice.choice(["sin", "cos", "exp", "atan"]), make(depth - 1))
        if kind == 1:
            return "-" + make(depth - 1)
        if kind == 2:
            return "(%s)**%d" % (make(depth - 1), dice.randint(0, 3))
        return "(%s)%s%s" % (make(depth - 1), dice.choice("+-*/"), make(depth - 1))

    names = {n: getattr(math, n) for n in ("sin", "cos", "exp", "atan")}
    compared = 0
    for _ in range(600):
        text = make(dice.randint(1, 4))
        try:
            wanted = eval(text, {"__builtins__": {}}, dict(names, x=0.7))  # noqa: S307
        except (ZeroDivisionError, OverflowError):
            continue
        try:
            got = core.number(core.read(text).subs(X, sp.Rational(7, 10)))
        except core.Wrong:
            continue
        if got is not None and abs(wanted) < 1e12:
            assert abs(got - wanted) <= 1e-7 * (1 + abs(wanted)), (text, got, wanted)
            compared += 1
    assert compared > 400, compared


def calculating():
    for f, F in (("x*cos(3x)", "x*sin(3x)/3+cos(3x)/9"), ("1/(x^2+1)", "atan(x)"), ("exp(x)/(x+1)^2*x", "exp(x)/(x+1)")):
        out = ask("integrate", f)
        assert out["proof"] == "proven", out
        assert sp.simplify(sp.diff(core.read(out["result"]) - core.read(F), X)) == 0, out
    out = ask("integrate", "exp(-x^2)", **{"from": "-oo", "to": "oo"})
    assert (out["result"], out["proof"]) == ("sqrt(pi)", "checked"), out
    out = ask("integrate", "1/x", **{"from": "-1", "to": "1"})
    assert out["result"] is None and "value" not in out, out
    out = ask("integrate", "exp(x^2)*sin(cos(x))", **{"from": "0", "to": "1"})
    assert out["result"] is None and out["value"].startswith("1.0349425931") and out["by"] == "numbers alone", out
    assert ask("derive", "x^3", times=2)["result"] == "6*x"
    assert ask("solve", "x^2-5x+6=0")["result"] == "x = 2; or x = 3"
    assert ask("solve", "x+y=3; x-y=1")["result"] == "x = 2, y = 1"
    assert ask("solve", "cos(x)=x")["result"].startswith("x = 0.7390851332")
    assert "6.8067840" in ask("solve", "sin(x)=1/2")["note"]
    out = ask("ode", "y''+y=sin(x)", at="y(0)=1, y'(0)=0")
    assert out["proof"] == "proven"
    same(out["result"], "(1-x/2)*cos(x)+sin(x)/2")
    assert ask("ode", "dy/dx = x*y")["proof"] == "proven"
    assert "cos(2*t)" in ask("ode", "x''+4x=0")["result"]
    for a, b, wanted in (("sin(x)^2+cos(x)^2", "1", "equal"), ("(x+1)^2", "x^2+1", "not equal"), ("sqrt(x^2)", "x", "equal only for positive values"), ("x", "x+1/10^12", "not equal"),
                         ("sqrt(2)*sqrt(3)", "sqrt(6)", "equal"), ("0.333333", "1/3", "not equal")):
        assert ask("check", a, **{"with": b})["result"] == wanted, (a, b)
    assert ask("value", "2^100")["result"] == str(2 ** 100)
    assert ask("value", "sin(pi/8)")["value"].startswith("0.38268343236508977172845998403")
    assert ask("limit", "sin(x)/x", to="0")["proof"] == "checked"
    out = ask("limit", "(1+1/x)^x", to="oo")
    assert (out["result"], out["proof"]) == ("E", "checked"), out
    assert ask("limit", "1/x", to="0")["result"].startswith("no limit")
    assert ask("series", "exp(x)*cos(x)", terms=5)["proof"] == "checked"
    assert ask("sum", "1/n^2", **{"from": "1", "to": "oo"})["result"] == "pi**2/6"
    same(ask("sum", "k^2", var="k", **{"from": "1", "to": "n"})["result"], "n*(n+1)*(2n+1)/6")
    assert ask("factor", "x^2-1")["result"] in ("(x - 1)*(x + 1)", "(x + 1)*(x - 1)")
    for q in ({}, {"op": "eval"}, {"op": "integrate"}, {"op": "value", "expr": "x"}, {"op": "derive", "expr": "x", "times": "many"}, {"op": "ode", "expr": "y=1"}, {"op": "formula", "points": "no"}, [], None):
        assert core.run(q).get("error"), q


def proposals():
    """SymPy 1.14 misses this one, though it has an answer"""
    f, F = "2*x*exp(cos(x))*cos(x^2) - exp(cos(x))*sin(x)*sin(x^2)", "exp(cos(x))*sin(x^2)"
    out = ask("integrate", f)
    assert out["result"] is None and out["ask"]["kind"] == "antiderivative" and out["ask"]["windows"][0]["shift"] == 0, out
    for wrong in (F + " + x/1000", "0.9999*" + F, "x", "log(0)", "__import__('os')", "", "sin("):
        out = ask("integrate", f, proposals=[{"formula": wrong}])
        assert out["result"] is None and "ask" not in out, (wrong, out)
    out = ask("integrate", f, proposals=[{"formula": "x"}, {"formula": F + " + 3", "integral": True}])
    assert out["proof"] == "proven" and "JEPA" in out["by"], out
    out = ask("integrate", f, proposals=[{"formula": "1.0000000003*exp(cos(x + 4))*sin((x+4)^2)", "shift": 4, "integral": True}])  # a fitted number is rounded
    assert out["proof"] == "proven", out
    out = ask("integrate", f, proposals=[{"formula": F}], **{"from": "0", "to": "1"})
    assert out["proof"] == "checked" and "exact" not in out["why"] and out["result"], out
    out = ask("integrate", f, proposals=[{"formula": "x"}], **{"from": "0", "to": "1"})
    assert out["result"] is None and out["value"], out
    assert ask("integrate", "a*x*exp(cos(x))*sin(x^2)", var="x").get("ask") is None  # letters for constants
    if not SCIPY:
        return
    q = dict(at="y(0)=1, y'(0)=-2")
    out = ask("ode", "y'' = 6*y^2", proposals=[{"formula": "1/(1+x)^3"}, {"formula": "1/(1+x)^2"}], **q)
    assert out["proof"] == "proven", out
    assert ask("ode", "y'' = 6*y^2", proposals=[{"formula": "1/(1+2x)^2"}], **q)["result"] is None
    assert ask("ode", "y'' = 6*y^2", proposals=[{"formula": "1/(2+x)^2"}], **q)["result"] is None  # solves it, but starts elsewhere
    out = ask("ode", "y' = sin(x*y)", at="y(0)=1")
    assert out["ask"]["kind"] == "regress" and len(out["ask"]["windows"][0]["y"]) == 64 and out["table"] and out["result"] is None, out
    points = [[k / 5, 2 * math.sin(1.3 * k / 5) + 0.5] for k in range(60)]
    out = ask("formula", points=points)
    assert out["ask"]["kind"] == "fit" and len(out["ask"]["x"]) == 48 and out["proof"] == "unproven", out
    out = ask("formula", points=points, proposals=[{"formula": "2.0*sin(1.3*x)+0.5"}])
    assert out["by"] == "Func-JEPA" and out["proof"] == "unproven", out
    out = ask("formula", points=[[k, 3 * k + 1] for k in range(20)], proposals=[{"formula": "3*x+1+sin(x)/1000000"}])
    same(out["result"], "3*x+1")  # the shorter one of two that fit


def grid():
    spots = core.nodes()
    assert len(spots) == 64 and all(-math.pi < t < math.pi for t in spots) and abs(sum(spots)) < 1e-12
    if SCIPY:
        import numpy as np
        assert np.abs(np.polynomial.legendre.leggauss(64)[0] * math.pi - np.array(spots)).max() < 1e-12


FAKES = {
    "torch.py": "class Tensor:\n    pass\ndef set_num_threads(n):\n    pass\n",
    "fjepa/tokenizer.py": "import sympy\nX = sympy.Symbol('x', real=True)\n",
    "fjepa/__init__.py": """
import os, time
import numpy as np
import sympy as sp
from .tokenizer import X
class FuncJEPA:
    nodes = np.polynomial.legendre.leggauss(64)[0] * np.pi
    @classmethod
    def from_pretrained(cls, source, device=None):
        assert device == "cpu"
        if source == "broken":
            raise ValueError("no weights")
        return cls()
    def antiderivative(self, f):
        print("noise on stdout")
        if "exp(cos(x))" not in f:
            if f == "leave": os._exit(3)
            if f == "sleep": time.sleep(30)
            raise ValueError("nothing for " + f)
        return sp.exp(sp.cos(X)) * sp.sin(X ** 2) + 5, True
    def regress(self, y):
        c = np.polynomial.Polynomial.fit(self.nodes, y, 1).convert().coef
        return sp.Float(float(c[0])) + sp.Float(float(c[1])) * X
""",
}


def processes(folder):
    """the real calculating process, and the real proposing process around the stand-in"""
    out = tool.core({"op": "integrate", "expr": "x"}, 30)
    assert out["proof"] == "proven", out
    start = time.time()
    assert "stopped" in tool.core({"op": "integrate", "expr": "x"}, 0.05)["error"] and time.time() - start < 5
    if not SCIPY:
        return
    for name, text in FAKES.items():
        os.makedirs(os.path.dirname("%s/%s" % (folder, name)), exist_ok=True)
        with open("%s/%s" % (folder, name), "w") as f:
            f.write(text)
    os.environ["PYTHONPATH"] = folder
    try:
        command = [sys.executable, ROOT + "/scripts/tools/math_jepa.py"]
        with tool.Jepa(command + ["weights"]) as jepa:
            q = {"op": "integrate", "expr": "2*x*exp(cos(x))*cos(x^2) - exp(cos(x))*sin(x)*sin(x^2)"}
            out = tool.solve(q, jepa)
            assert out["proof"] == "proven" and "JEPA" in out["by"] and "ask" not in out, out
            assert "proven" in tool.tell(out)
            out = tool.solve(q, "not there")
            assert out["result"] is None and out["no_ask"] == "not there" and "ask" not in out, out

            def one(f, seconds=20):
                return jepa.ask({"kind": "antiderivative", "windows": [{"shift": 0, "f": f}]}, seconds)
            first = jepa.run.pid
            assert "nothing for" in one("x")["error"] and jepa.run.pid == first  # one failure does not end it
            assert "error" in one("leave")
            assert one("exp(cos(x))")["proposals"][0]["integral"] is True  # started again
            assert "within" in one("sleep", 1)["error"]
            got = jepa.ask({"kind": "fit", "x": [float(k) for k in range(20)], "y": [2000.0 * k + 7000 for k in range(20)]}, 20)
            assert got["proposals"], got
            f = sp.lambdify(X, core.read(got["proposals"][0]["formula"]))
            assert abs(f(3) - 13000) < 1, got
        with tool.Jepa(command + ["broken"]) as jepa:
            assert "no weights" in jepa.ask({"kind": "fit"}, 20)["error"]
        with tool.Jepa(["false"]) as jepa:
            assert "does not start" in jepa.ask({}, 5)["error"]
        with tool.Jepa(["true"]) as jepa:  # gone before a long question is taken: closing must not break
            assert "does not start" in jepa.ask({"long": "x" * 200000}, 5)["error"]
    finally:
        del os.environ["PYTHONPATH"]


def server():
    def send(method, params=None, **more):
        return tool.reply(dict({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}, **more), None, lambda q, s: core.run(dict(q, seconds=s)))

    assert send("initialize", {"protocolVersion": "2025-06-18"})["result"]["protocolVersion"] == "2025-06-18"  # RustingStrata's
    assert send("initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-11-25"
    assert tool.reply({"jsonrpc": "2.0", "method": "notifications/initialized"}, None) is None
    assert send("server/discover")["error"]["code"] == -32601  # a newer client goes on with initialize
    assert send("ping")["result"] == {}
    listed = send("tools/list")["result"]["tools"]
    assert [t["name"] for t in listed] == ["math"] and set(listed[0]["inputSchema"]["properties"]["op"]["enum"]) == set(core.OPS)
    got = send("tools/call", {"name": "math", "arguments": {"op": "integrate", "expr": "x", "from": 0, "to": 1, "proposals": [1], "seconds": 99}})["result"]  # numbers as numbers; unknown words dropped
    assert not got["isError"] and "1/2" in got["content"][0]["text"], got
    assert send("tools/call", {"name": "math", "arguments": {"op": "value", "expr": "1/0"}})["result"]["isError"]
    for params in ({"name": "shell"}, {"name": "math", "arguments": [1]}):
        assert send("tools/call", params)["error"]["code"] == -32602
    assert tool.reply([1], None)["error"]["code"] == -32600
    lines = ['{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}', '{"jsonrpc":"2.0","method":"notifications/initialized"}', "nonsense",
             '{"jsonrpc":"2.0","id":"b","method":"tools/call","params":{"name":"math","arguments":{"op":"derive","expr":"x^2"}}}']
    done = subprocess.run([sys.executable, ROOT + "/scripts/tools/math_tool.py", "mcp", "--no-jepa"], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=60)
    got = [json.loads(line) for line in done.stdout.splitlines()]
    assert [g["id"] for g in got] == [1, None, "b"] and "2*x" in got[2]["result"]["content"][0]["text"], (got, done.stderr)


def files(folder):
    os.environ["STRATA_MCP"] = path = folder + "/deep/mcp.json"
    try:
        tool.connect("rusting")
        with open(path) as f:
            assert json.load(f)["mcpServers"]["math"]["args"] == ["math", "mcp"]
        with open(path, "w") as f:
            json.dump({"mcpServers": {"notes": {"command": "x"}}, "more": 1}, f)
        tool.connect("rusting")
        with open(path) as f:
            both = json.load(f)
        assert set(both["mcpServers"]) == {"notes", "math"} and both["more"] == 1 and os.path.isfile(path + ".before-math")
        for text in ("{", "[]", '{"mcpServers": {"math": {"command": "mine"}}}'):
            with open(path, "w") as f:
                f.write(text)
            try:
                tool.connect("rusting")
            except SystemExit:
                with open(path) as f:
                    assert f.read() == text
            else:
                raise AssertionError("overwritten: " + text)
    finally:
        del os.environ["STRATA_MCP"]
    os.makedirs(folder + "/w/a")
    with open(folder + "/w/a/model.safetensors", "wb") as f:
        f.write(b"abc")
    right = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert tool.verify(folder + "/w", {"a": (3, right)}) == []
    assert tool.verify(folder + "/w", {"a": (3, "0" * 64), "b": (3, right)}) == ["a", "b"]
    assert all(len(h) == 64 and int(h, 16) for _, h in tool.FILES.values())
    with open(folder + "/m.csv", "w") as f:
        f.write("time;volt;amp\n1;2;3\n2;4;x\n3;6;9\n")
    assert tool.points(folder + "/m.csv", "time", "3") == [[1, 3], [3, 9]]
    for bad in (("time", "9e"), ("0", "1")):
        try:
            tool.points(folder + "/m.csv", *bad)
        except tool.Wrong:
            continue
        raise AssertionError(bad)
    assert tool.words(["-x^2", "--to", "-1", "-h"]) == [" -x^2", "--to", " -1", "-h"]


KNOWN = {"definite": {"op": "integrate", "expr": "x^3*exp(2x)", "from": "0", "to": "1"}, "ode": {"op": "ode", "expr": "y''+3y'+2y=exp(x)", "at": "y(0)=0, y'(0)=1"},
         "limit": {"op": "limit", "expr": "(sin(x)-x*cos(x))/x^3", "to": "0"}, "sum": {"op": "sum", "expr": "k^2*2^k", "var": "k", "from": "1", "to": "12"},
         "power": {"op": "value", "expr": "17^13-13^17"}, "system": {"op": "solve", "expr": "3a+2b-c=7; a-4b+5c=-2; 2a+b+3c=4"}}


def comparing(folder):
    """does the tool pay? (benchmarks/math_bench.py, and the tuner's step around it): the server's replies are made up, nothing listens anywhere"""
    os.environ.update(RUSTING_DIR=folder + "/state", RUSTING_BIN=folder + "/engine", RUSTING_MODEL=folder + "/model.gguf")
    import rusting_tune
    bench = rusting_tune.math_bench
    quick = lambda q, seconds: core.run(dict(q, seconds=seconds))
    for name, _, (how, wanted), _ in bench.QUESTIONS:  # the results that answers are marked against, calculated again
        if how == "is":
            out = core.run(KNOWN[name])
            same(out["result"].split("b = ")[1].split(",")[0] if name == "system" else out["result"], wanted)
    for text, wanted in (("so\nANSWER: x*exp(x)", "x*exp(x)"), ("**ANSWER:** `F(x) = x^2/2 + C`.", "x^2/2 + C"), ("ANSWER: 1\nno\nANSWER: $y = 2$", "2"), ("nothing", ""), (None, "")):
        assert bench.answer_in(text) == wanted, (text, bench.answer_in(text))
    assert bench.right("x*sin(x)+cos(x)+C", ("anti", "x*cos(x)"), quick) and not bench.right("x*sin(x)", ("anti", "x*cos(x)"), quick)
    assert bench.right("0.125*exp(2)+3/8", ("is", "(exp(2)+3)/8"), quick)
    for bad in ("", "\\frac{1}{3}", "0.3333", "I do not know"):
        assert not bench.right(bad, ("is", "1/3"), quick), bad

    asked = []

    def send(body):  # knows nothing by itself, asks the tool where it has one
        asked.append(body)
        question, last = body["messages"][0]["content"], body["messages"][-1]
        reply = lambda message, why="stop": {"choices": [{"message": message, "finish_reason": why}], "usage": {"completion_tokens": 10}}
        if "17^13" not in question:
            return reply({"content": "ANSWER: 5"})
        if body["chat_template_kwargs"]["enable_thinking"]:
            return reply({"content": ""}, "length")
        if "tools" not in body:
            return reply({"content": "I guess.\nANSWER: 12"})
        if last["role"] == "tool":
            assert last["tool_call_id"] == "c1" and body["messages"][-2]["tool_calls"]
            return reply({"content": "ANSWER: " + last["content"].split("result : ")[1].split("\n")[0]})
        return reply({"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "math", "arguments": json.dumps({"op": "value", "expr": "17^13-13^17"})}}]}, "tool_calls")

    kept, said = [], []
    done = bench.run(send, None, keep=lambda d: kept.append(len(d)), say=said.append)
    assert kept == list(range(1, 37)) and done["tool/power"]["right"] and done["tool/power"]["calls"] == 1 and done["tool/power"]["tokens"] == 20, done["tool/power"]
    assert not done["alone/power"]["right"] and done["thinking/power"]["cut"] and sum(r["right"] for r in done.values()) == 1
    assert bench.report(done, said.append) is True and any("pays here, 1 right instead of 0" in x for x in said), said
    before = len(asked)
    done.pop("tool/power")
    bench.run(send, None, done, say=lambda *_: None)
    assert len(asked) == before + 2  # only what was missing
    for tool_way, wanted in (((8, 2, 20, 0, 9), False), ((9, 2, 20, 0, 9), False), ((8, 2, 5, 0, 9), True), ((12, 3, 99, 0, 0), False), ((9, 3, 99, 0, 9), True)):
        assert bench.verdict({"alone": (3, 0, 2, 0, 0), "thinking": (8 if tool_way[2] != 20 or tool_way[0] == 8 else 10, 2, 20, 0, 0), "tool": tool_way})[0] is wanted, tool_way

    starts, said = [], []

    def start(cmd, env, log, port, tokens, then):
        starts.append(cmd)
        try:
            return then("http://made.up") if len(starts) > 1 else dict(error="no card", x=0)
        except KeyError:
            return {"error": "the server died"}
    rusting_tune.run_once, rusting_tune.say, bench.request = start, said.append, lambda url, body, key=None: send(body)
    bench.M.jepa_there = lambda: "not here"
    config = {"args": {"--mtp": 1}, "set": {}, "extra": []}
    rusting_tune.with_math(config)
    assert "stopped, no card" in said[-1], said
    real, bench.request = bench.request, lambda url, body, key=None: send(body) if len(asked) % 10 else asked.append(0) or {}  # dies on the way
    rusting_tune.with_math(config)
    assert "the server died" in said[-1], said
    with open(folder + "/state/tune-math.json") as f:
        so_far = len(json.load(f)["done"])
    assert 0 < so_far < 36
    bench.request = real
    del said[:]
    rusting_tune.with_math(config)
    assert any("%d of 36 answers are there" % so_far in x for x in said) and any("the tool : " in x for x in said), said
    assert starts[-1][-4:-2] == ["--mtp", "1"] and starts[-1][-2] == "--port", starts[-1]
    rusting_tune.with_math(config)
    assert len(starts) == 3  # complete: told again, not measured again
    rusting_tune.with_math(dict(config, args={}))
    assert len(starts) == 4  # other settings: from the beginning


def main():
    begin = time.time()
    with tempfile.TemporaryDirectory() as folder:
        for part in (reading, grid, calculating, proposals, lambda: processes(folder), server, lambda: files(folder), lambda: comparing(folder)):
            part()
    print("math_check: ok (%d s)%s" % (time.time() - begin, "" if SCIPY else "; without SciPy the parts for differential equations and points were left out"))


if __name__ == "__main__":
    main()

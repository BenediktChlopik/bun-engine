#!/usr/bin/env python3
"""Does the tool "math" pay for this model on this PC? Twelve questions, each asked three ways of a server that runs already:

  alone      the model answers at once
  thinking   the model thinks first (up to 4096 tokens)
  tool       the model may call "math" (SymPy, Func-JEPA; scripts/tools/math_tool.py) and answers at once

SymPy marks the answers, the same way for all three: an antiderivative by its derivative, the rest against the known result. Three of the
integrals are ones that SymPy 1.14 misses, so there the tool needs Func-JEPA.

  bin/bun-engine math bench [--url http://127.0.0.1:8080] [--key KEY] [--no-jepa] [--out FILE]
"bin/bun-engine rusting tune" does the same near its end with the tuned settings (alone: rusting tune --math).
"""
import json
import os
import re
import sys
import time
import urllib.request

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import math_tool as M  # noqa: E402

HARD = "SymPy misses it"
QUESTIONS = [  # name, question, how it is marked ("anti": the formula to integrate, or the right result), remark
    ("parts", "Find an antiderivative of x^2*sin(3*x).", ("anti", "x^2*sin(3x)"), ""),
    ("cycle", "Find an antiderivative of exp(2*x)*cos(3*x).", ("anti", "exp(2x)*cos(3x)"), ""),
    ("fraction", "Find an antiderivative of (3*x+5)/(x^2+4*x+13).", ("anti", "(3x+5)/(x^2+4x+13)"), ""),
    ("hard1", "Find an antiderivative of 2*x*exp(cos(x))*cos(x^2) - exp(cos(x))*sin(x)*sin(x^2).", ("anti", "2x*exp(cos(x))*cos(x^2) - exp(cos(x))*sin(x)*sin(x^2)"), HARD),
    ("hard2", "Find an antiderivative of x*exp(x)*sin(x)/sqrt(x^2+1) + sqrt(x^2+1)*exp(x)*sin(x) + sqrt(x^2+1)*exp(x)*cos(x).",
     ("anti", "x*exp(x)*sin(x)/sqrt(x^2+1) + sqrt(x^2+1)*exp(x)*sin(x) + sqrt(x^2+1)*exp(x)*cos(x)"), HARD),
    ("hard3", "Find an antiderivative of cos(x)^3/(2*sqrt(sin(x)+2)) - 2*sqrt(sin(x)+2)*sin(x)*cos(x).", ("anti", "cos(x)^3/(2*sqrt(sin(x)+2)) - 2*sqrt(sin(x)+2)*sin(x)*cos(x)"), HARD),
    ("definite", "Calculate the integral of x^3*exp(2*x) from 0 to 1 exactly.", ("is", "(exp(2)+3)/8"), ""),
    ("ode", "Solve y'' + 3*y' + 2*y = exp(x) with y(0) = 0 and y'(0) = 1. Give y as a formula of x.", ("is", "exp(x)/6 + exp(-x)/2 - 2*exp(-2x)/3"), ""),
    ("limit", "Calculate the limit of (sin(x) - x*cos(x))/x^3 for x to 0.", ("is", "1/3"), ""),
    ("sum", "Calculate the sum of k^2*2^k for k = 1 to 12 exactly.", ("is", "1007610"), ""),
    ("power", "Calculate 17^13 - 13^17 exactly.", ("is", "-8640511341348431996"), ""),
    ("system", "Solve 3*a + 2*b - c = 7, a - 4*b + 5*c = -2, 2*a + b + 3*c = 4. Give only the value of b.", ("is", "37/46"), ""),
]
ENDING = "\nExact, no decimals. End with one line: ANSWER: and the result in plain text such as x*exp(2*x)/3 - sqrt(5), without LaTeX."
WAYS = {"alone": (False, False, 1024), "thinking": (True, False, 4096), "tool": (False, True, 1024)}  # thinks, has the tool, tokens a reply
ROUNDS = 5


def answer_in(text):
    """what stands behind the last ANSWER:, without decoration; "" without one"""
    found = re.findall(r"ANSWER\**\s*:\**[ \t]*(.*)", text or "")
    last = found[-1].lstrip("`$* ").rstrip("`$*. \r") if found else ""
    return re.sub(r"^(?:F\(x\)|y\(x\)|y|b)\s*=\s*", "", last)


def right(given, marking, calculate=M.core):
    """is it the right result?"""
    how, wanted = marking
    if not given:
        return False
    if how == "anti":
        d = calculate({"op": "derive", "expr": given, "var": "x"}, 20)
        if d.get("error"):
            return False
        given = d["result"]
    return str(calculate({"op": "check", "expr": given, "with": wanted}, 30).get("result") or "").startswith("equal")


def request(url, body, key=None):
    head = dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + key} if key else {}))
    with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), head), timeout=1800) as r:
        return json.load(r)


def one(question, way, send, work):
    """one question one way: {given, seconds, tokens, calls, cut}. send(body) -> the server's reply; work(arguments) -> the tool's text"""
    thinks, has_tool, tokens = WAYS[way]
    chat, out, began = [{"role": "user", "content": question + ENDING}], {"tokens": 0, "calls": 0, "cut": False}, time.time()
    body = {"model": "qwen4", "max_tokens": tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": thinks}}
    if has_tool:
        body["tools"] = [{"type": "function", "function": {"name": "math", "description": M.TOOL["description"], "parameters": M.TOOL["inputSchema"]}}]
    text = ""
    for _ in range(ROUNDS):
        r = send(dict(body, messages=chat))
        choice = r["choices"][0]
        message, text = choice["message"], choice["message"].get("content") or ""
        out["tokens"] += (r.get("usage") or {}).get("completion_tokens") or (r.get("timings") or {}).get("predicted_n") or 0
        out["cut"] = choice.get("finish_reason") == "length"
        calls = message.get("tool_calls") or []
        if not calls:
            break
        chat.append({"role": "assistant", "content": text, "tool_calls": calls})
        for c in calls:
            out["calls"] += 1
            try:
                given = json.loads(c["function"].get("arguments") or "{}")
                result = work(given) if c["function"]["name"] == "math" and isinstance(given, dict) else "error  : there is one tool here: math"
            except ValueError:
                result = "error  : the arguments are not JSON"
            chat.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": result})
    return dict(out, given=answer_in(text), seconds=round(time.time() - began, 1))


def run(send, jepa, done=None, keep=lambda done: None, say=print, work=None):
    """all questions all ways; done: {"way/name": result} of an earlier run, which is not asked again; keep(done) after every answer"""
    done = {} if done is None else done

    def tool(given):
        try:
            return M.tell(M.solve(M.question(given), jepa))
        except M.Wrong as e:
            return "error  : %s" % e
    for way in WAYS:
        for name, question, marking, _ in QUESTIONS:
            key = way + "/" + name
            if key not in done:
                r = one(question, way, send, work or tool)
                done[key] = dict(r, right=right(r["given"], marking))
                keep(done)
                say("  %-9s %-9s %-5s %5.0f s  %s" % (way, name, "right" if done[key]["right"] else "wrong", r["seconds"], r["given"][:70] or ("cut off" if r["cut"] else "no answer line")))
    return done


def summary(done):
    """{way: (right, right of the hard ones, seconds a question, tokens a question, calls)}"""
    out = {}
    for way in WAYS:
        got = [(done["%s/%s" % (way, q[0])], q[3]) for q in QUESTIONS]
        out[way] = (sum(r["right"] for r, _ in got), sum(r["right"] for r, hard in got if hard), sum(r["seconds"] for r, _ in got) / len(got),
                    sum(r["tokens"] for r, _ in got) / len(got), sum(r["calls"] for r, _ in got))
    return out


def verdict(s):
    """does the tool pay? More right than both other ways, or as many as the better one in less time"""
    tool, others = s["tool"], [s["alone"], s["thinking"]]
    best = max(others, key=lambda r: (r[0], -r[2]))
    if tool[4] == 0:
        return False, "the model never called the tool"
    if tool[0] > best[0]:
        return True, "%d right instead of %d" % (tool[0], best[0])
    if tool[0] == best[0] and tool[2] < 0.9 * best[2]:
        return True, "as many right in %.0f instead of %.0f seconds a question" % (tool[2], best[2])
    return False, "%d right against %d without it, %.0f against %.0f seconds a question" % (tool[0], best[0], tool[2], best[2])


def report(done, say=print):
    s, hard = summary(done), sum(bool(q[3]) for q in QUESTIONS)
    for way, (n, h, seconds, tokens, calls) in s.items():
        say("  %-9s: %2d of %d right (%d of %d that SymPy misses), %4.0f s and %5.0f tokens a question%s"
            % (way, n, len(QUESTIONS), h, hard, seconds, tokens, ", %d calls" % calls if calls else ""))
    pays, why = verdict(s)
    say("  the tool : %s, %s (twelve questions: one more or less can be chance)" % ("pays here" if pays else "does not pay here", why))
    if pays:
        say("  use it   : bin/bun-engine math connect rusting   (other programs: math connect)")
    return pays


def main(url, key, jepa, out):
    done = {}

    def keep(done):
        if out:
            with open(out, "w") as f:
                json.dump(done, f, indent=1)
    run(lambda body: request(url, body, key), jepa, done, keep)
    report(done)

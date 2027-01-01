#!/usr/bin/env python3
"""benchmarks/switch_quality.py without a server or a model: the replies are made up in this process. The tasks, their marking, the comparison of
two runs, and the code tasks with their own right solutions (run without the jail: it is our code, not a model's)."""
import contextlib
import io
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/benchmarks")
import switch_quality as Q  # noqa: E402

failed = []


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  %r" % (got,)), flush=True)
    if not ok:
        failed.append(name)


todo = Q.tasks()
kinds = {k: sum(t["kind"] == k for t in todo) for k in Q.KINDS}
check("the tasks are fixed: as many of each kind as the help says", kinds == {"chain": 24, "output": 16, "math": 4, "code": 10, "tools": 8}, kinds)
check("each has its own id, and a second list is the same", len({t["id"] for t in todo}) == len(todo) and Q.tasks() == todo)


def right_reply(task):
    calls, text = [], ""
    if task["kind"] in ("chain", "output"):
        text = "so\nANSWER: " + task["sampling"]["answer"]
    elif task["kind"] == "math":
        text = "ANSWER: " + task["right"]
    elif task["kind"] == "code":
        text = "```python\n%s```" % task["solution"]
    else:
        calls = [{"function": {"name": n, "arguments": json.dumps(x)}} for n, x in reversed(task["calls"])]
        text = task["holds"]
    return {"choices": [{"message": {"content": text, "tool_calls": calls}, "finish_reason": "stop"}]}


by_prompt = {t["prompt"]: t for t in todo}
sent = []


def send(body):
    sent.append(body)
    return right_reply(by_prompt[body["messages"][0]["content"]])


with tempfile.TemporaryDirectory() as folder:
    good = {t["id"]: Q.run_code(t, "```python\n%s```" % t["solution"], folder, jailed=False) for t in todo if t["kind"] == "code"}
    check("code: every task's own solution passes", all(good.values()), good)
    task = next(t for t in todo if t["id"] == "code-second_largest")
    check("code: a wrong function fails", not Q.run_code(task, "```python\ndef second_largest(xs):\n    return sorted(xs)[-2]\n```", folder, jailed=False))
    check("code: no function at all fails", not Q.run_code(task, "I cannot do that.", folder, jailed=False))

code = lambda task, content, folder: task["solution"] in content
right = Q.ask_all(send, todo, False, 1500, code=code, say=lambda *_: None)
check("right replies are all marked right", all(r["ok"] for r in right.values()), [k for k, r in right.items() if not r["ok"]])
check("asked without chance and without thinking, tools only for the tool tasks", all(b["temperature"] == 0 and b["reasoning_effort"] == "none" for b in sent)
      and sum("tools" in b for b in sent) == 8)
check("with --think nothing switches thinking off", "reasoning_effort" not in Q.body_for(todo[0], True, 6000))

weather = Q.CALLS[0][1]
check("calls: a wrong argument, an extra one, a second call and unreadable arguments are wrong", not any(Q.same_calls(got, weather) for got in (
    [["get_weather", {"city": "Bergen", "unit": "celsius"}]], [["get_weather", {"city": "Oslo", "unit": "celsius", "days": 2}]],
    [["get_weather", {"city": "Oslo", "unit": "celsius"}]] * 2, [["get_weather", None]], [])))
check("calls: case and outer spaces do not count", Q.same_calls([["get_weather", {"city": " oslo", "unit": "Celsius"}]], weather))
check("calls: 15.0 is 15", Q.same_calls([["set_timer", {"minutes": 15.0}]], [("set_timer", {"minutes": 15})]))
cut = dict(Q.read_reply(right_reply(todo[0])), finish="length")
check("a cut-off answer is wrong", not Q.mark(todo[0], cut))

lines, worse = Q.compare(right, right)
check("compare: the same run is the same answers", not worse and lines[-1] == "verdict : the same answers", lines)
one_lost = dict(right, **{"math-sum": dict(right["math-sum"], ok=False, content="ANSWER: 1")})
lines, worse = Q.compare(right, one_lost)
check("compare: a lost task is named and counts as worse", worse and "lost    : math-sum" in lines and "WORSE" in lines[-1], lines)
lines, worse = Q.compare(one_lost, right)
check("compare: gained is not worse, and no proof of equality", not worse and "cannot show a small difference" in lines[-1], lines)
lines, worse = Q.compare(dict(right, **{"math-limit": dict(right["math-limit"], ok=False)}), one_lost)
check("compare: as many right, but one lost: look at it", not worse and "look at them" in lines[-1], lines)

with tempfile.TemporaryDirectory() as folder:
    file = folder + "/without.json"
    with open(file, "w") as f:
        json.dump({"settings": {"think": False, "tokens": 1500}, "model": "m", "rows": right}, f)
    rows, model = Q.saved(file, todo, {"think": False, "tokens": 1500})
    check("--against reads what --save wrote", rows == right and model == "m")
    for why, settings in (("other settings", {"think": True, "tokens": 6000}), ("no such file", None)):
        try:
            Q.saved(file if settings else folder + "/none", todo, settings)
            check("--against refuses: " + why, False)
        except SystemExit as e:
            check("--against refuses: " + why, "quality:" in str(e), e)

    Q.sender = lambda url, key: send
    Q.model_at = lambda url, key: "m"
    for args, want in ((["--only", "chain,math", "--save", folder + "/a.json"], "right   : 28 of 28"),
                       (["--only", "chain,math", "--against", folder + "/a.json"], "verdict : the same answers")):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code_ = Q.main(args)
        check("main %s" % args[2], code_ == 0 and want in out.getvalue(), out.getvalue())

print("\n%d failed" % len(failed) if failed else "\nall ok")
sys.exit(1 if failed else 0)

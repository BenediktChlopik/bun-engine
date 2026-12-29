#!/usr/bin/env python3
"""bin/bun-engine crew with a stand-in for the model: is a plan checked, does the solver keep to the order and the places, do agents really work at the
same time and get the results they need, and does a run go on where it failed. No GPU, no model; OR-Tools is optional."""
import http.server
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import crew as C  # noqa: E402

failed = []


def check(name, ok, *notes):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "".join("\n" + str(n)[:1500] for n in notes)))
    if not ok:
        failed.append(name)


def wrong(plan, **how):
    try:
        C.checked(plan, **how)
        return ""
    except C.PlanError as e:
        return str(e)


T = lambda i, *after, **more: dict({"id": i, "do": "write " + i, "after": list(after)}, **more)
check("a plan that cannot work is refused with the reason", "circle" in wrong([T("a", "b"), T("b", "a")]) and "no task" in wrong([T("a", "x")]) and "two tasks" in wrong([T("a"), T("A")])
      and "no id" in wrong([T("../x")]) and "at most 2" in wrong([T(x) for x in "abcd"], most=2) and "tasks" in wrong({}) and "number" in wrong([T("a", words="5")]) and "do" in wrong([{"id": "a"}]))
got = C.checked([T("a"), T("b"), T("c", "a")])
check("loose ends are joined by a last task", got["result"]["after"] == ["b", "c"] and len(got) == 4, got)
got = C.checked([T("a"), T("b"), T("result", "a")])
check("... which may be the plan's own", got["result"]["after"] == ["a", "b"] and len(got) == 3, got)
check("JSON is found between other words", C.json_in('Sure:\n```json\n{"tasks": []}\n```') == {"tasks": []})


def valid(start, times, after, places, busy):
    ends = dict(busy, **{n: start[n] + times[n] for n in times})
    return all(start[n] >= ends[x] for n in times for x in after[n] if x in ends) and all(
        sum(start[n] <= t < start[n] + times[n] for n in times) + sum(t < b for b in busy.values()) <= places for t in start.values())


rnd, solver = random.Random(4), importlib.util.find_spec("ortools") is not None
bad, better = [], 0
for _ in range(60 if solver else 200):
    names = ["t%d" % i for i in range(rnd.randint(2, 9))]
    times = {n: rnd.randint(1, 30) for n in names}
    busy = {"run": rnd.randint(1, 20)} if rnd.random() < 0.5 else {}
    after = {n: [x for x in names[:i] if rnd.random() < 0.3] + (["run"] if busy and rnd.random() < 0.2 else []) for i, n in enumerate(names)}
    places = rnd.randint(1, 4)
    rule = C.by_rule(times, after, places, busy)
    end = lambda s: max(s[n] + times[n] for n in names)
    if not valid(rule, times, after, places, busy):
        bad.append(("rule", times, after, places, busy, rule))
    if solver:
        best = C.by_solver(times, after, places, busy, 5)
        if not best or not valid(best, times, after, places, busy) or end(best) > end(rule):
            bad.append(("solver", times, after, places, busy, best))
        else:
            better += end(best) < end(rule)
check("order and places are kept in made-up plans%s" % (", the solver never ends later than the rule (earlier in %d of 60)" % better if solver else " (OR-Tools is not installed: rule only)"), not bad, bad[:1])


class Model(http.server.BaseHTTPRequestHandler):
    seen, now, most, broken, lock, plans = [], 0, 0, set(), threading.Lock(), []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.reply(json.dumps({"total_slots": 3}).encode(), "application/json")

    def reply(self, data, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system, last = body["messages"][0]["content"], body["messages"][-1]["content"]
        if system.startswith("You plan"):
            text = Model.plans.pop(0)
        else:
            name = re.search(r'Your task \("([^"]+)"\)', last)[1]
            with Model.lock:
                Model.now += 1
                Model.most = max(Model.most, Model.now)
                Model.seen.append((name, last, system))
            time.sleep(0.25)
            with Model.lock:
                Model.now -= 1
            if name in Model.broken:
                return self.reply(b"no", "text/plain", 500)
            text = "TEXT-OF-" + name
        self.reply(("data: %s\n\ndata: [DONE]\n\n" % json.dumps({"choices": [{"delta": {"content": text}}]})).encode(), "text/event-stream")


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
threading.Thread(target=server.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory() as d:
    env = dict(os.environ, CREW_DIR=d + "/crew", CREW_PAUSE="0", USERS_FILE=d + "/none")

    def crew(*args):
        r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "crew", "--url", "http://127.0.0.1:%d/v1" % server.server_address[1], *args], env=env, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=120)
        return r.returncode, r.stdout + r.stderr

    plan = json.dumps({"tasks": [T("a"), T("b"), T("c"), T("d"), T("e", "a", "b")]})
    Model.plans = ["I would say", "Here: " + plan]
    code, out = crew("Compare", "things")
    order = [n for n, *_ in Model.seen]
    check("the model's plan runs to the end, after a plan that was none", code == 0 and "asked again" in out and "TEXT-OF-result" in out and sorted(order) == ["a", "b", "c", "d", "e", "result"], out)
    check("the server's places are used, and no more", Model.most == 3 and "3 at once" in out, Model.most, out)
    last = {n: (text, system) for n, text, system in Model.seen}
    check("a task gets the results it needs and no others", all("TEXT-OF-" + x in last["e"][0] for x in "ab") and "TEXT-OF-c" not in last["e"][0] and "TEXT-OF-e" in last["result"][0], last["e"][0])
    check("all chats begin the same, so that the server reads it once", len({s for _, s in last.values()}) == 1 and "Compare things" in last["a"][1])
    run = d + "/crew/" + sorted(os.listdir(d + "/crew"))[-1]
    check("plan, tasks and result are kept", {"plan.json", "task-a.md", "result.md"} <= set(os.listdir(run)) and open(run + "/result.md").read() == "TEXT-OF-result", os.listdir(run))

    with open(d + "/own.json", "w") as f:
        json.dump({"goal": "mine", "tasks": [T("one"), T("two", "one"), T("three")]}, f)
    Model.seen.clear()
    code, out = crew("--file", d + "/own.json", "--plan")
    check("--plan shows and starts nothing", code == 0 and not Model.seen and "--continue" in out, out)
    Model.broken = {"one"}
    code, out = crew("--continue")
    check("a task that fails twice stops what needs it, not the others", code != 0 and [n for n, *_ in Model.seen].count("one") == 2 and "three" in [n for n, *_ in Model.seen] and "two" not in [n for n, *_ in Model.seen]
          and "1 of 4 tasks done" in out, out)
    Model.broken, Model.most = set(), 0
    Model.seen.clear()
    code, out = crew("--continue", "--users", "1")
    check("--continue does only the rest; --users 1: one at a time", code == 0 and [n for n, *_ in Model.seen] == ["one", "two", "result"] and Model.most == 1, out)
    Model.plans = ["no"] * 3
    code, out = crew("x")
    check("three bad plans: an end with a way out", code != 0 and "--file" in out and "Traceback" not in out, out)
    code, out = crew("--url", "http://127.0.0.1:1/v1", "x")
    check("no server: said in words", code != 0 and "no answer" in out and "Traceback" not in out, out)
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

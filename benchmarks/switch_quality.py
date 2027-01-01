#!/usr/bin/env python3
"""bin/bun-engine quality [--url URL] [--with URL2 | --save FILE | --against FILE] [--think] [--tokens N] [--only KIND,KIND] [--key KEY]

Do the answers get worse with a switch? Fixed tasks, each with one right result, asked of an engine that runs already, at temperature 0:
  chain    24 sums over several steps, beside a second chain that leads nowhere   (run_server_sampling.py)
  output   16 programs: what do they print?                                       (run_server_sampling.py)
  math      4 exact results: a number or a fraction                               (math_bench.py)
  code     10 functions to write, run on fixed inputs in a jail                   (run_quality_bench.py; needs bubblewrap, else left out)
  tools     8 requests with tools: the right calls with exactly the right arguments, or none

Without and with the switch, one engine at a time (a switch is an option of its start):
  bin/bun-engine start qwen                       bin/bun-engine quality --save without.json
  bin/bun-engine stop; bin/bun-engine start qwen --fast
                                                  bin/bun-engine quality --against without.json
With two engines at once: --url without --with URL2.

It says which tasks were right only without and only with, and how many answers are the same word for word. Exit 1: fewer right with the switch.
So few tasks show a switch that breaks answers, not one that makes them a little worse: "no task lost" is no proof of equal quality.
Never run against a real model."""
import argparse
import json
import os
import sys
import tempfile
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math_bench  # noqa: E402
import run_quality_bench as jail  # noqa: E402
import run_server_sampling as sampling  # noqa: E402

KINDS = ("chain", "output", "math", "code", "tools")
MATH = ("sum", "power", "system", "limit")  # those of math_bench whose result is one number or fraction: no SymPy needed to mark them
QUIET = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
# name, what the function does, the right one, inputs to run both on
CODE = (
    ("is_palindrome", "is_palindrome(s): True if the text s reads the same in both directions, ignoring case and everything that is not a letter or a digit",
     "def is_palindrome(s):\n    t = [c.lower() for c in s if c.isalnum()]\n    return t == t[::-1]\n",
     [["A man, a plan, a canal: Panama"], ["abc"], [""], ["No 'x' in Nixon"], ["12 21"], ["ab"]]),
    ("merge_intervals", "merge_intervals(intervals): merges all overlapping or touching [start, end] lists and returns them as a list of lists, ordered by start",
     "def merge_intervals(intervals):\n    out = []\n    for a, b in sorted(intervals):\n        if out and a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n"
     "        else:\n            out.append([a, b])\n    return out\n",
     [[[[1, 3], [2, 6], [8, 10], [15, 18]]], [[[5, 6], [1, 4], [4, 5]]], [[]], [[[1, 10], [2, 3]]]]),
    ("second_largest", "second_largest(xs): the second largest distinct value of the list of numbers xs, or None if there is none",
     "def second_largest(xs):\n    v = sorted(set(xs))\n    return v[-2] if len(v) > 1 else None\n",
     [[[3, 1, 4, 4, 5, 5]], [[2, 2]], [[]], [[-1, -5, -3]], [[7]]]),
    ("run_length", "run_length(s): the run-length encoding of the text s as one string, each run as the character and then its length, \"aaab\" gives \"a3b1\"",
     "def run_length(s):\n    out, i = '', 0\n    while i < len(s):\n        j = i\n        while j < len(s) and s[j] == s[i]:\n            j += 1\n"
     "        out += s[i] + str(j - i)\n        i = j\n    return out\n",
     [["aaab"], [""], ["abc"], ["zzzzzzzzzzzz"], ["aabbaa"]]),
    ("roman_to_int", "roman_to_int(s): the number that the Roman numeral s (upper case, 1 to 3999) stands for",
     "def roman_to_int(s):\n    v = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n"
     "    return sum(-v[c] if i + 1 < len(s) and v[s[i + 1]] > v[c] else v[c] for i, c in enumerate(s))\n",
     [["XIV"], ["MCMXCIV"], ["III"], ["LVIII"], ["MMMCMXCIX"], ["XL"]]),
    ("brackets_ok", "brackets_ok(s): True if the brackets ()[]{} in s are balanced and properly nested; other characters do not count",
     "def brackets_ok(s):\n    open_, pairs = [], {')': '(', ']': '[', '}': '{'}\n    for c in s:\n        if c in '([{':\n            open_.append(c)\n"
     "        elif c in pairs:\n            if not open_ or open_.pop() != pairs[c]:\n                return False\n    return not open_\n",
     [["([]{})"], ["(]"], ["(("], [""], ["a(b[c]d)e"], [")("]]),
    ("rotate", "rotate(xs, k): a new list with the elements of xs moved k places to the right, around the end; k may be negative or larger than the list",
     "def rotate(xs, k):\n    if not xs:\n        return []\n    k %= len(xs)\n    return xs[-k:] + xs[:-k] if k else list(xs)\n",
     [[[1, 2, 3, 4, 5], 2], [[1, 2, 3], -1], [[], 3], [[1, 2], 7], [[9], 0]]),
    ("primes_below", "primes_below(n): the list of all prime numbers smaller than n, in ascending order",
     "def primes_below(n):\n    return [p for p in range(2, n) if all(p % d for d in range(2, int(p ** 0.5) + 1))]\n",
     [[30], [2], [0], [3], [200]]),
    ("common_prefix", "common_prefix(words): the longest beginning that all texts in the list words share, \"\" for an empty list",
     "def common_prefix(words):\n    if not words:\n        return ''\n    a, b = min(words), max(words)\n    n = 0\n    while n < len(a) and a[n] == b[n]:\n        n += 1\n    return a[:n]\n",
     [[["flower", "flow", "flight"]], [["dog", "car"]], [[]], [["same", "same"]], [["", "a"]]]),
    ("digit_sum_until_one", "digit_sum_until_one(n): adds up the decimal digits of the whole number n >= 0 again and again until one digit is left and returns it",
     "def digit_sum_until_one(n):\n    while n > 9:\n        n = sum(map(int, str(n)))\n    return n\n",
     [[0], [9], [10], [9875], [123456789]]),
)


def tool(name, what, **params):
    """a tool as a program would offer it; params: name="string" | "integer" | [choices]"""
    of = lambda x: {"type": "string", "enum": x} if isinstance(x, list) else {"type": x}
    return {"type": "function", "function": {"name": name, "description": what,
                                             "parameters": {"type": "object", "properties": {k: of(v) for k, v in params.items()}, "required": list(params)}}}


TOOLS = [tool("get_weather", "The weather of a city now", city="string", unit=["celsius", "fahrenheit"]),
         tool("read_file", "The lines of a file, both ends included", path="string", from_line="integer", to_line="integer"),
         tool("set_timer", "A timer that rings after so many minutes", minutes="integer"),
         tool("search_code", "Looks for a text in the files of a folder", pattern="string", folder="string"),
         tool("create_event", "An entry in the calendar", title="string", date="string", hour="integer"),
         tool("send_message", "Sends a message to a person", to="string", text="string")]
# what is asked, the calls that are right (in any order), and for a task without calls what the text has to hold
CALLS = (
    ("What is the weather in Oslo right now? Use degrees Celsius.", [("get_weather", {"city": "Oslo", "unit": "celsius"})], ""),
    ("Show me lines 20 to 45 of the file src/app/main.py.", [("read_file", {"path": "src/app/main.py", "from_line": 20, "to_line": 45})], ""),
    ("Set a timer for a quarter of an hour.", [("set_timer", {"minutes": 15})], ""),
    ("Search the folder scripts for the text def load_items", [("search_code", {"pattern": "def load_items", "folder": "scripts"})], ""),
    ("Put an entry with the title Dentist into my calendar, on 2027-03-09 at 2 pm. Write the date as YYYY-MM-DD and the hour from 0 to 23.",
     [("create_event", {"title": "Dentist", "date": "2027-03-09", "hour": 14})], ""),
    ("Send Kim exactly this message: build is green", [("send_message", {"to": "Kim", "text": "build is green"})], ""),
    ("What is the weather now in Lima and in Cairo, both in degrees Celsius?",
     [("get_weather", {"city": "Lima", "unit": "celsius"}), ("get_weather", {"city": "Cairo", "unit": "celsius"})], ""),
    ("How much is 6 times 7? Answer with the number only; no tool is needed.", [], "42"),
)


def tasks():
    """[{id, kind, prompt, ...}], always the same"""
    out = [{"id": t["id"].replace("code-", "output-"), "kind": "output" if t["kind"] == "code" else t["kind"], "prompt": t["prompt"], "sampling": t}
           for t in sampling.build_tasks()]
    for name, question, marking, _ in math_bench.QUESTIONS:
        if name in MATH:
            out.append({"id": "math-" + name, "kind": "math", "prompt": question + math_bench.ENDING, "right": marking[1]})
    for name, what, solution, inputs in CODE:
        out.append({"id": "code-" + name, "kind": "code", "entry": name, "solution": solution, "inputs": inputs,
                    "prompt": "Write a Python function %s. Reply with one code block that holds the function, and nothing else." % what})
    out += [{"id": "tools-%d" % i, "kind": "tools", "prompt": prompt, "calls": calls, "holds": holds} for i, (prompt, calls, holds) in enumerate(CALLS, 1)]
    return out


def plain(value):
    """a value of a call, as it is compared: without case and outer spaces; 15.0 is 15"""
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def same_calls(got, wanted):
    """got: [[name, arguments dict or None]]. The same calls, in any order, with exactly these arguments"""
    key = lambda name, args: json.dumps([name, {k: plain(v) for k, v in args.items()}], sort_keys=True)
    if any(not isinstance(args, dict) for _, args in got):
        return False
    return sorted(key(*c) for c in got) == sorted(key(*c) for c in wanted)


def run_code(task, content, folder, jailed=True):
    """does the function in the answer give what the right one gives, for every input?"""
    # grade_humaneval puts "prompt" in front of the code, and "    pass" behind it if the code defines the function itself
    row = {"task_id": task["id"], "prompt": "def _unused():\n", "entry_point": task["entry"], "canonical_solution": "    pass\n\n" + task["solution"],
           "base_input": task["inputs"], "plus_input": [], "atol": 0}
    return jail.grade_humaneval({"content": content}, row, jail.Path(folder), 20, jailed)["correct"]


def mark(task, answer, code=run_code, folder=None):
    """is the answer right? A cut-off answer is not"""
    if answer["finish"] == "length":
        return False
    text = answer["content"]
    if task["kind"] in ("chain", "output"):
        return sampling.grade(task["sampling"], text)[0]
    if task["kind"] == "math":
        return math_bench.answer_in(text).replace(" ", "").replace(",", "") == task["right"]
    if task["kind"] == "code":
        return code(task, text, folder)
    return same_calls(answer["calls"], task["calls"]) and task["holds"] in text


def body_for(task, think, tokens):
    body = {"messages": [{"role": "user", "content": task["prompt"]}], "temperature": 0, "max_tokens": tokens, "stream": False}
    if not think:
        body.update(QUIET)
    if task["kind"] == "tools":
        body["tools"] = TOOLS
    return body


def read_reply(reply):
    """{content, calls: [[name, arguments]], finish} of a server's reply"""
    choice = reply["choices"][0]
    calls = []
    for c in choice["message"].get("tool_calls") or []:
        f = c.get("function") or {}
        try:
            args = json.loads(f.get("arguments") or "{}")
        except (ValueError, TypeError):
            args = None
        calls.append([f.get("name"), args])
    return {"content": choice["message"].get("content") or "", "calls": calls, "finish": choice.get("finish_reason")}


def ask_all(send, todo, think, tokens, code=run_code, say=print):
    """{id: {kind, ok, content, calls, finish}}; send(body) -> the server's reply. An error of the server ends the run: it is no wrong answer"""
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        for i, task in enumerate(todo, 1):
            answer = read_reply(send(body_for(task, think, tokens)))
            out[task["id"]] = dict(answer, kind=task["kind"], ok=bool(mark(task, answer, code, folder)))
            say("  %3d/%d %-26s %s" % (i, len(todo), task["id"], "right" if out[task["id"]]["ok"] else "wrong"))
    return out


def counts(rows):
    """"chain 20/24, ..." in the order of KINDS"""
    out = []
    for kind in KINDS:
        got = [r["ok"] for r in rows.values() if r["kind"] == kind]
        if got:
            out.append("%s %d/%d" % (kind, sum(got), len(got)))
    return ", ".join(out)


def compare(without, with_):
    """(the lines of the comparison, True if there are fewer right with the switch). Both: rows of ask_all for the same tasks"""
    lost = [k for k in without if without[k]["ok"] and not with_[k]["ok"]]
    gained = [k for k in without if with_[k]["ok"] and not without[k]["ok"]]
    same = sum((without[k]["content"], without[k]["calls"]) == (with_[k]["content"], with_[k]["calls"]) for k in without)
    right = [sum(r["ok"] for r in x.values()) for x in (without, with_)]
    cut = [sum(r["finish"] == "length" for r in x.values()) for x in (without, with_)]
    lines = ["without : %d of %d right (%s)%s" % (right[0], len(without), counts(without), ", %d cut off" % cut[0] if cut[0] else ""),
             "with    : %d of %d right (%s)%s" % (right[1], len(with_), counts(with_), ", %d cut off" % cut[1] if cut[1] else ""),
             "answers : %d of %d the same, word for word" % (same, len(without))]
    for name, ids in (("lost", lost), ("gained", gained)):
        if ids:
            lines.append("%-8s: %s" % (name, ", ".join(ids)))
    p = sampling.mcnemar(without, with_)[2]
    if same == len(without):
        verdict = "the same answers"
    elif right[1] < right[0]:
        verdict = "WORSE with the switch: %d right only without, %d only with (McNemar p = %.2f)" % (len(lost), len(gained), p)
    elif lost:
        verdict = "not fewer right, but %d tasks were right only without: look at them" % len(lost)
    else:
        verdict = "no task lost; %d tasks cannot show a small difference" % len(without)
    return lines + ["verdict : " + verdict], right[1] < right[0]


def sender(url, key):
    def send(body):
        try:
            return math_bench.request(url, body, key)
        except (OSError, ValueError) as e:
            sys.exit("quality: %s does not answer: %s. Is the engine running there?" % (url, e))
    return send


def model_at(url, key):
    head = {"Authorization": "Bearer " + key} if key else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/v1/models", headers=head), timeout=30) as r:
            return json.load(r)["data"][0]["id"]
    except (OSError, ValueError, LookupError, TypeError):
        return "unknown"


def chosen(a):
    """the tasks of this run"""
    kinds = a.only.split(",") if a.only else KINDS
    if unknown := set(kinds) - set(KINDS):
        sys.exit("quality: no kind of task %s; there are %s" % (", ".join(sorted(unknown)), ", ".join(KINDS)))
    todo = [t for t in tasks() if t["kind"] in kinds]
    if any(t["kind"] == "code" for t in todo):
        try:
            jail.check_jail()
        except SystemExit:
            print("quality : the code tasks are left out: they run what the model wrote, and that only in a jail (bubblewrap), which does not work here")
            todo = [t for t in todo if t["kind"] != "code"]
    if not todo:
        sys.exit("quality: no task is left")
    return todo


def saved(file, todo, settings):
    """the rows of an earlier --save, if they are of the same tasks asked the same way"""
    try:
        with open(file) as f:
            old = json.load(f)
        rows, there = old["rows"], old["settings"]
    except (OSError, ValueError, KeyError, TypeError):
        sys.exit("quality: %s is not a file of --save" % file)
    if there != settings:
        sys.exit("quality: %s was asked with other settings (%s), this run has %s" % (file, there, settings))
    if lost := [t["id"] for t in todo if t["id"] not in rows]:
        sys.exit("quality: %s has no answers for %s" % (file, ", ".join(lost[:8])))
    return {t["id"]: rows[t["id"]] for t in todo}, old.get("model")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bun-engine quality", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    two = ap.add_mutually_exclusive_group()
    two.add_argument("--with", dest="second", metavar="URL2")
    two.add_argument("--save", metavar="FILE")
    two.add_argument("--against", metavar="FILE")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--tokens", type=int, help="of one answer (1500; with --think 6000)")
    ap.add_argument("--only", default="")
    ap.add_argument("--key")
    a = ap.parse_args(argv)
    settings = {"think": a.think, "tokens": a.tokens or (6000 if a.think else 1500)}
    todo = chosen(a)
    before, model = saved(a.against, todo, settings) if a.against else (None, None)
    rows = ask_all(sender(a.url, a.key), todo, settings["think"], settings["tokens"])
    here = model_at(a.url, a.key)
    if a.second:
        before, model = rows, here
        rows, here = ask_all(sender(a.second, a.key), todo, settings["think"], settings["tokens"]), model_at(a.second, a.key)
    if a.save:
        with open(a.save, "w") as f:
            json.dump({"settings": settings, "model": here, "rows": rows}, f, indent=1)
    if before is None:
        print("right   : %d of %d (%s)%s" % (sum(r["ok"] for r in rows.values()), len(rows), counts(rows), "; kept in " + a.save if a.save else ""))
        return 0
    if model != here:
        print("quality : NOTE: not the same model: %s without, %s with" % (model, here))
    lines, worse = compare(before, rows)
    print("\n".join(lines))
    return 1 if worse else 0


if __name__ == "__main__":
    sys.exit(main())

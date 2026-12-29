#!/usr/bin/env python3
"""bin/bun-engine crew "GOAL"      several agents work on one goal at the same time, all of them users of ONE model server

The model splits the goal into tasks and says which task needs the result of which other. A solver (CP-SAT of Google's OR-Tools) decides what runs
when on the server's places, so that everything is done as early as possible. Every task is a chat of its own, and a task gets the results of
those it needs. After every task the rest is planned anew with the speed measured so far. The last task joins everything into one result.

  first:  bin/bun-engine start rusting --users 4        one Qwen4 that answers 4 chats at once
  then:   bin/bun-engine crew "Compare three ways to back up a home server and recommend one"

  --url URL        the server (http://127.0.0.1:8080/v1);  --model NAME: the model's name there, if it serves several (the pool)
  --users N        so many tasks at once; without it as many as the server says it has places for
  --tasks N        at most so many tasks (12);  --words N: at most so many words per task (400)
  --file FILE      your own plan instead of the model's: {"goal": "...", "tasks": [{"id": "a", "do": "...", "after": [], "words": 300}, ...]}
  --plan           only make and show the plan; change it in the printed file if you like, then --continue
  --continue       go on with the last run: what is done stays done
  --yes            do not ask before the start;  --seconds S: thinking time of the solver per plan (2)

Read the plan before you start: a solver also carries out a wrong plan perfectly. The agents only write text. They open no files, run no commands
and look nothing up, so what they claim is as reliable as the model.
OR-Tools is optional: pip install ortools (NixOS: python3Packages.ortools). Without it a simple rule plans: the task with the longest way behind it
goes first. Both only guess how long a task takes. Several chats at once write more in total, but each one slower than alone.
Everything is kept in runs/crew/DATE/: plan.json, one file per task, result.md. Tried with a stand-in for the model only."""
import argparse
import datetime
import graphlib
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.request

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/scripts")
import ports  # noqa: E402  every standard port, in one place
from talk import LOCAL, TalkError, answer, say  # noqa: E402  one message of a model
import users  # noqa: E402

FOLDER = os.environ.get("CREW_DIR") or ROOT + "/runs/crew"
READS, WRITES = 1000, 60  # characters a second of one chat among several: a guess, corrected by every task that is done
FEED, FEED_ALL = 12000, 48000  # characters of one result, and of all results, that a later task is given
RESULT = "result"
PLANNER = """You plan the work of several agents that work at the same time. Split the goal into tasks.
Answer with JSON only: {"tasks": [{"id": "short-name", "do": "what exactly to write, complete in itself", "after": ["ids whose results it needs"], "words": 300}]}
Rules: at most %d tasks, at most %d words each. The agents only write text: no files, no commands, no internet. An agent sees the goal, its own task and
the results named in "after", nothing else. Name in "after" only what is really needed: what does not depend on each other runs at the same time.
Do not split what is one piece. The last task, id "result", writes the finished answer to the goal from the others. Write in the language of the goal."""
AGENT = """You are one of several agents that work on one goal. Do only your own task; others do the rest. Write the result itself, not a plan and no
remarks about the task. If something you would need is missing, say so in one line instead of inventing it. Write in the language of the goal."""


class PlanError(ValueError):
    pass


# ---- the plan

def checked(plan, most=100, words=400):
    """the tasks of a plan as {id: {"do", "after", "words"}}, with one last task that joins the rest; PlanError says what is wrong"""
    rows = plan.get("tasks") if isinstance(plan, dict) else plan
    if not isinstance(rows, list) or not rows:
        raise PlanError('no "tasks" list')
    tasks = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("do"), str) or not row["do"].strip():
            raise PlanError('every task needs an "id" and a text "do"')
        name, after, n = str(row.get("id", "")), row.get("after") or [], row.get("words", words)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", name):
            raise PlanError('"%s" is no id: letters, digits, - and _, at most 40' % name[:60])
        if name.lower() in {x.lower() for x in tasks}:
            raise PlanError('two tasks with the id "%s"' % name)
        if not isinstance(after, list) or not all(isinstance(x, str) for x in after):
            raise PlanError('%s: "after" is a list of ids' % name)
        if isinstance(n, bool) or not isinstance(n, (int, float)):
            raise PlanError('%s: "words" is a number' % name)
        tasks[name] = {"do": row["do"].strip(), "after": list(dict.fromkeys(after)), "words": max(20, min(int(n), words))}
    for name, t in tasks.items():
        for x in t["after"]:
            if x not in tasks:
                raise PlanError('%s waits for "%s", which is no task' % (name, x))
    try:
        list(graphlib.TopologicalSorter({n: t["after"] for n, t in tasks.items()}).static_order())
    except graphlib.CycleError as e:
        raise PlanError("the tasks wait for each other in a circle: %s" % " -> ".join(e.args[1]))
    needed = {x for t in tasks.values() for x in t["after"]}
    ends = [n for n in tasks if n not in needed]
    if len(ends) > 1:  # somebody has to join them
        if any(n.lower() == RESULT for n in tasks):
            last = next(n for n in tasks if n.lower() == RESULT)
            if last not in ends:
                raise PlanError('nothing may wait for "%s": it is the last task' % last)
            tasks[last]["after"] += [n for n in ends if n != last]
        else:
            tasks[RESULT] = {"do": "Write the finished answer to the goal from the results of the others.", "after": ends, "words": words}
    if len(tasks) > most + 1:
        raise PlanError("%d tasks, at most %d were asked for" % (len(tasks), most))
    return tasks


def json_in(text):
    """the JSON object in an answer, also between other words"""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise PlanError("no JSON in the answer")
    try:
        return json.loads(text[start:end + 1])
    except ValueError as e:
        raise PlanError("no valid JSON: %s" % e)


def make_plan(ask, goal, most, words):
    """asks the model for a plan; what is wrong with it is told, twice at most"""
    chat = [{"role": "system", "content": PLANNER % (most, words)}, {"role": "user", "content": "The goal: " + goal}]
    for turn in range(3):
        text = ask(chat, 2000)
        try:
            return checked(json_in(text), most, words)
        except PlanError as e:
            say("plan    : not usable (%s)%s" % (e, ", asked again" if turn < 2 else ""))
            chat += [{"role": "assistant", "content": text}, {"role": "user", "content": "That plan cannot be used: %s. Answer with the whole corrected JSON only." % e}]
    raise PlanError("the model made no usable plan in three tries. Write one yourself: --file")


# ---- when does what run

def by_rule(times, after, places, busy):
    """{task: start}: whenever a place is free, the ready task with the longest way behind it. busy: {running task: seconds left}"""
    behind = {}
    for n in reversed(list(graphlib.TopologicalSorter({n: [x for x in after[n] if x in times] for n in times}).static_order())):
        behind[n] = times[n] + max((behind[m] for m in times if n in after[m]), default=0)
    ends, start, now = dict(busy), {}, 0
    while len(start) < len(times):
        ready = [n for n in times if n not in start and all(ends.get(x, 0 if x not in times else 1 << 60) <= now for x in after[n])]
        free = places - sum(e > now for e in ends.values())
        for n in sorted(ready, key=lambda n: -behind[n])[:max(free, 0)]:
            start[n], ends[n] = now, now + times[n]
        if len(start) < len(times):
            now = min(e for e in ends.values() if e > now)
    return start


def by_solver(times, after, places, busy, seconds):
    """the same from CP-SAT: the earliest end, and among those the earliest starts. None: OR-Tools is not there or found nothing"""
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        return None
    hint = by_rule(times, after, places, busy)
    horizon = max([hint[n] + times[n] for n in times] + list(busy.values()))
    model = cp_model.CpModel()
    start = {n: model.new_int_var(0, horizon, n) for n in times}
    rows = [model.new_fixed_size_interval_var(start[n], times[n], "run " + n) for n in times]
    rows += [model.new_fixed_size_interval_var(0, left, "busy " + n) for n, left in busy.items()]
    model.add_cumulative(rows, [1] * len(rows), places)
    end = model.new_int_var(0, horizon, "end")
    for n in times:
        model.add(end >= start[n] + times[n])
        for x in after[n]:
            if x in times:
                model.add(start[n] >= start[x] + times[x])
            elif x in busy:
                model.add(start[n] >= busy[x])
        model.add_hint(start[n], hint[n])
    model.minimize(end * (len(times) * horizon + 1) + sum(start.values()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 2  # the CPU belongs to the engine
    if solver.solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return {n: solver.value(start[n]) for n in times}


def schedule(times, after, places, busy=None, seconds=2.0):
    """({task: second it starts}, who planned). times: whole seconds >= 1 of what is not started; busy: {running task: seconds left}"""
    busy = {n: max(1, int(s)) for n, s in (busy or {}).items()}
    if not times:
        return {}, "nothing"
    if len(times) > 1:
        got = by_solver(times, after, places, busy, seconds)
        if got:
            return got, "CP-SAT"
    return by_rule(times, after, places, busy), "longest way first"


# ---- the work

class Crew:
    def __init__(self, goal, tasks, done, places, ask, save, seconds=2.0):
        """done: {id: text}; ask(messages, words) -> text; save(id, text): keeps a result"""
        self.goal, self.tasks, self.done, self.places, self.ask, self.save, self.seconds = goal, tasks, dict(done), places, ask, save, seconds
        self.factor, self.running, self.lost, self.events = 1.0, {}, {}, queue.Queue()

    def prompt(self, name):
        t, parts, left = self.tasks[name], [], FEED_ALL
        for x in t["after"]:
            text = self.done[x]
            keep = min(FEED, left)
            parts.append("Result of \"%s\"%s:\n%s" % (x, " (cut)" if len(text) > keep else "", text[:keep]))
            left -= min(len(text), keep)
        # the goal first and the same for all: the server reads what two chats begin with only once
        return [{"role": "system", "content": AGENT + "\n\nThe goal: " + self.goal},
                {"role": "user", "content": "\n\n".join(parts + ["Your task (\"%s\"), at most %d words: %s" % (name, t["words"], t["do"])])}]

    def guess(self, name):
        """seconds this task will take"""
        t = self.tasks[name]
        read = len(self.goal) + len(AGENT) + len(t["do"]) + sum(min(FEED, len(self.done[x]) if x in self.done else 6 * self.tasks[x]["words"]) for x in t["after"])
        return max(1, round(self.factor * (read / READS + 6 * t["words"] / WRITES)))

    def open(self):
        """what can still be done: not done, not running, and nothing lost before it"""
        dead = set(self.lost)
        for n in graphlib.TopologicalSorter({n: t["after"] for n, t in self.tasks.items()}).static_order():
            if set(self.tasks[n]["after"]) & dead:
                dead.add(n)
        return [n for n in self.tasks if n not in self.done and n not in self.running and n not in dead]

    def plan(self):
        now = time.monotonic()
        busy = {n: max(1, self.guess(n) - (now - since)) for n, since in self.running.items()}
        return schedule({n: self.guess(n) for n in self.open()}, {n: t["after"] for n, t in self.tasks.items()}, self.places, busy, self.seconds)

    def work(self, name, messages, words):
        for turn in range(2):
            try:
                return self.events.put((name, self.ask(messages, words), None))
            except TalkError as e:
                error = str(e)
            except Exception as e:  # a thread that dies silently would leave the crew waiting for ever
                error = "%s: %s" % (type(e).__name__, e)
            time.sleep(0 if turn else float(os.environ.get("CREW_PAUSE", 2)))
        self.events.put((name, None, error))

    def begin(self, name):
        self.running[name] = time.monotonic()
        say("start   : %s (%d of %d places busy)" % (name, len(self.running), self.places))
        threading.Thread(target=self.work, args=(name, self.prompt(name), self.tasks[name]["words"]), daemon=True).start()

    def run(self):
        """True if every task is done"""
        while True:
            start, _ = self.plan()
            free = self.places - len(self.running)
            ready = [n for n in sorted(start, key=start.get) if all(x in self.done for x in self.tasks[n]["after"])]
            now = [n for n in ready if start[n] == 0] or ([] if self.running else ready[:1])
            for n in now[:free]:
                self.begin(n)
            if not self.running:
                return len(self.done) == len(self.tasks)
            name, text, error = self.events.get()
            took, guessed = time.monotonic() - self.running[name], self.guess(name)
            del self.running[name]
            if text is None:
                self.lost[name] = error
                say("failed  : %s: %s" % (name, error))
                continue
            t = self.tasks[name]
            real = guessed * min(1.0, max(0.1, len(text) / (6 * t["words"])))  # it may write less than it was allowed to
            self.factor = min(20.0, max(0.05, self.factor * (1 + (took / max(real, 0.1) - 1) / 2)))
            self.done[name] = text
            self.save(name, text)
            say("done    : %s, %d words in %.0f s (%d of %d)" % (name, len(text.split()), took, len(self.done), len(self.tasks)))


def places_of(url, model):
    """how many chats the server answers at once, None if it does not say"""
    head = {"Authorization": "Bearer " + k for k in list(users.load_keys())[:1]}
    try:
        with LOCAL.open(urllib.request.Request(re.sub(r"/v1/?$", "", url.rstrip("/")) + "/props", headers=head), timeout=10) as r:
            n = json.loads(r.read()).get("total_slots")
            return n if isinstance(n, int) and n > 0 else None
    except (OSError, ValueError, AttributeError):
        return None


def show(crew):
    start, who = crew.plan()
    crew_ends = {n: start[n] + crew.guess(n) for n in start}
    say("plan    : %d tasks, %d at once, planned by %s. Seconds are a rough guess" % (len(crew.tasks), crew.places, who))
    for n in sorted(start, key=start.get):
        t = crew.tasks[n]
        say("  %5d s  %s%s\n           %s" % (start[n], n, "  (after %s)" % ", ".join(t["after"]) if t["after"] else "", " ".join(t["do"].split())[:150]))
    if start:
        alone = sum(crew.guess(n) for n in start)
        say("end     : about %d s; one after the other at this speed about %d s (a single chat writes faster, so the real gain is smaller)" % (max(crew_ends.values()), alone))


def newest():
    runs = sorted(x for x in (os.listdir(FOLDER) if os.path.isdir(FOLDER) else []) if os.path.isfile("%s/%s/plan.json" % (FOLDER, x)))
    if not runs:
        raise SystemExit("crew: no run to continue in " + FOLDER)
    return FOLDER + "/" + runs[-1]


def write(path, text):
    with open(path + ".new", "w") as f:
        f.write(text)
    os.replace(path + ".new", path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bun-engine crew", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("goal", nargs="*")
    ap.add_argument("--url", default="http://127.0.0.1:%d/v1" % ports.ENGINE)
    ap.add_argument("--model", default="")
    ap.add_argument("--file")
    for name, usual in (("--users", None), ("--tasks", 12), ("--words", 400)):
        ap.add_argument(name, type=int, default=usual)
    ap.add_argument("--seconds", type=float, default=2.0)
    for name in ("--plan", "--continue", "--yes"):
        ap.add_argument(name, action="store_true", dest=name[2:] if name != "--continue" else "again")
    a = ap.parse_args(argv)
    goal = " ".join(a.goal).strip()
    if any(x is not None and x < 1 for x in (a.users, a.tasks, a.words)) or a.seconds <= 0:
        ap.error("--users, --tasks, --words and --seconds are numbers above 0")
    if a.again and (goal or a.file) or a.file and goal or not (a.again or a.file or goal):
        ap.error('one of: "GOAL", --file FILE, --continue')
    places = a.users or places_of(a.url, a.model)
    if not places:
        places = 1
        say("note    : %s does not say how many chats it answers at once: one task at a time. Name it with --users N" % a.url)
    elif places == 1:
        say("note    : one task at a time. For several: bin/bun-engine start rusting --users 4")

    def ask(messages, words):
        return answer(a.url, a.model, messages, words, warm=0.4)[0]

    try:
        if a.again or a.file:
            folder = newest() if a.again else None
            try:
                with open(folder + "/plan.json" if folder else a.file) as f:
                    plan = json.load(f)
            except (OSError, ValueError) as e:
                raise PlanError("%s: %s" % (folder or a.file, e))
            goal = plan.get("goal") if isinstance(plan, dict) else None
            if not isinstance(goal, str) or not goal.strip():
                raise PlanError('the plan has no "goal"')
            tasks = checked(plan, words=2000)  # your own numbers stay
        else:
            say("plan    : the model splits the goal into tasks")
            tasks, folder = make_plan(ask, goal, a.tasks, a.words), None
    except (PlanError, TalkError) as e:
        raise SystemExit("crew: %s" % e)
    if not folder:
        folder = FOLDER + "/" + datetime.datetime.now().strftime("%Y-%m-%d-%H%M%S-%f")
        os.makedirs(folder)
    write(folder + "/plan.json", json.dumps({"goal": goal, "tasks": [dict(t, id=n) for n, t in tasks.items()]}, indent=1, ensure_ascii=False))
    done = {}
    for n in graphlib.TopologicalSorter({n: t["after"] for n, t in tasks.items()}).static_order():
        path = "%s/task-%s.md" % (folder, n)
        if os.path.isfile(path) and all(x in done for x in tasks[n]["after"]):  # what came before it was done again: so is this
            with open(path) as f:
                done[n] = f.read()
    crew = Crew(goal, tasks, done, places, ask, lambda n, text: write("%s/task-%s.md" % (folder, n), text), a.seconds)
    if done:
        say("done    : %d of %d tasks from before" % (len(done), len(tasks)))
    show(crew)
    say("folder  : " + folder)
    if a.plan:
        return say("next    : bin/bun-engine crew --continue (change plan.json before, if you like)")
    if not a.yes and sys.stdin.isatty() and len(done) < len(tasks):
        try:
            if input("start? [Y/n] ").strip().lower() not in ("", "y", "yes", "j", "ja"):
                return say("next    : bin/bun-engine crew --continue")
        except EOFError:
            return
    began = time.monotonic()
    try:
        whole = crew.run()
    except KeyboardInterrupt:
        raise SystemExit("\ncrew: stopped. What is done is kept: bin/bun-engine crew --continue")
    if not whole:
        raise SystemExit("crew: %d of %d tasks done, %d failed. Go on: bin/bun-engine crew --continue" % (len(crew.done), len(tasks), len(crew.lost)))
    needed = {x for t in tasks.values() for x in t["after"]}
    text = crew.done[next(n for n in tasks if n not in needed)]
    write(folder + "/result.md", text)
    say("\n%s\n\nresult  : %s/result.md, %.0f s" % (text, folder, time.monotonic() - began))


if __name__ == "__main__":
    main()

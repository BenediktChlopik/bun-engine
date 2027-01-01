#!/usr/bin/env python3
"""Tasks for later: questions to the model that are answered only while nobody else asks for anything.

usage: bin/bun-engine later "TASK" [--file F]... [--tokens N]    put a task on the list; --file: with the text of this file, as it is now
       bin/bun-engine later list                                 what is on it
       bin/bun-engine later show N                               the answer, or what there is of it
       bin/bun-engine later drop N                               off the list, its answer too
       bin/bun-engine later run [--quiet 120] [--stay] [--at-once N] [--model NAME] [--door http://127.0.0.1:8092]
              does the tasks only after --quiet seconds in which nobody asked, as many at once as the server answers chats (the cluster, a server with
              several slots; else one after the other; --at-once: at most N). It needs the front door ("bin/bun-engine start door") with your programs behind
              it, or behind the cluster. Ends when the list is done; --stay: waits for new ones. Ctrl-C stops, the list stays
              A cluster with several models is asked by name: --model NAME, else its name for the most of them ("cluster add all --among ..."), which
              spreads tasks at once over those PCs

A real request ends the running tasks at once: the door hangs up on them, and RustingStrata stops behind the token or the piece of the prompt it is at. What
was written until then is kept ("later show N"), but the task begins from the start the next time: `later` does not go on with a half answer.
The model only writes text here. No command is run, no file of yours is changed, and it gets no tools. An answer can be wrong, as always.
A task that ended although nobody asked runs alone the next time, so that one that ends the engine does not take others with it.
The list is in runs/later/, one file for each task, readable for you only. A task with --file holds a copy of that text.
Checked against a stand-in (tests/checks/later_check.py), not with an engine."""
import argparse
import fcntl
import http.client
import json
import os
import signal
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import door  # noqa: E402  the address, and whether it is quiet
import live  # noqa: E402  what the engine is doing
import night  # noqa: E402  whether the cluster is quiet
import ports  # noqa: E402  every standard port, in one place
import users  # noqa: E402  keys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLDER = os.environ.get("LATER_DIR") or ROOT + "/runs/later"
MOST = 2_000_000  # characters of one --file
AT_ONCE = 8  # chats that a server of this project answers at once, at most
LOOK = float(os.environ.get("LATER_LOOK", 1))  # seconds between two looks; the tests take less
ASKED = "somebody asked"
WORDS = ("list", "show", "drop", "run")


def die(text):
    sys.exit("later: " + text)


# --- the list: runs/later/N.json, written beside it and then renamed, so that a crash leaves the old or the new one, never a half

def file_of(n):
    return "%s/%d.json" % (FOLDER, n)


def save(task):
    tmp = file_of(task["n"]) + ".new"
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(task, f, indent=1, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, file_of(task["n"]))


def read(n):
    try:
        with open(file_of(n)) as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except ValueError:
        print("later: %s is damaged and is left alone" % file_of(n), file=sys.stderr)
        return None


def tasks():
    try:
        names = os.listdir(FOLDER)
    except FileNotFoundError:
        return []
    return [t for n in sorted(int(x[:-5]) for x in names if x.endswith(".json") and x[:-5].isdigit()) if (t := read(n))]


class Lock:
    """one at a time. what: "list" for a moment while it changes, "run" as long as "later run" runs"""

    def __init__(self, what, wait=True):
        os.makedirs(FOLDER, mode=0o700, exist_ok=True)
        self.f, self.wait = open("%s/%s.lock" % (FOLDER, what), "w"), wait

    def __enter__(self):
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | (0 if self.wait else fcntl.LOCK_NB))
        except BlockingIOError:
            die("\"later run\" runs already")

    def __exit__(self, *_):
        self.f.close()


def add(argv):
    ap = argparse.ArgumentParser(prog="bun-engine later", allow_abbrev=False)
    ap.add_argument("task", nargs="+")
    ap.add_argument("--file", action="append", default=[])
    ap.add_argument("--tokens", type=int, default=16384)
    a = ap.parse_args(argv)
    text = " ".join(a.task).strip()
    if not text:
        die("an empty task")
    for name in a.file:
        try:
            with open(name, encoding="utf-8") as f:
                inside = f.read(MOST + 1)
        except UnicodeDecodeError:
            die("%s is not a text file" % name)
        except OSError as e:
            die("%s: %s" % (name, e.strerror))
        if len(inside) > MOST:
            die("%s has more than %d characters" % (name, MOST))
        text += "\n\nThe file %s:\n\n%s" % (os.path.basename(name), inside)
    with Lock("list"):
        n = max([t["n"] for t in tasks()] + [last()]) + 1
        with open(FOLDER + "/last", "w") as f:  # a number is not given twice, also when its task was dropped
            f.write(str(n))
        save({"n": n, "task": " ".join(a.task), "files": a.file, "text": text, "tokens": a.tokens, "state": "waiting", "added": time.time(), "tries": 0, "answer": ""})
    print("later   : task %d is on the list. Done in quiet times: bin/bun-engine later run" % n)


def last():
    try:
        with open(FOLDER + "/last") as f:
            return int(f.read())
    except (OSError, ValueError):
        return 0


def one(argv):
    if len(argv) != 1 or not argv[0].isdigit():
        die("which one? \"later list\" shows the numbers")
    return read(int(argv[0])) or die("there is no task %s" % argv[0])


def show_list(argv):
    all_ = tasks()
    for t in all_:
        state = t["state"] + (", ended early %d time%s" % (t["tries"], "" if t["tries"] == 1 else "s") if t["state"] == "waiting" and t["tries"] else "")
        line = " ".join(t["task"].split())
        print("%4d  %-8s  %s%s" % (t["n"], state, line[:70] + ("..." if len(line) > 70 else ""), "  (%s)" % ", ".join(map(os.path.basename, t["files"])) if t["files"] else ""))
    if not all_:
        print("later   : nothing on the list")


def show(argv):
    t = one(argv)
    print("task %d (%s): %s" % (t["n"], t["state"], t["task"]))
    if t.get("error"):
        print("error   : " + t["error"])
    if t["state"] != "done" and t["answer"]:
        print("(not finished: this far it came in one of %d tries)" % t["tries"])
    if t["answer"]:
        print("\n" + t["answer"])
    elif t["state"] == "done":
        print("(no answer%s)" % (": all of its %d tokens went into thinking; more with --tokens" % t["tokens"] if t.get("finish") == "length" else ""))


def drop(argv):
    t = one(argv)
    with Lock("list"):
        os.remove(file_of(t["n"]))
    print("later   : task %d is off the list" % t["n"])


# --- doing them

class Ended(Exception):
    """somebody asked, or the engine went away: the task goes back on the list"""


class Refused(Exception):
    """the engine does not want this request: trying again would change nothing"""


def answer(task, where, open_, model=None):
    """the model's answer to the task, piece by piece into task["answer"] of the file. Raises Ended or Refused. open_: {number: [socket, somebody asked]}
    of the tasks that run, for the watch of run()"""
    host, port = door.split(where)
    keys = users.load_keys()
    headers = {"Content-Type": "application/json", door.LATER: "1"} | ({"Authorization": "Bearer " + next(iter(keys))} if keys else {})
    body = {"messages": [{"role": "user", "content": task["text"]}], "stream": True, "max_tokens": task["tokens"]} | ({"model": model} if model else {})
    c, got, finish, mine = http.client.HTTPConnection(host, port, timeout=7200), "", None, [None, False]

    try:
        c.connect()
        mine[0] = c.sock  # http.client lets go of it once the answer begins
        open_[task["n"]] = mine
        c.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        r = c.getresponse()
        if r.status != 200:
            said = r.read(4096).decode(errors="replace")
            raise (Ended if r.status in (429, 502, 503) else Refused)("HTTP %d: %s" % (r.status, said[:300]))
        saved = time.monotonic()
        while finish is None:
            line = r.readline()
            if not line:
                break
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            v = json.loads(line[5:])
            if v.get("error"):
                raise Ended(str(v["error"])[:300])
            for choice in v.get("choices") or []:
                got += (choice.get("delta") or {}).get("content") or ""
                finish = choice.get("finish_reason") or finish
            if time.monotonic() - saved > 5:  # a crash of this PC costs five seconds, not the night
                saved = time.monotonic()
                keep(task, got)
    except (OSError, http.client.HTTPException, ValueError, AttributeError) as e:  # AttributeError: http.client, when its socket is closed under it
        if not finish:
            raise Ended(ASKED if mine[1] else str(e) or type(e).__name__) from None
    finally:
        open_.pop(task["n"], None)
        keep(task, got)
        c.close()
    if not finish:
        raise Ended("its answer broke off")
    task["answer"] = got
    return finish


def keep(task, got):
    """the longest of what the tries wrote stays"""
    if len(got) > len(task["answer"]):
        task["answer"] = got
        if read(task["n"]):  # not dropped meanwhile
            save(task)


def set_(task, **more):
    task.update(more)
    if read(task["n"]):
        save(task)


class Quiet(night.ClusterQuiet):
    """door.Quiet for one server behind the door, night.ClusterQuiet for the cluster, which has no /api/stats. pool: the last one asked was the cluster"""
    pool = False

    def engine(self, address):
        one = door.Quiet.engine(self, address)
        many = None if one else night.ClusterQuiet.engine(self, address)
        self.pool = bool(many)
        return one or many

    def asked_last(self, address):
        return (night.ClusterQuiet if self.pool else door.Quiet).asked_last(self, address)


def listed(address):
    """{name: its line} of the cluster's /v1/models; {} if it does not say"""
    keys = users.load_keys()
    headers = {"Authorization": "Bearer " + next(iter(keys))} if keys else {}
    try:
        with live.LOCAL.open(urllib.request.Request(address + "/v1/models", headers=headers), timeout=5) as r:
            return {m["id"]: m for m in json.load(r)["data"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def target(quiet, address, wanted):
    """(the "model" that the requests of the tasks name, the servers of the cluster that answer it). One engine needs no name and has no such list:
    (wanted, None). A cluster with several models answers no request without one: without --model it is the name for the most of them (--among), so
    that tasks at once go to several PCs, or the one model it has"""
    lines = listed(address) if quiet.pool else {}
    if not lines:
        return wanted, None
    name = wanted
    if name and name.split(":")[0] not in lines:
        die("the cluster has no %s. It has: %s" % (name, ", ".join(lines)))
    if not name:
        groups = [m for m in lines.values() if m.get("kind") == "group"]
        models = [m for m in lines.values() if m.get("kind", "model") in ("model", "remote") and m.get("text", True) and not m.get("external")]
        if not groups and len(models) != 1:
            die("the cluster has several models (%s) and no name for all of them: later run --model NAME, or first bin/bun-engine cluster add all --among A,B"
                % ", ".join(m["id"] for m in models))
        name = max(groups, key=lambda m: len(m.get("among", ())))["id"] if groups else models[0]["id"]
    line = lines[name.split(":")[0]]
    if line.get("kind") == "agent":
        line = lines.get(line.get("model"), {"id": line.get("model")})
    members = line.get("among") or [line.get("of") or line.get("id")]
    return name, {lines.get(x, {}).get("of") or x for x in members}


def places(quiet, address, members=None):
    """chats that the server there answers at once; one that does not say it: 1. The cluster opens its places as the chats come ("most"); members: only
    those of its servers count"""
    try:
        if quiet.pool:
            n = sum(x["chats"]["most"] for x in quiet.cluster(address)["devices"]
                    if x["state"] == "ready" and x.get("chats") and (members is None or x.get("name") in members))
        else:
            n = door.engine_health(door.split(address))[1].get("slots")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        n = 1
    return min(max(n, 1), AT_ONCE) if isinstance(n, int) else 1


def others(quiet, address, mine):
    """somebody may ask past the door: the server then has more chats than ours, or one stands in line. A page that only looks at the engine counts as
    standing in line for a moment, so run() wants to see it twice"""
    if quiet.pool:
        try:
            return sum(x["chats"]["busy"] for x in quiet.cluster(address)["devices"] if x.get("chats")) > mine
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
    line = door.engine_health(door.split(address))[1].get("waiting")
    return (isinstance(line, int) and line > mine) or (live.of(address) or {}).get("chats", 0) > mine


def do(task, where, open_, quiet, model=None):
    """one task, to its end"""
    began, at = time.monotonic(), time.time()
    try:
        finish = answer(task, where, open_, model)
        set_(task, state="done", ended=time.time(), finish=finish)
        print("later   : task %d is done after %.0f s%s: bin/bun-engine later show %d" % (task["n"], time.monotonic() - began, ", cut at --tokens" if finish == "length" else "", task["n"]), flush=True)
    except Ended as e:
        asked = str(e) == ASKED or ((quiet.ask() or {}).get("last") or 0) >= at
        lost = 0 if asked else task.get("lost", 0) + 1
        if lost >= 3:  # nobody asked, and yet it ended three times: it may be what ends the engine
            set_(task, state="failed", tries=task["tries"] + 1, error="ended three times although nobody asked: %s" % e, ended=time.time())
            print("later   : task %d is given up: it ended three times although nobody asked (%s)" % (task["n"], e), flush=True)
        else:
            set_(task, state="waiting", tries=task["tries"] + 1, lost=lost)
            print("later   : task %d ended early (%s); it begins again in the next quiet time" % (task["n"], ASKED if asked else e), flush=True)
        time.sleep(LOOK)
    except Refused as e:
        set_(task, state="failed", error=str(e), ended=time.time())
        print("later   : task %d failed: %s" % (task["n"], e), flush=True)


def run(argv):
    ap = argparse.ArgumentParser(prog="bun-engine later run", allow_abbrev=False)
    ap.add_argument("--quiet", type=float, default=120)
    ap.add_argument("--stay", action="store_true")
    ap.add_argument("--at-once", type=int, default=AT_ONCE)
    ap.add_argument("--model")
    ap.add_argument("--door", default="http://127.0.0.1:%d" % ports.DOOR)
    a = ap.parse_args(argv)
    quiet, told, model = Quiet(a.door), None, None

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with Lock("run", wait=False):
        for t in tasks():
            if t["state"] == "running":  # the run before did not end as it should
                set_(t, state="waiting", tries=t["tries"] + 1)
        running, open_ = {}, {}  # {thread: its task}, and what answer() keeps there
        address, most, since, seen, passed = None, 1, 0, 0, False
        try:
            while True:
                for thread in [x for x in running if not x.is_alive()]:
                    del running[thread]
                numbers = [t["n"] for t in running.values()]
                waiting = [t for t in tasks() if t["state"] == "waiting" and t["n"] not in numbers]
                if not running:
                    if not waiting and not a.stay:
                        print("later   : nothing left to do", flush=True)
                        return
                    free = quiet.seconds()
                    if free is None:
                        die(quiet.why)
                    if not waiting or free < a.quiet:
                        why = "waiting for a task" if not waiting else "waiting for %.0f quiet seconds, task %d is next" % (a.quiet, waiting[0]["n"])
                        if why != told:
                            told = why
                            print("later   : " + why, flush=True)
                        time.sleep(min(LOOK, max(a.quiet - free, 0.05)) if waiting else LOOK)
                        continue
                    there = quiet.ask()
                    if not there:  # the door closed between two questions
                        continue
                    address = there["address"]
                    model, members = target(quiet, address, a.model)
                    most = max(min(places(quiet, address, members), a.at_once), 1)
                    told, since, seen, passed, more = None, time.time(), 0, False, True
                else:
                    seen = seen + 1 if others(quiet, address, len(open_)) else 0
                    if seen > 1:
                        passed = True
                        for x in list(open_.values()):
                            x[1] = True
                            door.hang_up(x[0])
                    d = quiet.ask()  # one that is done makes room for the next, as long as nobody asked since they began
                    more = bool(not passed and d and not d["running"] and not d["waiting"] and (d["last"] or 0) < since)
                for t in waiting if more else []:
                    # one that was lost before runs alone: it may be what ends the engine
                    if len(running) >= most or (running and (t.get("lost") or any(x.get("lost") for x in running.values()))):
                        break
                    print("later   : task %d%s: %s" % (t["n"], " (model %s)" % model if model else "", " ".join(t["task"].split())[:70]), flush=True)
                    set_(t, state="running")
                    thread = threading.Thread(target=do, args=(t, a.door, open_, quiet, model), daemon=True)
                    running[thread] = t
                    thread.start()
                if running:
                    next(iter(running)).join(LOOK)
        except KeyboardInterrupt:
            for t in running.values():
                if t["state"] == "running":
                    set_(t, state="waiting", tries=t["tries"] + 1)
            print("\nlater   : stopped, the list stays", flush=True)
            sys.exit(130)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return
    if argv[0] in WORDS:
        return {"list": show_list, "show": show, "drop": drop, "run": run}[argv[0]](argv[1:])
    add(argv)


if __name__ == "__main__":
    main()

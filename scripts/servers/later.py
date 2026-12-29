#!/usr/bin/env python3
"""Tasks for later: questions to the model that are answered only while nobody else asks for anything.

usage: bin/bun-engine later "TASK" [--file F]... [--tokens N]    put a task on the list; --file: with the text of this file, as it is now
       bin/bun-engine later list                                 what is on it
       bin/bun-engine later show N                               the answer, or what there is of it
       bin/bun-engine later drop N                               off the list, its answer too
       bin/bun-engine later run [--quiet 120] [--stay] [--door http://127.0.0.1:8092]
              does the tasks one after the other, each only after --quiet seconds in which nobody asked. It needs the front door ("bin/bun-engine start door")
              with your programs behind it. Ends when the list is done; --stay: waits for new ones. Ctrl-C stops, the list stays

A real request ends a running task at once: the door hangs up on it, and RustingStrata stops behind the token or the piece of the prompt it is at. What
was written until then is kept ("later show N"), but the task begins from the start the next time: the engine cannot go on with a half answer of a chat.
The model only writes text here. No command is run, no file of yours is changed, and it gets no tools. An answer can be wrong, as always.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import door  # noqa: E402  the address, and whether it is quiet
import live  # noqa: E402  what the engine is doing
import ports  # noqa: E402  every standard port, in one place
import users  # noqa: E402  keys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLDER = os.environ.get("LATER_DIR") or ROOT + "/runs/later"
MOST = 2_000_000  # characters of one --file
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


def answer(task, where, engine):
    """the model's answer to the task, piece by piece into task["answer"] of the file. Raises Ended or Refused"""
    host, port = door.split(where)
    keys = users.load_keys()
    headers = {"Content-Type": "application/json", door.LATER: "1"} | ({"Authorization": "Bearer " + next(iter(keys))} if keys else {})
    body = {"messages": [{"role": "user", "content": task["text"]}], "stream": True, "max_tokens": task["tokens"]}
    c, got, finish, over, passed = http.client.HTTPConnection(host, port, timeout=7200), "", None, threading.Event(), []

    def watch():
        """somebody may ask the engine past the door: it then has more than our one chat, or a second one stands in line. A page that only looks at the
        engine counts as standing in line for a moment, so that has to be seen twice"""
        lines = 0
        while not over.wait(LOOK):
            line = door.engine_health(door.split(engine))[1].get("waiting")
            lines = lines + 1 if isinstance(line, int) and line > 1 else 0
            if lines > 1 or (live.of(engine) or {}).get("chats", 0) > 1:
                passed.append(True)
                door.hang_up(sock)
                return

    try:
        c.connect()
        sock = c.sock  # http.client lets go of it once the answer begins
        threading.Thread(target=watch, daemon=True).start()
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
            raise Ended(ASKED if passed else str(e) or type(e).__name__) from None
    finally:
        over.set()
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


def run(argv):
    ap = argparse.ArgumentParser(prog="bun-engine later run", allow_abbrev=False)
    ap.add_argument("--quiet", type=float, default=120)
    ap.add_argument("--stay", action="store_true")
    ap.add_argument("--door", default="http://127.0.0.1:%d" % ports.DOOR)
    a = ap.parse_args(argv)
    quiet, told = door.Quiet(a.door), None

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with Lock("run", wait=False):
        for t in tasks():
            if t["state"] == "running":  # the run before did not end as it should
                set_(t, state="waiting", tries=t["tries"] + 1)
        task = None
        try:
            while True:
                task = next((t for t in tasks() if t["state"] == "waiting"), None)
                if not task and not a.stay:
                    print("later   : nothing left to do", flush=True)
                    return
                free = quiet.seconds()
                if free is None:
                    die(quiet.why)
                if not task or free < a.quiet:
                    why = "waiting for a task" if not task else "waiting for %.0f quiet seconds, task %d is next" % (a.quiet, task["n"])
                    if why != told:
                        told = why
                        print("later   : " + why, flush=True)
                    time.sleep(min(LOOK, max(a.quiet - free, 0.05)) if task else LOOK)
                    continue
                there = quiet.ask()
                if not there:  # the door closed between two questions
                    continue
                told, began, at = None, time.monotonic(), time.time()
                print("later   : task %d: %s" % (task["n"], " ".join(task["task"].split())[:70]), flush=True)
                set_(task, state="running")
                try:
                    finish = answer(task, a.door, there["address"])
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
                task = None
        except KeyboardInterrupt:
            if task and task["state"] == "running":
                set_(task, state="waiting", tries=task["tries"] + 1)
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

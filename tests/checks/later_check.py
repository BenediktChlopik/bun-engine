#!/usr/bin/env python3
"""scripts/servers/later.py with a stand-in for the engine behind the real front door: the list, a task that waits for quiet, gives way to a real request at once and begins again,
one that the engine refuses, one that ends the engine, a crash. No engine, no model, no network beyond 127.0.0.1."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

from quiet_standin import ROOT, Engine, ask, front_door, until

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)), flush=True)
    if not ok:
        failed.append(name)


tmp = tempfile.TemporaryDirectory()
d = tmp.name
env = dict(os.environ, LATER_DIR=d + "/later", LATER_LOOK="0.05", USERS_FILE=d + "/none")
TOOL = [sys.executable, ROOT + "/bin/bun-engine", "later"]


def later(*words, **more):
    return subprocess.run(TOOL + list(words), capture_output=True, text=True, env=dict(env, **more), timeout=60)


def runs(*words):
    return subprocess.Popen(TOOL + ["run", "--door", "http://127.0.0.1:%d" % port, *words], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)


def task(n):
    with open(d + "/later/%d.json" % n) as f:
        return json.load(f)


e = Engine().up()
port = front_door(e).server_address[1]
with open(d + "/notes.txt", "w") as f:
    f.write("line one\nline two ü\n")
check("nothing on the list", "nothing on the list" in later("list").stdout)
r = later("Sum up this file", "--file", d + "/notes.txt")
later("second task")
r3 = later("list")
check("tasks get numbers and are listed", "task 1 is on the list" in r.stdout and "   1  waiting" in r3.stdout and "(notes.txt)" in r3.stdout and "   2  waiting" in r3.stdout, r.stdout + r.stderr + r3.stdout)
check("... in files that only the owner can read, the text of --file with them", os.stat(d + "/later/1.json").st_mode & 0o77 == 0 and task(1)["text"].endswith("line one\nline two ü\n")
      and os.stat(d + "/later").st_mode & 0o77 == 0)
later("third")
later("drop", "3")
r = later("fourth")
check("a dropped number is not given again", "task 4" in r.stdout and later("show", "3").returncode != 0, r.stdout)
later("drop", "4")
check("a file that is not there, or no text, is refused", later("x", "--file", d + "/no").returncode != 0 and later("x", "--file", sys.executable).returncode != 0)

n = len(e.asked)
ask(port, {"messages": []})
p = runs("--quiet", "1.5")
began = time.monotonic()
waited = until(lambda: len(e.asked) > n + 1, 15) and time.monotonic() - began
out = p.communicate(timeout=20)[0]
sent = e.asked[n + 1][2]
check("later run begins only after the quiet seconds", waited > 1, (waited, out))
check("... and does the list in its order, then ends", p.returncode == 0 and task(1)["state"] == task(2)["state"] == "done" and task(1)["answer"] == "w0 w1 w2 " and "nothing left to do" in out, out)
check("... only text is asked for: no tools go along", set(sent) == {"messages", "stream", "max_tokens"} and "line two" in sent["messages"][0]["content"], sent)
check("later show", later("show", "1").stdout.endswith("\nw0 w1 w2 \n"), later("show", "1").stdout)

# --- somebody asks
later("a long one")
e.pace, e.long = 0.02, 400
n = len(e.asked)
p = runs("--quiet", "0.5")
until(lambda: len(e.asked) == n + 1 and e.busy)
time.sleep(0.4)
e.left, began = 0, time.monotonic()
got = ask(port, {"messages": []})
gave_way = until(lambda: e.left == 1, 5)
took = time.monotonic() - began
until(lambda: task(5)["tries"] == 1)
half = task(5)
e.long = 5  # at once: the task begins again after half a quiet second, on a busy PC before "later show" is through
check("a real request ends the task at once, what was written stays", got[0] == 200 and gave_way and took < 1 and half["state"] == "waiting" and half["answer"].startswith("w0 w1 "), (took, half))
check("... later show says that it is not finished", "not finished" in later("show", "5").stdout or task(5)["state"] == "done")
out = p.communicate(timeout=20)[0]
check("... and it begins again from the start in the next quiet time", task(5)["state"] == "done" and task(5)["answer"] == "w0 w1 w2 w3 w4 " and "somebody asked" in out, out + str(task(5)))

later("watched")
e.long, n = 400, len(e.asked)
p = runs("--quiet", "0.3")
until(lambda: len(e.asked) == n + 1 and e.busy)
time.sleep(0.2)
e.busy += 1  # one that asked the engine itself, not the door
gave_way = until(lambda: task(6)["tries"] == 1, 5)
check("a request past the door ends it too", gave_way and task(6)["state"] == "waiting", task(6))
time.sleep(0.5)
still = len(e.asked) == n + 1
e.busy -= 1
e.long = 3
p.communicate(timeout=20)
check("... and as long as that one runs, none begins", still and task(6)["state"] == "done", task(6))

later("in line")
e.long, n = 400, len(e.asked)
p = runs("--quiet", "0.1")
until(lambda: len(e.asked) == n + 1 and e.busy)
time.sleep(0.2)
e.line = 1
gave_way = until(lambda: task(7)["tries"] == 1, 5)
e.line, e.long = 0, 3
p.communicate(timeout=20)
check("... also one that only stands in line there", gave_way and task(7)["state"] == "done", task(7))

# --- what goes wrong
e.pace = 0
later("refused")
e.refuse = True
out = runs("--quiet", "0.1").communicate(timeout=20)[0]
e.refuse = False
check("what the engine refuses is not tried again", task(8)["state"] == "failed" and "no such thing" in task(8)["error"], out)
later("deadly")
e.deaths = ["middle"] * 9
out = runs("--quiet", "0.1").communicate(timeout=20)[0]
e.deaths = []
check("one that ends three times although nobody asked is given up", task(9)["state"] == "failed" and task(9)["tries"] == 3, out)
later("killed")
e.pace, e.long, n = 0.02, 400, len(e.asked)
p = runs("--quiet", "0.1")
until(lambda: len(e.asked) == n + 1 and e.busy)
second = runs("--quiet", "0.1").communicate(timeout=20)[0]
p.kill()
p.wait()
crashed = task(10)["state"]
e.long, e.pace = 3, 0
until(lambda: not e.busy)
runs("--quiet", "0.1").communicate(timeout=20)
check("only one \"later run\" at a time", "runs already" in second, second)
check("after a crash the task is there and done the next time", crashed == "running" and task(10)["state"] == "done" and not [x for x in os.listdir(d + "/later") if x.endswith(".new")], task(10))
later("stopped")
e.long, e.pace, n = 400, 0.02, len(e.asked)
p = runs("--quiet", "0.1", "--stay")
until(lambda: len(e.asked) == n + 1 and e.busy)
p.send_signal(signal.SIGINT)
p.communicate(timeout=20)
check("Ctrl-C: it stops, the task waits on", p.returncode == 130 and task(11)["state"] == "waiting" and until(lambda: not e.busy))
e.stats = False
out = runs("--quiet", "0.1").communicate(timeout=20)[0]
check("an engine that does not say what it does (a key) is not taken for a quiet one", "nobody can know" in out and task(11)["state"] == "waiting", out)
e.stats = True
r = later("run", "--door", "http://127.0.0.1:9")
check("without the front door it says how to start it", r.returncode != 0 and "start door" in r.stderr, r.stderr)

# --- a server that answers several chats at once
for n in (11,):
    later("drop", str(n))
for i in range(4):
    later("one of four %d" % i)
e.slots, e.long, e.pace, n = 3, 60, 0.02, len(e.asked)
p = runs("--quiet", "0.1")
together = until(lambda: e.busy == 3, 15) and len(e.asked) == n + 3
out = p.communicate(timeout=40)[0]
check("as many tasks at once as the server has slots, the rest as they finish", together and all(task(i)["state"] == "done" and task(i)["tries"] == 0 for i in range(12, 16))
      and len(e.asked) == n + 4, (together, out))
for i in range(3):
    later("three %d" % i)
e.long, n, e.left = 400, len(e.asked), 0
p = runs("--quiet", "0.3")
until(lambda: e.busy == 3, 15)
time.sleep(0.2)
ask(port, {"messages": [], "pieces": 1})
all_gone = until(lambda: e.left == 3 and all(task(i)["tries"] == 1 for i in range(16, 19)), 5)
e.long = 3
p.communicate(timeout=40)
check("a real request ends all of them, and they begin again", all_gone and all(task(i)["state"] == "done" for i in range(16, 19)), [task(i) for i in range(16, 19)])
for i in range(2):
    later("two %d" % i)
e.long = 400
p = runs("--quiet", "0.3", "--at-once", "2")
until(lambda: e.busy == 2, 15)
time.sleep(0.2)
e.busy += 1  # one that asked the engine itself, not the door
gave_way = until(lambda: task(19)["tries"] == 1 and task(20)["tries"] == 1, 5)
e.busy -= 1
e.long = 3
p.communicate(timeout=40)
check("... and so does a request past the door", gave_way and task(19)["state"] == task(20)["state"] == "done", (task(19), task(20)))
e.slots, e.pace = None, 0

# --- the cluster behind the door: no /api/stats, it says at /v1/cluster what it does
os.environ["LATER_DIR"] = d + "/later"
sys.path.insert(0, ROOT + "/scripts/servers")
import later as L  # noqa: E402
import door as door_module  # noqa: E402

q = L.Quiet("http://127.0.0.1:%d" % port)
q.cluster = lambda address, more="": {"devices": [{"state": "ready", "live": {"state": "writing"}, "chats": {"busy": 3, "open": 4, "most": 8}},
                                                  {"state": "away", "live": None, "chats": None}]}
seen = q.engine("http://127.0.0.1:9")
check("behind the door the cluster counts: busy or not, its places are the tasks at once, one more chat than ours is somebody",
      seen == {"state": "writing"} and q.pool and L.places(q, "http://127.0.0.1:9") == 8 and not L.others(q, "http://127.0.0.1:9", 3) and L.others(q, "http://127.0.0.1:9", 2), (seen, q.pool))

# --- a cluster with several models behind the door: every request has to name one
import pools  # noqa: E402  (later has put the folders on the import path)

servers = [Engine().up(), Engine().up()]
for x in servers:
    x.stats, x.long, x.pace = False, 40, 0.02
vectors = Engine().up()
os.environ["POOLS_LOGS"] = d
gate = pools.gate(("127.0.0.1", 0), {"laptop": servers[0].port, "tower": servers[1].port, "embed": vectors.port}, {"laptop": True, "tower": True, "embed": True}, True,
                  ready={"laptop", "tower", "embed"}, among={"all": ["laptop", "tower"]})
gate.RequestHandlerClass.desk.mute.add("embed")
for x in ("laptop", "tower"):
    gate.RequestHandlerClass.desk.places.follow(x, 1, gib=64)  # one chat each, so that the second task cannot join the first
gate.RequestHandlerClass.desk.book.say = lambda text, flush=True: None
threading.Thread(target=gate.serve_forever, daemon=True).start()
door = door_module.Door(("127.0.0.1", 0), ("127.0.0.1", gate.server_port), wait=20)
threading.Thread(target=door.serve_forever, daemon=True).start()
port = door.server_address[1]
q = L.Quiet("http://127.0.0.1:%d" % port)
q.pool = True
where = "http://127.0.0.1:%d" % gate.server_port
chosen = L.target(q, where, None)
check("a cluster: the tasks go to its name for the most servers, and only their places count", chosen == ("all", {"laptop", "tower"}), chosen)
check("... --model names another", L.target(q, where, "tower") == ("tower", {"tower"}))
for i in range(2):
    later("spread %d" % i)
p = runs("--quiet", "0.1")
both = until(lambda: servers[0].asked and servers[1].asked, 20)
out = p.communicate(timeout=40)[0]
check("... and two tasks at once are written by two PCs", p.returncode == 0 and both and [x[2]["model"] for s in servers for x in s.asked] == ["all", "all"] and not vectors.asked, out)
gate.RequestHandlerClass.desk.among.clear()
try:
    L.target(q, where, None)
    said = ""
except SystemExit as e:
    said = str(e)
check("... several models and no name for them: it says what to do", "has several models (laptop, tower)" in said and "--model NAME" in said, said)
gate.shutdown()
door.shutdown()
tmp.cleanup()
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

#!/usr/bin/env python3
"""scripts/servers/door.py between made-up programs and a stand-in for the engine: what goes through unchanged, a request that comes while the engine loads or is away, an engine
that dies before and after its first byte, a program that hangs up, tasks of "later" that give way, and who gets in. No engine, no model, no network beyond 127.0.0.1."""
import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

from quiet_standin import D, ROOT, Engine, aside, ask, front_door, until

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)), flush=True)
    if not ok:
        failed.append(name)


CHAT = {"messages": [{"role": "user", "content": "hi ü"}]}
STREAM = dict(CHAT, stream=True)
out = contextlib.redirect_stdout(open(os.devnull, "w"))

e = Engine().up()
door = front_door(e)
port = door.server_address[1]
direct, through = ask(e.port, STREAM), ask(port, STREAM, x_api_key="k", X_Forwarded_For="1.2.3.4")
head = {k.lower(): v for k, v in e.asked[-1][1].items()}
check("ready: a stream comes through byte by byte as from the engine", through[0] == 200 and through[2] == direct[2] and through[1]["Transfer-Encoding"] == "chunked" and not through[4], through)
check("... the engine gets the same request, the key too, and the word that it came through a server", e.asked[-1][2] == STREAM and e.asked[-1][0] == "/v1/chat/completions"
      and head["x-api-key"] == "k" and head["x-forwarded-for"] == "1.2.3.4, 127.0.0.1", head)  # who was before stays: a server behind sees them all
got = ask(port, CHAT)
check("... an answer in one piece keeps its headers", got[0] == 200 and b"hello" in got[2] and got[1]["X-Engine"] == "stand-in", got)
check("... a refusal of the engine stays what it is", ask(port, dict(STREAM, no=1))[0] == 400)
check("... /health and /v1/models are the engine's", b"waiting" in ask(port, path="/health")[2] and b'"m"' in ask(port, path="/v1/models")[2])
big = dict(CHAT, big="x" * 3_000_000)
check("... a long chat arrives whole", ask(port, big)[0] == 200 and e.asked[-1][2] == big)
check("the engine's own pages do not go through, a web page of another site gets nothing", ask(port, path="/api/stats")[0] == 404 and ask(port, CHAT, Origin="https://evil.example")[0] == 403
      and ask(port, path="/door", Host="evil.example")[0] == 403)
s = json.loads(ask(port, path="/door")[2])
check("GET /door: how long it has been quiet, and the engine's state", s["engine"] == "ok" and 0 <= s["quiet"] < 30 and s["requests"] == 4 and s["waiting"] == s["running"] == 0 and s["last"], s)

# --- not ready
with out:
    e.state, n = "loading", len(e.asked)
    t, plain = aside(ask, port, CHAT)
    t2, streamed = aside(ask, port, STREAM)
    t3, listed = aside(ask, port, path="/v1/models")
    waits = until(lambda: door.state()["waiting"] == 3)
    time.sleep(1)
    s, h = json.loads(ask(port, path="/door")[2]), ask(port, path="/health")
    still = len(e.asked) == n
    e.state = "ok"
    [x.join(10) for x in (t, t2, t3)]
check("while it loads the requests wait, and the engine gets none of them", waits and still and s["engine"] == "loading" and s["quiet"] == 0, s)
check("... /health says that the door takes requests", h[0] == 200 and json.loads(h[2])["status"] == "ok" and json.loads(h[2])["door"]["engine"] == "loading", h)
check("... then each is sent once and answered", plain[0][0] == 200 and b"hello" in plain[0][2] and listed[0][0] == 200 and len(e.asked) == n + 2, plain)
check("... the streamed one got comment lines meanwhile, then the same stream", streamed[0][0] == 200 and streamed[0][2].startswith(b": waiting\n\n" * 2) and streamed[0][2].endswith(direct[2]), streamed)

e.state = "degraded"
got = ask(port, CHAT)
e.state = "ok"
check("an engine whose last request failed (\"degraded\", also 503) gets the next one, or it would never recover", got[0] == 200, got)

with out:
    e.down()
    t, got = aside(ask, port, STREAM)
    until(lambda: door.state()["waiting"] == 1)
    away = json.loads(ask(port, path="/door")[2])["engine"]
    time.sleep(0.6)
    e.up()
    t.join(10)
check("the engine is away and comes back: the same", away == "away" and got and got[0][2].endswith(direct[2]), got)

with out:
    e.state = "loading"
    t, got = aside(ask, port, dict(STREAM, no=1))
    t2, msg = aside(ask, port, dict(STREAM, no=1), path="/v1/messages")
    time.sleep(1)
    e.state = "ok"
    t.join(10), t2.join(10)
check("a refusal after the first comment line comes inside the stream", got[0][0] == 200 and b'data: {"error": {"message": "no such thing"' in got[0][2], got)
check("... in the words of the Messages API there", b'event: error\ndata: {"type": "error"' in msg[0][2] and b"no such thing" in msg[0][2], msg)

with out:
    e.state = "loading"
    short = front_door(e, wait=0.6)
    a, b = ask(short.server_address[1], CHAT), ask(short.server_address[1], STREAM)
    e.state = "ok"
check("--wait is over: 503 that says why", a[0] == 503 and b"was not ready within" in a[2] and a[3] < 5, a)
check("... or as an error inside the stream", b[0] == 200 and b[2].startswith(b": waiting") and b'"code": 503' in b[2], b)

# --- it dies
with out:
    n, e.deaths = len(e.asked), ["before"]
    got = ask(port, STREAM)
check("the engine dies before the first byte: the request is sent once more", got[0] == 200 and got[2] == direct[2] and len(e.asked) == n + 2, got)
with out:
    n, e.deaths = len(e.asked), ["before", "before", "before"]
    got = ask(port, CHAT)
    e.deaths = []
check("... twice: not a third time", got[0] == 502 and b"ended twice" in got[2] and len(e.asked) == n + 2, got)
with out:
    n, e.deaths = len(e.asked), ["middle"]
    got = ask(port, STREAM)
check("the engine dies after the first byte: never sent again, the program sees that it broke off", got[4] and b"w0" in got[2] and b"w1" not in got[2] and len(e.asked) == n + 1, got)
with out:
    e.state, n = "loading", len(e.asked)
    t, got = aside(ask, port, STREAM)
    time.sleep(0.8)
    e.deaths, e.state = ["middle"], "ok"
    t.join(10)
check("... inside a stream that began with comment lines: said as an error", b"w0" in got[0][2] and b"in the middle of its answer" in got[0][2] and len(e.asked) == n + 1, got)

# --- the program hangs up
def begin(body, **headers):
    s = socket.create_connection(("127.0.0.1", port))
    data = json.dumps(body).encode()
    more = "".join("%s: %s\r\n" % (k.replace("_", "-"), v) for k, v in headers.items())
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n%sContent-Length: %d\r\n\r\n" % (more.encode(), len(data)) + data)
    return s


with out:
    e.pace, e.left = 0.05, 0
    s = begin(dict(STREAM, pieces=400))
    s.recv(4096)
    s.close()
    left = until(lambda: e.left == 1, 5)
check("a program that hangs up in the middle: the connection to the engine ends too", left and until(lambda: door.state()["running"] == 0))
with out:
    e.state, n = "loading", len(e.asked)
    s = begin(STREAM)
    until(lambda: door.state()["waiting"] == 1)
    s.close()
    left = until(lambda: door.state()["waiting"] == 0, 5)
    e.state = "ok"
    time.sleep(0.6)
check("... while it waits: the engine never gets it", left and len(e.asked) == n)

# --- tasks of "later"
with out:
    e.left = 0
    s = begin(dict(STREAM, pieces=400), X_Bun_Engine_Later="1")
    s.recv(4096)
    before = door.state()
    head = {k.lower() for k in e.asked[-1][1]}
    began = time.monotonic()
    got = ask(port, CHAT)
    gave_way = until(lambda: e.left == 1, 5)
    took = time.monotonic() - began
    s.close()
check("a task of \"later\" runs, does not count as somebody asking, and ends the moment a real request comes", before["later"] == 1 and before["quiet"] > 0 and got[0] == 200 and gave_way and took < 2
      and D.LATER.lower() not in head, (before, got, took))
with out:
    e.state = "loading"
    waiting, told = aside(ask, port, CHAT)
    until(lambda: door.state()["waiting"] == 1)
    refused = ask(port, STREAM, X_Bun_Engine_Later="1")
    e.state = "ok"
    waiting.join(10)
check("... and never waits in line", refused[0] == 503 and refused[3] < 1, refused)

q = D.Quiet("http://127.0.0.1:%d/v1" % port)
time.sleep(1.1)
a = q.seconds()
e.recent = [{"at": int(time.time()) + 3, "prompt_tokens": 5, "completion_tokens": 5}]
b = q.seconds()
e.recent, e.busy = [], 1
c = q.seconds()
e.busy, e.stats = 0, False
none = (q.seconds(), q.why)
e.stats = True
check("quiet: counted from the last request; one past the door counts, an engine at work is not quiet, one that keeps silent is nobody's guess", a >= 1 and b < 1 and c == 0 and none[0] is None
      and "does not say" in none[1] and D.Quiet("http://127.0.0.1:9").seconds() is None, (a, b, c, none))

# --- keys
with tempfile.TemporaryDirectory() as tmp:
    with open(tmp + "/users", "w") as f:
        f.write("anna tf-anna\n")
    D.users.KEYS, old = tmp + "/users", D.users.KEYS
    lan = front_door(e, open_door=False).server_address[1]
    check("open to the network it wants a key", ask(lan, CHAT)[0] == ask(lan, path="/door")[0] == 401 and ask(lan, CHAT, Authorization="Bearer tf-anna")[0] == 200)
    D.users.KEYS = old

r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "door", "--help"], capture_output=True, text=True)
check("bin/bun-engine door --help", r.returncode == 0 and "--wait N" in r.stdout, r.stdout + r.stderr)
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

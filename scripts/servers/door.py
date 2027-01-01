#!/usr/bin/env python3
"""The front door: one address that is always there. While the engine behind it loads, restarts or is being tuned, a request waits here instead
of failing, and goes on as soon as the engine is ready.

usage: bin/bun-engine door [--port 8092] [--engine http://127.0.0.1:8080] [--wait 300] [--preserve on|off] [--keep-effort]
       in the background: bin/bun-engine start door
       Point your programs at http://127.0.0.1:8092/v1 instead of the engine. Everything of the API (/v1/..., /health, /props) goes through as it is,
       streams too; the engine's own pages stay at its own address.
       --wait N   how many seconds a request waits for the engine at most; then it is refused with 503
       --preserve on|off   preserved thinking for every chat that has no setting of its own (default: what the program or the server wants)
       --keep-effort   the reasoning effort of a chat's first request holds for its later ones (/v1/chat/completions): another effort changes the
                  beginning of Qwen4's prompt, and the engine reads the whole chat again. Off unless given; answers can differ with it.
                  Thinking switched off is left as asked

A line "#preserve on" or "#preserve off" in a chat, or "bin/bun-engine preserve", switches preserved thinking for that chat alone (preserve.py -h). Only then, or with
--keep-effort, is a request changed.

What it does with a request:
  engine ready         it goes on at once. If the program hangs up, so does the door: the engine then stops working for it
  loading, or away     it waits. A streamed one gets a comment line (": waiting") every 10 seconds, so that the program does not give up; from then on its
                       answer has the status 200, and a failure comes as an error inside the stream
  the engine dies      before the first byte of its answer: the request waits and is sent once more, not a third time (it may be what ended the engine).
                       After the first byte: never again, or the program would get an answer twice. The answer then breaks off, as without the door
GET /health says "ok" while the engine is away too, because the door does take requests then; "door" in it names the engine's state.
GET /door: {"engine": "ok" | "loading" | "away" | "busy", "waiting", "running", "quiet": seconds since somebody last asked for something, ...}
"later" sends its tasks with the header X-Bun-Engine-Later: such a request never waits here and is ended the moment a real one comes.

It listens on this PC only and answers no web page of another site; with Q4_HOST=0.0.0.0 in the network, and only for the keys of "bun-engine users".
What it adds is one question to the engine (/health) before each request. Checked against a stand-in (tests/checks/door_check.py), not against an engine."""
import argparse
import http.client
import http.server
import json
import os
import select
import signal
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import front  # noqa: E402  who may ask and what goes on to the engine: the same for every server in front of one
import live  # noqa: E402  what an engine is doing, whichever it is
import ports  # noqa: E402  every standard port, in one place
import preserve  # noqa: E402  preserved thinking, on or off for each chat
import users  # noqa: E402  keys
from read_ahead import HOP, Dechunk  # noqa: E402

LATER = "X-Bun-Engine-Later"
BEAT = float(os.environ.get("DOOR_BEAT", 10))  # seconds between two comment lines; the tests take less
LOOK = 0.25  # seconds between two looks at an engine that is not ready
HERE = ("127.0.0.1", "localhost", "::1")


def split(url):
    """(host, port) of http://HOST:PORT[/v1]"""
    got = urllib.parse.urlsplit(url if "//" in url else "http://" + url)
    if got.scheme != "http" or not got.hostname:
        sys.exit("error: an address looks like http://127.0.0.1:8080")
    return got.hostname, got.port or 80


def engine_health(engine):
    """(what engine_state says, the engine's answer to /health)"""
    try:
        s = socket.create_connection(engine, timeout=2)
    except OSError:
        return "away", {}
    try:
        with s:
            s.sendall(b"GET /health HTTP/1.1\r\nHost: %s:%d\r\nConnection: close\r\n\r\n" % (engine[0].encode(), engine[1]))
            got = b""
            while part := s.recv(65536):
                got += part
    except TimeoutError:
        return "busy", {}
    except OSError:
        return "away", {}
    head, _, body = got.partition(b"\r\n\r\n")
    status = head.split(b" ", 2)[1:2]
    if not status:
        return "away", {}
    try:
        say = json.loads(body[body.index(b"{"):body.rindex(b"}") + 1])
    except ValueError:
        say = {}  # a server without a /health of its own is there all the same
    # "degraded" comes with 503 too: RustingStrata's last request failed (no video memory), and only the next one that works ends that, so it has to be sent
    ready = say.get("status") == "degraded" or status != [b"503"] and say.get("status") != "loading" and say.get("loaded", True) is not False
    return "ok" if ready else "loading", say


def engine_state(engine):
    """"ok", "loading" (it answers 503), "away" (nobody listens) or "busy" (somebody listens but does not answer in time: it gets the request all the same)"""
    return engine_health(engine)[0]


class Door(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine, wait=300, open_door=True, chats=None):
        super().__init__(address, Handler)
        self.engine, self.wait, self.open_door, self.chats = engine, wait, open_door, chats or preserve.Chats()
        self.lock = threading.Lock()
        self.running, self.waiting, self.requests, self.last, self.ended = 0, 0, 0, None, None
        self.since = time.monotonic()  # when it was last busy with a real request, or began
        self.later = {}  # tasks of "later" that run: {socket to the engine: True}

    def begin(self):
        """somebody asks: whatever ran only because nobody did ends now"""
        with self.lock:
            self.running += 1
            self.requests += 1
            self.last = time.time()
            for s in self.later:
                hang_up(s)

    def end(self):
        with self.lock:
            self.running -= 1
            self.since, self.ended = time.monotonic(), time.time()

    def take_later(self, s):
        """may a task of "later" run over this connection?"""
        with self.lock:
            if self.running or self.waiting:
                return False
            self.later[s] = True
            return True

    def end_later(self, s):
        with self.lock:
            self.later.pop(s, None)
            self.ended = time.time()

    def state(self):
        with self.lock:
            busy = self.running or self.waiting
            return {"waiting": self.waiting, "running": self.running, "later": len(self.later), "requests": self.requests, "last": self.last, "ended": self.ended,
                    "quiet": 0 if busy else round(time.monotonic() - self.since, 1)}


def hang_up(s):
    try:
        s.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def body(self):
        """the request's body; None: it is too large"""
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            d, out = Dechunk(), b""
            while d.at != "end":
                line = self.rfile.readline(65536)
                if not line or len(out) > front.MAX_BODY:
                    return None
                out += d.feed(line)
            return out
        n = self.headers.get("Content-Length", "0")
        return self.rfile.read(int(n)) if n.isdigit() and int(n) <= front.MAX_BODY else None

    def whole(self, status, kind, data):
        self.connection.sendall(b"HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % (
            status, http.client.responses[status].encode(), kind.encode(), len(data)) + data)

    def json(self, value):
        self.whole(200, "application/json", json.dumps(value).encode())

    def chats(self, data, who):
        """GET: the chats of this key and what holds for each; POST {"id", "preserve": "on" | "off" | "auto"}: sets it"""
        if self.command == "GET":
            return self.json(self.server.chats.list(who))
        try:
            ask = json.loads(data)
            done = self.command == "POST" and self.server.chats.set(ask["id"], ask["preserve"], who)
        except (ValueError, KeyError, TypeError):
            done = False
        return self.json({"ok": True}) if done else front.refuse(self, 400, 'no such chat, or not {"id": ..., "preserve": "on" | "off" | "auto"}')

    def handle_one(self):
        srv, path = self.server, self.path.split("?")[0]
        self.close_connection = True
        if front.shut(self, srv.open_door, api_only=path not in ("/door", "/door/chats")):
            return
        who = "" if srv.open_door else front.key_name(self.headers, users.load_keys())
        if path != "/health" and who is None:
            return front.refuse(self, 401, "unknown key")
        try:
            data = self.body()
            if data is None:
                return front.refuse(self, 413, "a body of at most %d bytes, please" % front.MAX_BODY)
            if self.command == "GET" and path == "/door":
                return self.json(dict(srv.state(), engine=engine_state(srv.engine), address="http://%s:%d" % srv.engine))
            if path == "/door/chats":
                return self.chats(data, who)
            self.sent = False  # has the program been sent anything?
            asks = self.command not in ("GET", "HEAD", "OPTIONS")
            if path in ("/health", "/props"):
                there = engine_state(srv.engine)
                if there == "ok" and self.once(data, None) in ("done", "gone"):
                    return
                if path == "/health" and not self.sent:
                    return self.json({"status": "ok", "door": {"engine": there, "waiting": srv.waiting}})
                return self.sent or self.fail(503, "the engine at %s:%d is not ready" % srv.engine)
            if self.headers.get(LATER):
                return self.task(data)
            if self.command == "POST" and path in preserve.PATHS:
                data, said = srv.chats.take(path, self.headers, data, who)
                if said:
                    return self.whole(200, *preserve.answer(path, json.loads(data), said))
            if asks:
                srv.begin()
            try:
                self.forward(data)
            finally:
                if asks:
                    srv.end()
        except OSError:  # the program has gone
            pass

    do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_HEAD = do_PATCH = handle_one

    # --- to the engine -----------------------------------------------------------------------------------------------------------------
    def whole_request(self, data):
        """the program's request as the engine gets it: the same, but for the headers of the connection itself, and the word that it came through a server"""
        kept = [(k, v) for k, v in self.headers.items() if k.lower() not in HOP | {"x-forwarded-for", LATER.lower()}]
        kept += list(front.forwarded(self.client_address[0], self.headers).items()) + [("Host", "%s:%d" % self.server.engine), ("Content-Length", str(len(data))), ("Connection", "close")]
        return ("%s %s HTTP/1.1\r\n%s\r\n" % (self.command, self.path, "".join("%s: %s\r\n" % x for x in kept))).encode("latin-1") + data

    def task(self, data):
        """a task of "later": now or not at all"""
        try:
            up = socket.create_connection(self.server.engine, timeout=10)
        except OSError:
            return self.fail(503, "the engine is not there")
        try:
            if not self.server.take_later(up):
                return self.fail(503, "somebody is asking right now")
            if self.once(data, up) == "nothing":
                self.fail(503, "ended before it began")
        finally:
            self.server.end_later(up)
            up.close()

    def forward(self, data):
        srv, began, tries, counted = self.server, time.monotonic(), 0, False
        try:
            stream = self.command == "POST" and json.loads(data).get("stream") is True
        except (ValueError, AttributeError):
            stream = False
        beat = began + BEAT
        try:
            while True:
                there = engine_state(srv.engine)
                if there in ("ok", "busy"):
                    got = self.once(data, None)
                    if got in ("done", "gone"):
                        return
                    if got == "nothing":  # it took the request and ended without a byte of an answer
                        tries += 1
                        if tries > 1:
                            return self.fail(502, "the engine ended twice over this request without an answer. See: bin/bun-engine logs")
                if not counted:
                    counted = True
                    with srv.lock:
                        srv.waiting += 1
                    print("door    : a request waits, the engine is %s" % {"ok": "restarting", "busy": "restarting"}.get(there, there), flush=True)
                now = time.monotonic()
                if now - began > srv.wait:
                    return self.fail(503, "the engine at %s:%d was not ready within %.0f seconds. Does it run? bin/bun-engine status" % (*srv.engine, srv.wait))
                if front.gone(self.connection):
                    return
                if stream and now >= beat:
                    beat = now + BEAT
                    if not self.sent:
                        self.connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")
                        self.sent = True
                    self.connection.sendall(b": waiting\n\n")
                time.sleep(LOOK)
        finally:
            if counted:
                with srv.lock:
                    srv.waiting -= 1
                print("door    : ... it waited %.0f s in all" % (time.monotonic() - began), flush=True)

    def once(self, data, up):
        """Sends the request once. "done": its answer went to the program, whole or broken off. "gone": the program hung up. "refused": the engine is not ready
        after all and did nothing with it. "nothing": it ended without one byte of an answer; only then may the request be sent again"""
        client, own = self.connection, up is None
        if own:
            try:
                up = socket.create_connection(self.server.engine, timeout=10)
            except OSError:
                return "refused"
        try:
            up.setblocking(False)
            out, head, watch = memoryview(self.whole_request(data)), b"", [up, client]
            while True:  # until its head is there. The body can be larger than what a busy engine takes at once, so sending waits here too
                ready, room, _ = select.select(watch, [up] if out else [], [])
                if client in ready:
                    if front.gone(client):
                        return "gone"
                    watch = [up]  # it sent more; that waits
                if room:
                    try:
                        out = out[up.send(out):]
                    except BlockingIOError:
                        pass
                    except OSError:
                        out = None  # it closed: perhaps with an answer (too large), which is read below
                if up in ready:
                    try:
                        part = up.recv(65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        part = b""
                    if not part:
                        if head:
                            self.fail(502, "the engine ended in the middle of its answer")
                            return "done"
                        return "nothing"
                    head += part
                    if b"\r\n\r\n" in head:
                        break
            top, rest = head.split(b"\r\n\r\n", 1)
            status = top.split(b" ", 2)[1:2]
            if status == [b"503"] and own and engine_state(self.server.engine) in ("loading", "away"):
                return "refused"  # not an answer: it says that it has not begun
            return self.through(up, client, top, rest, status == [b"200"], watch)
        finally:
            if own:
                up.close()

    def through(self, up, client, top, rest, good, watch):
        """the answer from its head on, to the program as it comes"""
        lines, low = top.split(b"\r\n"), top.lower()
        inside = Dechunk() if b"\r\ntransfer-encoding:" in low and b"chunked" in low else None
        length = next((int(x.split(b":")[1]) for x in lines if x.lower().startswith(b"content-length:") and x.split(b":")[1].strip().isdigit()), None)
        comments, seen, wrong = self.sent, 0, b""  # comments: the status 200 is out already, and what follows has to be a stream
        if not comments:
            self.sent = True
            client.sendall(b"\r\n".join(x for x in lines if x.split(b":")[0].strip().lower() not in (b"connection", b"keep-alive")) + b"\r\nConnection: close\r\n\r\n")
        while True:
            if rest:
                plain = inside.feed(rest) if inside else rest
                seen += len(plain)
                if not comments:
                    client.sendall(rest)
                elif good:
                    client.sendall(plain)
                else:
                    wrong = (wrong + plain)[:65536]
            if length is not None and seen >= length:
                break
            ready = select.select(watch, [], [])[0]
            if client in ready:
                if front.gone(client):
                    return "gone"
                watch = [up]
            rest = b""
            if up in ready:
                try:
                    rest = up.recv(65536)
                except BlockingIOError:
                    continue
                except OSError:
                    pass
                if not rest:
                    break
        whole = inside.at == "end" if inside else length is None or seen >= length
        if comments and not good:
            try:
                said = json.loads(wrong)["error"]
                said = said.get("message") if isinstance(said, dict) else said
            except (ValueError, KeyError, TypeError):
                said = wrong.decode(errors="replace")[:500]
            self.fail(502, str(said or "the engine refused the request"))
        elif comments and not whole:
            self.fail(502, "the engine ended in the middle of its answer")
        return "done"

    def fail(self, code, text):
        """a refusal: with its status, or inside the stream that has begun"""
        if not self.sent:
            self.sent = True
            return front.refuse(self, code, text, "server_error", code_too=True)
        if self.path.split("?")[0].endswith("/messages"):
            self.connection.sendall(b"event: error\ndata: %s\n\n" % json.dumps({"type": "error", "error": {"type": "api_error", "message": text}}).encode())
        else:
            self.connection.sendall(b"data: %s\n\n" % json.dumps({"error": {"message": text, "type": "server_error", "code": code}}).encode())


class Quiet:
    """for "later" and "night": how long nobody has asked for anything, at the door or at the engine past it"""

    def __init__(self, door):
        self.door, self.why = door.rstrip("/").removesuffix("/v1"), ""

    def ask(self):
        """what the door says, None if there is none"""
        try:
            keys = users.load_keys()
            headers = {"Authorization": "Bearer " + next(iter(keys))} if keys else {}
            with live.LOCAL.open(urllib.request.Request(self.door + "/door", headers=headers), timeout=5) as r:
                return json.load(r)
        except (OSError, ValueError):
            return None

    def engine(self, address):
        """what the engine there does now, as live.of() says it, or None"""
        return live.of(address)

    def asked_last(self, address):
        """when the engine there last answered anybody, as far as it says it (RustingStrata does); else KeyError and the like"""
        return (live.ask(address + "/api/stats") or {})["recent"][-1]["at"]

    def seconds(self):
        """seconds of quiet; 0 while something runs, None if nobody can say (no door, or an engine that does not tell what it does: a 401 is not quiet).
        self.why says which"""
        d = self.ask()
        if not d:
            self.why = "no front door at %s. First: bin/bun-engine start door" % self.door
            return None
        if d["engine"] != "ok":
            self.why = "the engine at %s is %s" % (d["address"], d["engine"])
            return 0
        now = self.engine(d["address"])
        if not now:
            self.why = "the engine at %s does not say what it does (does it want a key?), so nobody can know whether it is free" % d["address"]
            return None
        if now["state"] != "idle" or d["running"] or d["waiting"]:
            self.why = "somebody is asking"
            return 0
        self.why, quiet = "", d["quiet"]
        try:  # a program that asks the engine past the door: the engine's last answer is newer than the door's
            at = self.asked_last(d["address"])
            if at > (d["ended"] or 0) + 2:
                quiet = min(quiet, max(time.time() - at, 0))
        except (live.Silent, OSError, ValueError, KeyError, IndexError, TypeError):
            pass
        return quiet


def main(argv=None):
    host = (os.environ.get("Q4_HOST") or "127.0.0.1").replace("0.0.0.0", "127.0.0.1")
    ap = argparse.ArgumentParser(prog="bun-engine door", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--port", type=int, default=ports.DOOR)
    ap.add_argument("--engine", default="http://%s:%d" % (host, ports.ENGINE))
    ap.add_argument("--wait", type=float, default=300)
    ap.add_argument("--preserve", choices=("on", "off"), default="auto")
    ap.add_argument("--keep-effort", action="store_true")
    a = ap.parse_args(argv)
    engine, address = split(a.engine), os.environ.get("Q4_HOST") or "127.0.0.1"
    if engine[0] in HERE and engine[1] == a.port:
        sys.exit("error: --engine is this door itself")
    if address not in HERE and not users.load_keys():
        sys.exit("error: open to the network only with keys: bin/bun-engine users add NAME")
    srv = Door((address, a.port), engine, a.wait, address in HERE, preserve.Chats(default=a.preserve, keep_effort=a.keep_effort))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print("door    : http://%s:%d/v1 for the engine at %s:%d; a request waits up to %.0f s for it. What it knows: GET /door" % (address, a.port, *engine, a.wait), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

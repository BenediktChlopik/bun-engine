#!/usr/bin/env python3
"""Notices thinking that goes in circles in other words. It stands in front of an engine, cuts the thinking of a streamed reply into paragraphs,
asks the small embedding model ("start embed", on the CPU) what each one means, and counts paragraphs that come back to an earlier one.

usage: bin/bun-engine thoughts [--port 8093] [--engine http://127.0.0.1:8080] [--act] [--similar 0.92] [--times 4] [--window 25]
       in the background: bin/bun-engine start thoughts [--act]     first: start embed, start qwen
       Point your programs at http://127.0.0.1:8093/v1 instead of the engine.
       --similar X   from which cosine two paragraphs say the same (0.92: a guess, look at the log and set it for your model)
       --times N     in circles: N of the last N+1 paragraphs came back to one of the --window before (the paragraph just before does not count)
       --act         do something: end that thinking and ask the engine once more, its thinking closed after one token, so that the
                     answer follows. The thinking switches stay as they are, so the chat stays read; an engine that does not take that
                     limit is asked with thinking off. Without --act only a line in the log, and no reply is changed.

Watched: POST /v1/chat/completions with "stream": true, while the reply only thinks. Everything else of the API goes through as it is, also the
Messages API of Claude Code. RustingStrata's --loop-guard sees lines that repeat; this is for the same thought in new words. The idea is the first
step of github.com/juyun-jung/sophia-gate-qwen4; none of its code. Comparing meanings raises false alarms (2608.10216: never better than 0.70),
so count first. Checked against stand-ins (tests/checks/thoughts_check.py), not with a model. The log holds numbers, never text."""
import argparse
import http.client
import http.server
import json
import math
import os
import queue
import signal
import socket
import sys
import threading
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401
import front  # noqa: E402  who may ask and what goes on to the engine
import ports  # noqa: E402
import users  # noqa: E402  keys
from door import split  # noqa: E402
from read_ahead import HOP  # noqa: E402

SHORT, LONG = 200, 1500  # characters of a paragraph: shorter ones are joined to the next, longer ones cut
IGNORED = 200  # characters of thought in the second try from which on the engine did not take the limit of one token
HERE = ("127.0.0.1", "localhost", "::1")


class Circles:
    """the meanings of one reply's paragraphs"""

    def __init__(self, similar=0.92, times=4, window=25):
        self.similar, self.times, self.window = similar, times, window
        self.seen, self.back, self.closest, self.at = [], [], 0.0, 0  # at: the paragraph at which it went in circles

    def add(self, vector):
        """True from the paragraph on at which it goes in circles"""
        size = math.sqrt(sum(x * x for x in vector)) or 1.0
        vector = [x / size for x in vector]
        earlier = self.seen[-self.window - 1:-1]  # not the one just before: a thought goes on
        near = max((sum(map(float.__mul__, vector, v)) for v in earlier), default=0.0)
        self.seen.append(vector)
        self.closest = max(self.closest, near)
        self.back.append(near >= self.similar)
        if not self.at and sum(self.back[-self.times - 1:]) >= self.times:
            self.at = len(self.seen)
        return bool(self.at)


def paragraphs(text):
    """(the paragraphs that are complete, the rest)"""
    out = []
    while True:
        cut = text.find("\n\n", SHORT)
        if cut < 0 or cut > LONG:
            if len(text) <= LONG:
                return out, text
            cut = max(text.rfind(" ", SHORT, LONG), SHORT)
        out.append(text[:cut].strip())
        text = text[cut:].lstrip("\n ")


class Watch:
    """reads along one reply's thinking; the embedding runs beside, so that the stream is never held up"""

    def __init__(self, embed, circles):
        self.embed, self.circles, self.rest, self.looped, self.broken = embed, circles, "", threading.Event(), ""
        self.todo = queue.Queue()
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()

    def think(self, text):
        whole, self.rest = paragraphs(self.rest + text)
        for x in whole:
            self.todo.put(x)

    def work(self):
        while (text := self.todo.get()) is not None:
            if self.broken or self.looped.is_set():
                continue
            try:
                ask = urllib.request.Request(self.embed, json.dumps({"input": [text]}).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(ask, timeout=30) as r:
                    if self.circles.add([float(x) for x in json.load(r)["data"][0]["embedding"]]):
                        self.looped.set()
            except (OSError, ValueError, KeyError, IndexError, TypeError, http.client.HTTPException) as e:
                self.broken = type(e).__name__

    def close(self):
        self.todo.put(None)
        self.thread.join(5)


def thinking_off(ask):
    """the request with thinking off. An effort beside that switch is a conflict, which llama.cpp's template refuses"""
    ask = {k: v for k, v in ask.items() if k != "reasoning_effort"}
    inside = {k: v for k, v in (ask.get("chat_template_kwargs") or {}).items() if k != "reasoning_effort"}
    return dict(ask, chat_template_kwargs=dict(inside, enable_thinking=False))


def delta(line):
    """(the chunk, its delta) of a line of the stream, or (None, {})"""
    if not line.startswith(b"data:"):
        return None, {}
    try:
        chunk = json.loads(line[5:])
        return chunk, (chunk["choices"][0].get("delta") or {}) if chunk.get("choices") else {}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None, {}


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 7200

    def log_message(self, *a):
        pass

    def say(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def headers_on(self, body):
        kept = {k: v for k, v in self.headers.items() if k.lower() not in HOP | {"x-forwarded-for", "accept-encoding", "content-length", "host"}}
        kept.update(front.forwarded(self.client_address[0], self.headers), **{"Host": "%s:%d" % self.server.engine, "Connection": "close"})
        if body is not None:
            kept["Content-Length"] = str(len(body))
        return kept

    def handle_one(self):
        srv, path = self.server, self.path.split("?")[0]
        self.close_connection = True
        if front.shut(self, srv.open_door, api_only=path != "/thoughts"):
            return
        if not srv.open_door and path != "/health" and front.key_name(self.headers, users.load_keys()) is None:
            return front.refuse(self, 401, "unknown key")
        if path == "/thoughts":
            return self.say(dict(srv.counts, act=srv.act, similar=srv.similar, times=srv.times))
        length = self.headers.get("Content-Length", "0")
        if not length.isdigit() or int(length) > front.MAX_BODY or self.headers.get("Transfer-Encoding"):
            return front.refuse(self, 413, "a body with its length, of at most %d bytes, please" % front.MAX_BODY)
        body = self.rfile.read(int(length)) or None
        ask = self.watched(path, body)
        upstream = http.client.HTTPConnection(*srv.engine, timeout=7200)
        try:
            if ask:
                self.watch(upstream, body, ask)
            else:
                front.pass_back(self, upstream, self.command, self.path, body, self.headers_on(body))
        except (front.NoAnswer, OSError, http.client.HTTPException):
            if path == "/health":
                return self.say({"status": "ok", "engine": "away"})
            front.refuse(self, 502, "no answer from the engine at %s:%d. bin/bun-engine status" % srv.engine, "server_error")
        finally:
            upstream.close()

    do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_HEAD = handle_one

    def watched(self, path, body):
        """the request, if its thinking is to be read along"""
        if self.command != "POST" or path != "/v1/chat/completions":
            return None
        try:
            ask = json.loads(body)
            thinks = (ask.get("chat_template_kwargs") or {}).get("enable_thinking") is not False
            return ask if ask.get("stream") is True and ask.get("n", 1) in (1, None) and thinks else None
        except (ValueError, TypeError, AttributeError):
            return None

    def watch(self, upstream, body, ask):
        """the stream to the program line by line, its thinking to the Watch"""
        srv, sent = self.server, False
        upstream.request("POST", self.path, body, self.headers_on(body))
        r = front.answer_for(self.connection, upstream)
        if not r:
            return
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type", "text/event-stream"))
        self.send_header("Connection", "close")
        self.end_headers()
        watch = Watch(srv.embed, Circles(srv.similar, srv.times, srv.window))
        answered, again, first = False, False, None
        try:
            while line := r.readline():
                chunk, d = delta(line)
                first = first or (chunk or {}).get("id")
                self.wfile.write(line)
                self.wfile.flush()
                sent = True
                answered = answered or bool(d.get("content") or d.get("tool_calls"))
                thought = d.get("reasoning_content") or d.get("reasoning")
                if thought and not answered:
                    watch.think(thought)
                if srv.act and watch.looped.is_set() and not answered and r.status == 200 and line.endswith(b"\n"):
                    again = True
                    break
            if again:
                self.wfile.write(b"\n")  # ends the event that was passed on
                upstream.close()
                self.answer_now(ask, first)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, http.client.HTTPException):
            if not sent:
                raise
        finally:
            try:
                self.connection.shutdown(socket.SHUT_WR)  # the program has all of it; the last paragraphs may still be compared
            except OSError:
                pass
            watch.close()
            self.note(watch, again)

    def answer_now(self, ask, first):
        """the same request once more, the thinking closed at once; its stream goes on where the first one stopped. An engine that does not
        know that limit thinks on: then it is asked with thinking off, and reads the chat again"""
        if not self.goes_on(front.brief_thinking(ask), first, IGNORED):
            self.goes_on(thinking_off(ask), first)

    def goes_on(self, ask, first, most=None):
        """the stream of this request behind what the program has. False: its thinking got longer than most characters, and it was left"""
        body = json.dumps(ask).encode()
        upstream = http.client.HTTPConnection(*self.server.engine, timeout=7200)
        try:
            upstream.request("POST", self.path, body, dict(self.headers_on(body), **{"Content-Type": "application/json"}))
            r = front.answer_for(self.connection, upstream)
            if not r:
                return True
            if r.status != 200:
                raise OSError("status %d" % r.status)
            thought = 0
            while line := r.readline():
                chunk, d = delta(line)
                thought += len(d.get("reasoning_content") or d.get("reasoning") or "")
                if most and thought > most:
                    self.wfile.write(b"\n")  # ends the event that was passed on
                    return False
                if chunk is not None and first:
                    line = b"data: %s\n" % json.dumps(dict(chunk, id=first)).encode()
                self.wfile.write(line)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            raise
        except (OSError, http.client.HTTPException):
            error = {"error": {"message": "the thinking went in circles, and the engine did not answer the second try", "type": "server_error"}}
            self.wfile.write(b"data: %s\n\n" % json.dumps(error).encode())
        finally:
            upstream.close()
        return True

    def note(self, watch, again):
        c, counts = watch.circles, self.server.counts
        if watch.broken:
            print("thoughts: the embedding model does not answer (%s): bin/bun-engine start embed. Nothing was watched" % watch.broken, flush=True)
        if not c.seen:
            return
        with self.server.lock:
            counts["replies"] += 1
            counts["circles"] += bool(c.at)
            counts["ended"] += again
        print("thoughts: %d paragraphs, %d came back, closest %.2f%s%s" % (
            len(c.seen), sum(c.back), c.closest, "; in circles from paragraph %d" % c.at if c.at else "", "; asked again, its thinking closed at once" if again else ""), flush=True)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine, embed, act=False, similar=0.92, times=4, window=25, open_door=True):
        super().__init__(address, Handler)
        self.engine, self.embed, self.act, self.open_door = engine, embed, act, open_door
        self.similar, self.times, self.window = similar, times, window
        self.counts, self.lock = {"replies": 0, "circles": 0, "ended": 0}, threading.Lock()


def main(argv=None):
    host = (os.environ.get("Q4_HOST") or "127.0.0.1").replace("0.0.0.0", "127.0.0.1")
    ap = argparse.ArgumentParser(prog="bin/bun-engine thoughts", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--port", type=int, default=ports.THOUGHTS)
    ap.add_argument("--engine", default="http://%s:%d" % (host, ports.ENGINE))
    ap.add_argument("--embed", default="http://127.0.0.1:%d/v1/embeddings" % ports.EMBED)
    ap.add_argument("--act", action="store_true")
    ap.add_argument("--similar", type=float, default=0.92)
    ap.add_argument("--times", type=int, default=4)
    ap.add_argument("--window", type=int, default=25)
    a = ap.parse_args(argv)
    engine, address = split(a.engine), os.environ.get("Q4_HOST") or "127.0.0.1"
    if engine[0] in HERE and engine[1] == a.port:
        sys.exit("error: --engine is this server itself")
    if address not in HERE and not users.load_keys():
        sys.exit("error: open to the network only with keys: bin/bun-engine users add NAME")
    if a.times < 2 or not 0 < a.similar <= 1 or a.window < a.times:
        sys.exit("error: --times 2 or more, --window at least as much, --similar above 0 and at most 1")
    srv = Server((address, a.port), engine, a.embed, a.act, a.similar, a.times, a.window, address in HERE)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print("thoughts: http://%s:%d/v1 for the engine at %s:%d; %s" % (address, a.port, *engine, "ends thinking in circles" if a.act else "only counts (--act ends such thinking)"), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

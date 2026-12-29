#!/usr/bin/env python3
"""Reading ahead while a tool runs: a small server between a program and the engine. When the model asks for tools and the result can be
known before the program sends it, the engine already reads it, so the wait for the tool is reading time (after Sleep-time Compute,
arXiv 2504.13171, IdleSpec, arXiv 2605.22154, and PASTE, arXiv 2603.18897; those plan or run tools ahead, this only reads).

usage: bin/bun-engine rusting ahead [--port 8091] [--engine http://127.0.0.1:8080] [--files FOLDER]... [--quiet]
       Point the program at http://127.0.0.1:8091/v1 instead of the engine. Its requests to the API (/v1/..., /health, /props) go on unchanged.
       It listens on this PC only and answers no web page of another site; the engine's own pages are not reachable through it.

What it guesses, and only that:
  again        the model calls a tool with the very arguments of an earlier call of this chat, and that tool has so far answered the same
               when it was asked the same (a file read twice, "git status" not)
  --files F    the model reads a file in FOLDER: the file is read here and shown as the program showed two files before (line numbers,
               the lines around them). Only files inside FOLDER; without --files no file is opened
A guess is the whole next request as the program will send it, sent to the engine for one token. A request of the program ends it at once
("rusting run" sets STRATA_DROP_GONE=1: the engine stops behind the piece it reads and keeps what it read). Nothing is guessed before the
program has once sent a reply of the model back the way this server would have written it.

A wrong guess is not free: the engine has then read text that nobody asked for, cannot take it back out of Qwen4's recurrent state, and may have
to read a part of the chat again from the last state it kept.
So the server counts: with fewer than half of the last 8 guesses right it stops guessing for 20 tool calls, and GET /ahead (and the line
at the end) says how long the first word took after right, wrong and no guesses. Only /v1/chat/completions; the Messages API goes through
unread. Checked against a stand-in server (tests/bantam/read_ahead_check.py), never against the engine: measure before you rely on it."""
import argparse
import collections
import copy
import hashlib
import http.server
import json
import os
import re
import select
import socket
import statistics
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import users  # noqa: E402  who may ask and what goes on to the engine
import ports  # noqa: E402  every standard port, in one place

HOP = {"host", "connection", "keep-alive", "proxy-connection", "transfer-encoding", "content-length", "expect", "accept-encoding", "te", "upgrade"}
PATH = "\x00path\x00"  # where a file's name stands in the lines around it
MOST = 400_000  # characters of one file that are read ahead; a longer one is cut by most programs anyway
LAST, REST, CHATS = 8, 20, 32
RESULTS, ROOM = 2000, 64 << 20  # what is kept of tool results: so many, and so many characters


def text_of(m):
    """the text of a message, whether it came as a string or in parts; None if it is neither"""
    c = m.get("content")
    if c is None or isinstance(c, str):
        return c
    if isinstance(c, list) and all(isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) for p in c):
        return "".join(p["text"] for p in c)
    return None


def norm(m):
    """what the engine reads of a message: two messages with the same value are the same prompt"""
    c = m.get("content")
    calls = [(x.get("id"), (x.get("function") or {}).get("name"), (x.get("function") or {}).get("arguments")) for x in m.get("tool_calls") or []]
    return (m.get("role"), c if c is None or isinstance(c, str) else json.dumps(c, sort_keys=True), calls, m.get("reasoning_content") or "", m.get("tool_call_id"))


def canon(arguments):
    """the arguments of a call, the same for the same values"""
    try:
        return json.dumps(json.loads(arguments), sort_keys=True)
    except (TypeError, ValueError):
        return arguments


def chat_key(body):
    """one chat: its model and how it began"""
    msgs = body.get("messages") or []
    user = next((i for i, m in enumerate(msgs) if m.get("role") == "user"), 0)
    return hashlib.sha256(json.dumps([body.get("model"), [norm(m) for m in msgs[:user + 1]]], sort_keys=True).encode()).hexdigest()


def echoes(fields):
    """the ways a program may send the model's reply back: with or without the thinking, the arguments as they came or written anew"""
    styles = [lambda a: a]
    for kw in ({}, {"separators": (",", ":")}, {"ensure_ascii": False}, {"separators": (",", ":"), "ensure_ascii": False}):
        styles.append(lambda a, kw=kw: json.dumps(json.loads(a), **kw))
    for thinking in (True, False):
        for null in (True, False):  # an empty text as null or as ""
            for n, style in enumerate(styles):
                try:
                    calls = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": style(c["arguments"])}} for c in fields["calls"]]
                except (TypeError, ValueError):
                    continue
                m = {"role": "assistant", "content": fields["content"] or (None if null else "")}
                if thinking and fields["reasoning"]:
                    m["reasoning_content"] = fields["reasoning"]
                m["tool_calls"] = calls
                yield (thinking, null, n), m


class Shape:
    """how a program shows a file: lines in front, the file's lines with or without their numbers, lines behind"""

    def __init__(self, head, tail, width, sep, numbered, last):
        self.head, self.tail, self.width, self.sep, self.numbered, self.last = head, tail, width, sep, numbered, last

    def body(self, text):
        lines = text.split("\n")
        if not self.last and lines[-1] == "":
            lines = lines[:-1]
        return "\n".join(("%*d%s%s" % (self.width, i + 1, self.sep, x) if self.numbered else x) for i, x in enumerate(lines))

    def render(self, text, given):
        return self.head.replace(PATH, given) + self.body(text) + self.tail.replace(PATH, given)

    @staticmethod
    def of(text, shown, given):
        """the shape that turns the file `text` into `shown`, None if no simple one does"""
        for last in (True, False):
            lines = text.split("\n")
            if lines[-1] == "":
                if not last:
                    lines = lines[:-1]
            elif not last:
                break
            if len(lines) < 2:
                return None
            rows = shown.split("\n")
            for j in range(min(len(rows) - 1, 60)):
                if not (rows[j].endswith(lines[0]) and rows[j + 1].endswith(lines[1])):
                    continue
                a, b = rows[j][:len(rows[j]) - len(lines[0])], rows[j + 1][:len(rows[j + 1]) - len(lines[1])]
                if a == b == "":
                    shape = Shape("", "", 0, "", False, last)
                else:
                    m, n = re.fullmatch(r"( *)(\d+)(\D*)", a, re.S), re.fullmatch(r"( *)(\d+)(\D*)", b, re.S)
                    if not m or not n or (int(m[2]), int(n[2])) != (1, 2) or m[3] != n[3] or len(m[1]) != len(n[1]):
                        continue
                    shape = Shape("", "", len(m[1]) + 1 if m[1] else 0, m[3], True, last)
                body = shape.body(text)
                at = shown.find(body)
                if at < 0:
                    continue
                shape.head, shape.tail = shown[:at].replace(given, PATH), shown[at + len(body):].replace(given, PATH)
                if shape.render(text, given) == shown:
                    return shape
        return None


class Ahead:
    """what is learned from the requests, and the guesses. No sockets: handle() of the server calls arrive() and reply()"""

    def __init__(self, folders=(), say=lambda line: None):
        self.folders = [os.path.realpath(f) for f in folders]
        self.say, self.lock = say, threading.Lock()
        self.echo = None  # how the program sends a reply back, once seen
        self.seen, self.size = collections.OrderedDict(), 0  # (chat, tool, arguments) -> its last result message; the characters in it
        self.steady = collections.defaultdict(lambda: [0, 0])  # tool -> asked again: [answered the same, answered otherwise]
        self.shapes = {}  # (tool, argument that names the file, other arguments) -> [Shape, files it fitted, a result message]
        self.done = collections.OrderedDict()  # results that were learned from
        self.pending = collections.OrderedDict()  # chat -> what was replied last and guessed
        self.recent, self.rest = collections.deque(maxlen=LAST), 0
        self.count = collections.Counter()
        self.waits = {"right": [], "wrong": [], "none": []}

    # --- learning -------------------------------------------------------------------------------------------------------------------
    def file(self, given):
        """the file that `given` names, if it lies in a folder of --files: (path, text)"""
        if not isinstance(given, str) or not given or "\x00" in given or len(given) > 4096:
            return None
        for folder in self.folders:
            real = os.path.realpath(os.path.join(folder, given))
            if not real.startswith(folder + os.sep) or not os.path.isfile(real) or os.path.getsize(real) > 4 * MOST:
                continue
            try:
                with open(real, encoding="utf-8", newline="") as f:
                    text = f.read()
            except (OSError, UnicodeDecodeError):
                return None
            return (real, text) if len(text) <= MOST else None
        return None

    def named(self, arguments):
        """(argument, the other arguments, path, text) of a call that names one file of --files"""
        try:
            args = json.loads(arguments)
        except (TypeError, ValueError):
            return None
        if not isinstance(args, dict) or not self.folders:
            return None
        for k, v in args.items():
            found = self.file(v)
            if found:
                return k, json.dumps({x: y for x, y in args.items() if x != k}, sort_keys=True), v, found[0], found[1]
        return None

    def keep(self, key, m):
        """the last result of a call; the oldest ones go when there are too many"""
        self.size += len(text_of(m)) - len(text_of(self.seen.pop(key)) if key in self.seen else "")
        self.seen[key] = m
        while len(self.seen) > 1 and (len(self.seen) > RESULTS or self.size > ROOM):
            self.size -= len(text_of(self.seen.popitem(last=False)[1]))

    def learn(self, chat, msgs):
        calls = {}
        for m in msgs:
            for c in m.get("tool_calls") or [] if m.get("role") == "assistant" else []:
                f = c.get("function") or {}
                calls[c.get("id")] = (f.get("name"), f.get("arguments"))
            if m.get("role") != "tool" or m.get("tool_call_id") not in calls or text_of(m) is None:
                continue
            name, arguments = calls[m["tool_call_id"]]
            mark = hashlib.sha256(json.dumps([chat, m["tool_call_id"], name, arguments, norm(m)]).encode()).digest()
            if mark in self.done:
                continue
            self.done[mark] = True
            if len(self.done) > 20 * RESULTS:
                self.done.popitem(last=False)
            key = (chat, name, canon(arguments))
            if key in self.seen:
                self.steady[name][text_of(self.seen[key]) != text_of(m)] += 1
            self.keep(key, m)
            file = self.named(arguments)
            if file:
                arg, others, given, path, text = file
                had = self.shapes.get((name, arg, others))
                if had and had[0].render(text, given) == text_of(m):
                    had[1].add(path)
                else:
                    shape = Shape.of(text, text_of(m), given)
                    if shape:
                        self.shapes[(name, arg, others)] = [shape, {path}, {k: v for k, v in m.items() if k != "content"} | {"content": "" if isinstance(m["content"], str) else []}]

    # --- a request arrives ----------------------------------------------------------------------------------------------------------
    def arrive(self, body):
        """learns from a request of the program and says what became of the guess for it: "right", "wrong" or "none\""""
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not all(isinstance(m, dict) for m in msgs):
            return "none"
        with self.lock:
            chat = chat_key(body)
            p, verdict = self.pending.pop(chat, None), "none"
            if p and len(msgs) > p["base"] and [norm(m) for m in msgs[:p["base"]]] == p["before"]:
                back = norm(msgs[p["base"]])
                self.echo = next((how for how, m in echoes(p["fields"]) if norm(m) == back), None)
                if p["guess"] and p["sent"]:
                    there = msgs[p["base"]:p["base"] + len(p["guess"])]
                    right = len(there) == len(p["guess"]) and all(norm(a) == norm(b) for a, b in zip(p["guess"], there))
                    verdict = "right" if right else "wrong"
                    self.count[verdict] += 1
                    self.recent.append(right)
                    if len(self.recent) >= 4 and 2 * sum(self.recent) < len(self.recent):
                        self.say("ahead: %d of the last %d guesses were wrong: no guesses for the next %d tool calls" % (len(self.recent) - sum(self.recent), len(self.recent), REST))
                        self.rest = REST
                        self.recent.clear()
            self.learn(chat, msgs)
            return verdict

    # --- the model has replied ------------------------------------------------------------------------------------------------------
    def result(self, chat, call):
        """the message a tool will answer this call with, and where that is known from; None if it is not known. A file as it is now comes
        before what the tool said the last time: the model may have changed it since"""
        name, arguments = call["name"], call["arguments"]
        file = self.named(arguments)
        if file:
            arg, others, given, path, text = file
            had = self.shapes.get((name, arg, others))
            if had and len(had[1]) >= 2:
                m = dict(copy.deepcopy(had[2]), tool_call_id=call["id"])
                shown = had[0].render(text, given)
                m["content"] = shown if isinstance(m["content"], str) else [{"type": "text", "text": shown}]
                return m, "files"
        again, (same, other) = self.seen.get((chat, name, canon(arguments))), self.steady[name]
        if again and same > 2 * other:
            return dict(copy.deepcopy(again), tool_call_id=call["id"]), "again"
        return None

    def reply(self, body, fields):
        """notes the model's reply to `body` and returns the messages to read ahead, None if there is nothing to guess"""
        msgs = body.get("messages")
        if not fields or not fields["calls"] or not isinstance(msgs, list):
            return None
        with self.lock:
            guess, found = None, []
            self.count["tool turns"] += 1
            if self.rest:
                self.rest -= 1
            elif self.echo is not None:
                found = [self.result(chat_key(body), c) for c in fields["calls"]]
                back = next((m for how, m in echoes(fields) if how == self.echo), None)
                if back and all(found):
                    guess = [back] + [m for m, _ in found]
            self.pending[chat_key(body)] = {"base": len(msgs), "before": [norm(m) for m in msgs], "fields": fields, "guess": guess, "how": [how for _, how in found] if guess else [],
                                            "sent": False}
            while len(self.pending) > CHATS:
                self.pending.popitem(last=False)
            return guess

    def sent(self, body):
        """the guess for the reply to `body` went to the engine: only such a guess is counted"""
        with self.lock:
            p = self.pending.get(chat_key(body))
            if not p or not p["guess"]:
                return
            p["sent"] = True
            self.count["guesses"] += 1
            self.count.update(p["how"])
            results = p["guess"][1:]
            self.say("ahead: the engine reads %d result%s ahead, %d characters (%s)" % (len(results), "" if len(results) == 1 else "s", sum(len(text_of(m) or "") for m in results),
                                                                                  ", ".join(sorted(set(p["how"])))))

    def waited(self, verdict, seconds):
        with self.lock:
            self.waits[verdict].append(seconds)
            if verdict != "none":
                self.say("ahead: the guess was %s, the first word came after %.1f s" % (verdict, seconds))

    def state(self):
        with self.lock:
            return {"tool turns": self.count["tool turns"], "guesses": self.count["guesses"], "right": self.count["right"], "wrong": self.count["wrong"],
                    "again": self.count["again"], "files": self.count["files"], "ended early": self.count["ended early"], "pause": self.rest,
                    "program sends replies back as expected": self.echo is not None,
                    "seconds to the first word (median)": {k: round(statistics.median(v), 2) if v else None for k, v in self.waits.items()}}

    def summary(self):
        s = self.state()
        w = s["seconds to the first word (median)"]
        times = ", ".join("%s %.1f s" % (k if k != "none" else "without a guess", v) for k, v in w.items() if v is not None)
        return "ahead: %d tool turns, %d guesses: %d right, %d wrong%s" % (s["tool turns"], s["guesses"], s["right"], s["wrong"], ". First word after a tool: " + times if times else "")


class Dechunk:
    """the bytes inside a chunked body, piece by piece"""

    def __init__(self):
        self.buf, self.left, self.at = b"", 0, "size"

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            if self.at == "size":
                i = self.buf.find(b"\r\n")
                if i < 0:
                    break
                self.left, self.buf = int(self.buf[:i].split(b";")[0].strip() or b"0", 16), self.buf[i + 2:]
                self.at = "data" if self.left else "end"
            elif self.at == "data":
                if not self.buf:
                    break
                out.append(self.buf[:self.left])
                self.buf, self.left = self.buf[len(out[-1]):], self.left - len(out[-1])
                if not self.left:
                    self.at = "crlf"
            elif self.at == "crlf":
                if len(self.buf) < 2:
                    break
                self.buf, self.at = self.buf[2:], "size"
            else:
                break
        return b"".join(out)


class Reply:
    """the model's reply, gathered from the bytes that go back to the program (a stream of events or one JSON)"""

    def __init__(self, head):
        low = head.lower()
        self.chunks = Dechunk() if re.search(rb"\r\ntransfer-encoding:[^\r]*chunked", low) else None
        self.stream = b"text/event-stream" in low
        self.ok = head.split(b" ", 2)[1:2] == [b"200"]
        length = re.search(rb"\r\ncontent-length:\s*(\d+)", low)
        self.length = int(length[1]) if length else None
        self.buf, self.first = b"", None
        self.content, self.reasoning, self.calls, self.finish = [], [], {}, None

    def feed(self, data):
        if self.chunks:
            data = self.chunks.feed(data)
        self.buf += data
        if not self.stream or not self.ok:
            return
        *events, self.buf = self.buf.replace(b"\r\n", b"\n").split(b"\n\n")
        for e in events:
            for line in e.split(b"\n"):
                if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                    self.event(json.loads(line[5:]))

    def event(self, v):
        for choice in v.get("choices") or []:
            d = choice.get("delta") or {}
            if (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")) and self.first is None:
                self.first = time.monotonic()
            self.content.append(d.get("content") or "")
            self.reasoning.append(d.get("reasoning_content") or "")
            for c in d.get("tool_calls") or []:
                call = self.calls.setdefault(c.get("index", 0), {"id": None, "name": "", "arguments": ""})
                f = c.get("function") or {}
                call["id"] = c.get("id") or call["id"]
                call["name"] += f.get("name") or ""
                call["arguments"] += f.get("arguments") or ""
            self.finish = choice.get("finish_reason") or self.finish

    def whole(self):
        """whether the model's reply is all there, before the program can know that it is"""
        return bool(self.finish) if self.stream else self.length is not None and len(self.buf) >= self.length

    def fields(self):
        """content, thinking and tool calls of a reply that ended as it should; None for anything else"""
        if not self.ok:
            return None
        if not self.stream:
            m = (json.loads(self.buf).get("choices") or [{}])[0]
            self.finish, m = m.get("finish_reason"), m.get("message") or {}
            self.first = self.first or time.monotonic()
            calls = [{"id": c.get("id"), "name": (c.get("function") or {}).get("name"), "arguments": (c.get("function") or {}).get("arguments")} for c in m.get("tool_calls") or []]
            got = {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "", "calls": calls}
        else:
            got = {"content": "".join(self.content), "reasoning": "".join(self.reasoning), "calls": [self.calls[i] for i in sorted(self.calls)]}
        whole = self.finish == "tool_calls" and all(c["id"] and c["name"] and isinstance(c["arguments"], str) for c in got["calls"])
        return got if whole else None


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine, ahead):
        super().__init__(address, Handler)
        self.engine, self.ahead = engine, ahead
        self.lock, self.busy, self.reading = threading.Lock(), 0, None

    def begin(self):
        """a request of a program: the engine is no longer free, so reading ahead ends"""
        with self.lock:
            self.busy += 1
            s, self.reading = self.reading, None
        if s:
            self.ahead.count["ended early"] += 1
            for close in (lambda: s.shutdown(socket.SHUT_RDWR), s.close):
                try:
                    close()
                except OSError:
                    pass

    def end(self, read=None):
        with self.lock:
            self.busy -= 1
            free = self.busy == 0
        if read and free:
            threading.Thread(target=self.read_ahead, args=read, daemon=True).start()

    def read_ahead(self, path, headers, body, chat):
        data = json.dumps(body).encode()
        head = "POST %s HTTP/1.1\r\n%sHost: %s:%d\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % (path, headers, *self.engine, len(data))
        try:
            s = socket.create_connection(self.engine, timeout=10)
        except OSError:
            return
        with self.lock:
            if self.busy or self.reading:
                s.close()
                return
            self.reading = s
        self.ahead.sent(chat)
        try:
            s.settimeout(None)
            s.sendall(head.encode("latin-1") + data)
            while s.recv(65536):
                pass
        except OSError:
            pass
        with self.lock:
            if self.reading is s:
                self.reading = None
        try:
            s.close()
        except OSError:
            pass


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def body(self):
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            d, out = Dechunk(), b""
            while d.at != "end":
                line = self.rfile.readline()
                if not line:
                    break
                out += d.feed(line)
            return out
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def handle_one(self):
        srv, a = self.server, self.server.ahead
        self.close_connection = True
        # To the engine this server is a program on its own PC, which may use its owner's pages (tools, a sandbox that runs commands, saved chats).
        # So only programs of this PC get in, not a web page of another site that is open in a browser here, and only the API goes on
        n = self.headers.get("Content-Length", "0")
        for code, why in ((403, None if users.this_pc(self.headers) else users.FOREIGN),
                          (404, None if self.path == "/ahead" or users.passes(self.path) else "only the API goes through here (/v1/..., /health, /props)"),
                          (413, None if n.isdigit() and int(n) <= users.MAX_BODY else "a Content-Length of at most %d bytes is needed" % users.MAX_BODY)):
            if why:
                data = json.dumps({"error": {"message": why, "type": "invalid_request_error"}}).encode()
                self.wfile.write(b"HTTP/1.1 %d Refused\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % (code, len(data)) + data)
                return
        if self.command == "GET" and self.path == "/ahead":
            data = json.dumps(a.state(), indent=1).encode()
            self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(data) + data)
            return
        data = self.body()
        srv.begin()
        read = []
        try:
            chat, verdict = None, "none"
            if self.command == "POST" and urllib.parse.urlsplit(self.path).path.rstrip("/").endswith("/chat/completions"):
                try:
                    chat = json.loads(data)
                    verdict = a.arrive(chat)
                except (ValueError, AttributeError, TypeError, KeyError):
                    chat = None
            kept = "".join("%s: %s\r\n" % (k, v) for k, v in list(self.headers.items()) + list(users.forwarded(self.client_address[0]).items()) if k.lower() not in HOP)
            started, read = time.monotonic(), []

            def replied(reply):
                """the model's reply is whole: note it before the program has its last piece, so that its next request finds the note"""
                try:
                    fields = reply.fields()
                    if chat["messages"] and chat["messages"][-1].get("role") == "tool" and reply.first:
                        a.waited(verdict, reply.first - started)
                    guess = a.reply(chat, fields)
                    if guess:
                        ask = {k: v for k, v in chat.items() if k not in ("stream_options", "max_completion_tokens")}
                        ask.update(messages=chat["messages"] + guess, max_tokens=1, stream=False)
                        read.append((self.path, kept, ask, chat))
                except (ValueError, AttributeError, TypeError, KeyError, IndexError) as e:
                    a.say("ahead: a reply was not understood (%s); it went through all the same" % type(e).__name__)

            self.relay(("%s %s HTTP/1.1\r\n%sHost: %s:%d\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % (self.command, self.path, kept, *srv.engine, len(data))).encode("latin-1") + data,
                       replied if chat and isinstance(chat.get("messages"), list) else None)
        finally:
            srv.end(read[0] if read else None)

    do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_HEAD = do_PATCH = handle_one

    def relay(self, request, replied):
        """sends the request to the engine and its answer back as it comes; if the program hangs up, so does this (the engine then stops reading
        for it). `replied` is called once with the model's reply when it is whole, before its last piece goes to the program"""
        client = self.connection
        try:
            up = socket.create_connection(self.server.engine, timeout=10)
        except OSError:
            self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            return
        reply, head, watch = None, b"", [up, client]
        try:
            up.settimeout(None)
            up.sendall(request)
            while True:
                ready, _, _ = select.select(watch, [], [])
                if client in ready:
                    if client.recv(1, socket.MSG_PEEK) == b"":
                        return  # the program has gone
                    watch = [up]  # it sent more; that waits
                if up not in ready:
                    continue
                data = up.recv(65536)
                if not data:
                    break
                if reply is None:
                    head += data
                    if b"\r\n\r\n" not in head:
                        continue
                    top, data = head.split(b"\r\n\r\n", 1)
                    lines = [x for x in top.split(b"\r\n") if x.split(b":")[0].strip().lower() not in (b"connection", b"keep-alive")]
                    client.sendall(b"\r\n".join(lines) + b"\r\nConnection: close\r\n\r\n")
                    reply = Reply(top)
                if data:
                    try:
                        reply.feed(data)
                        if replied and reply.whole():
                            note, replied = replied, None
                            note(reply)
                    except (ValueError, AttributeError, TypeError, KeyError):
                        reply.ok = False  # an answer this does not understand goes through all the same
                    client.sendall(data)
            if replied and reply:
                replied(reply)
        except OSError:
            pass
        finally:
            up.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=ports.AHEAD)
    ap.add_argument("--engine", default="http://%s:%d" % ((os.environ.get("Q4_HOST") or "127.0.0.1").replace("0.0.0.0", "127.0.0.1"), ports.ENGINE))
    ap.add_argument("--files", action="append", default=[], metavar="FOLDER")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    url = urllib.parse.urlsplit(a.engine if "//" in a.engine else "http://" + a.engine)
    if url.scheme != "http" or not url.hostname:
        sys.exit("error: --engine is http://HOST:PORT")
    for f in a.files:
        if not os.path.isdir(f):
            sys.exit("error: --files %s is not a folder" % f)
    ahead = Ahead(a.files, (lambda line: None) if a.quiet else (lambda line: print(line, flush=True)))
    srv = Server(("127.0.0.1", a.port), (url.hostname, url.port or 80), ahead)
    print("ahead: http://%s:%d/v1 reads ahead for the engine at %s:%d%s. Its counts: GET /ahead" % ("127.0.0.1", a.port, url.hostname, url.port or 80,
          "; files only from " + ", ".join(ahead.folders) if a.files else "; no files, only tools that answer the same twice (--files FOLDER: files too)"), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    print(ahead.summary())


if __name__ == "__main__":
    main()

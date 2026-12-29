#!/usr/bin/env python3
"""bin/bun-engine diet [--on [USER@]PC[:DIR]] [--url http://127.0.0.1:8000/v1] [--budget 16384] [--share 25] [--port 8088]
a server between a program and its model: the model gets the parts of a long chat that fit the question, not all of it

The program talks to http://127.0.0.1:8088/v1 as it would to the model. As long as a chat fits the budget it goes through unchanged. After that the
model gets: the system prompt and the tools; passages of the older chat, found by the small embedding model ("download embed"); the last user message;
the latest messages word for word. The program keeps its whole chat and notices nothing.

  --budget N    tokens of the chat that the model gets at most, system prompt and tools not counted (16384). The newest message always goes whole
  --share PCT   this part of the budget always holds found passages once a chat was shortened (25)
  --url URL     the model's address, as seen from this PC (http://127.0.0.1:8000/v1, the pool; one server: port 8080)
  --on PC       embedding model and database are on that PC, through SSH: --on me@laptop. "ssh me@laptop true" has to work without a question. The program
                still uses the address on this PC
  --db FILE     the database (runs/diet/memory.sqlite where the embedding model runs): vectors and checksums, no text
  --no-embed    find passages by their words only, without the embedding model
  --no-ahead    prepare nothing ahead (below)
  Q4_HOST=ADDRESS opens it to the network, then with a key (bin/bun-engine users add NAME)

What is shortened stays the same from one request to the next, and new messages are only added behind it: so the engine reads just the new ones. When the
budget is full it is put together anew, and read once from the system prompt on. That happens ahead: from three quarters of the budget on the next
version is put together after an answer and given to the model to read, while you read the answer; your next message then finds it read. A message that
comes earlier goes on with the old version, and stops the reading if the model takes one chat at a time ("cluster --users 1" cannot stop: --no-ahead). The model does not see what was left out; the text in front of the
passages says so.  Only /v1/chat/completions is shortened; everything else goes through.
"""
import argparse
import array
import collections
import hashlib
import hmac
import http.client
import json
import math
import os
import re
import shlex
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/scripts")
import users  # noqa: E402  keys, hung-up clients
import ports  # noqa: E402  every standard port, in one place

EMBED = shlex.split(os.environ.get("DIET_EMBED", "")) or [ROOT + "/bin/bun-engine", "embed"]  # the tests replace it
PIECE = 1200  # characters of a passage, about 300 tokens
KEPT = 200000  # vectors in the database, the longest unused ones go: about 400 MB
CHATS = 200  # shortened chats remembered
AHEAD = 0.75  # share of the budget from which on the next version is prepared
PATIENCE = 1.0  # seconds that a request waits for the vector of its question; then passages are found by their words
INSTRUCT = "Instruct: Given the latest messages of a chat, retrieve earlier passages of it that help to answer them\nQuery: "
NOTE = ("[This chat was shortened: %d earlier messages are left out. Below are passages from them that a search found, oldest first; they may be incomplete. "
        "If something you need is missing, say so or look it up again instead of guessing.]\n")
WORD = re.compile(r"\w{3,}")


def die(text):
    raise SystemExit("diet: " + text)


# ---- messages

def text_of(message):
    """what a message says, with its tool calls; pictures as a word"""
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(p.get("text") or "" if p.get("type") == "text" else "[%s]" % p.get("type") for p in content if isinstance(p, dict))
    out = [content] if isinstance(content, str) and content else []
    for call in message.get("tool_calls") or []:
        f = call.get("function") or {}
        out.append("%s(%s)" % (f.get("name"), f.get("arguments")))
    return "\n".join(out)


def with_text(message, front):
    """the message with FRONT before its text"""
    content = message.get("content")
    if isinstance(content, list):
        return dict(message, content=[{"type": "text", "text": front}] + content)
    return dict(message, content=front + "\n\n" + (content or ""))


def chain(messages):
    """a checksum for every beginning of the chat. Thinking does not count: programs leave it out later"""
    out, h = [], hashlib.sha256()
    for m in messages:
        h.update(json.dumps([m.get("role"), m.get("content"), m.get("tool_calls"), m.get("tool_call_id")], sort_keys=True, ensure_ascii=False).encode())
        out.append(h.hexdigest())
    return out


Piece = collections.namedtuple("Piece", "key at role text")


def pieces_of(messages, start):
    """the passages of messages[start:]; whole lines where they are not too long"""
    out = []
    for at, m in enumerate(messages[start:], start):
        part = ""
        for line in text_of(m).splitlines(True) + [None]:
            if part and (line is None or len(part) + len(line) > PIECE):
                if part.strip():
                    out.append(Piece(hashlib.sha256(part.strip().encode()).digest()[:16], at, m.get("role") or "", part.strip()))
                part = ""
            while line and len(line) > PIECE:
                out.append(Piece(hashlib.sha256(line[:PIECE].encode()).digest()[:16], at, m.get("role") or "", line[:PIECE]))
                line = line[PIECE:]
            part += line or ""
    return out


# ---- the memory: a vector for every passage

class Memory:
    """vectors by checksum in a database, made by the embedding server in the background. url None: none are made"""

    def __init__(self, path, url):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS vector (key BLOB PRIMARY KEY, half BLOB NOT NULL, used INTEGER NOT NULL)")
        self.db.commit()
        os.chmod(path, 0o600)
        self.url, self.lock, self.more, self.waiting = url, threading.Lock(), threading.Condition(), collections.OrderedDict()
        if url:
            threading.Thread(target=self.work, daemon=True).start()

    def embed(self, texts, timeout=300):
        """unit vectors of the texts"""
        request = urllib.request.Request(self.url, json.dumps({"input": texts}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as r:
            data = sorted(json.load(r)["data"], key=lambda x: x.get("index", 0))
        out = []
        for d in data:
            v = array.array("f", d["embedding"])
            size = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append(array.array("f", (x / size for x in v)))
        if len(out) != len(texts):
            raise ValueError("%d vectors for %d texts" % (len(out), len(texts)))
        return out

    def known(self, keys):
        """{key: vector} of those that are there"""
        out, keys = {}, list(dict.fromkeys(keys))
        with self.lock:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                marks = ",".join("?" * len(part))
                for key, half in self.db.execute("SELECT key, half FROM vector WHERE key IN (%s)" % marks, part):
                    out[bytes(key)] = memoryview(half)
                self.db.execute("UPDATE vector SET used = ? WHERE key IN (%s)" % marks, [int(time.time())] + part)
            self.db.commit()
        return {k: struct.unpack("<%de" % (len(h) // 2), h) for k, h in out.items()}

    def want(self, pieces):
        """these get a vector when there is time"""
        if not self.url:
            return
        with self.lock:
            have = set()
            keys = list({p.key for p in pieces})
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                have |= {bytes(k) for k, in self.db.execute("SELECT key FROM vector WHERE key IN (%s)" % ",".join("?" * len(part)), part)}
        with self.more:
            for p in pieces:
                if p.key not in have:
                    self.waiting.setdefault(p.key, p.text)
            self.more.notify()

    def work(self):
        while True:
            with self.more:
                while not self.waiting:
                    self.more.wait()
                batch = [self.waiting.popitem(last=False) for _ in range(min(8, len(self.waiting)))]
            try:
                vectors = self.embed([t for _, t in batch])
            except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
                print("diet    : the embedding model does not answer (%s); again in 10 s" % e, flush=True)
                with self.more:
                    for key, text in batch:
                        self.waiting.setdefault(key, text)
                time.sleep(10)
                continue
            with self.lock:
                now = int(time.time())
                self.db.executemany("INSERT OR REPLACE INTO vector VALUES (?, ?, ?)", [(k, struct.pack("<%de" % len(v), *v), now) for (k, _), v in zip(batch, vectors)])
                self.db.execute("DELETE FROM vector WHERE key IN (SELECT key FROM vector ORDER BY used DESC LIMIT -1 OFFSET ?)", (KEPT,))
                self.db.commit()


def rank(pieces, questions, memory, patience=PATIENCE):
    """the passages, best first: near to one of the questions as a vector, and with its rare words (names, paths, numbers). A passage that has no vector
    yet counts by its words alone"""
    vectors, asked = memory.known([p.key for p in pieces]), []
    if vectors and questions:
        try:
            asked = memory.embed([INSTRUCT + q for q in questions], timeout=patience)
        except (OSError, ValueError, KeyError, http.client.HTTPException):
            pass
    words = [set(WORD.findall(p.text.lower())) for p in pieces]
    often = collections.Counter(w for ws in words for w in ws)
    rare = {w: math.log(1 + len(pieces) / often[w]) for q in questions for w in set(WORD.findall(q.lower())) if w in often}
    full = sum(rare.values()) or 1.0
    scored = []
    for i, p in enumerate(pieces):
        near = max((sum(map(float.__mul__, map(float, v), vectors[p.key])) for v in asked if p.key in vectors and len(v) == len(vectors[p.key])), default=0.0)
        scored.append((near + 0.4 * sum(rare.get(w, 0.0) for w in words[i]) / full, i))
    return [(pieces[i], s) for s, i in sorted(scored, reverse=True)]


# ---- what the model gets

class Diet:
    """budget, share: tokens. A layout says how a chat was shortened: {"cut": first message that goes word for word, "front": passages before it,
    "added": {index of a later user message: passages}}; it is found again by the checksum of the chat's beginning"""

    def __init__(self, memory, budget, share):
        self.memory, self.budget, self.share = memory, budget, budget * share // 100
        self.layouts, self.lock, self.ratio = collections.OrderedDict(), threading.Lock(), 3.5  # characters per token, learned from the answers
        self.ready = collections.OrderedDict()  # {checksum of the chat's beginning: the next layout, which the model has read}

    def cost(self, text):
        return len(text) / self.ratio + 8

    def learn(self, characters, tokens):
        if characters > 2000 and tokens > 200:
            self.ratio = min(6.0, max(1.5, 0.8 * self.ratio + 0.2 * characters / tokens))

    def pick(self, pieces, questions, room, least=-1.0, patience=PATIENCE):
        """the best passages that fit into ROOM tokens, oldest first; of two equal ones the later"""
        last = {p.key: p for p in pieces}
        out = []
        for p, score in rank(list(last.values()), questions, self.memory, patience):
            if score < least:
                break
            if self.cost(p.text) + 6 <= room:
                out.append(p)
                room -= self.cost(p.text) + 6
        order = {p: i for i, p in enumerate(pieces)}
        return sorted(out, key=order.get)

    @staticmethod
    def show(pieces, note=""):
        return note + "\n".join("--- message %d, %s:\n%s" % (p.at + 1, p.role, p.text) for p in pieces) + "\n--- end of the passages"

    @staticmethod
    def lead(messages):
        """how many messages are the system prompt"""
        return next((i for i, m in enumerate(messages) if m.get("role") != "system"), len(messages))

    @staticmethod
    def questions(messages, texts, asks):
        """what passages are looked for"""
        out = [texts[i][-2000:] for i in asks[-1:]]
        said = next((t for m, t in zip(reversed(messages), reversed(texts)) if m.get("role") == "assistant" and t.strip()), "")
        if said and (not asks or messages[-1].get("role") != "user"):  # in the middle of its work: what it does now counts too
            out.append(said[-1500:])
        return out

    def store(self, where, mark, layout):
        with self.lock:
            where[mark] = layout
            where.move_to_end(mark)
            while len(where) > CHATS:
                where.popitem(last=False)

    def prepare(self, messages):
        """after an answer to MESSAGES: (mark, the next layout, the messages it makes), or None while there is room or if it is there already"""
        lead, texts, marks = self.lead(messages), [text_of(m) for m in messages], chain(messages)
        if lead == len(messages):
            return None
        with self.lock:
            layout = next((self.layouts[h] for h in reversed(marks) if h in self.layouts), None)
            if marks[-1] in self.ready:
                return None
        size = self.size(messages, texts, lead, layout) if layout else sum(map(self.cost, texts[lead:]))
        if size < AHEAD * self.budget:
            return None
        asks = [i for i, m in enumerate(messages) if m.get("role") == "user" and texts[i].strip()]
        new = self.cut(messages, texts, lead, self.questions(messages, texts, asks), asks, patience=30)
        if not new or self.size(messages, texts, lead, new) > 0.9 * size:  # one message fills it: nothing would be won
            return None
        return marks[-1], new, self.build(messages, lead, new)

    def shorten(self, messages):
        """(messages for the model, what was done)"""
        lead = self.lead(messages)
        texts = [text_of(m) for m in messages]
        whole = sum(map(self.cost, texts[lead:]))
        marks = chain(messages)
        with self.lock:
            layout = ahead = None
            for h in reversed(marks):  # the version that was prepared last, unless one was put together after it
                if h in self.layouts or h in self.ready:
                    ahead = h in self.ready
                    layout = self.ready[h] if ahead else self.layouts[h]
                    break
            if not ahead:
                late = next((self.ready[h] for h in reversed(marks) if h in self.ready), None)
                if late and (not layout or late["cut"] > layout["cut"]):
                    layout, ahead = late, True
        if not layout and whole <= self.budget or lead == len(messages):
            return messages, "whole, %d tokens" % whole
        asks = [i for i, m in enumerate(messages) if m.get("role") == "user" and texts[i].strip()]
        questions = self.questions(messages, texts, asks)
        done = "prepared before" if ahead else "goes on"
        if layout:
            layout = {"cut": layout["cut"], "front": layout["front"], "added": dict(layout["added"])}
            new = len(messages) - 1
            if messages[new].get("role") == "user" and new > layout["cut"] and new not in layout["added"]:
                there = {p.key for ps in [layout["front"], *layout["added"].values()] for p in ps}
                old = [p for p in pieces_of(messages[:layout["cut"]], lead) if p.key not in there]
                layout["added"][new] = self.pick(old, [q[-600:] for q in questions], self.share / 4, least=0.55 if self.memory.url else 0.2)
        if not layout or self.size(messages, texts, lead, layout) > self.budget:
            layout, done = self.cut(messages, texts, lead, questions, asks), "put together anew"
        if not layout:
            return messages, "whole, %d tokens: the newest message alone fills the budget" % whole
        self.store(self.layouts, marks[-1], layout)
        found = len(layout["front"]) + sum(map(len, layout["added"].values()))
        return self.build(messages, lead, layout), "%d -> %d tokens, %d passages, %s" % (whole, self.size(messages, texts, lead, layout), found, done)

    def size(self, messages, texts, lead, layout):
        found = sum(self.cost(p.text) + 6 for ps in [layout["front"], *layout["added"].values()] for p in ps)
        cut = layout["cut"]
        ask = self.asked(messages, lead, cut)
        return found + sum(map(self.cost, texts[cut:])) + (self.cost(self.ask_text(messages, ask)) if ask is not None else 0)

    @staticmethod
    def asked(messages, lead, cut):
        """the user message that the kept ones answer, if it is not among them"""
        if messages[cut].get("role") == "user":
            return None
        return next((i for i in range(cut - 1, lead - 1, -1) if messages[i].get("role") == "user" and text_of(messages[i]).strip()), None)

    def ask_text(self, messages, i):
        """its text; of a very long one the beginning and the end"""
        text, most = text_of(messages[i]), int(self.budget / 4 * self.ratio)
        return text if len(text) <= most else text[:most // 2] + "\n[...]\n" + text[-(most // 2):]

    def cut(self, messages, texts, lead, questions, asks, patience=PATIENCE):
        """a new layout: the latest messages in half of what the passages leave, so that the chat can grow before the next one"""
        starts = [i for i in range(lead + 1, len(messages)) if messages[i].get("role") in ("user", "assistant")]
        if not starts:
            return None
        room, at, total = (self.budget - self.share) / 2, len(messages), 0
        for i in range(len(messages) - 1, lead, -1):
            total += self.cost(texts[i])
            if total > room and at < len(messages):
                break
            if i in starts:  # never between a tool call and its result
                at = i
        if at == len(messages):
            at = starts[-1]
        ask = self.asked(messages, lead, at)
        old = [p for p in pieces_of(messages[:at], lead) if p.at != ask]
        layout = {"cut": at, "front": [], "added": {}}
        layout["front"] = self.pick(old, questions, self.share, patience=patience)
        return layout

    def build(self, messages, lead, layout):
        cut, note = layout["cut"], NOTE % (layout["cut"] - lead)
        front, ask = self.show(layout["front"], note), self.asked(messages, lead, cut)
        rest = [with_text(m, self.show(layout["added"][i], "[More passages from the part that was left out:]\n")) if layout["added"].get(i) else m
                for i, m in enumerate(messages[cut:], cut)]
        if messages[cut].get("role") == "user":
            rest[0] = with_text(rest[0], front)
        else:
            text = "\n\n[The message that the work below answers:]\n" + self.ask_text(messages, ask) if ask is not None else ""
            rest.insert(0, {"role": "user", "content": front + text})
        return messages[:lead] + rest


# ---- the server

def server(address, port, url, diet, open_door, ahead=True):
    to = urllib.parse.urlsplit(url)
    if to.scheme not in ("http", "https") or not to.hostname:
        die("--url looks like http://127.0.0.1:8000/v1")
    base = to.path.rstrip("/").removesuffix("/v1")
    connect = lambda: (http.client.HTTPSConnection if to.scheme == "https" else http.client.HTTPConnection)(to.hostname, to.port, timeout=3600)
    reading, one_at_a_time = {}, threading.Lock()  # "up": the connection over which the model reads a version ahead, "many": it takes several chats at once

    def asks_now():
        """somebody wants an answer: a model that takes one chat at a time stops to read ahead. What it has read stays with it"""
        up = reading.get("up")
        if up and not reading.get("many"):
            reading["stopped"] = True
            try:
                up.sock.shutdown(socket.SHUT_RDWR)
            except (OSError, AttributeError):
                pass

    def read_ahead(path, headers, body, messages):
        """after an answer: the next version of the chat, before it is needed"""
        if not ahead or not one_at_a_time.acquire(blocking=False):
            return
        up = None
        try:
            plan = diet.prepare(messages)
            if not plan or reading.get("asking"):
                return
            mark, layout, less = plan
            if "many" not in reading:
                up = connect()
                up.request("GET", base + "/props", None, {k: v for k, v in headers.items() if k.lower() in ("authorization", "x-api-key")})
                r = up.getresponse()
                data = r.read()
                reading["many"] = r.status == 200 and (json.loads(data).get("total_slots") or 1) > 1
                up.close()
            t0, reading["stopped"] = time.monotonic(), False
            up = connect()
            up.connect()
            reading["up"] = up
            if reading.get("asking") and not reading["many"]:
                return
            for k in ("max_completion_tokens", "stream_options", "n"):
                body.pop(k, None)
            up.request("POST", base + path, json.dumps(dict(body, messages=less, max_tokens=1, stream=False)).encode(), headers)
            r = up.getresponse()
            r.read()
            if r.status == 200 and not reading["stopped"]:
                diet.store(diet.ready, mark, layout)
                print("diet    : the next version of this chat is ready, read ahead in %.0f s" % (time.monotonic() - t0), flush=True)
        except (OSError, http.client.HTTPException, ValueError, AttributeError):
            pass  # stopped, or the model is gone: the next version is put together when it is needed
        finally:
            reading.pop("up", None)
            if up:
                up.close()
            one_at_a_time.release()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # the answer ends with the connection, so a stream needs no chunk framing
        timeout = 600

        def setup(self):
            users.watch_peer(self.request)
            super().setup()

        def log_message(self, *a):
            pass

        def refuse(self, code, text):
            data = json.dumps({"error": {"message": text, "type": "invalid_request_error" if code < 500 else "server_error"}}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            given = self.headers.get("x-api-key") or (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
            return open_door or any(hmac.compare_digest(given.encode(), k.encode()) for k in users.load_keys())

        def shut(self):
            """True, and the refusal sent, for what this server does not pass on: a web page of another site while no key is asked for, and
            everything of the engine but its API (to the engine we look like its owner at the PC itself)"""
            if open_door and not users.this_pc(self.headers):
                self.refuse(403, users.FOREIGN)
            elif not users.passes(self.path):
                self.refuse(404, "only the API goes through here (/v1/..., /health, /props); the engine's own pages are at its own address")
            else:
                return False
            return True

        def do_GET(self):
            if self.shut():
                return
            if self.path == "/health":
                data = json.dumps({"status": "ok", "diet": {"budget": diet.budget, "waiting": len(diet.memory.waiting)}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                return self.wfile.write(data)
            if not self.allowed():
                return self.refuse(401, "unknown key")
            self.relay("GET", None)

        def do_POST(self):
            if self.shut():
                return
            if not self.allowed():
                return self.refuse(401, "unknown key")
            n = self.headers.get("Content-Length", "")
            if not n.isdigit() or int(n) > users.MAX_BODY:
                return self.refuse(413, "a Content-Length of at most %d bytes is needed" % users.MAX_BODY)
            data, sent, messages, counted = self.rfile.read(int(n)), 0, None, False
            if self.path.split("?")[0].endswith("/chat/completions"):
                try:
                    body = json.loads(data)
                    messages = body["messages"]
                    t0 = time.monotonic()
                    with diet.lock:
                        reading["asking"] = reading.get("asking", 0) + 1
                    counted = True
                    asks_now()
                    less, what = diet.shorten(messages)
                    if less is not messages:
                        data = json.dumps(dict(body, messages=less)).encode()
                    sent = sum(len(text_of(m)) for m in less) + len(json.dumps(body.get("tools") or ""))
                    print("diet    : %d messages, %s (%.1f s)" % (len(messages), what, time.monotonic() - t0), flush=True)
                except (ValueError, KeyError, TypeError, AttributeError):  # not a chat: the model's server says what is wrong
                    messages = None
            try:
                self.relay("POST", data, sent)
            finally:
                if counted:
                    with diet.lock:
                        reading["asking"] -= 1
            if messages:  # while the model has nothing to do and the user reads
                diet.memory.want(pieces_of(messages, diet.lead(messages)))
                self.close_now()
                read_ahead(self.path, self.passed_on(), body, messages)

        def close_now(self):
            """the client has its answer; what follows is not its business"""
            try:
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass

        def passed_on(self):
            return {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "accept", "authorization", "x-api-key", "anthropic-version", "anthropic-beta")} \
                | users.forwarded(self.client_address[0])

        def relay(self, method, data, sent=0):
            up = connect()
            started, tail = False, b""
            try:
                up.request(method, base + self.path, data, self.passed_on())
                r = users.answer_for(self.connection, up)
                if not r:
                    return  # the program hung up; closing our side stops the engine
                self.send_response(r.status)
                self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
                self.end_headers()
                started = True
                while chunk := r.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    tail = (tail + chunk)[-4096:]
                used = re.findall(rb'"prompt_tokens"\s*:\s*(\d+)', tail)
                if sent and used and r.status == 200:
                    diet.learn(sent, int(used[-1]))
            except (OSError, http.client.HTTPException) as e:
                if not started:
                    self.refuse(502, "no answer from the model at %s (%s)" % (url, e))
            finally:
                up.close()

    class Server(ThreadingHTTPServer):
        daemon_threads = True

    return Server((address, port), Handler)


def embedding(port):
    """the process of an embedding server of our own, or None if one answers there already"""
    try:
        urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2).close()
        return None
    except (OSError, http.client.HTTPException):
        pass
    p = subprocess.Popen(EMBED + ["--port", str(port)], start_new_session=True)
    try:
        for _ in range(240):
            if p.poll() is not None:
                die("the embedding model did not start (above). Once: bin/bun-engine download embed, and bin/bun-engine build. Or --no-embed")
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2).close()
                return p
            except (OSError, http.client.HTTPException):
                time.sleep(0.5)
        die("the embedding model is not ready after two minutes")
    except BaseException:  # also "stop" while it loads
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
        raise


def elsewhere(a):
    """the command that runs all this on the other PC: its port comes here, the model's address goes there"""
    host, _, folder = a.on.partition(":")
    to = urllib.parse.urlsplit(a.url)
    if not host or host.startswith("-"):
        die("a PC looks like me@laptop or me@laptop:DIR")
    if to.scheme != "http" or not to.hostname:
        die("--on needs an --url like http://127.0.0.1:8000/v1")
    there = a.port + 10000  # the model's address, as seen from there
    words = ["bin/bun-engine", "diet", "--url", "http://127.0.0.1:%d%s" % (there, to.path), "--port", str(a.port), "--budget", str(a.budget), "--share", str(a.share),
             "--embed-port", str(a.embed_port)] + (["--db", a.db] if a.db else []) + (["--no-embed"] if a.no_embed else []) + (["--no-ahead"] if a.no_ahead else [])
    line = " ".join(map(shlex.quote, words))
    script = "cd %s && if [ -e /etc/NIXOS ] && [ -z \"$IN_NIX_SHELL\" ]; then exec nix-shell --run %s; else exec %s; fi" % (shlex.quote(folder or "bun-engine"), shlex.quote("exec " + line), line)
    listen = os.environ.get("Q4_HOST") or "127.0.0.1"
    if listen not in ("127.0.0.1", "localhost", "::1"):
        die("--on listens on this PC only; without --on, Q4_HOST opens it to the network with a key")
    return ["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
            "-L", "127.0.0.1:%d:127.0.0.1:%d" % (a.port, a.port), "-R", "127.0.0.1:%d:%s:%d" % (there, to.hostname, to.port or 80), host, script]


def main(argv):
    ap = argparse.ArgumentParser(prog="bun-engine diet", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--on")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--share", type=int, default=25)
    ap.add_argument("--port", type=int, default=ports.DIET)
    ap.add_argument("--db")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--no-ahead", action="store_true")
    ap.add_argument("--embed-port", type=int, default=ports.EMBED)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.budget < 2048 or not 0 <= a.share <= 75:
        die("--budget from 2048 on, --share 0 to 75")
    if a.on:
        cmd = elsewhere(a)
        print("there   : " + shlex.join(cmd), flush=True)
        return 0 if a.dry_run else subprocess.call(cmd)
    address, db = os.environ.get("Q4_HOST") or "127.0.0.1", os.path.expanduser(a.db or ROOT + "/runs/diet/memory.sqlite")
    open_door = address in ("127.0.0.1", "localhost", "::1")
    if not open_door and not users.load_keys():
        die("open to the network only with keys: bin/bun-engine users add NAME")
    print("model   : %s\nbudget  : %d tokens of a chat, %d of them for found passages\ndatabase: %s" % (a.url, a.budget, a.budget * a.share // 100, db), flush=True)
    if a.dry_run:
        return 0
    for sig in (signal.SIGTERM, signal.SIGHUP):  # "stop", and an SSH connection that ends
        signal.signal(sig, lambda *_: sys.exit(0))
    helper = None if a.no_embed else embedding(a.embed_port)
    try:
        memory = Memory(db, None if a.no_embed else "http://127.0.0.1:%d/v1/embeddings" % a.embed_port)
        s = server(address, a.port, a.url, Diet(memory, a.budget, a.share), open_door, not a.no_ahead)
        print("ready   : http://%s:%d/v1" % (address, a.port), flush=True)
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if helper and helper.poll() is None:
            os.killpg(helper.pid, signal.SIGTERM)
            helper.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

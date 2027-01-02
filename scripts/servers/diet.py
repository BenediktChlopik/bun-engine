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
  --recall      the model can ask for text that was left out: the shortened request gets one more tool, recall, and its calls are answered here, out of the
                chat that the program sent. The program sees one answer. At most 3 times in a reply, each at most an eighth of the budget (at least 1024 tokens)
  --trim [N]    tool results longer than N characters (8000, at least 1000) are made shorter before the model reads them for the first time: repeats and
                the middle go, lines with errors stay (diet_trim.py). All three APIs. With --recall every OpenAI chat request gets the tool, so that the
                model can ask for a whole result; without, the note tells it to run the tool again
  --memory      what fits a question from your earlier chats goes in front of it (diet_chats.py). The text of questions and answers is then KEPT ON THIS
                PC, NOT ENCRYPTED, in runs/diet/chats/ ("bin/bun-engine sources chats list | show | delete | forget"). Only for programs on this PC,
                off while the diet is open to the network; with keys every person has their own. Found by words only
  --tool-repair the model's tool calls are checked against the request's tools: what can be mended without guessing is mended, else the model is asked
                once more (tool_repair.py). OpenAI chat requests. Not for a request that got the tool recall
  --rerank      a small reranker on the CPU puts the best of the found passages and source pieces first (rerank.py). Once: "bin/bun-engine download
                rerank". Runs llama-server on port --rerank-port (8094) of this PC; without it the order stays as found
  --db FILE     the database (runs/diet/memory.sqlite where the embedding model runs): vectors and checksums, no text
  --no-embed    find passages by their words only, without the embedding model
  --no-ahead    prepare nothing ahead (below)
  --no-sources  without the sources of your tools ("bin/bun-engine sources"). With sources that are on, what fits a question goes in front of it,
                also in short chats, and /v1/messages and /v1/responses get it too.
                "bin/bun-engine sources inserted": how much the last request got
  --source-tokens N  at most so much of it in front of one question (1000)
  --source-least X   how near a pushed piece has to be (0.55; without --only-near there is no such threshold unless you give one)
  --only-near   what was found goes along only if it is near enough. Usual: the best hits of your databases and of --memory go along with every
                question, also in short chats, near or not (by words only, one word has to be shared). A database's own --least always holds.
                Never what stands in the chat word for word already
  --passage-least X  how near a passage of a shortened chat has to be to go along with a later question (with --only-near: 0.55, by words 0.2)
  --vector-share PCT  1 to 60: the vector area, as a part of the model's context window (asked from its /props; else --budget stands in, and it
                says so). Databases, passages and memory share it 2:2:1; parts that are not there leave theirs to the others. Databases and memory
                then have one window each on the newest question, on top of --budget; the passages' part takes the place of --share in the budget.
                --share, --source-tokens and --source-window keep their part as you set it
  --context-window N  the context window in tokens, if the model's server does not tell it
  --source-window PCT  this part of the budget (5 to 60) is reserved for your databases: one window in front of the newest question, filled anew with
                each question from what was asked and answered; --source-tokens then has no say. The engine reads the last exchange again each time
  --jepa        a small predictor guesses from the earlier questions what the next one is about and moves the found pieces by it (diet_jepa.py).
                Silent until it has learned from your chats and beats simple guesses; needs numpy
  Q4_HOST=ADDRESS opens it to the network, then with a key (bin/bun-engine users add NAME)

What is shortened stays the same from one request to the next, and new messages are only added behind it: so the engine reads just the new ones. When the
budget is full it is put together anew, and read once from the system prompt on. That happens ahead: from three quarters of the budget on the next
version is put together after an answer and given to the model to read, while you read the answer; your next message then finds it read. A message that
comes earlier goes on with the old version, and stops the reading if the model takes one chat at a time ("cluster --users 1" cannot stop: --no-ahead). The model does not see what was left out; the text in front of the
passages says so (--recall: and can ask for it).  Only /v1/chat/completions is shortened; everything else goes through (what your sources,
--trim and --memory add and leave out aside). None of --trim, --memory, --tool-repair and --rerank has run with a real model.
"""
import argparse
import array
import collections
import hashlib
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
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import users  # noqa: E402  keys, hung-up clients
import front  # noqa: E402  what the servers in front of an engine share
import ports  # noqa: E402  every standard port, in one place
import diet_area  # noqa: E402  --vector-share, and what was put in
import diet_extras  # noqa: E402  --trim, --memory, --tool-repair
import diet_recall  # noqa: E402  --recall
import diet_sources  # noqa: E402  "bun-engine sources"
import diet_trim  # noqa: E402  --trim
import embed_models  # noqa: E402  the chosen embedding model
import rerank  # noqa: E402  --rerank
from diet_sources import PIECE, own_words  # noqa: E402

EMBED = shlex.split(os.environ.get("DIET_EMBED", "")) or [ROOT + "/bin/bun-engine", "embed"]  # the tests replace it
KEPT = 200000  # vectors in the database, the longest unused ones go: about 400 MB
CHATS = 200  # shortened chats remembered
AHEAD = 0.75  # share of the budget from which on the next version is prepared
PATIENCE = 1.0  # seconds that a request waits for the vector of its question; then passages are found by their words
INSTRUCT = "Instruct: Given the latest messages of a chat, retrieve earlier passages of it that help to answer them\nQuery: "
NOTE = ("[This chat was shortened: %d earlier messages are left out. Below are passages from them that a search found, oldest first; they may be incomplete. "
        "If something you need is missing, say so or look it up again instead of guessing.]\n")
RECALL_NOTE = "[Left out are messages %d to %d. The tool recall gets their text word for word: recall(query) searches them, recall(message) reads one.]\n"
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
    return [Piece(diet_sources.key_of(part), at, m.get("role") or "", part)
            for at, m in enumerate(messages[start:], start) for part in diet_sources.split(own_words(text_of(m)))]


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
            if None in d["embedding"]:  # llama-server writes a NaN as null
                raise ValueError("the embedding model gave a broken vector (NaN): none of these is stored")
            v = array.array("f", d["embedding"])
            size = math.sqrt(sum(x * x for x in v)) or 1.0
            if not math.isfinite(size):
                raise ValueError("the embedding model gave a broken vector (NaN): none of these is stored")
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
            asked = memory.embed([embed_models.instruct(INSTRUCT) + q for q in questions], timeout=patience)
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

    def __init__(self, memory, budget, share, recall=False):
        self.memory, self.budget, self.share, self.recall = memory, budget, budget * share // 100, recall
        self.layouts, self.lock, self.ratio = collections.OrderedDict(), threading.Lock(), 3.5  # characters per token, learned from the answers
        self.ready = collections.OrderedDict()  # {checksum of the chat's beginning: the next layout, which the model has read}
        self.reranker = self.parameters = None  # rerank.Reranker; more parameters of recall (diet_trim.PARAMETER)
        self.always, self.least = False, None  # the best passages without a threshold; --passage-least

    def cost(self, text):
        return len(text) / self.ratio + 8

    def learn(self, characters, tokens):
        if characters > 2000 and tokens > 200:
            self.ratio = min(6.0, max(1.5, 0.8 * self.ratio + 0.2 * characters / tokens))

    def pick(self, pieces, questions, room, least=-1.0, patience=PATIENCE):
        """the best passages that fit into ROOM tokens, oldest first; of two equal ones the later"""
        last = {p.key: p for p in pieces}
        out = []
        found = [p for p, score in rank(list(last.values()), questions, self.memory, patience) if score >= least]
        if self.reranker:
            found = self.reranker.order(questions[0] if questions else "", found, lambda p: p.text)
        for p in found:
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
        """how many messages are the system prompt, which OpenAI also calls the developer's"""
        return next((i for i, m in enumerate(messages) if m.get("role") not in ("system", "developer")), len(messages))

    @staticmethod
    def questions(messages, texts, asks):
        """what passages are looked for"""
        out = [own_words(texts[i])[-2000:] for i in asks[-1:]]
        said = next((t for m, t in zip(reversed(messages), reversed(texts)) if m.get("role") == "assistant" and t.strip()), "")
        if said and (not asks or messages[-1].get("role") != "user"):  # in the middle of its work: what it does now counts too
            out.append(said[-1500:])
        return out

    def near_enough(self):
        """the score from which a passage is added to a later question"""
        if self.least is not None:
            return self.least
        return 1e-9 if self.always else 0.55 if self.memory.url else 0.2

    @staticmethod
    def new_pieces(pieces, messages, lead, cut):
        """without those that stand word for word in what goes to the model anyway"""
        have = "\n".join(map(text_of, messages[:lead] + messages[cut:]))
        return [p for p in pieces if p.text not in have]

    def store(self, where, mark, layout):
        with self.lock:
            where[mark] = layout
            where.move_to_end(mark)
            while len(where) > CHATS:
                where.popitem(last=False)

    def prepare(self, messages, recall=False):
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
        return marks[-1], new, self.build(messages, lead, new, recall)

    def shorten(self, messages, recall=False):
        """(messages for the model, what was done, the layout; None if the chat goes whole). recall: the request gets the tool"""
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
            return messages, "whole, %d tokens" % whole, None
        asks = [i for i, m in enumerate(messages) if m.get("role") == "user" and texts[i].strip()]
        questions = self.questions(messages, texts, asks)
        done = "prepared before" if ahead else "goes on"
        if layout:
            layout = {"cut": layout["cut"], "front": layout["front"], "added": dict(layout["added"])}
            new = len(messages) - 1
            if messages[new].get("role") == "user" and new > layout["cut"] and new not in layout["added"]:
                there = {p.key for ps in [layout["front"], *layout["added"].values()] for p in ps}
                old = [p for p in pieces_of(messages[:layout["cut"]], lead) if p.key not in there]
                old = self.new_pieces(old, messages, lead, layout["cut"])
                layout["added"][new] = self.pick(old, [q[-600:] for q in questions], self.share / 4, least=self.near_enough())
        if not layout or self.size(messages, texts, lead, layout) > self.budget:
            layout, done = self.cut(messages, texts, lead, questions, asks), "put together anew"
        if not layout:
            return messages, "whole, %d tokens: the newest message alone fills the budget" % whole, None
        self.store(self.layouts, marks[-1], layout)
        found = len(layout["front"]) + sum(map(len, layout["added"].values()))
        done = "%d -> %d tokens, %d passages, %s" % (whole, self.size(messages, texts, lead, layout), found, done)
        return self.build(messages, lead, layout, recall), done, layout

    def recalled(self, messages, layout, arguments):
        """the text for the model's recall: out of the messages of this request before the cut, and out of nothing else"""
        lead, cut = self.lead(messages), layout["cut"]
        most = max(self.budget // 8, 1024) * 3  # characters
        try:
            asked = json.loads(arguments or "{}")
            number, query = asked.get("message"), asked.get("query")
            if number is not None:
                at, part = int(number) - 1, int(asked.get("part") or 1)
                if not lead <= at < cut:
                    return "Message %d is not among the left-out ones: they are %d to %d." % (at + 1, lead + 1, cut)
                text = text_of(messages[at])
                parts = max(1, math.ceil(len(text) / most))
                part = min(max(part, 1), parts)
                return "--- message %d, %s, part %d of %d:\n%s" % (at + 1, messages[at].get("role"), part, parts, text[(part - 1) * most:part * most])
        except (ValueError, TypeError, AttributeError, OverflowError):
            query = None
        if not isinstance(query, str) or not query.strip():
            return "recall needs query (words to search for) or message (a number)."
        shown = {p.key for ps in [layout["front"], *layout["added"].values()] for p in ps}
        old = [p for p in pieces_of(messages[:cut], lead) if p.key not in shown]
        found = self.pick(old, [query[:600]], most / self.ratio, least=1e-9)
        return self.show(found) if found else "Nothing further was found. Try other words, or a message number from %d to %d." % (lead + 1, cut)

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
        old = self.new_pieces([p for p in pieces_of(messages[:at], lead) if p.at != ask], messages, lead, at)
        layout = {"cut": at, "front": [], "added": {}}
        layout["front"] = self.pick(old, questions, self.share, patience=patience)
        return layout

    def build(self, messages, lead, layout, recall=False):
        cut = layout["cut"]
        note = NOTE % (cut - lead) + (RECALL_NOTE % (lead + 1, cut) if recall else "")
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

class Model:
    """the model's server behind the diet: where it is, and the reading ahead, which stops as soon as somebody asks"""

    def __init__(self, url, diet, ahead=True, sources=None, extras=None):
        to = urllib.parse.urlsplit(url)
        if to.scheme not in ("http", "https") or not to.hostname:
            die("--url looks like http://127.0.0.1:8000/v1")
        self.url, self.to, self.diet, self.ahead, self.sources, self.extras = url, to, diet, ahead, sources, extras or diet_extras.Extras()
        self.base = to.path.rstrip("/").removesuffix("/v1")
        self.reading, self.one_at_a_time = {}, threading.Lock()  # "up": the connection over which the model reads a version ahead, "many": it takes several chats at once

    def connect(self):
        return (http.client.HTTPSConnection if self.to.scheme == "https" else http.client.HTTPConnection)(self.to.hostname, self.to.port, timeout=3600)

    def asks_now(self):
        """somebody wants an answer: a model that takes one chat at a time stops to read ahead. What it has read stays with it"""
        up = self.reading.get("up")
        if up and not self.reading.get("many"):
            self.reading["stopped"] = True
            try:
                up.sock.shutdown(socket.SHUT_RDWR)
            except (OSError, AttributeError):
                pass

    def read_ahead(self, path, headers, body, messages, recall=False):
        """after an answer: the next version of the chat, before it is needed"""
        if not self.ahead or not self.one_at_a_time.acquire(blocking=False):
            return
        up = None
        try:
            plan = self.diet.prepare(messages, recall)
            if not plan or self.reading.get("asking"):
                return
            mark, layout, less = plan
            if "many" not in self.reading:
                up = self.connect()
                up.request("GET", self.base + "/props", None, {k: v for k, v in headers.items() if k.lower() in ("authorization", "x-api-key")})
                r = up.getresponse()
                data = r.read()
                self.reading["many"] = r.status == 200 and (json.loads(data).get("total_slots") or 1) > 1
                up.close()
            t0, self.reading["stopped"] = time.monotonic(), False
            up = self.connect()
            up.connect()
            self.reading["up"] = up
            if self.reading.get("asking") and not self.reading["many"]:
                return
            for k in ("max_completion_tokens", "stream_options", "n"):
                body.pop(k, None)
            if recall:  # the tools are read with the system prompt: the next request carries this one, too
                body = diet_recall.with_tool(body, self.diet.parameters)
            up.request("POST", self.base + path, json.dumps(dict(body, messages=less, max_tokens=1, stream=False)).encode(), headers)
            r = up.getresponse()
            r.read()
            if r.status == 200 and not self.reading["stopped"]:
                self.diet.store(self.diet.ready, mark, layout)
                print("diet    : the next version of this chat is ready, read ahead in %.0f s" % (time.monotonic() - t0), flush=True)
        except (OSError, http.client.HTTPException, ValueError, AttributeError):
            pass  # stopped, or the model is gone: the next version is put together when it is needed
        finally:
            self.reading.pop("up", None)
            if up:
                up.close()
            self.one_at_a_time.release()


class Chat:
    """what one chat request leaves behind: the request before it was shortened, its messages, is it counted as asking, does it have recall"""
    body = messages = None
    counted = recall = False


class Handler(BaseHTTPRequestHandler):
    """the model's API with shortened chats. model and open_door are those of the server: server() sets them"""
    protocol_version = "HTTP/1.0"  # the answer ends with the connection, so a stream needs no chunk framing
    timeout = 600
    model, open_door = None, False
    own_keys = ()  # headers that hold a connection's key: not for the model's server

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
        return self.open_door or front.key_name(self.headers, users.load_keys()) is not None

    def for_sources(self):
        """may this request see or change your sources? Only one of this PC, and none while the diet is open to the network"""
        return bool(self.model.sources) and self.open_door and front.from_this_pc(self)

    def change_source(self):
        if not self.for_sources():
            return self.refuse(403, "sources are for programs on this PC, and off with --no-sources or while the diet is open to the network")
        n = self.headers.get("Content-Length") or ("0" if self.command == "DELETE" else "")
        if not n.isdigit() or int(n) > users.MAX_BODY:
            return self.refuse(413, "a Content-Length of at most %d bytes is needed" % users.MAX_BODY)
        code, answer = self.model.sources.request(self.command, self.path, self.headers, lambda: self.rfile.read(int(n)))
        data = json.dumps(answer).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_DELETE(self):
        if self.shut():
            return
        if not self.path.startswith("/v1/sources/"):
            return self.refuse(404, "only a source can be removed here (/v1/sources/NAME)")
        self.change_source()

    def shut(self):
        """True, and the refusal sent, for what this server does not pass on: a web page of another site while no key is asked for, and
        everything of the engine but its API (to the engine we look like its owner at the PC itself)"""
        return front.shut(self, self.open_door, api_only=True, refuse=type(self).refuse)

    def do_GET(self):
        if self.shut():
            return
        if self.path == "/health":
            data = json.dumps({"status": "ok", "diet": {"budget": self.model.diet.budget, "waiting": len(self.model.diet.memory.waiting)}}).encode()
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
        if self.path.startswith("/v1/sources/"):  # the source's own key, not a user's
            return self.change_source()
        if not self.allowed():
            return self.refuse(401, "unknown key")
        n = self.headers.get("Content-Length", "")
        if not n.isdigit() or int(n) > users.MAX_BODY:
            return self.refuse(413, "a Content-Length of at most %d bytes is needed" % users.MAX_BODY)
        data, path = self.rfile.read(int(n)), self.path.split("?")[0]
        self.own_keys = diet_extras.limited(self)
        chat, onward, again, sent = None, None, None, 0
        if path.endswith("/chat/completions"):
            chat = Chat()
            data, onward, again, sent = self.shortened(path, data, chat)
        elif path in ("/v1/messages", "/v1/responses"):
            data = self.rewritten(path, data)
        try:
            if again:
                self.converse(*again, sent)
            elif onward is not None and diet_extras.repairs(self, path, onward):
                diet_extras.repaired(self, onward, sent)
            else:
                self.relay("POST", data, sent)
        finally:
            if chat and chat.counted:
                with self.model.diet.lock:
                    self.model.reading["asking"] -= 1
        if chat and chat.messages:  # while the model has nothing to do and the user reads
            self.model.diet.memory.want(pieces_of(chat.messages, self.model.diet.lead(chat.messages)))
            self.close_now()
            self.model.read_ahead(self.path, self.passed_on(), chat.body, chat.messages, chat.recall)

    def shortened(self, path, data, chat):
        """a chat request as the model gets it: (its bytes, as an object or None, (request, answers) if recall is answered here, characters sent)"""
        again = None
        try:
            original = json.loads(data)
            given = original["messages"]
            t0 = time.monotonic()
            with self.model.diet.lock:
                self.model.reading["asking"] = self.model.reading.get("asking", 0) + 1
            chat.counted = True
            self.model.asks_now()
            chat.recall = diet_extras.offers(self, path, original)
            chat.body = diet_extras.prepared(self, path, original, chat.recall)
            chat.messages = messages = chat.body["messages"]
            less, what, layout = self.model.diet.shorten(messages, chat.recall)
            cut, shown = less is not messages, diet_extras.windows(self, messages, less)
            diet_extras.noted(self, shown, layout)
            onward = chat.body if shown is messages else dict(chat.body, messages=shown)
            if chat.recall and (cut or self.model.extras.trim):  # with --trim at once and every time: the engine keeps what it read
                onward = diet_recall.with_tool(onward, self.model.diet.parameters)
                again = onward, diet_extras.answers(self.model.diet, self.model.extras.trim, original, messages, layout)
            if shown is not given or again:
                data = json.dumps(onward).encode()
            sent = sum(len(text_of(m)) for m in shown) + len(json.dumps(onward.get("tools") or ""))
            print("diet    : %d messages, %s (%.1f s)" % (len(messages), what, time.monotonic() - t0), flush=True)
            return data, onward, again, sent
        except (ValueError, KeyError, TypeError, AttributeError):  # not a chat: the model's server says what is wrong
            chat.messages = None
            return data, None, None, 0

    def rewritten(self, path, data):
        """the body of /v1/messages or /v1/responses with what the switches add and leave out; as it came if that is nothing or it is something else"""
        try:
            body = json.loads(data)
            got = diet_extras.prepared(self, path, body)
            diet_extras.noted(self, got.get("input" if path == "/v1/responses" else "messages"))
            return data if got is body else json.dumps(got).encode()
        except diet_extras.ERRORS:
            return data

    def close_now(self):
        """the client has its answer; what follows is not its business"""
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    def passed_on(self):
        return {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "accept", "authorization", "x-api-key", "anthropic-version", "anthropic-beta") and k not in self.own_keys} \
            | front.forwarded(self.client_address[0], self.headers)

    def converse(self, body, answer, sent):
        """a shortened request whose answer may ask for left-out text (diet_recall.py)"""
        reply = diet_recall.Reply(self, self.model.connect, self.model.base + self.path, self.passed_on(), body, answer)
        try:
            used = reply.run()
            if sent and used:
                self.model.diet.learn(sent, used)
        except front.NoAnswer as e:
            self.refuse(502, "no answer from the model at %s (%s)" % (self.model.url, e))
        if reply.asked:
            print("diet    : the model asked %d times for left-out text" % reply.asked, flush=True)

    def relay(self, method, data, sent=0):
        up, tail = self.model.connect(), [b""]

        def piece(chunk):
            tail[0] = (tail[0] + chunk)[-4096:]

        try:
            status = front.pass_back(self, up, method, self.model.base + self.path, data, self.passed_on(), piece)
            used = re.findall(rb'"prompt_tokens"\s*:\s*(\d+)', tail[0])
            if sent and used and status == 200:
                self.model.diet.learn(sent, int(used[-1]))
        except front.NoAnswer as e:
            self.refuse(502, "no answer from the model at %s (%s)" % (self.model.url, e))
        finally:
            up.close()


class Server(ThreadingHTTPServer):
    daemon_threads = True


def server(address, port, url, diet, open_door, ahead=True, sources=None, extras=None):
    return Server((address, port), type("Handler", (Handler,), {"model": Model(url, diet, ahead, sources, extras), "open_door": open_door}))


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
    words = ["bin/bun-engine", "diet", "--url", "http://127.0.0.1:%d%s" % (there, to.path), "--port", str(a.port), "--budget", str(a.budget),
             "--embed-port", str(a.embed_port)] + (["--db", a.db] if a.db else []) + (["--no-embed"] if a.no_embed else []) + (["--no-ahead"] if a.no_ahead else []) \
        + (["--recall"] if a.recall else []) + (["--no-sources"] if a.no_sources else []) + (["--jepa"] if a.jepa else []) \
        + (["--trim", str(a.trim)] if a.trim else []) + (["--memory"] if a.memory else []) + (["--tool-repair"] if a.tool_repair else []) \
        + (["--rerank", "--rerank-port", str(a.rerank_port)] if a.rerank else []) \
        + (["--source-window", str(a.source_window)] if a.source_window else []) + ([] if a.source_tokens is None else ["--source-tokens", str(a.source_tokens)]) + ([] if a.source_least is None else ["--source-least", str(a.source_least)])
    for flag, value in (("--share", a.share), ("--passage-least", a.passage_least), ("--vector-share", a.vector_share or None),
                        ("--context-window", a.context_window or None)):
        words += [] if value is None else [flag, str(value)]
    words += ["--only-near"] if a.only_near else []
    line = " ".join(map(shlex.quote, words))
    script = "cd %s && if [ -e /etc/NIXOS ] && [ -z \"$IN_NIX_SHELL\" ]; then exec nix-shell --run %s; else exec %s; fi" % (shlex.quote(folder or "bun-engine"), shlex.quote("exec " + line), line)
    listen = os.environ.get("Q4_HOST") or "127.0.0.1"
    if listen not in ("127.0.0.1", "localhost", "::1"):
        die("--on listens on this PC only; without --on, Q4_HOST opens it to the network with a key")
    return ["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
            "-L", "127.0.0.1:%d:127.0.0.1:%d" % (a.port, a.port), "-R", "127.0.0.1:%d:%s:%d" % (there, to.hostname, to.port or 80), host, script]


def own_sources(a, memory, this_pc_only):
    """what "bun-engine sources" has, or None"""
    if a.no_sources or not this_pc_only:
        return None
    tokens = a.budget * a.source_window // 100 or a.source_tokens or min(diet_sources.TOKENS, a.budget // 4)
    least = a.source_least if a.source_least is not None else diet_sources.LEAST if a.only_near else None
    got = diet_sources.Sources(memory.embed if memory.url else None, tokens, least, makes=True, chain=chain, window=int(a.budget / 4 * 3.5))
    got.renew, got.whole = bool(a.source_window or a.vector_share), int(a.budget * 3.5)
    if got.embed:
        threading.Thread(target=got.work, daemon=True).start()
    if on := got.on():
        print("sources : %s (bin/bun-engine sources list)" % ", ".join(sorted(on)), flush=True)
    if a.jepa:
        import diet_jepa
        got.jepa = diet_jepa.Jepa(got)
        print("jepa    : %s" % got.jepa.state, flush=True)
    return got


def main(argv):
    ap = argparse.ArgumentParser(prog="bun-engine diet", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--on")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--share", type=int)
    ap.add_argument("--vector-share", type=int, default=0)
    ap.add_argument("--context-window", type=int, default=0)
    ap.add_argument("--only-near", action="store_true")
    ap.add_argument("--passage-least", type=float)
    ap.add_argument("--port", type=int, default=ports.DIET)
    ap.add_argument("--db")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--source-window", type=int, default=0)
    ap.add_argument("--no-ahead", action="store_true")
    ap.add_argument("--recall", action="store_true")
    ap.add_argument("--trim", type=int, nargs="?", const=diet_trim.LIMIT, default=0)
    ap.add_argument("--memory", action="store_true")
    ap.add_argument("--tool-repair", action="store_true")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--rerank-port", type=int, default=ports.RERANK)
    ap.add_argument("--no-sources", action="store_true")
    ap.add_argument("--source-tokens", type=int)
    ap.add_argument("--source-least", type=float)
    ap.add_argument("--jepa", action="store_true")
    ap.add_argument("--embed-port", type=int, default=ports.EMBED)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.trim and a.trim < diet_trim.LEAST:
        die("--trim from %d characters on" % diet_trim.LEAST)
    if a.budget < 2048 or not 0 <= (a.share or 0) <= 75:
        die("--budget from 2048 on, --share 0 to 75")
    if not 0 <= a.vector_share <= 60 or (a.context_window and a.context_window < 2048):
        die("--vector-share is 1 to 60 per cent of the context window, --context-window from 2048 tokens on")
    if a.source_tokens is not None and not 200 <= a.source_tokens <= a.budget // 4:
        die("--source-tokens from 200 to a quarter of --budget")
    if a.source_window and (not 5 <= a.source_window <= 60 or a.no_sources):
        die("--source-window is 5 to 60 per cent of the budget, and needs the sources")
    if a.jepa and (a.no_sources or a.no_embed):
        die("--jepa needs the sources and the embedding model")
    if a.on:
        cmd = elsewhere(a)
        print("there   : " + shlex.join(cmd), flush=True)
        return 0 if a.dry_run else subprocess.call(cmd)
    address, db = os.environ.get("Q4_HOST") or "127.0.0.1", os.path.expanduser(a.db or ROOT + "/runs/diet/" + embed_models.memory_db())
    open_door = address in ("127.0.0.1", "localhost", "::1")
    if not open_door and not users.load_keys():
        die("open to the network only with keys: bin/bun-engine users add NAME")
    passages = a.budget * (25 if a.share is None else a.share) // 100
    print("model   : %s\nbudget  : %d tokens of a chat, %d of them for found passages\ndatabase: %s" % (a.url, a.budget, passages, db), flush=True)
    print("found   : %s" % ("only what is near enough" if a.only_near else "the best hits go along with every question"), flush=True)
    if a.vector_share:
        print("vectors : %d %% of the context window, %s" % (a.vector_share, "%d tokens" % a.context_window if a.context_window else "asked of the model at the first question"), flush=True)
    if a.dry_run:
        return 0
    for sig in (signal.SIGTERM, signal.SIGHUP):  # "stop", and an SSH connection that ends
        signal.signal(sig, lambda *_: sys.exit(0))
    serve(a, address, db, open_door)
    return 0


def switches(a, open_door):
    """--trim, --memory, --tool-repair as the server takes them"""
    chats = None
    if a.memory:
        import diet_chats
        chats = diet_chats.MEMORY
        print("memory  : %s" % ("questions and answers are kept on this PC, NOT ENCRYPTED, in %s (bin/bun-engine sources chats list)" % chats.store.folder
                                if diet_chats.enabled(open_door) else "off while the diet is open to the network"), flush=True)
    if chats:
        chats.always, chats.renew = not a.only_near, bool(a.vector_share)
    databases = a.budget * a.source_window // 100 or a.source_tokens or None
    area = diet_area.Area(a.vector_share, a.budget, a.share, a.context_window, databases)
    return diet_extras.Extras(a.trim, chats, a.tool_repair, int(a.budget / 4 * 3.5), area, not a.only_near)


def serve(a, address, db, open_door):
    """until "stop"; what was started for it ends with it"""
    helper = None if a.no_embed else embedding(a.embed_port)
    reranker = None
    try:
        memory = Memory(db, None if a.no_embed else "http://127.0.0.1:%d/v1/embeddings" % a.embed_port)
        sources = own_sources(a, memory, open_door)
        window = a.budget * a.source_window // 100 if sources and not a.vector_share else 0  # reserved: the chat gets the rest
        diet = Diet(memory, a.budget - window, 25 if a.share is None else a.share, a.recall)
        diet.always, diet.least = not a.only_near, a.passage_least
        if window:
            print("window  : %d tokens of the budget for your databases, filled anew with every question" % window, flush=True)
        diet.parameters = diet_trim.PARAMETER if a.trim else None
        if a.rerank:
            diet.reranker, reranker = rerank.setup(a.rerank_port)
            if sources:
                sources.reranker = diet.reranker
        s = server(address, a.port, a.url, diet, open_door, not a.no_ahead, sources, switches(a, open_door))
        print("ready   : http://%s:%d/v1" % (address, a.port), flush=True)
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        rerank.stop(reranker)
        if helper and helper.poll() is None:
            os.killpg(helper.pid, signal.SIGTERM)
            helper.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

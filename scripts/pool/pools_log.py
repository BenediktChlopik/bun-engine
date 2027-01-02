"""The pool, its log: two lines for every request (when it goes to a server and when it is done), with what was read and written and how fast, and what each
server of the pool does right now. A part of pools.py, which is the file to start and to import. No text of a chat is written or kept, only how much it was.

The tokens and speeds are those the engine names at the end of its answer ("usage", "timings"). An engine that names none gets what the clock says.
"GET /v1/cluster" at the pool's address gives all of it to "bun-engine status" and the web page, also if the pool was started somewhere else."""

import collections
import concurrent.futures
import json
import re
import socket
import sys
import threading
import time

import live

KEPT = 3000  # lines for those who ask at the address
EDGE = 16384  # bytes of an answer that are kept from its start and its end, for the engine's figures
LIVE = 0.8  # seconds an engine's word on what it does is good for
WINDOW = 10  # seconds that the speed of one chat is taken over
READOUT = 32 << 20  # bytes of an answer that are kept to sum up its J-Lens readout
ADDRESS = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b|\[[0-9a-fA-F:]{3,}\](?::\d+)?|(?<=//)[^\s/,;:]+(?::\d+)?")
WORDS = re.compile(rb'"(?:content|reasoning_content|text|thinking|delta|partial_json|arguments)"\s*:\s*"((?:[^"\\]|\\.)+)"')
NUMBERS = {"new": "prompt_n", "cache": "cache_n", "out": "predicted_n", "read_rate": "prompt_per_second", "write_rate": "predicted_per_second", "drafts": "draft_n", "taken": "draft_n_accepted",
           "prompt": "prompt_tokens", "input": "input_tokens", "cached": "cached_tokens", "cache_read": "cache_read_input_tokens", "completion": "completion_tokens", "output": "output_tokens"}
FIND = {k: re.compile(rb'"%s"\s*:\s*(-?\d+(?:\.\d+)?)' % v.encode()) for k, v in NUMBERS.items()}
FINISH = re.compile(rb'"(?:finish_reason|stop_reason)"\s*:\s*"([\w-]+)"')


def figures(data):
    """what an engine said about its answer: {"prompt", "cached", "out": tokens, "read_rate", "write_rate", "drafts", "taken", "finish"}, None for what it did not say"""
    found = {k: (float(m[-1]) if (m := r.findall(data)) else None) for k, r in FIND.items()}
    whole = lambda v: None if v is None else int(v)
    first = lambda *names: next((found[n] for n in names if found[n] is not None), None)
    cached = first("cache", "cached", "cache_read")
    if found["new"] is not None:
        prompt = found["new"] + (found["cache"] or 0)
    elif found["prompt"] is not None:
        prompt = found["prompt"]
    elif found["input"] is not None:  # the Messages API counts only what is new
        prompt = found["input"] + (found["cache_read"] or 0)
    else:
        prompt = None
    end = FINISH.findall(data)
    return {"prompt": whole(prompt), "cached": whole(cached), "out": whole(first("out", "completion", "output")), "read_rate": found["read_rate"] or None, "write_rate": found["write_rate"] or None,
            "drafts": whole(found["drafts"]), "taken": whole(found["taken"]), "finish": end[-1].decode() if end else None}


def summary(prompt=None, cached=None, out=None, read_rate=None, write_rate=None, first=None, total=None, drafts=None, taken=None, finish=None, more=()):
    """one line about an answer, the same for the pool's log and for the engines' own (cli_logs.py)"""
    n, speed, parts = lambda v: format(int(v), ","), lambda r: " at %.1f tok/s" % r if r else "", []
    if prompt is not None:
        parts.append("input %s tok%s%s" % (n(prompt), " (%s cached, %s read)" % (n(cached), n(max(prompt - cached, 0))) if cached is not None else "", speed(read_rate)))
    if out is not None:
        parts.append("output %s tok%s" % (n(out), speed(write_rate)))
    times = [t for t in ("first word %.1f s" % first if first is not None else "", "%.1f s in total" % total if total is not None else "") if t]
    parts += [", ".join(times)] if times else []
    if prompt is not None and out is not None:
        parts.append("window %s" % n(prompt + out))
    if drafts:
        parts.append("drafts %s of %s taken (%.0f %%)" % (n(taken or 0), n(drafts), 100 * (taken or 0) / drafts))
    return " | ".join(parts + [m for m in more if m] + (["finish " + finish] if finish else []))


def steps_of(data, stream):
    """the J-Lens readout in an answer, [{"token", "layers": [{"layer", "top": [{"id", "logit"}]}]}], or []"""
    if not stream:
        return json.loads(data)["choices"][0]["message"].get("jlens") or []
    for line in data.split(b"\n"):  # it comes with the last piece
        if line.startswith(b"data:") and b'"jlens"' in line:
            if got := json.loads(line[5:])["choices"][0]["delta"].get("jlens"):
                return got
    return []


def readout(data, stream):
    """one line about a J-Lens readout, in numbers only: its words would be the text of the chat, which the log does not keep. For each layer: how often its
    likeliest token was the one that the reply got, how often that one was among its likeliest, and by how much the first logit led the second"""
    try:
        steps, layers = steps_of(data, stream), {}
        for step in steps:
            for x in step["layers"]:
                ids, logits = [t["id"] for t in x["top"]], [t["logit"] for t in x["top"]]
                n = layers.setdefault(int(x["layer"]), {"tokens": 0, "first": 0, "among": 0, "top": 0, "lead": []})
                n["tokens"] += 1
                n["first"] += ids[:1] == [step["token"]]
                n["among"] += step["token"] in ids
                n["top"] = max(n["top"], len(ids))
                if len(logits) > 1:
                    n["lead"].append(logits[0] - logits[1])
        said = ["layer %d: its first is the reply's token %.0f %%, that one in its top %d %.0f %%%s" % (
            layer, 100 * n["first"] / n["tokens"], n["top"], 100 * n["among"] / n["tokens"], ", lead %.1f" % (sum(n["lead"]) / len(n["lead"])) if n["lead"] else "")
            for layer, n in sorted(layers.items())]
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError):
        return "the readout of the answer cannot be read"
    return "%d tokens read | %s" % (len(steps), " | ".join(said)) if said else "the answer has no readout"


class Record:
    """one request on its way through the pool"""
    used = None  # told how many tokens it read and wrote, where somebody counts them (pools_limits.py)
    lens = None  # the agent whose answer is read with a J-Lens: its readout goes into the log
    why = None  # for a name that stands for several servers: what each was expected to take
    left = ()  # [(PC or model of that name, why the request could not go there)]
    extern = tally = None  # for an answer from the internet: what the log says about it, and who counts it (pools_server.py)

    def __init__(self, book, number, name, path, body, size, person):
        self.book, self.number, self.name, self.path, self.person = book, number, name, path, person
        self.stream, self.size, self.asked = body.get("stream") is True, size, body.get("model")
        chat = body.get("messages", body.get("input"))
        self.messages, self.tools = len(chat) if isinstance(chat, list) else 0, len(body.get("tools") or ())
        self.came, self.server, self.of = time.monotonic(), None, 1  # of: how many servers could have it
        self.fresh()

    def fresh(self):
        self.start, self.first, self.head, self.tail, self.written, self.status, self.over = time.monotonic(), None, b"", b"", 0, None, False
        self.pieces, self.times = 0, collections.deque()  # pieces of a streamed answer (about one token each), and when they came
        self.whole = bytearray()  # the answer, only for "lens"
        self.engine = collections.deque()  # (when, tokens written): what the engine said of an answer in one piece

    def goes(self, server):
        """it is handed to this server"""
        self.fresh()
        self.server = server
        what = ["stream" if self.stream else "in one piece", "%d messages" % self.messages if self.messages else "", "%d tools" % self.tools if self.tools else "",
                "%.0f KB" % (self.size / 1024) if self.size >= 1024 else "%d bytes" % self.size]
        waited = self.start - self.came
        beside = self.book.begin(self)
        chosen = "; chosen from %d%s" % (self.of, " (expected: %s)" % self.why if self.why else "") if self.of > 1 else ""
        chosen += "; not asked: %s" % ", ".join("%s (%s)" % x for x in self.left) if self.left else ""
        self.book.note("#%d %s: POST %s, model %s, %s%s%s%s" % (self.number, server, self.path, self.asked or self.name, ", ".join(w for w in what if w), chosen,
                       "; waited %.1f s" % waited if waited >= 0.1 else "", "; %d more at work there" % beside if beside else ""), self.person)

    def add(self, piece):
        """a piece of the answer"""
        if not piece:
            return
        if self.lens and len(self.whole) <= READOUT:
            self.whole += piece
        if len(self.head) < EDGE:
            self.head += piece[:EDGE - len(self.head)]
        self.tail = (self.tail + piece)[-EDGE:]
        if self.stream and (words := WORDS.findall(piece)):
            now = time.monotonic()
            if self.first is None:
                self.first = now
            self.written += sum(map(len, words))
            self.pieces += len(words)
            self.times.append((now, self.pieces))
            while len(self.times) > 2 and now - self.times[0][0] > WINDOW:
                self.times.popleft()

    def now(self):
        """this chat while it is answered, for the web page: {"id", "model": as asked for, "state": "reading", "writing" or "working" (the pool cannot tell:
        the answer comes in one piece; see by_engine), "written": tokens so far, "rate": tokens per second over the last seconds or None, "since": seconds}"""
        now, rate = time.monotonic(), None
        state = "working" if not self.stream else "reading" if self.first is None else "writing"
        if state == "writing" and self.times:
            began, had = self.times[0]
            rate = round((self.pieces - had) / (now - began), 1) if now - began >= 1 else None
        return {"id": self.number, "model": str(self.asked or self.name)[:80], "state": state, "written": self.pieces, "rate": rate, "since": round(now - self.start)}

    def by_engine(self, live):
        """an answer in one piece, which shows the pool nothing until it is done: what the engine says it does, for the one chat that it has (Book.chats)"""
        got = {"state": live["state"]}
        if live["state"] == "reading":
            got.update({k: live[k] for k in ("read", "to_read", "guess", "read_rate") if live.get(k) is not None})
            return got
        rate = live.get("write_rate")
        if (written := live.get("written")) is not None:
            if self.engine and written < self.engine[-1][1]:  # it counts from the start again
                self.engine.clear()
            if not self.engine or live["at"] > self.engine[-1][0]:
                self.engine.append((live["at"], written))
            while len(self.engine) > 2 and live["at"] - self.engine[0][0] > WINDOW:
                self.engine.popleft()
            (began, had), (at, last) = self.engine[0], self.engine[-1]
            got["written"] = written
            rate = rate or (round((last - had) / (at - began), 1) if at - began >= 1 else None)
        return dict(got, rate=rate)

    def refused(self, text):
        """no server answers it"""
        self.done("it broke off")
        self.book.note("#%d %s: not answered: %s" % (self.number, self.name or "-", text), self.person)

    def phases(self, got, new, now):
        """seconds of a complete answer: "wait" before a server took it, "read" until its first word, "write" after it, "total" at the server. An answer
        in one piece shows no first word: then from the engine's speeds, and without them "read" and "write" are 0"""
        if self.first is not None:
            read, write = self.first - self.start, now - self.first
        else:
            read = new / got["read_rate"] if new and got["read_rate"] else 0
            write = got["out"] / got["write_rate"] if got["out"] and got["write_rate"] else 0
        return {"wait": max(self.start - self.came, 0), "read": read, "write": write, "total": now - self.start}

    def done(self, why=None):
        """the answer is complete, or not: why"""
        if self.over or not self.server:
            return
        self.over = True
        now = time.monotonic()
        got = figures(self.head + b"\n" + self.tail if len(self.head) == EDGE else self.head)
        new = max(got["prompt"] - (got["cached"] or 0), 0) if got["prompt"] is not None else None
        if self.first is not None and not why:  # the clock, where the engine names no speed
            if not got["read_rate"] and new and self.first - self.start > 0.05:
                got["read_rate"] = new / (self.first - self.start)
            if not got["write_rate"] and got["out"] and now - self.first > 0.05:
                got["write_rate"] = got["out"] / (now - self.first)
        self.book.end(self, got, new, why)
        if self.used:
            self.used((new or 0) + (got["out"] if got["out"] is not None else self.written // 4))  # four characters are about a token
        head = "stopped, %s" % why if why else "done" if self.status in (None, 200) else "refused with HTTP %d" % self.status
        if head == "done":
            self.book.timed(self.server, self.phases(got, new, now))
        if self.tally:
            self.tally(got["prompt"], got["out"])
        text = summary(first=self.first - self.start if self.first is not None else None, total=now - self.start, more=(self.extern,), **got)
        self.book.note("#%d %s: %s: %s" % (self.number, self.server, head, text), self.person)
        if self.lens and head == "done":
            said = readout(bytes(self.whole), self.stream) if len(self.whole) <= READOUT else "the readout is too large to sum up"
            self.book.note("#%d %s: jlens (agent %s): %s" % (self.number, self.server, self.lens, said), self.person)


class Book:
    """the pool's log and its figures. running: {server: its open requests}"""

    def __init__(self, say=print):
        self.lock, self.say, self.number, self.began = threading.Lock(), say, 0, time.time()
        self.lines, self.next = collections.deque(maxlen=KEPT), 0  # (text, whose request or None)
        self.open, self.last, self.sums = {}, {}, {}
        self.spent, self.busy_since, self.busy_for = {}, {}, {}  # {server: seconds by phase}, since when it has a request, seconds it had one before
        self.heard = {}  # {server: (when, what its engine said)}

    def request(self, name, path, body, size, person):
        with self.lock:
            self.number += 1
            return Record(self, self.number, name, path, body, size, person)

    def keep(self, text, person=None):
        """a line for those who ask at the address"""
        with self.lock:
            self.lines.append((text, person))
            self.next += 1

    def note(self, text, person=None):
        text = time.strftime("%Y-%m-%d %H:%M:%S ") + text
        self.keep(text, person)
        self.say(text + (" | for %s" % person if person else ""), flush=True)

    def begin(self, record):
        with self.lock:
            there = self.open.setdefault(record.server, [])
            if not there:
                self.busy_since[record.server] = time.monotonic()
            there.append(record)
            return len(there) - 1

    def end(self, record, got, new, why):
        with self.lock:
            if record in self.open.get(record.server, ()):
                self.open[record.server].remove(record)
                if not self.open[record.server]:
                    self.busy_for[record.server] = self.busy_for.get(record.server, 0) + time.monotonic() - self.busy_since.pop(record.server)
            s = self.sums.setdefault(record.server, {"requests": 0, "failed": 0, "prompt": 0, "cached": 0, "written": 0})
            s["requests"] += 1
            s["failed"] += bool(why) or record.status not in (None, 200)
            for k, v in (("prompt", got["prompt"]), ("cached", got["cached"]), ("written", got["out"])):
                s[k] += v or 0
            if got["prompt"] is not None or got["out"] is not None:
                self.last[record.server] = {"read": new or 0, "written": got["out"] or 0, "read_rate": got["read_rate"] and round(got["read_rate"], 1),
                                            "write_rate": got["write_rate"] and round(got["write_rate"], 1)}

    def timed(self, name, phases):
        """one complete answer of a server"""
        with self.lock:
            spent = self.spent.setdefault(name, {"answers": 0, "wait": 0, "read": 0, "write": 0, "total": 0})
            spent["answers"] += 1
            for k, v in phases.items():
                spent[k] += v

    def times(self, name):
        """"times" of a server in /v1/cluster, None before it had a request: "answers" complete ones, the sums of their seconds "wait_s", "read_s",
        "write_s" and "total_s" (chats at once count each for itself), "busy_s" the seconds in which it had at least one request, "busy_share" the
        part of the time since the pool began, and "longest": "wait", "read" or "write", where most of the time of the answers went, or None"""
        with self.lock:
            spent, since = self.spent.get(name), self.busy_since.get(name)
            if not spent and since is None and name not in self.busy_for:
                return None
            busy = self.busy_for.get(name, 0) + (time.monotonic() - since if since is not None else 0)
            spent = spent or {"answers": 0, "wait": 0, "read": 0, "write": 0, "total": 0}
            longest = max(("wait", "read", "write"), key=lambda k: spent[k])
            return {"answers": spent["answers"], **{k + "_s": round(spent[k], 1) for k in ("wait", "read", "write", "total")}, "busy_s": round(busy, 1),
                    "busy_share": round(min(busy / max(time.time() - self.began, 1e-3), 1), 3), "longest": longest if spent[longest] > 0 else None}

    def since(self, at, person):
        """(the lines from number AT on, the next number). Somebody with a key sees whose a line is only if it is their own"""
        with self.lock:
            first = self.next - len(self.lines)
            lines = list(self.lines)[max(at - first, 0):] if at <= self.next else list(self.lines)  # a number from before a restart: all
            return [t if who is None else t + " | for " + (who if person in (None, who) else "somebody else") for t, who in lines], self.next

    def chats(self, name, live):
        """the chats that are at this server now (Record.now). live: what its engine says; how far it has read is one chat's, if one chat is reading.
        If the server has one chat, and that one is answered in one piece, all that the engine says is about it"""
        with self.lock:
            there = list(self.open.get(name, ()))
            out = [r.now() for r in there]
            # "ctx": the engine said it itself, it is not guessed()
            if len(there) == 1 and not there[0].stream and live and "ctx" in live and live.get("state") in ("reading", "writing") and live.get("chats", 0) <= 1:
                out[0].update(there[0].by_engine(live))
                return out
        reading = [c for c in out if c["state"] == "reading"]
        if len(reading) == 1 and live and live.get("state") == "reading":
            reading[0].update({k: live[k] for k in ("read", "to_read", "guess", "read_rate") if live.get(k) is not None})
        return out

    def guessed(self, name):
        """what the pool itself sees of a server whose engine tells nothing"""
        with self.lock:
            there, last = list(self.open.get(name, ())), self.last.get(name)
        got = {"state": "idle", "chats": len(there), "at": time.time()}
        if last:
            got["last"] = last
        if there:
            writes = [r for r in there if r.first is not None]
            got["state"] = "writing" if writes or not any(r.stream for r in there) else "reading"
            if writes:
                got["written"] = sum(r.written for r in writes) // 4  # about four characters are a token
        return got

    def live(self, where):
        """{server: what it does now}. where: {server: its address}. The engines are asked at the same time, and at most once in LIVE seconds"""
        now, ask = time.monotonic(), {}
        for n, url in where.items():
            if now - self.heard.get(n, (0, None))[0] > LIVE or n not in self.heard:
                ask[n] = url
        if ask:
            with concurrent.futures.ThreadPoolExecutor(min(len(ask), 16)) as work:
                for n, got in zip(ask, work.map(live.of, ask.values())):
                    self.heard[n] = time.monotonic(), got
        out = {}
        for n in where:
            got = self.heard[n][1]
            out[n] = got if got and got["state"] != "busy" else {**self.guessed(n), **({"card": got["card"]} if got and "card" in got else {})}
            if "last" not in out[n] and n in self.last:
                out[n]["last"] = self.last[n]
        return out

    def shown(self, desk, at, person, open_door):
        """the answer of /v1/cluster. at: only the log, from this line on"""
        if at is not None:  # for the log alone no engine is asked
            lines, following = self.since(at, person)
            return {"object": "cluster", "began": int(self.began), "log": {"next": following, "lines": lines}}
        servers, where = dict(desk.ports), {}
        for n, x in servers.items():
            if desk.alive.get(n) and (n in desk.ready or not isinstance(x, int)):
                where[n] = "http://127.0.0.1:%d" % x if isinstance(x, int) else "%s://%s:%d" % ("https" if x[0] else "http", "[%s]" % x[1] if ":" in x[1] else x[1], x[2])
        now, devices = self.live(where), []
        for n, x in servers.items():
            here = isinstance(x, int)
            devices.append({"name": n, "here": here, "state": "ready" if n in where else "loading" if here and desk.alive.get(n) else "ended" if here else "away", "live": now.get(n),
                            "why": None if n in where else desk.away.get(n) or None, "pcs": desk.pcs.get(n, 1),
                            "chats": desk.places.shown(n, desk.running.get(n, 0)), "sums": self.sums.get(n), "times": self.times(n), "running": self.chats(n, now.get(n))})
        for n, other in dict(desk.far).items():  # the same model on a PC that helps out
            name = n + " (other PC)"
            devices.append({"name": name, "here": False, "state": {"ready": "ready", "busy": "in use there"}.get(other.state, other.state), "live": self.guessed(name) if other.state == "ready" else None,
                            "chats": None, "sums": self.sums.get(name), "times": self.times(name), "running": self.chats(name, None)})
        return {"object": "cluster", "at": time.time(), "began": int(self.began), "pc": socket.gethostname() if open_door else None, "devices": devices, "names": sorted(desk.among),
                "waiting": desk.queued}


class Both:
    """what the pool prints goes on as before, and whole lines of it into the book: without the addresses of the other PCs"""

    def __init__(self, out, book):
        self.out, self.book, self.half, self.lock = out, book, "", threading.Lock()

    def write(self, text):
        self.out.write(text)
        with self.lock:
            *lines, self.half = (self.half + text).split("\n")
        for line in lines:
            if line.strip():
                self.book.keep(time.strftime("%Y-%m-%d %H:%M:%S ") + ADDRESS.sub("(address)", line))
        return len(text)

    def __getattr__(self, name):
        return getattr(self.out, name)


def follow(book):
    """from now on the book has what this process prints, too. Its own lines go straight to the old place, or they would be there twice"""
    out = sys.stdout
    book.say = lambda text, flush=True: print(text, file=out, flush=flush)
    sys.stdout = Both(out, book)

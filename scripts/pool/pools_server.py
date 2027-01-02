"""The pool, its one address: the server in front of the models. It picks the model of a request, spreads requests over copies and other PCs,
and passes the answer back. A part of pools.py, which is the file to start and to import."""

import collections
import hashlib
import http.client
import json
import os
import re
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import dual
import remote
import users
import front
import pools_agents
import pools_claude_chat as claude
import pools_context
import pools_loop
from pools_limits import BUDGET, Clock, TOO_LONG
from pools_members import connect, Flights, probe
import preserve
import pools_log
import pools_split
from pools_chats import Places
from pools_plan import External, GENERATE
import freellm


def copies_of(cfg):
    """{name of a loaded copy: the model whose server answers it}"""
    return {n: p["like"] for n, p in cfg["pools"].items() if "like" in p and not p.get("off")}


class Spread:
    """Who answers for a name that stands for several servers: the one that will be done first, by our estimate. That counts what it has to read of
    this chat (nothing it has read before), the replies that run there, and how fast it reads and writes, measured on its own streamed answers.
    So an RTX 3060 beside a GTX 1660 gets more of the chats, also a second one while the first is written, if that is still sooner. Before
    anything is measured all count as equally fast, and the order of the list decides. A server whose speed is not measured yet then counts as fast as
    the fastest measured one and goes before it: else one that was measured fast would get every chat that comes alone, and the others would never be
    measured. After TRIES requests that showed nothing (not streamed, too short) it counts with the assumed speed again.
    "spread" of the pool file (written by "pool tune") changes that: {"rule": "left", "chats": {"laptop": 2}}. "usual" counts every running reply as one
    of usual length; "left" counts what each still takes, also the long prompt that a server is reading, and that "chats" of them go at once. "short": NAME
    keeps that server free for short questions: they go there while it does nothing else, and longer requests only if no other server takes them."""
    READS = 1000  # characters a second: about 300 tokens, what a 6 GB card reads
    WRITES = 100  # characters a second: about 30 tokens
    REPLY = 2000  # characters of a usual reply: 20 seconds at WRITES
    LEAST = 4000, 400  # characters: less read or written says nothing about the speed
    TRIES = 3  # requests that a server without a measured speed is preferred for
    SHORT = 4000  # characters of a whole request (about 1,200 tokens): up to so many it is a short question
    WORDS = re.compile(rb'"(?:content|reasoning_content|text|thinking|delta|partial_json|arguments)"\s*:\s*"((?:[^"\\]|\\.)+)"')

    def __init__(self, file=None, settings=None):
        """file: keeps the speeds for the next start; settings: "spread" of the pool file"""
        self.lock, self.busy, self.seen, self.file = threading.Lock(), collections.Counter(), {}, file
        self.tried = collections.Counter()  # {server without a measured speed: requests it has taken}
        self.work = {}  # {server: [when each of its running answers should be complete]}
        self.follow(settings)
        self.speed = {}  # {server: [characters read a second, written a second]}
        try:
            with open(file or os.devnull) as f:
                self.speed = {str(n): [float(r), float(w)] for n, (r, w) in json.load(f).items() if r > 0 and w > 0}
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def follow(self, settings):
        self.rule, self.chats = (settings or {}).get("rule", "usual"), dict((settings or {}).get("chats", {}))
        self.free = (settings or {}).get("short")

    @staticmethod
    def marks(body):
        """[(hash of the chat up to here, its characters)], one after each message"""
        chat = body.get("messages") or body.get("input") or body.get("prompt") or []
        out, h, n = [], hashlib.sha256(), 0
        for part in [[body.get("system"), body.get("tools")]] + (chat if isinstance(chat, list) else [chat]):
            text = json.dumps(part, sort_keys=True)
            h.update(text.encode())
            n += len(text)
            out.append((h.hexdigest(), n))
        return out

    def known(self, name, marks):
        seen = self.seen.get(name, ())
        return max((n for h, n in marks[1:] if h in seen), default=0)  # the system prompt alone binds no chat to a server

    def figures(self, name):
        """[characters read a second, written a second] that count for a server: measured, or assumed"""
        if name in self.speed:
            return self.speed[name]
        if not self.speed or self.tried[name] >= self.TRIES:
            return self.READS, self.WRITES
        return [max(usual, *(x[i] for x in self.speed.values())) for i, usual in enumerate((self.READS, self.WRITES))]

    def alone(self, name, marks):
        """seconds for this request on a server that does nothing else: (writing the reply, reading what is new to it)"""
        reads, writes = self.figures(name)
        return self.REPLY / writes, (marks[-1][1] - self.known(name, marks)) / reads

    def left(self, name):
        """seconds that each running answer of a server still takes. One that is late has at least a quarter of a reply before it, by our guess"""
        now, late = time.monotonic(), self.REPLY / self.figures(name)[1] / 4
        return [max(end - now, late) for end in self.work.get(name, ())]

    def takes(self, n, marks):
        """seconds until a server would be done with this request, by our estimate (the caller holds the lock)"""
        reply, read = self.alone(n, marks)
        if self.rule != "left":
            return (self.busy[n] + 1) * reply + read
        before = self.left(n)
        one_by_one = sum(before) + reply + read
        if len(before) >= self.chats.get(n, 1):
            return one_by_one
        return min((len(before) + 1) * (reply + read), one_by_one)  # they share the server, until the shorter ones are through

    def order(self, names, marks):
        with self.lock:
            got = sorted(names, key=lambda n: (self.takes(n, marks), n in self.speed))  # equal: the one that has to be measured
            if self.free in got:
                if marks[-1][1] > self.SHORT:
                    got.sort(key=lambda n: n == self.free)  # last: asked only if no other takes it
                elif not self.busy[self.free]:
                    got.sort(key=lambda n: n != self.free)
            return got

    def words(self, names, marks):
        """for the log, why the first of NAMES was chosen: for each the seconds expected, how much of the chat it holds, and whether its speed was measured"""
        def one(n):
            said = ["has %d %% of the chat" % (100 * self.known(n, marks) / max(marks[-1][1], 1))] * bool(self.known(n, marks))
            said += ["%d at work" % self.busy[n]] * bool(self.busy[n]) + ["speed not measured"] * (n not in self.speed)
            said += ["kept free for short questions"] * (n == self.free)
            return "%s %.0f s%s" % (n, self.takes(n, marks), " (%s)" % ", ".join(said) if said else "")
        with self.lock:
            return ", ".join(map(one, names))

    def watch(self, name, marks):
        """a Stopwatch for an answer that starts now, or None: only a server that does nothing else shows how fast it is"""
        with self.lock:
            return Stopwatch(self, name, marks[-1][1] - self.known(name, marks)) if not self.busy[name] else None

    def learn(self, name, which, value):
        """one measured speed (which: 0 reading, 1 writing); a third of it counts, so that one odd answer does not decide"""
        usual = (self.READS, self.WRITES)[which]
        value = min(max(value, usual / 20), usual * 50)
        with self.lock:
            now = self.speed.setdefault(name, [self.READS, self.WRITES])
            now[which] += (value - now[which]) / 3
            if self.file:
                try:
                    with open(self.file + ".new", "w") as f:
                        json.dump(self.speed, f)
                    os.replace(self.file + ".new", self.file)
                except OSError:
                    pass

    def begin(self, name, marks, taken=True):
        """a request goes to this server; what it returns belongs into end()"""
        with self.lock:
            end = time.monotonic() + sum(self.alone(name, marks))
            self.work.setdefault(name, []).append(end)
            self.busy[name] += 1
        if taken:  # else note() follows, once the server has a place for it
            self.note(name, marks)
        return end

    def note(self, name, marks):
        """this server takes the request: the chat counts as read by it from now on"""
        with self.lock:
            self.tried[name] += name not in self.speed
            seen = self.seen.setdefault(name, collections.OrderedDict())
            for h, _ in marks[1:]:
                seen[h] = seen.pop(h, True)
            while len(seen) > 5000:
                seen.popitem(last=False)

    def forget(self, name):
        """its engine starts anew: what it had read is gone with it, and no chat is sent there for it"""
        with self.lock:
            self.seen.pop(name, None)

    def end(self, name, end=None):
        with self.lock:
            self.busy[name] -= 1
            self.work[name].remove(min(self.work[name]) if end is None else end)


BEAT = float(os.environ.get("POOLS_BEAT", 10))  # seconds between two comment lines to a request that waits; the tests take less
NO_REST = "the answer broke off on the other PC and cannot be continued: ask again"
BACK_WAIT = float(os.environ.get("POOLS_BACK_WAIT", 900))  # seconds a request waits for a model over several PCs that starts anew
QUEUE_ENV = os.environ.get("POOLS_QUEUE")  # requests at one model at once beyond its places before a new one gets 429; None: the default (its places), "0": off
BURST_ENV = os.environ.get("POOLS_BURST")  # extra requests allowed above that for a short burst; None: the default (its places), "0": no burst
BURST_CALM = float(os.environ.get("POOLS_BURST_CALM", 30))  # seconds without needing the burst, then the cap settles back


def cut_off(line):
    """is this line of a stream the pool of another PC saying that its model is gone (Handler.fail)?"""
    if not line.startswith(b'data: {"error"'):
        return False
    try:
        return json.loads(line[5:])["error"].get("code") == 503
    except (ValueError, AttributeError, TypeError):
        return False


class Beat:
    """a request that waits: a streamed one gets a comment line now and then, so that the program does not give up"""

    def __init__(self, handler, body, name):
        self.handler, self.name, self.next = handler, name, time.monotonic() + BEAT
        self.stream = body.get("stream") is True and handler.path.split("?")[0] in remote.TEXT

    def now(self, started):
        """-> has the client got the head of the stream?"""
        if not self.stream or time.monotonic() < self.next:
            return started
        self.next += BEAT
        if not started:
            self.handler.head("text/event-stream")
        self.handler.send(b": waiting for %s\n\n" % self.name.encode())
        return True


class Stopwatch:
    """how fast one server reads and writes, from the pieces of a streamed answer"""

    def __init__(self, spread, name, unread):
        self.spread, self.name, self.unread, self.start, self.first, self.written = spread, name, unread, time.monotonic(), None, 0

    def add(self, piece):
        words = sum(map(len, Spread.WORDS.findall(piece)))
        if not words:
            return
        if self.first is None:  # what comes before the first word is reading
            self.first = time.monotonic()
        else:
            self.written += words

    def end(self):
        """the answer is complete"""
        if self.first is None:
            return
        took = self.first - self.start, time.monotonic() - self.first
        for which, much in enumerate((self.unread, self.written)):
            if much >= Spread.LEAST[which] and took[which] > 0:
                self.spread.learn(self.name, which, much / took[which])


def answers(where):
    """probe() without the reason: 0 if it takes no request"""
    return probe(where)[0]


def remotes_of(cfg):
    return {n: p["remote"] for n, p in cfg["pools"].items() if p.get("remote") and not p.get("off")}


class Pieces:
    """a streamed answer on its way to the client. With `heard` only whole lines go on: another server could not complete a line that broke off"""

    def __init__(self, heard):
        self.heard, self.half = heard, b""

    def add(self, chunk):
        """what of it goes to the client now. OSError: the server says that its model is gone"""
        if not self.heard:
            return chunk
        *lines, self.half = (self.half + chunk).split(b"\n")
        for line in lines:
            if cut_off(line):
                raise OSError("its model is gone")
            self.heard.add(line + b"\n")
            self.heard.done |= line.startswith((b'data: {"error"', b"event: error"))  # its own error: another server would say the same
        return b"".join(line + b"\n" for line in lines)

    def end(self):
        """the server closed: what is left for the client. OSError: the answer is not complete"""
        if not self.heard:
            return b""
        if self.half:  # no line end behind the last line
            self.heard.add(self.half)
        if not self.heard.done:
            raise OSError("the answer broke off")
        return self.half


def for_server(where, body, data):
    """(headers, data) of a request to this server: on another PC with its key and its name for the model"""
    headers = {"Content-Type": "application/json"}
    if not isinstance(where, int):
        if where[3]:
            headers["Authorization"] = "Bearer " + where[3]
        if where[4]:
            words = [where[4]] + str(body.get("model") or "").split(":")[1:]
            if isinstance(where, External) and words[1:]:  # "freellm:coding" or "freellm:PROVIDER/MODEL": the proxy's own word in place of "auto"
                words = words[1:]
            data = json.dumps(dict(body, model=":".join(words))).encode()
    return headers, data


def may_ask(handler, where):
    """providers on the internet are asked only by programs of this PC, and where the pool has keys only by those that its entry names ("for")"""
    return not isinstance(where, External) or front.from_this_pc(handler) and (handler.open_door or handler.person in where.people)


def came_from_outside(record, answer, who):
    """an answer of a provider on the internet: the log says so and which model it was, and it is counted for the provider, the model, who asked and
    which of the provider's keys was sent (the proxy names its number, never the key)"""
    provider, model = (freellm.clean(answer.getheader(h) if answer else None) for h in ("X-Used-Provider", "X-Used-Model"))
    slot = answer.getheader("X-Used-Key-Slot") if answer else None
    record.extern = "from the internet: %s %s" % (provider, model)
    record.tally = lambda read, written: freellm.count(provider, model, who, read, written, slot)


class Desk:
    """what the address of the pools knows: which name is answered by which servers. The arguments are those of gate()"""

    def __init__(self, ports, alive, off, like, far, ready, running, among, speeds, spread=None, demand=None):
        self.demand = demand  # models on request (pools_demand.py), or None
        self.flights = Flights()  # the requests that servers on other PCs have (pools_members.py)
        self.away = {}  # {server on another PC: why it does not answer}
        self.judge = None  # Claude Confidence (pools_judge_capture.py): only the pool that "up" starts has it
        self.agents = {}  # {name: settings}: names that answer with settings of their own (pools_agents.py)
        self.no_jlens = {}  # {model: why no J-Lens can read its replies, "" if one can} (pools_plan.no_jlens)
        self.urgent = collections.Counter()  # requests of agents with "priority" that wait for a place, by model
        self.extra = {}  # {model that crowded() asked for: the name that had no free place}
        self.book = pools_log.Book()  # the log of the requests, and how fast each server was
        self.places = Places()  # how many chats each model answers at once (pools_chats.py)
        self.ports, self.alive, self.off, self.ready = ports, alive, off, ready
        self.split = set()  # the models that are computed by several PCs together
        self.pcs, self.queued = {}, 0  # {model of "split": how many PCs}; requests that wait for a place
        self.burst_since = {}  # {model: when its POOLS_BURST allowance was last needed}
        self.mute = set()  # the models that write no text (embed, speak): /v1/models says so
        self.native = {}  # {model: how its engine goes on in an unfinished reply, remote.goes_on()}
        self.like, self.far, self.running, self.among = [{} if x is None else x for x in (like, far, running, among)]
        self.lock, self.spread = threading.Lock(), Spread(speeds, spread)
        self.asked = time.monotonic()  # the last request, for /health: "autoupdate" waits for quiet

    def count(self, name, n):
        """one request more or less at work there. False: that server does not run any more"""
        with self.lock:
            if n > 0 and not self.alive.get(name):
                return False
            self.running[name] = self.running.get(name, 0) + n
            self.asked = time.monotonic()
        if self.demand:
            self.demand.used(name)
        return True

    def quiet(self):
        """seconds since somebody last asked for an answer; 0 while one is being made"""
        return 0 if any(self.running.values()) else round(time.monotonic() - self.asked, 1)

    def may_go(self, server, urgent):
        """does this request go to that model now? While an agent has "priority", the others wait here when every place is taken or an urgent request waits
        for one: the next free place is then the urgent one's"""
        running = self.running.get(server, 0)
        if not urgent and server in self.places.most and any(a.get("priority") for a in self.agents.values()) and (self.places.full(server, running) or self.urgent[server]):
            return False
        return self.places.may(server, running)

    def take(self, server, urgent):
        """may_go() and one request more in one step, so that two cannot take the last place. True: taken. False: no place. None: the server does not run"""
        with self.lock:
            if not self.alive.get(server):
                return None
            if not self.may_go(server, urgent):
                return False
            self.running[server] = self.running.get(server, 0) + 1
            self.asked = time.monotonic()
        if self.demand:
            self.demand.used(server)
        return True

    def limits(self, server):
        """(queue, burst) in effect for this model: the pool file wins, then POOLS_QUEUE/POOLS_BURST, then a default that is on (its own places). A
        server on another PC looks after itself: (0, 0)."""
        most = self.places.most.get(server)
        if most is None or server in self.places.remote:
            return 0, 0
        q = self.places.queue.get(server)
        q = q if q is not None else int(QUEUE_ENV) if QUEUE_ENV is not None else most
        b = self.places.burst.get(server)
        b = b if b is not None else int(BURST_ENV) if BURST_ENV is not None else most
        return max(q, 0), max(b, 0)

    def cap_full(self, server, urgent):
        """True if this model already holds as many requests at once as it takes (its places plus the queue, with a short burst on top): a new one
        should get 429. Agents count here like any request. urgent (an agent with "priority") is never refused."""
        if urgent:
            return False
        most = self.places.most.get(server)
        if most is None:
            return False
        queue, burst = self.limits(server)
        if queue <= 0:
            return False
        base = most + queue
        with self.lock:
            running = self.running.get(server, 0)
            now = time.monotonic()
            if running >= base:
                self.burst_since[server] = now  # a burst began or goes on: the cap stays raised for a while
            bursting = burst > 0 and now - self.burst_since.get(server, now - BURST_CALM - 1) < BURST_CALM
            return running >= (base + burst if bursting else base)

    def capacity(self, server):
        """(limit, remaining) requests for this model, for the x-ratelimit headers. With the cap off its places are reported"""
        most = self.places.most.get(server, 0)
        running = self.running.get(server, 0)
        queue, burst = self.limits(server)
        limit = most if queue <= 0 else most + queue + burst
        return limit, max(limit - running, 0)

    def crowded(self, name):
        """a name for several models, and every one that answers has all its places taken: with models on request the next of them is started, if there is room for it without
        taking any away. -> its name, or None"""
        group = self.demand.groups.get(name) if self.demand and self.demand.auto else None
        if not group or not all(self.places.full(n, self.running.get(n, 0)) for n in group if self.answering().get(n)):
            return None
        want = next((n for n in group if n in self.demand.mine and n in self.off and not self.demand.no(n)), None)
        if want:
            self.demand.wish(want)
            self.extra[want] = name
        return want

    def relax(self):
        """what crowded() asked for and what found no room so far is taken back once there is a free place again"""
        for want, name in list(self.extra.items()):
            if want in self.ready or not self.crowded(name):
                del self.extra[want]
                if want not in self.ready:
                    self.demand.unwish(want)

    def knows(self, name):
        """is there a model of this name in the pool, loaded or not?"""
        return any(name in x for x in (self.ports, self.like, self.among, self.off)) or bool(self.demand and name in self.demand.mine)

    def close(self, name):
        """no further request goes to this model, because it makes room for another one. False: one is at work there"""
        with self.lock:
            if self.running.get(name):
                return False
            self.alive[name] = False
            return True

    def missing(self, name):
        """the model that has to be started before a request for this name can be answered, or None"""
        want = self.demand and self.demand.model_for(name)
        if not want or name in self.among and (self.answering().get(name) or any(self.there(n) for n in self.demand.groups.get(name, ()))):
            return None
        return None if self.here(want) or self.there(want) else want

    def left_out(self, name, servers):
        """[(a PC or model of this name for several, why the request cannot go to it)]: all of the name that are not in servers"""
        asked, out = {s for s, _ in servers}, []
        for n in (self.demand and self.demand.groups.get(name)) or self.among.get(name, ()):  # the pool file's list, also those that are off
            server = self.like.get(n, n)
            if server in asked:
                continue
            if n in self.off or server in self.off:
                out.append((n, "not loaded"))
            elif server in self.ports and not isinstance(self.ports[server], int):
                out.append((n, self.away.get(server) or "does not answer"))
            else:
                out.append((n, "its engine does not run"))
        return out

    def offered(self):
        """the names of the models that a request can go to now: those that run, and with models on request those that one would start. One whose
        start failed is left out until the pool file changes or it starts after all"""
        on = [n for n, on in self.answering().items() if on or self.there(n)]
        if self.demand and self.demand.auto:
            on += [n for n in self.demand.mine if n not in on and self.demand.like.get(n, n) not in self.demand.broken]
        return on

    def entry(self, name):
        """one line of /v1/models. "id", "object" and "owned_by" are OpenAI's; ours, which programs pass over, say what stands behind the name: "kind"
        "model" (on this PC), "copy" (of "of"), "remote" (a server on another PC), "group" (one of "among" answers) or "agent" (settings in front of
        "model"), "state" "ready", "loading" or "on request" (a request starts it), and "text": false for a model that writes none"""
        runs, loaded = self.answering(), self.loaded()
        if name in self.agents:
            more, behind = {"kind": "agent", "model": self.agents[name]["model"]}, self.agents[name]["model"]
        else:
            behind = name
            if isinstance(self.ports.get(name), External):
                more = {"kind": "external"}
            elif name in self.among:
                more = {"kind": "group", "among": list(self.among[name])}
            elif name in self.like:
                more = {"kind": "copy", "of": self.like[name]}
            else:
                more = {"kind": "model" if isinstance(self.ports.get(name, 0), int) else "remote"}
        if behind in self.mute:
            more["text"] = False
        if isinstance(self.ports.get(behind), External):
            more["external"] = True  # its answers come from the internet: no program takes it unless it is asked to
        state = "ready" if loaded.get(behind) or self.there(behind) else "loading" if runs.get(behind) else "on request"
        return {"id": name, "object": "model", "owned_by": "pool", **more, "state": state}

    def at_once(self, ready):
        """{ready name: places for chats}; a name for several has those of all that are ready. "": of the model that a request without a name gets"""
        most, like, among = dict(self.places.most), dict(self.like), dict(self.among)
        out = {n: most[like.get(n, n)] for n, on in ready.items() if on and like.get(n, n) in most}
        for n, names in among.items():
            if got := sum(most.get(s, 0) for s in {like.get(x, x) for x in names if ready.get(x)}):
                out[n] = got
        own = [n for n in [*self.ports, *like] if not isinstance(self.ports.get(n), External)]  # as route() has it
        if len(own) == 1 and own[0] in out:
            out[""] = out[own[0]]
        return out

    def here(self, name):
        """is the model of this name loaded and ready?"""
        return name not in self.off and dict(self.like).get(name, name) in self.ready

    def answering(self, runs=None):
        """{every name: does it answer?} runs: {server: bool} in place of "it runs" (alive)"""
        runs = self.alive if runs is None else runs
        out = {**runs, **{c: runs.get(m, False) for c, m in dict(self.like).items()}}
        return {**out, **{n: any(out.get(x) for x in names) for n, names in dict(self.among).items()}}

    def loaded(self):
        """answering(), but a model of this PC, also one over several PCs, counts only once its engine said that it is loaded (pools.py, check()), or
        while the other PC of it takes its requests"""
        return self.answering({n: bool(on and (n in self.ready or not isinstance(self.ports.get(n), int)) or self.there(n)) for n, on in dict(self.alive).items()})

    def there(self, name):
        """does the other PC of this model (remote.py) take requests?"""
        base = dict(self.like).get(name, name)
        return base in self.far and self.far[base].state == "ready"

    def route(self, name, body):
        """(name, [(server, where it is)] in the order they are asked, marks of the chat if they share the name), or (code, why not)"""
        known, copies, groups, now = dict(self.ports), dict(self.like), dict(self.among), self.answering()
        known.update({copy: known[base] for copy, base in copies.items() if base in known})
        own = [n for n in known if not isinstance(known[n], External)]  # the internet is never the model by itself
        if not name and len(own) == 1:
            name = own[0]
        if name in self.off:
            return 503, "the pool %s is not loaded" % name
        if name not in known and name not in groups:
            return 404, '"model" must be one of: ' + ", ".join([*known, *groups])
        if name not in groups:
            server = copies.get(name, name)
            return name, [(server, known[server])], None
        try:
            marks = self.spread.marks(body)
        except (TypeError, ValueError):
            return 400, "not a chat"
        there = dict.fromkeys(copies.get(n, n) for n in groups[name] if n in known and (now.get(n) or self.there(n)))
        return name, [(s, known[s]) for s in self.spread.order(list(there), marks)], marks


class Handler(BaseHTTPRequestHandler):
    """one request at the address of the pools. gate() makes a class of it with these four"""
    desk = open_door = only = about = None
    person = own = record = None  # whose key it brought; the agent whose address was asked; the request in the log (pools_log.py)
    urgent = False  # it is for an agent with "priority"
    agent = None  # (name, settings) of the agent that the request is for
    loop = None  # {name of a tool that the pool answers itself for this request: what answers it} (pools_loop.py)
    deadline = None  # when its answer has to be complete ("max_seconds")
    sent = b""  # the request as the program sent it, before an agent's settings
    protocol_version = "HTTP/1.0"  # the answer ends with the connection, so a stream needs no chunk framing
    timeout = 600

    def setup(self):
        users.watch_peer(self.request)
        super().setup()

    def log_message(self, *a):
        pass

    def answer(self, code, value):
        data = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def refuse(self, code, text):
        if self.record:
            self.record.refused(text)
        self.answer(code, {"error": {"message": text, "type": "invalid_request_error"}})

    def allowed(self):
        self.person = None if self.open_door else front.key_name(self.headers, users.load_keys())
        return self.open_door or self.person is not None

    def address(self):
        """/agents/NAME/v1/...: the address of one agent. What follows is the API as everywhere"""
        m = re.match(r"/agents/([^/?]+)(/.*)", self.path)
        if m:
            self.own, self.path = unquote(m[1]), m[2]
        return self.path.split("?")[0]

    def with_agent(self, name, body, data):
        """(name of the model, the request, its bytes), with the settings of the agent that it is for; None: refused"""
        path, agents = self.path.split("?")[0], {} if self.only else self.desk.agents
        self.urgent, self.agent, self.deadline, self.record, self.loop = False, None, None, None, {}  # a connection is used for several requests
        try:
            found = pools_agents.pick(agents, name, self.person, self.own)
        except KeyError:
            return self.refuse(404, "there is no agent %s here" % self.own)
        if not found:
            return name, body, data
        agent, a = found
        self.agent = found
        if a.get("day_tokens") and BUDGET.of(self.spent()) >= a["day_tokens"]:
            return self.refuse(429, "the agent %s has used its %d tokens for today" % (agent, a["day_tokens"]))
        self.urgent = bool(a.get("priority"))
        if path not in pools_agents.TEXT:
            return (name, body, data) if self.own is None and name != agent else self.refuse(404, "an agent writes text: " + ", ".join(pools_agents.TEXT))
        # somebody's settings for everything they ask: the model they name stays, if there is one
        model = name if self.own is None and name != agent and self.desk.knows(name) else a["model"]
        if not self.desk.knows(model):
            return self.refuse(503, "the model %s of the agent %s is not in the pool" % (model, agent))
        rest = str(body.get("model") or "").split(":")[1:] if name in (agent, model) else []  # "NAME:high" goes on to the engine; the end of a foreign name does not
        if "jlens" in a and (why := self.desk.no_jlens.get(model)):
            if model == a["model"]:
                return self.refuse(400, "the agent %s has J-Space on, but %s" % (agent, why))
            a = {k: v for k, v in a.items() if k != "jlens"}  # "usual": another model that the person named answers, without a readout
            self.agent = agent, a
        base = model.split(":")[0]
        if model != a["model"] and isinstance(self.desk.ports.get(dict(self.desk.like).get(base, base)), External):
            a = pools_agents.without_private(a, a.get("from_defaults", ()))  # "usual": the person named FreeLLM
            self.agent = agent, a
        try:
            body = pools_agents.settle(a, path, body, ":".join([model] + rest))
            if a.get("preserve") == "off" and isinstance(body.get("messages"), list) and (body.get("chat_template_kwargs") or {}).get("preserve_thinking") is not True:
                body["messages"] = preserve.without_thinking(body["messages"])  # the engine does not take the switch over the Messages API
            if any(a.get(k) for k in pools_context.SETTINGS):
                body = pools_context.CONTEXT.apply(a, path, body, front.from_this_pc(self), self.person, self.loop, agent)
        except (TypeError, ValueError, AttributeError):
            return self.refuse(400, "not a chat")
        return model, body, json.dumps(body).encode()

    def spent(self):
        """under this name the tokens of the request are counted: the agent's, for this person"""
        return "%s\t%s" % (self.agent[0], self.person or "")

    def pools_health(self):
        """the part of /health about the models: "pools" {name: ready?}, "loading" [names that run, but cannot answer yet] and "places" {name: how
        many chats it answers at once}, which a pool on another PC asks for. A gate for one model (share.py) runs only once that model is loaded"""
        runs = self.desk.answering()
        ready = runs if self.only else self.desk.loaded()
        return {"pools": ready, "loading": sorted(n for n, on in runs.items() if on and not ready.get(n)), "places": self.desk.at_once(ready)}

    def do_GET(self):
        path = self.address()
        if front.shut(self, self.open_door, refuse=type(self).refuse):
            return None
        if path == "/health":
            return self.answer(200, {"status": "ok", "quiet": self.desk.quiet(), **self.about(), **self.pools_health()})
        if not self.allowed():
            return self.refuse(401, "unknown key")
        if path == "/v1/cluster":  # what every server does now, and the lines of the log from ?log=N on
            at = parse_qs(urlsplit(self.path).query).get("log", [""])[0]
            return self.answer(200, self.desk.book.shown(self.desk, int(at) if at.isdigit() and len(at) < 16 else None, self.person, self.open_door))
        if path != "/v1/models":
            return self.refuse(404, "not available here")
        on = sorted((n for n in self.desk.offered() if may_ask(self, self.desk.ports.get(n))), key=lambda n: isinstance(self.desk.ports.get(n), External))
        mine = [] if self.only else [n for n, a in self.desk.agents.items() if a["model"] in on and pools_agents.may(a, self.person)]
        if self.own is not None and self.own not in mine:
            return self.refuse(404, "there is no agent %s here, or its model is not loaded" % self.own)
        on = [self.own] if self.own is not None else on + mine + (claude.listed(self) if self.desk.judge and not self.only else [])
        self.answer(200, {"object": "list", "data": [self.desk.entry(n) for n in on]})

    def read_body(self):
        """(the name of the model it is for, the request, its bytes), or None: refused"""
        self.address()
        if front.shut(self, self.open_door, refuse=type(self).refuse):
            return None
        if not self.allowed():
            return self.refuse(401, "unknown key")
        if self.path.split("?")[0] not in GENERATE:
            return self.refuse(404, "not available here")
        self.desk.asked = time.monotonic()  # also one that goes on to another PC
        n = self.headers.get("Content-Length", "")
        if not n.isdigit() or int(n) > users.MAX_BODY:
            return self.refuse(413, "a Content-Length of at most %d bytes is needed" % users.MAX_BODY)
        data = self.rfile.read(int(n))
        try:
            body = json.loads(data)
            model = body.get("model") or ""
            name = self.only or model.split(":")[0]  # "name:high" keeps its suffix for the engine
        except (ValueError, AttributeError):
            return self.refuse(400, "not a JSON object")
        if claude.chosen(self, name):  # Claude by its name, and only so (pools_claude_chat.py): no agent, no local server
            return name, body, None
        self.sent = data
        return self.with_agent(name, body, data)

    def do_POST(self):
        got = self.read_body()
        if not got:
            return
        if got[2] is None:
            return claude.serve(self, got[0], got[1])
        judge = None if self.only else self.desk.judge
        seen = judge.watch(self, self.sent) if judge else None
        try:
            self.answer_post(*got)
        finally:
            if seen:
                judge.done(self, seen)

    def answer_post(self, name, body, data):
        self.record = self.desk.book.request(name, self.path.split("?")[0], body, len(data), self.person)
        if self.agent and "jlens" in self.agent[1] and body.get("jlens"):
            self.record.lens = self.agent[0]
        if self.agent and self.agent[1].get("day_tokens"):
            key = self.spent()
            self.record.used = lambda tokens: BUDGET.add(key, tokens)
        started = self.wait_for_model(name, body)
        if started is None:
            return
        way = self.desk.route(name, body)
        if len(way) == 2:
            return self.fail(True, way[1]) if started else self.refuse(*way)
        (name, servers, marks), spread = way, self.desk.spread
        if not all(may_ask(self, where) for _, where in servers):
            return self.refuse(403, "%s is on the internet: only programs of this PC may ask it, and where the cluster has keys only those named with "
                               "\"bun-engine freellm cluster --for NAME\"" % name)
        self.desk.crowded(name)
        self.record.of, self.record.left = len(servers), self.desk.left_out(name, servers)
        if not self.urgent and servers and all(self.desk.cap_full(s, self.urgent) for s, _ in servers):
            self.record.refused("busy")
            return self.busy(name, servers[0])
        if marks and len(servers) > 1:  # before the first begin(), which counts this request
            self.record.why = spread.words([s for s, _ in servers], marks)
        self.marks = marks
        if pools_split.wanted(self.path, body, servers):  # many texts for an "among": all of it at once, in parts
            return pools_split.answer(self, name, body, servers, connect, for_server)
        if len(servers) > 1 and not any(self.desk.far.get(s) or self.desk.may_go(s, self.urgent) for s, _ in servers):  # all full: the first place that frees
            started = self.wait_for_place([s for s, _ in servers], body, started)
            if started is None:
                return
            servers = sorted(servers, key=lambda x: not self.desk.may_go(x[0], self.urgent))
        for i, (server, where) in enumerate(servers):
            watch = spread.watch(server, marks) if marks and body.get("stream") else None  # before begin(), which counts the chat as read
            until = spread.begin(server, marks, taken=False) if marks else None
            try:
                left = self.turn(server, where, name, body, data, i + 1 < len(servers), started, watch)
            finally:
                if marks:
                    spread.end(server, until)
            if not left:
                return
            if left[0] is not body:
                data = json.dumps(left[0]).encode()
            body, started = left
        why = ", ".join("%s: %s" % x for x in self.record.left)
        self.fail(started, "the pool %s is not running%s" % (name, " (%s)" % why if why else ""))

    def wait_for_model(self, name, body):
        """a pool that starts models on request: waits until the one for this name is ready. A streamed request gets a comment line now and then, so that
        the program does not give up. -> has the client got a part of the answer (the head of a stream)? None: there is nothing more to do"""
        desk, want, started = self.desk, self.desk.missing(name), False
        if not want:
            return False
        demand, most, began, beat = desk.demand, desk.demand.auto["wait"], time.monotonic(), Beat(self, body, want)
        demand.ask(want)
        try:
            while not desk.here(want):
                waited, why = time.monotonic() - began, demand.no(want)
                if why or waited > most:
                    return self.fail(started, "%s was not started: %s" % (want, why or "%s (waited %d s)" % (demand.why(want) or "it is still loading", waited)))
                if front.gone(self.connection):
                    return None
                started = beat.now(started)
                time.sleep(0.2)
            return started
        except (OSError, remote.ClientGone):
            return None
        finally:
            demand.leave(want)

    def wait_for_place(self, servers, body, started):
        """the PC is short of RAM for one more chat beside those that this model answers now, or the place is for an agent with priority: waits until one of them
        is done. As wait_for_model()"""
        desk, beat, urgent = self.desk, Beat(self, body, servers[0]), self.urgent
        for server in servers:
            desk.urgent[server] += urgent
        with desk.lock:
            desk.queued += 1
        try:
            while any(desk.alive.get(s) for s in servers) and not any(desk.alive.get(s) and desk.may_go(s, urgent) for s in servers):
                if front.gone(self.connection):
                    return None
                started = beat.now(started)
                time.sleep(0.2)
            return started
        except (OSError, remote.ClientGone):
            return None
        finally:
            with desk.lock:
                desk.queued -= 1
            for server in servers:
                desk.urgent[server] -= urgent

    def turn(self, server, where, name, body, data, more, started, watch=None):
        """the request goes to this server, or first to the other PC that has the same model. None: done; else what the next server is to do:
        (request, has the client got a part of the answer?). more: there is a next one"""
        desk = self.desk
        other = desk.far.get(server)
        if other:
            other.why = ""
        # an agent with a time limit goes through relay(), where the clock is; a reply that the pool makes itself through pools_loop
        if other and not pools_loop.wanted(self, body) and not (self.agent and self.agent[1].get("max_seconds")) and not started and self.path.split("?")[0] in remote.TEXT and other.first(body, desk.running.get(server, 0) if server in desk.ready else None):
            self.record.goes(server + " (other PC)")
            left = other.answer(self, self.path, body)
            self.record.done("it broke off there" if left else None)
            if not left:
                return None
            body, started = left
            if body is None:
                return self.fail(started, NO_REST)
            data, watch = json.dumps(body).encode(), None
        if other and other.why:
            self.record.left = self.record.left + [(server + " (other PC)", other.why)]
        while not (taken := desk.take(server, self.urgent)):
            if more:  # the next one behind this name
                return body, started
            if taken is None:
                return self.fail(started, "the pool %s is not running%s" % (name, self.why_not(server)))
            started = self.wait_for_place([server], body, started)
            if started is None:
                return None
        if self.marks:
            desk.spread.note(server, self.marks)
        try:
            if pools_loop.wanted(self, body):
                if isinstance(where, External):  # the pool answers tool calls in between: which provider it was is not seen then
                    came_from_outside(self.record, None, self.agent[0] if self.agent else self.person or "-")
                headers, out = for_server(where, body, data)
                return pools_loop.reply(self, server, lambda: connect(where), headers, out, started, body, more)
            if server not in desk.split:
                self.sat = 0  # seconds this request has waited for a provider that said when to come back
                return self.relay(server, where, data, started, name, body, more, watch)
            return self.over_pcs(server, where, data, started, name, body, more, watch)
        finally:
            desk.count(server, -1)

    def why_not(self, server):
        """' (SERVER: why)' for a server on another PC of which we know why it is not asked, else ''"""
        why = self.desk.away.get(server)
        return " (%s: %s)" % (server, why) if why else ""

    def over_pcs(self, server, where, data, started, name, body, more, watch):
        """as relay(), for a model over several PCs: it starts anew when a game takes one of them, and the answer goes on where it stopped"""
        until = None  # BACK_WAIT is for the request, not for each of the tries
        for tries in (2, 1, 0):  # as if there was a next server: what it has answered is kept, to go on from there
            left = self.relay(server, where, data, started, name, body, more or tries > 0, watch)
            if not left or more or not tries:
                return left
            body, started = left
            data, watch = json.dumps(body).encode(), None
            until = until or time.monotonic() + BACK_WAIT
            started = self.wait_back(server, where, body, started, until)
            if started is None:
                return None

    def wait_back(self, server, where, body, started, until):
        """wait until the engine of this model answers again. As wait_for_model()"""
        beat = Beat(self, body, server)
        try:
            while self.desk.alive.get(server) and not dual.healthy(where):
                if front.gone(self.connection):
                    return None
                if time.monotonic() >= until:  # a model over several PCs cannot compute without each part of it
                    return self.fail(started, "%s, one model over several PCs, did not come back within %d s: a PC of it is gone or it is still loading "
                                              "(bin/bun-engine logs pool)" % (server, BACK_WAIT))
                started = beat.now(started)
                time.sleep(1)
            return started
        except (OSError, remote.ClientGone):
            return None

    def busy(self, name, server):
        """a 429 when too many requests are at this model at once (POOLS_QUEUE): a short Retry-After and the rate-limit headers, so a client backs off"""
        data = json.dumps({"error": {"message": "the pool %s is busy: too many requests at once, retry shortly" % name, "type": "rate_limit_error", "code": 429}}).encode()
        self.send_response(429)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Retry-After", "2")
        limit, left = self.desk.capacity(server)
        self.send_header("x-ratelimit-limit-requests", str(limit))
        self.send_header("x-ratelimit-remaining-requests", str(left))
        self.end_headers()
        self.wfile.write(data)

    def head(self, kind, code=200, wait=None, server=None):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        if wait and wait.isdigit():
            self.send_header("Retry-After", wait)
        if server is not None and not self.only and server in self.desk.places.most and self.desk.limits(server)[0] > 0:
            limit, left = self.desk.capacity(server)
            self.send_header("x-ratelimit-limit-requests", str(limit))
            self.send_header("x-ratelimit-remaining-requests", str(left))
        self.end_headers()

    def fail(self, started, text):
        if not started:
            return self.refuse(503, text)
        if self.record:
            self.record.refused(text)
        try:  # the client is reading a stream already
            self.wfile.write(b"data: %s\n\n" % json.dumps({"error": {"message": text, "type": "server_error", "code": 503}}).encode())
        except OSError:
            pass

    def send(self, data):
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except OSError:
            raise remote.ClientGone

    def relay(self, server, where, data, started, name, body, more, watch=None):
        """the answer of that server goes to the client. None: done; else as turn(): it is not there, or its answer broke off (a game on that PC,
        the network) and the next server goes on with it"""
        # a broken answer: an engine that can goes on in the reply itself, the others get the new message that asks for the rest
        own = body.own(self.desk.native.get(server) if isinstance(where, int) else None) if isinstance(body, remote.Rest) else None
        plain = data
        headers, data = for_server(where, own or body, json.dumps(own).encode() if own else data)
        path, upstream, record, why, flight = self.path.split("?")[0], None, self.record, None, None
        record.goes(server)
        most, clock = self.agent and self.agent[1].get("max_seconds"), Clock(None, None)
        if most and self.deadline is None:  # from here on; a wait for a place or a model does not count
            self.deadline = time.monotonic() + most
        def listen(own):  # what the client has got of a streamed answer, so that another server can go on with it
            if not (more and body.get("stream") is True and path in remote.TEXT):
                return None
            return remote.Heard(path, body if isinstance(body, remote.Rest) and (own or body.text) else None)
        heard = listen(own)
        try:
            upstream, clock, flight = self.hand_over(server, where, data, headers)
            r = users.answer_for(self.connection, upstream)
            if r and own and r.status not in (200, 429, 502, 503):  # it does not take that: ask the other way
                print("%-8s: refuses to go on in the unfinished reply (HTTP %d), it is asked for the rest instead" % (server, r.status), flush=True)
                clock.stop()
                upstream.close()
                heard = listen(None)
                headers, data = for_server(where, body, plain)
                upstream, clock, flight = self.hand_over(server, where, data, headers, flight)
                r = users.answer_for(self.connection, upstream)
            if not r:
                why = "the client left"
                return None
            record.status = r.status
            if isinstance(where, External) and r.status == 200:
                came_from_outside(record, r, self.agent[0] if self.agent else self.person or "-")
            if more and (r.status in (429, 502, 503) or started and r.status != 200):  # its model is not there (a game, still loading) or it is full
                return body, started
            if (again := self.sat_out(r, where, server, body, started, more)) is not None:
                return self.relay(server, where, plain, again, name, body, more, watch)
            if started and r.status != 200:
                return self.fail(True, "the pool %s refuses to go on (HTTP %d)" % (name, r.status))
            if r.status != 200:
                heard = watch = None
            if not started:
                try:
                    self.head(r.getheader("Content-Type", "application/json"), r.status, r.getheader("Retry-After") if isinstance(where, External) else None, server=server)
                except OSError:
                    raise remote.ClientGone
                started = True
            self.pour(r, heard, watch, flight)
            if clock.hit:
                return self.too_long(started)
        except remote.ClientGone:
            why = "the client left"
            return None  # closing our side stops the engine's answer
        except (OSError, http.client.HTTPException):
            if clock.hit:
                return self.too_long(started)
            why = None if heard and heard.done else flight.cut if flight and flight.cut else "the server broke off" if record.status else "the server does not answer"
            record.done(why)
            return self.broke_off(server, where, name, body, more, started, heard)
        finally:
            if flight:
                self.desk.flights.drop(server, flight)
            clock.stop()
            record.done(why)
            if upstream:
                upstream.close()
        return None

    def hand_over(self, server, where, data, headers, flight=None):
        """the request goes to that server: (the connection, the clock of the agent's time limit, and for a server on another PC what keeps an eye on
        it, as it may hang without closing anything)"""
        upstream = connect(where)
        upstream.request("POST", self.path, data, headers)
        sock = getattr(upstream, "sock", None)
        if flight:
            flight.sock = sock
        elif sock and not isinstance(where, (int, External)):
            flight = self.desk.flights.add(server, sock)
        return upstream, Clock(self.deadline, sock), flight

    def pour(self, r, heard, watch, flight):
        """the answer goes to the client piece by piece. OSError: it is not complete"""
        pieces = Pieces(heard)
        while chunk := r.read1(65536):
            if flight:
                flight.heard()
            chunk = pieces.add(chunk)
            self.send(chunk)
            self.record.add(chunk)
            if watch:
                watch.add(chunk)
        if flight and flight.cut and not (heard and heard.done):  # a cut connection reads like an answer that ended
            raise OSError(flight.cut)
        if last := pieces.end():
            self.send(last)
        if watch:
            watch.end()

    def sat_out(self, r, where, server, body, started, more):
        """a provider on the internet said 503 and when to come back (Retry-After): waited for, as far as its entry allows ("wait", 0 unless set) and no
        other server is behind this name. -> None: not waited; else has the client got the head of the stream?"""
        after = r.getheader("Retry-After") or ""
        if r.status != 503 or more or not isinstance(where, External) or not after.isdigit():
            return None
        pause = max(int(after), 1)
        if self.sat + pause > where.wait or self.deadline and time.monotonic() + pause >= self.deadline:
            return None
        self.sat += pause
        self.record.done("HTTP 503, asked again in %d s" % pause)  # this try is over: the next one is counted anew
        beat, end = Beat(self, body, server), time.monotonic() + pause
        try:
            while (left := end - time.monotonic()) > 0:
                if front.gone(self.connection):
                    raise remote.ClientGone
                started = beat.now(started)
                time.sleep(min(left, 0.5))
        except OSError:
            raise remote.ClientGone
        return started

    def too_long(self, started):
        """the answer is over the agent's time: it is not sent on to another server"""
        self.record.done(TOO_LONG)
        said = {"error": {"message": "the answer was cut off: " + TOO_LONG, "type": "timeout_error"}}
        try:
            if started:
                self.wfile.write(b"data: %s\n\n" % json.dumps(said).encode())
            else:
                self.answer(408, said)
        except OSError:
            pass

    def broke_off(self, server, where, name, body, more, started, heard):
        """the server is not there or stopped in the middle: as relay()"""
        if heard and heard.done:
            return None
        if not isinstance(where, int) and not (heard and heard.steps):
            self.desk.alive[server] = False  # until it answers again (up)
        if more and not started:
            return body, False
        if not heard:
            return self.fail(started, "the pool %s does not answer yet%s" % (name, self.why_not(server)))
        rest = heard.rest(body)
        if rest is None:
            return self.fail(True, NO_REST)
        print("%-8s: broke off, the next one goes on" % server, flush=True)
        return rest, True


class Server(ThreadingHTTPServer):
    daemon_threads = True

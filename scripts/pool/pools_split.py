"""A large embedding job to a name for several PCs or models (an "among"): the texts of one request to /v1/embeddings go to all of them at once, in parts, and
the vectors come back as one answer, in the order of the texts. One that is faster takes more parts; one that fails gives its part to the others. Every name
of the "among" has to run the same embedding model: that holds without this too, as each request can go to any of them."""
import collections
import http.client
import json
import threading
import time

import front
from pools_plan import External

PART = 32  # texts of one part
FROM = 2 * PART  # fewer texts go to one of them, as ever


def wanted(path, body, servers):
    """is this a request whose texts are divided? servers: [(name, where)]. Never one of them on the internet"""
    texts = body.get("input")
    return (path.split("?")[0] == "/v1/embeddings" and len(servers) > 1 and isinstance(texts, list) and len(texts) >= FROM
            and all(isinstance(t, (str, list)) for t in texts) and not any(isinstance(w, External) for _, w in servers))


class Job:
    """the parts of one request and what came back for them"""

    def __init__(self, desk, path, body, ask, gone, urgent):
        self.desk, self.path, self.body, self.ask, self.gone, self.urgent = desk, path, body, ask, gone, urgent
        texts = body["input"]
        self.parts = collections.deque((i, texts[i:i + PART]) for i in range(0, len(texts), PART))
        self.got, self.did, self.failed = {}, collections.Counter(), {}  # {first text of a part: answer}, {name: texts}, {name: why}
        self.refused, self.left = None, False  # (status, bytes) of a server that does not take the request; the client is gone

    def one(self, server, where, start, texts):
        """this part at this server; False: it does not take parts any more"""
        try:
            status, data = self.ask(server, where, self.path, dict(self.body, input=texts))
        except (OSError, http.client.HTTPException, ValueError):
            status, data = 0, b""
        if 400 <= status < 500 and status != 429:  # the request itself: no other one takes it either
            self.refused = status, data
            return False
        try:
            answer = json.loads(data) if status == 200 else None
            if sorted(d["index"] for d in answer["data"]) != list(range(len(texts))):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.failed[server] = "HTTP %d" % status if status else "does not answer"
            return False
        self.got[start] = answer
        self.did[server] += len(texts)
        return True

    def work(self, server, where):
        while self.parts and not (self.refused or self.left):
            if self.gone():
                self.left = True
                return
            taken = self.desk.take(server, self.urgent)
            if taken is None:
                self.failed[server] = "not running"
                return
            if not taken:  # full: the part stays where another server can take it
                time.sleep(0.2)
                continue
            try:
                try:
                    start, texts = self.parts.popleft()
                except IndexError:
                    return
                if not self.one(server, where, start, texts):
                    self.parts.appendleft((start, texts))
                    return
            finally:
                self.desk.count(server, -1)

    def run(self, servers):
        """True: every part has its answer"""
        while self.parts and servers and not (self.refused or self.left):  # again where one failed after the others had finished
            threads = [threading.Thread(target=self.work, args=x, daemon=True) for x in servers]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            servers = [x for x in servers if x[0] not in self.failed]
        return not (self.parts or self.refused or self.left) and sum(self.did.values()) == len(self.body["input"])  # never a short answer

    def merged(self):
        """one answer for all; "usage" in front, where the pool's log looks"""
        data, usage, first = [], collections.Counter(), None
        for start, answer in sorted(self.got.items()):
            first = first or answer
            usage.update({k: v for k, v in (answer.get("usage") or {}).items() if isinstance(v, int)})
            data += [dict(d, index=start + d["index"]) for d in sorted(answer["data"], key=lambda d: d["index"])]
        return json.dumps({"object": "list", "model": first.get("model"), "usage": dict(usage), "data": data}).encode()


def asking(connect, for_server, flights):
    """-> ask(server, where, path, body): (status, the whole answer) of one server; connect and for_server are the pool's (pools_server.py).
    flights: the pool's, so that a part at a PC that hangs is taken from it as every request is (pools_members.py)"""
    def ask(server, where, path, body):
        headers, data = for_server(where, body, json.dumps(body).encode())
        c = connect(where, timeout=600)
        flight = None if isinstance(where, int) else flights.add(server, c.sock)
        try:
            c.request("POST", path, data, headers)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            if flight:
                flights.drop(server, flight)
            c.close()
    return ask


def answer(handler, name, body, servers, connect, for_server):
    """the whole request: asks, and gives the client one answer"""
    ask = asking(connect, for_server, handler.desk.flights)
    job = Job(handler.desk, handler.path, body, ask, lambda: front.gone(handler.connection), handler.urgent)
    record = handler.record
    record.goes(servers[0][0])
    done = job.run(list(servers))
    if job.left:
        return record.done("the client left")
    if not done and not job.refused:
        why = ", ".join("%s: %s" % x for x in job.failed.items())
        return handler.fail(False, "the pool %s is not running%s" % (name, " (%s)" % why if why else ""))
    status, out = (200, job.merged()) if done else job.refused
    record.status = status
    record.add(out)
    handler.desk.book.note("#%d %s: %d texts divided: %s%s" % (record.number, name, len(body["input"]), ", ".join("%s %d" % x for x in job.did.items()),
                           "".join("; %s stopped (%s)" % x for x in job.failed.items())), handler.person)
    try:
        handler.head("application/json", status)
        handler.wfile.write(out)
    except OSError:
        return record.done("the client left")
    record.done()

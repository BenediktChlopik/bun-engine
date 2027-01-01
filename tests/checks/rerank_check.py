#!/usr/bin/env python3
"""scripts/servers/rerank.py against a stand-in of llama-server: no model is needed. The stand-in scores a text by the words it shares with the question."""
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import rerank  # noqa: E402

failed = []


def check(name, ok, more=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(more)[:2000]), flush=True)
    if not ok:
        failed.append(name)


def words(text):
    return set(re.findall(r"\w{3,}", text.lower()))


class Standin(BaseHTTPRequestHandler):
    mode, asked = "good", []

    def log_message(self, *a):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200, {"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Standin.asked.append(body)
        if self.mode == "slow":
            time.sleep(1)
        if self.mode == "error":
            return self.reply(501, {"error": "no --reranking"})
        q = words(body["query"])
        scores = [1e-23 if self.mode == "broken" else len(q & words(d)) / (len(q) or 1) for d in body["documents"]]
        results = sorted(({"index": i, "relevance_score": s} for i, s in enumerate(scores)), key=lambda r: -r["relevance_score"])
        if self.mode == "short":
            results = results[:1]
        self.reply(200, {"results": results})


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, address):  # the client that gave up
        pass


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def order_checks(port):
    items = ["a note about lunch", "nothing here", "the port of the diet server is set in ports"]
    query = "which port has the diet server"
    got = rerank.Reranker(port).order(query, items)
    check("the passage that fits goes first, equal ones keep their place", got == [items[2], items[0], items[1]], got)
    check("only the first MOST are read, the rest keep their place", rerank.Reranker(port, most=2).order(query, items) == items)
    pairs = [(t, i) for i, t in enumerate(items)]
    got = rerank.Reranker(port).order(query, pairs, text=lambda x: x[0])
    check("any kind of item, with its text", got[0] == pairs[2], got)
    Standin.asked.clear()
    rerank.Reranker(port).order("x" * 5000 + " end", ["y" * 5000, "z"])
    sent = Standin.asked[-1]
    check("a long question keeps its end, a long passage its beginning",
          len(sent["query"]) == rerank.QUERY and sent["query"].endswith(" end") and len(sent["documents"][0]) == rerank.TEXT, sent["query"][-20:])
    for mode, name in (("error", "an error"), ("short", "an answer with scores missing"), ("broken", "a model without its last layer")):
        Standin.mode = mode
        r = rerank.Reranker(port)
        check("%s: the order as found" % name, r.order(query, items) is items)
        Standin.mode, before = "good", len(Standin.asked)
        check("... and it is not asked again right away", r.order(query, items) is items and len(Standin.asked) == before)
    Standin.mode = "slow"
    t0, r = time.monotonic(), rerank.Reranker(port, wait=0.2, rest=0)
    check("too slow: the order as found, after the wait", r.order(query, items) is items and time.monotonic() - t0 < 0.8)
    Standin.mode = "good"
    check("... after the rest it is asked again", r.order(query, items)[0] == items[2])


def setup_checks(port, d):
    nothing = free_port()
    r = rerank.Reranker(nothing)
    check("no server: the order as found", r.order("one two", ["a", "b"]) == ["a", "b"])
    check("no model: nothing is started", rerank.setup(nothing, model=d + "/none.gguf", binary=sys.executable) == (None, None))
    open(d + "/model.gguf", "w").close()
    check("no llama-server: nothing is started", rerank.setup(nothing, model=d + "/model.gguf", binary=d + "/none") == (None, None))
    got, process = rerank.setup(port, model=d + "/none.gguf")
    check("a server that answers already is used", got is not None and process is None)
    with open(d + "/llama-server", "w") as f:
        f.write('#!/bin/sh\necho "$CUDA_VISIBLE_DEVICES|$*" > "%s/called"\nexec sleep 30\n' % d)
    os.chmod(d + "/llama-server", 0o700)
    got, process = rerank.setup(nothing, model=d + "/model.gguf", binary=d + "/llama-server")
    try:
        for _ in range(100):
            if os.path.isfile(d + "/called") and os.path.getsize(d + "/called"):
                break
            time.sleep(0.05)
        called = open(d + "/called").read()
        check("llama-server is started as a reranker, without a card, on this PC",
              got is not None and called.startswith("|-m " + d + "/model.gguf --reranking") and "-ngl 0" in called and "--host 127.0.0.1" in called, called)
    finally:
        rerank.stop(process)
    check("stop ends it", process.wait(timeout=10) is not None)


def main():
    server = Server(("127.0.0.1", 0), Standin)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    order_checks(server.server_port)
    with tempfile.TemporaryDirectory() as d:
        setup_checks(server.server_port, d)
    server.shutdown()
    print("%d failed" % len(failed) if failed else "all ok")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())

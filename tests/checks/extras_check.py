#!/usr/bin/env python3
"""Check that the switches are hooked in: --trim, --recall with it, --memory, --tool-repair and --rerank of "diet", the same and "math" as settings of an
agent of the pool, and voice telling a server behind it which device asks. The modules have checks of their own. Through the real servers, with a stand-in
for the model: nothing is downloaded, no model runs. python3 tests/checks/extras_check.py"""
import contextlib
import http.client
import io
import json
import os
import socket
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401

TMP = tempfile.mkdtemp()
os.environ["CHATS_DIR"], os.environ["SOURCES_DIR"] = TMP + "/chats", TMP + "/diet/sources"
os.environ.pop("Q4_HOST", None)
import diet  # noqa: E402
import diet_chats  # noqa: E402
import diet_extras  # noqa: E402
import diet_sources  # noqa: E402
import diet_trim  # noqa: E402
import front  # noqa: E402
import math_tool  # noqa: E402
import pools  # noqa: E402
import pools_agents  # noqa: E402
import pools_context  # noqa: E402
import ports  # noqa: E402
import voice  # noqa: E402

LONG = "".join("line %d of the build output, step %s\n" % (i, "abcdefg"[i % 7]) for i in range(200)) + "NEEDLE at the very end\n"
MIDDLE = LONG.replace("line 100 of", "the secret word is marzipan, line 100 of")
READ = {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}}}
HI = [{"role": "user", "content": "hi"}]
failed = []


def check(name, ok, *notes):
    print("%-4s %s" % ("ok" if ok else "FAIL", name), file=sys.__stdout__, flush=True)
    if not ok:
        failed.append(name)
        for n in notes:
            print("     %.600r" % (n,), file=sys.__stdout__, flush=True)


def call(name, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}]}


class Model(BaseHTTPRequestHandler):
    """answers with the messages in self.server.says, then "done"; keeps what it was asked"""
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data": [{"id": "m"}]}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.asked.append((body, self.headers.get("X-Forwarded-For")))
        message = self.server.says.pop(0) if self.server.says else {"role": "assistant", "content": "done"}
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        self.send_response(200)
        if not body.get("stream"):
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            return self.wfile.write(json.dumps({"choices": [{"index": 0, "message": message, "finish_reason": finish}],
                                                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}).encode())
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        delta = dict(message, tool_calls=[dict(c, index=i) for i, c in enumerate(message.get("tool_calls") or [])])
        for d, f in ((delta, None), ({}, finish)):
            self.wfile.write(b"data: " + json.dumps({"id": "x", "choices": [{"index": 0, "delta": d, "finish_reason": f}]}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


def up(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def post(port, body, path="/v1/chat/completions", **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", path, json.dumps(body).encode(), dict({"Content-Type": "application/json"}, **headers))
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def chat(result):
    return [{"role": "user", "content": "run the build"}, call("read", '{"path": "log"}'), {"role": "tool", "tool_call_id": "c1", "content": result}]


@contextlib.contextmanager
def through_diet(model, recall=False, **switches):
    """a diet with these switches in front of the stand-in"""
    d = diet.Diet(diet.Memory(TMP + "/diet/memory.sqlite", None), 16384, 25, recall)
    d.parameters = diet_trim.PARAMETER if switches.get("trim") and recall else None
    s = up(diet.server("127.0.0.1", 0, "http://127.0.0.1:%d/v1" % model.server_port, d, True, False, None, diet_extras.Extras(**switches)))
    try:
        yield s.server_port
    finally:
        s.shutdown()
        s.server_close()


def asked(model, says=()):
    model.asked[:], model.says[:] = [], list(says)
    return model.asked


def diet_checks(model):
    with through_diet(model) as port:
        seen = asked(model)
        post(port, {"messages": chat(LONG), "tools": [READ]})
        check("diet without switches: the chat as it came", seen[0][0] == {"messages": chat(LONG), "tools": [READ]}, seen)
    with through_diet(model, trim=1000) as port:
        seen = asked(model)
        post(port, {"messages": chat(LONG), "tools": [READ]})
        text = seen[0][0]["messages"][2]["content"]
        check("--trim: the result is shortened, its end stays, no tool added", text.startswith(diet_trim.MARK) and len(text) < 1500 and "NEEDLE" in text
              and "run the tool again" in text and seen[0][0]["tools"] == [READ], text)
        seen = asked(model)
        post(port, {"max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": LONG}]}]}, "/v1/messages")
        check("... over /v1/messages too", len(seen[0][0]["messages"][0]["content"][0]["content"]) < 1500, seen)
    key = diet_trim.key_of(MIDDLE)
    for stream in (False, True):
        with through_diet(model, recall=True, trim=1000) as port:
            seen = asked(model, [call("recall", json.dumps({"result": key}))])
            code, data = post(port, {"messages": chat(MIDDLE), "tools": [READ], "stream": stream})
            first = seen[0][0]["messages"][2]["content"]
            check("--trim --recall (stream %s): the model gets a whole result by its id, the program only the answer" % stream,
                  code == 200 and "marzipan" not in first and 'recall(result="%s")' % key in first and len(seen) == 2 and "marzipan" in seen[1][0]["messages"][-1]["content"]
                  and b"done" in data and b"recall" not in data, data, len(seen), first[:200])
            seen = asked(model)
            post(port, {"messages": HI, "stream": stream})
            tool = (seen[0][0].get("tools") or [{}])[0].get("function", {})
            check("... the tool is there from the first request on", tool.get("name") == "recall" and "result" in tool["parameters"]["properties"], seen)
    with through_diet(model, repair=True) as port:
        seen = asked(model, [call("read", '{"path": "a",}')])
        code, data = post(port, {"messages": HI, "tools": [READ]})
        got = json.loads(data)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        check("--tool-repair: a broken call is mended", json.loads(got) == {"path": "a"}, data)


def memory_checks(model):
    memory = diet_chats.Memory(TMP + "/chats")
    with through_diet(model, memory=memory) as port:
        seen = asked(model)
        post(port, {"messages": [{"role": "user", "content": "My greyhound is called Zanzibar."}]})
        ask = {"messages": [{"role": "user", "content": "What is my greyhound called?"}]}
        post(port, ask)
        check("--memory: a new chat gets what the earlier one said", "Zanzibar" in seen[1][0]["messages"][-1]["content"], seen)
        post(port, ask, **{"X-Forwarded-For": "192.168.1.9"})
        check("... and another device does not", seen[2][0] == ask, seen[2])


def voice_checks(model):
    seen = asked(model)
    a, b = socket.socketpair()
    came = front.forwarded("192.168.1.9")["X-Forwarded-For"]
    with contextlib.suppress(front.NoAnswer):
        list(voice.Engine("http://127.0.0.1:%d/v1" % model.server_port).write(a, HI, came))
        list(voice.Engine("http://127.0.0.1:%d/v1" % model.server_port).write(a, HI))
    a.close()
    b.close()
    check("voice says which device asks, and without knowing it says not this PC", [x for _, x in seen] == ["192.168.1.9", "unknown"], seen)
    with through_diet(model, memory=diet_chats.Memory(TMP + "/chats")) as port:
        seen = asked(model)
        post(port, {"messages": HI}, **{"X-Forwarded-For": "192.168.1.9"})
        check("... and a diet passes that on to the server behind it", seen[0][1] == "192.168.1.9, 127.0.0.1", seen)


def pool_checks(model):
    pools_context.CONTEXT = pools_context.Context()
    math_tool.python = lambda: sys.executable
    math_tool.jepa_there = lambda: "off here"
    math_tool.solve = lambda q, jepa=None: {"read": q["expr"], "result": "42", "proof": "proven", "why": "made up", "by": "the check"}
    ports.EMBED = 1  # nothing there: by words
    door = up(pools.gate(("127.0.0.1", 0), {"m": model.server_port}, {"m": True}, True))
    door.RequestHandlerClass.desk.agents = {"back": {"model": "m", "trim": True, "trim_limit": 1000, "recall": True}, "sums": {"model": "m", "math": True},
                                            "mend": {"model": "m", "tool_repair": True}, "keeps": {"model": "m", "memory": True},
                                            "short": {"model": "m", "diet": True, "diet_budget": 2048, "recall": True}}
    port = door.server_port
    key = diet_trim.key_of(MIDDLE)
    for stream in (False, True):
        seen = asked(model, [call("recall", json.dumps({"result": key}))])
        code, data = post(port, {"model": "back", "messages": chat(MIDDLE), "tools": [READ], "stream": stream})
        check("agent trim + recall (stream %s): the pool answers the call" % stream, code == 200 and len(seen) == 2 and "marzipan" in seen[1][0]["messages"][-1]["content"]
              and "marzipan" not in seen[0][0]["messages"][2]["content"] and b"done" in data and b"recall" not in data, code, data, seen[:1])
        seen = asked(model, [call("math", json.dumps({"op": "value", "expr": "6*7"}))])
        code, data = post(port, {"model": "sums", "messages": HI, "stream": stream})
        check("agent math (stream %s): the pool runs the tool" % stream, code == 200 and len(seen) == 2 and "42" in seen[1][0]["messages"][-1]["content"]
              and b"done" in data and b'"math"' not in data, code, data, seen[-1:])
    long = [{"role": "user", "content": "Start."}]
    for i in range(20):
        long += [{"role": "assistant", "content": "note %d " % i + "word " * 150}, {"role": "user", "content": "go on %d" % i}]
    seen = asked(model, [call("recall", '{"message": 2}')])
    code, data = post(port, {"model": "short", "messages": long})
    check("agent diet + recall: the pool gets a left-out message back for the model", code == 200 and len(seen) == 2 and len(seen[0][0]["messages"]) < len(long)
          and "note 0 " in seen[1][0]["messages"][-1]["content"] and b"done" in data, data, len(seen))
    seen = asked(model, [call("read", '{"path": "a",}')])
    code, data = post(port, {"model": "mend", "messages": HI, "tools": [READ]})
    check("agent tool_repair: a broken call is mended", code == 200 and json.loads(json.loads(data)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"path": "a"}, data)
    seen = asked(model)
    post(port, {"model": "keeps", "messages": [{"role": "user", "content": "The heron lives at the weir."}]})
    ask = [{"role": "user", "content": "Where does the heron live?"}]
    post(port, {"model": "keeps", "messages": ask})
    post(port, {"model": "keeps", "messages": ask}, **{"X-Forwarded-For": "192.168.1.9"})
    check("agent memory: this PC gets the earlier chat, another device does not", "weir" in seen[1][0]["messages"][-1]["content"] and seen[2][0]["messages"] == ask, seen[1:])
    door.shutdown()
    door.server_close()
    for bad in ({"recall": True}, {"rerank": True}, {"math": True, "max_seconds": 5}, {"trim_limit": 5}):
        try:
            pools_agents.check_one("x", dict(bad, model="m"))
            check("refused: %s" % bad, False)
        except pools_agents.Wrong:
            check("refused: %s" % bad, True)


class Backwards:
    """a reranker that puts the last first"""
    def order(self, query, items, text=str):
        return list(reversed(items))


def rerank_checks():
    d = diet.Diet(diet.Memory(TMP + "/diet/rerank.sqlite", None), 16384, 25)
    pieces = [diet.Piece(bytes([i]), i, "user", text) for i, text in enumerate(("harbour harbour tide", "harbour", "nothing of it"))]
    best = lambda: [p.at for p in d.pick(pieces, ["harbour tide"], 20, least=0.1)]
    plain = best()
    d.reranker = Backwards()
    check("rerank: only what is above the threshold is ordered anew", plain == [0] and best() == [1], plain, best())
    diet_sources.save_registry({"code": {"on": True, "key": "k"}})
    diet_sources.Store().put("code", [("a.md", "harbour tide table"), ("b.md", "harbour wall"), ("c.md", "bananas")])
    sources = diet_sources.Sources()
    plain = [h.doc for h in sources.lookup("harbour tide")]
    sources.reranker = Backwards()
    check("... the sources too", [h.doc for h in sources.lookup("harbour tide")] == plain[::-1] and "c.md" not in plain, plain)


def main():
    model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    model.asked, model.says = [], []
    up(model)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):  # what the servers say; check() writes past it
        diet_checks(model)
        memory_checks(model)
        voice_checks(model)
        pool_checks(model)
        rerank_checks()
    check("no text of a chat in the servers' log", not any(w in log.getvalue() for w in ("Zanzibar", "heron", "marzipan")), log.getvalue()[-600:])
    model.shutdown()
    raise SystemExit("%d failed" % len(failed) if failed else 0)


if __name__ == "__main__":
    main()

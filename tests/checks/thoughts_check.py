#!/usr/bin/env python3
"""bun-engine thoughts, with a stand-in engine and a stand-in embedding model: that circles in other words are counted, that the stream comes
through byte for byte without --act, that with it the answer is asked for without thinking, and that everything else passes through."""
import http.client
import http.server
import json
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401
import thoughts  # noqa: E402

failed, asked = [], []
MEANINGS = ("colour", "size", "price", "weight", "name", "age", "place", "time", "shape", "sound", "smell", "taste", "speed", "power")


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  %r" % (got,)), flush=True)
    if not ok:
        failed.append(name)


def paragraph(word, i):
    return "Wait, let me think about the %s once more, take %d. " % (word, i) + "x" * 180 + "\n\n"


ROUND = [paragraph("colour", i) if i % 2 else paragraph("size", i) for i in range(40)]  # the same two thoughts again and again
AHEAD = [paragraph(w, i) for i, w in enumerate(MEANINGS)]                              # a new one each time


def chunk(who, delta):
    return b"data: %s\n\n" % json.dumps({"id": who, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta}]}).encode()


class Engine(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.reply({"status": "ok", "data": [{"id": "stand-in"}]})

    def reply(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        ask = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        asked.append((ask, dict(self.headers)))
        if not ask.get("stream"):
            return self.reply({"choices": [{"message": {"content": "whole"}}]})
        thinks = (ask.get("chat_template_kwargs") or {}).get("enable_thinking") is not False and (ask.get("thinking_budget") != 1 or ask["model"] == "deaf")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            who = "first" if thinks else "second"
            self.wfile.write(chunk(who, {"role": "assistant"}))
            for text in (ROUND if ask["messages"][0]["content"] == "loop" else AHEAD) if thinks else []:
                self.wfile.write(chunk(who, {"reasoning_content": text}))
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(chunk(who, {"content": "the answer"}) + b"data: [DONE]\n\n")
        except OSError:
            pass


class Embed(Engine):
    def do_POST(self):
        text = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"][0]
        self.reply({"data": [{"index": 0, "embedding": [1.0 if w in text else 0.0 for w in MEANINGS]}]})


def up(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1]


def ask(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method, path, None if body is None else json.dumps(body), headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def chat(word, **more):
    return dict({"model": "m", "stream": True, "messages": [{"role": "user", "content": word}]}, **more)


def events(data):
    return [json.loads(x[6:]) for x in data.split(b"\n") if x.startswith(b"data: {")]


def said(data, key):
    return "".join(e["choices"][0]["delta"].get(key, "") for e in events(data) if e.get("choices"))


def settle(srv, replies):
    for _ in range(200):
        if srv.counts["replies"] >= replies:
            return
        time.sleep(0.02)


def pieces():
    whole, rest = thoughts.paragraphs("short\n\n" + "a" * 250 + "\n\nend")
    check("paragraphs: a short one joins the next, the rest waits", whole == ["short\n\n" + "a" * 250] and rest == "end", (whole, rest))
    whole, rest = thoughts.paragraphs("word " * 700)
    check("paragraphs: a text without breaks is cut", len(whole) >= 2 and all(len(x) <= thoughts.LONG for x in whole) and len(rest) <= thoughts.LONG, [len(x) for x in whole])
    c = thoughts.Circles(0.9, 3, 10)
    got = [c.add(v) for v in ([1, 0], [1, 0], [0, 1], [0, 1])]
    check("circles: the paragraph just before does not count", got == [False] * 4 and sum(c.back) == 0, (got, c.back))


def counting(port, srv, engine):
    del asked[:]
    code, data = ask(port, "POST", "/v1/chat/completions", chat("loop"))
    direct = ask(engine, "POST", "/v1/chat/completions", chat("loop"))[1]
    settle(srv, 1)
    check("without --act the stream is the engine's, byte for byte", code == 200 and data == direct, (code, len(data), len(direct)))
    check("circles are counted", srv.counts == {"replies": 1, "circles": 1, "ended": 0}, srv.counts)
    ask(port, "POST", "/v1/chat/completions", chat("ahead"))
    settle(srv, 2)
    check("thinking that goes on is not counted as circles", srv.counts == {"replies": 2, "circles": 1, "ended": 0}, srv.counts)
    code, data = ask(port, "GET", "/thoughts")
    check("GET /thoughts", code == 200 and json.loads(data)["circles"] == 1, data)


def acting(port, srv):
    del asked[:]
    code, data = ask(port, "POST", "/v1/chat/completions", chat("loop", chat_template_kwargs={"other": 1}), {"Authorization": "Bearer k"})
    settle(srv, 1)
    check("--act: the thinking ends before the engine's end", code == 200 and 0 < len(said(data, "reasoning_content")) < len("".join(ROUND)), len(said(data, "reasoning_content")))
    check("--act: the answer follows, and the stream ends", said(data, "content") == "the answer" and data.rstrip().endswith(b"[DONE]"), data[-200:])
    check("--act: one id in the whole stream", {e["id"] for e in events(data)} == {"first"}, {e.get("id") for e in events(data)})
    first, second = asked[0][0], asked[-1][0]
    check("--act: asked again, the thinking closed at once and what begins the prompt as it was", len(asked) == 2 and second == dict(first, thinking_budget=1, reasoning_budget_tokens=1), (len(asked), second))
    check("the program's headers go on, and that it came through a server", asked[0][1].get("Authorization") == "Bearer k" and "X-Forwarded-For" in asked[0][1], asked[0][1])
    check("--act: counted", srv.counts == {"replies": 1, "circles": 1, "ended": 1}, srv.counts)
    del asked[:]
    code, data = ask(port, "POST", "/v1/chat/completions", chat("ahead"))
    check("--act leaves thinking that goes on alone", len(asked) == 1 and said(data, "reasoning_content") == "".join(AHEAD), len(asked))


def deaf(port):
    del asked[:]
    code, data = ask(port, "POST", "/v1/chat/completions", chat("loop", model="deaf", reasoning_effort="low", chat_template_kwargs={"reasoning_effort": "low", "other": 1}))
    last = asked[-1][0]
    check("--act, an engine without that limit: then with thinking off, and no effort beside it", len(asked) == 3 and "reasoning_effort" not in last
          and "thinking_budget" not in last and last["chat_template_kwargs"] == {"other": 1, "enable_thinking": False}, (len(asked), last))
    check("... and the answer still follows", code == 200 and said(data, "content") == "the answer" and data.rstrip().endswith(b"[DONE]"), data[-200:])


def passing(port, engine, embed_down):
    del asked[:]
    code, data = ask(port, "POST", "/v1/chat/completions", dict(chat("loop"), stream=False))
    check("a reply that is not streamed passes through", code == 200 and json.loads(data)["choices"][0]["message"]["content"] == "whole", data)
    code, data = ask(port, "GET", "/v1/models")
    check("the rest of the API passes through", code == 200 and b"stand-in" in data, data)
    code, data = ask(port, "GET", "/tools")
    check("what is not the API does not", code == 404, (code, data))
    code, data = ask(port, "POST", "/v1/chat/completions", chat("loop"), {"Origin": "http://evil.example"})
    check("a web page of another site is turned away", code == 403, (code, data))
    srv = thoughts.Server(("127.0.0.1", 0), ("127.0.0.1", engine), embed_down, act=True)
    code, data = ask(up(srv), "POST", "/v1/chat/completions", chat("loop"))
    check("without the embedding model nothing is watched or changed", code == 200 and said(data, "reasoning_content") == "".join(ROUND), code)
    srv.shutdown()
    srv = thoughts.Server(("127.0.0.1", 0), ("127.0.0.1", 1), embed_down)
    port = up(srv)
    check("/health while the engine is away", ask(port, "GET", "/health")[0] == 200)
    check("a request while the engine is away: 502", ask(port, "POST", "/v1/chat/completions", chat("loop"))[0] == 502)
    srv.shutdown()


def main():
    pieces()
    engine = up(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Engine))
    embed = "http://127.0.0.1:%d/v1/embeddings" % up(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Embed))
    log = thoughts.Server(("127.0.0.1", 0), ("127.0.0.1", engine), embed)
    act = thoughts.Server(("127.0.0.1", 0), ("127.0.0.1", engine), embed, act=True)
    port = up(log)
    counting(port, log, engine)
    port_act = up(act)
    acting(port_act, act)
    deaf(port_act)
    passing(port, engine, "http://127.0.0.1:1/v1/embeddings")
    print("%d failed" % len(failed))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()

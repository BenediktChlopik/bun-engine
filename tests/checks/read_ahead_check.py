#!/usr/bin/env python3
"""scripts/servers/read_ahead.py between a made-up program and a stand-in for the engine: what goes through, what is learned from a chat, when the
engine is sent a guess and that the guess is the very request the program sends next, that a request of the program ends the reading ahead,
that wrong guesses stop the guessing, and that no file outside --files is opened. No engine, no model, no network beyond 127.0.0.1."""
import http.client
import http.server
import json
import os
import re
import select
import socket
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import read_ahead as A  # noqa: E402

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


# --- the parts without a socket -----------------------------------------------------------------------------------------------------
d = A.Dechunk()
check("a chunked body comes out whole, however it is cut", b"".join(d.feed(bytes([b])) for b in b"5\r\nhello\r\n6;x=1\r\n world\r\n0\r\n\r\n") == b"hello world" and d.at == "end")

text = "import os\n\n\ndef main():\n    return os.getcwd()\n"
numbered = "File: a.py\n" + "\n".join("%6d\t%s" % (i + 1, x) for i, x in enumerate(text.split("\n")[:-1])) + "\n(end of a.py)"
s = A.Shape.of(text, numbered, "a.py")
other = "x = 1\ny = 2\nz = 3\n"
check("a file shown with padded line numbers and lines around it: the same shape shows another file", s and s.numbered and s.width == 6 and s.sep == "\t"
      and s.render(other, "b.py") == "File: b.py\n     1\tx = 1\n     2\ty = 2\n     3\tz = 3\n(end of b.py)", vars(s) if s else None)
s = A.Shape.of(text, "\n".join("%d: %s" % (i + 1, x) for i, x in enumerate(text.split("\n"))), "a.py")
check("numbers without padding, the empty last line shown too", s and s.width == 0 and s.sep == ": " and s.last and s.render("a\nb\n", "q") == "1: a\n2: b\n3: ")
s = A.Shape.of(text, "<file>\n" + text + "</file>", "a.py")
check("a file shown as it is", s and not s.numbered and s.render(other, "b") == "<file>\n" + other + "</file>")
check("a result that is not the file (cut, or something else) gives no shape",
      A.Shape.of(text, "File: a.py\n     1\timport os\n     2\t\n[3 more lines]", "a.py") is None and A.Shape.of(text, "No such file", "a.py") is None and A.Shape.of("one line", "one line", "a") is None)

fields = {"content": "", "reasoning": "hm", "calls": [{"id": "c1", "name": "read", "arguments": '{"path":"a.py"}'}]}
ways = dict(A.echoes(fields))
check("a way that was learned from a reply without text also says how a reply with text goes back",
      dict(A.echoes(dict(fields, content="hi")))[(False, True, 1)] == {"role": "assistant", "content": "hi", "tool_calls": ways[(False, True, 1)]["tool_calls"]})
check("a reply can come back with or without its thinking, with null or empty text, the arguments as they came or written anew",
      len(ways) == 20 and sum("reasoning_content" in m for m in ways.values()) == 10 and {m["content"] for m in ways.values()} == {None, ""}
      and {m["tool_calls"][0]["function"]["arguments"] for m in ways.values()} == {'{"path":"a.py"}', '{"path": "a.py"}'})


U = A.front
ok_from = [{}, {"Host": "127.0.0.1:8080"}, {"Host": "localhost"}, {"Host": "[::1]:8080"}, {"Host": "LOCALHOST.:8080"}, {"Host": "127.0.0.1", "Origin": "http://localhost:3000"}]
no_from = [{"Host": "evil.example"}, {"Host": "127.0.0.1.evil.example"}, {"Host": ""}, {"Host": "192.168.1.5:8080"}, {"Host": "127.0.0.1", "Origin": "https://evil.example"},
           {"Host": "127.0.0.1", "Origin": "null"}, {"Host": "127.0.0.1", "Origin": "http://127.0.0.1.evil.example"}, {"Origin": "https://evil.example"}]
check("the gates without a key: a program of this PC is let in, a web page of another site is not, under whatever name it comes",
      all(U.this_pc(h) for h in ok_from) and not any(U.this_pc(h) for h in no_from), [h for h in ok_from if not U.this_pc(h)] + [h for h in no_from if U.this_pc(h)])
os.environ["BUN_ENGINE_ALLOWED_HOSTS"] = "my-pc.lan, tower"
check("BUN_ENGINE_ALLOWED_HOSTS names this PC otherwise", U.this_pc({"Host": "my-pc.lan:8080"}) and U.this_pc({"Host": "tower"}) and not U.this_pc({"Host": "evil.example"}))
del os.environ["BUN_ENGINE_ALLOWED_HOSTS"]
check("in front of an engine only its API goes on, never its owner's pages",
      all(U.passes(p) for p in ("/v1/chat/completions", "/v1/models?x=1", "/v1/messages", "/health", "/props"))
      and not any(U.passes(p) for p in ("/", "/api/sandbox/run", "/api/chats", "/api/chat?id=1", "/api/mcp/call", "/v1", "/v2/x", "/healthz", "//v1/x", "/slots")))


keys = {"tf-anna-key": "anna", "tf-ben-key": "ben"}
check("a key is found in x-api-key or after Bearer, whoever it belongs to; none, a wrong one and a part of one are nobody's",
      [U.key_name(h, keys) for h in ({"x-api-key": "tf-ben-key"}, {"Authorization": "Bearer tf-anna-key"}, {"Authorization": "bearer  tf-anna-key "}, {}, {"x-api-key": "tf-ben"},
                                     {"Authorization": "Bearer "}, {"Authorization": "tf-anna-key x"})] == ["ben", "anna", "anna", None, None, None, None]
      and U.key_name({"x-api-key": ""}, {}) is None)


class Asked:
    """a request as a server's handler holds it, for shut()"""

    def __init__(self, path, **headers):
        self.path, self.headers, self.sent = path, headers, []


def said(handler, code, text):
    handler.sent.append(code)


shut = lambda path, door, api, **h: (lambda a: (U.shut(a, door, api, refuse=said), a.sent))(Asked(path, **h))
check("the one rule of every server in front of an engine: a foreign page is shut out where no key is asked, the engine's own pages where every path would go on",
      [shut("/v1/models", True, True, Host="127.0.0.1"), shut("/v1/models", True, True, Host="evil.example"), shut("/api/chats", True, True, Host="localhost"),
       shut("/api/chats", False, False, Host="evil.example"), shut("/api/chats", False, True)] == [(False, []), (True, [403]), (True, [404]), (False, []), (True, [404])])


# --- a stand-in for the engine ------------------------------------------------------------------------------------------------------
class Engine(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), EngineHandler)
        self.asked, self.gone, self.slow, self.plan, self.plain = [], [], 0, [], False


class EngineHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        data = b'{"data":[{"id":"qwen4"}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        e = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ahead = body.get("max_tokens") == 1 and body.get("stream") is False
        e.asked.append({"path": self.path, "body": body, "key": self.headers.get("Authorization"), "ahead": ahead, "host": self.headers.get("Host"),
                        "forwarded": self.headers.get("X-Forwarded-For")})
        self.close_connection = True
        end = time.monotonic() + (e.slow if ahead or body.get("slow") else 0)
        while time.monotonic() < end:  # reading a prompt: the engine notices who hangs up
            if select.select([self.connection], [], [], 0.02)[0] and self.connection.recv(1, socket.MSG_PEEK) == b"":
                e.gone.append(ahead)
                return
        if ahead or not e.plan:
            return self.json({"choices": [{"index": 0, "message": {"role": "assistant", "content": "x"}, "finish_reason": "length"}]})
        calls, words = e.plan.pop(0)
        if not body.get("stream"):
            m = {"role": "assistant", "content": words or None, "reasoning_content": "let me see"}
            if calls:
                m["tool_calls"] = [{"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in calls]
            return self.json({"choices": [{"index": 0, "message": m, "finish_reason": "tool_calls" if calls else "stop"}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if not e.plain:
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        events = [{"role": "assistant", "content": None}, {"reasoning_content": "let me "}, {"reasoning_content": "see"}] + [{"content": w} for w in re.findall(r"\S+\s*", words)]
        for n, (i, name, args) in enumerate(calls):
            events.append({"tool_calls": [{"index": n, "id": i, "type": "function", "function": {"name": name, "arguments": ""}}]})
            events += [{"tool_calls": [{"index": n, "function": {"arguments": args[k:k + 7]}}]} for k in range(0, len(args), 7)]
        lines = ["data: " + json.dumps({"choices": [{"index": 0, "delta": x, "finish_reason": None}]}) + "\n\n" for x in events]
        lines += ["data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if calls else "stop"}]}) + "\n\n", "data: [DONE]\n\n"]
        for line in lines:
            data = line.encode()
            self.wfile.write(data if e.plain else b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
        if not e.plain:
            self.wfile.write(b"0\r\n\r\n")

    def json(self, v):
        data = json.dumps(v).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        try:
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            self.server.gone.append("late")  # hung up while the answer was written


class Program:
    """a made-up coding agent: sends the chat, runs the tools itself, sends the reply back as a client library would"""

    def __init__(self, port, tools, thinking=True, respace=False, stream=True, key="Bearer secret-key-123"):
        self.port, self.tools, self.thinking, self.respace, self.stream, self.key = port, tools, thinking, respace, stream, key
        self.msgs = [{"role": "system", "content": "You are an agent. %s" % id(self)}, {"role": "user", "content": "go"}]

    def turn(self, **more):
        """one request; adds the reply and the tool results to the chat. Returns (the body sent, seconds)"""
        body = dict({"model": "qwen4", "messages": list(self.msgs), "stream": self.stream, "max_tokens": 512, "tools": [{"type": "function", "function": {"name": "read"}}]}, **more)
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        t = time.monotonic()
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json", "Authorization": self.key, "Accept-Encoding": "gzip"})
        r = c.getresponse()
        raw = r.read().decode()
        c.close()
        content, thinking, calls = "", "", {}
        if self.stream:
            for line in raw.split("\n"):
                if line.startswith("data: ") and line != "data: [DONE]":
                    dl = json.loads(line[6:])["choices"][0]["delta"]
                    content, thinking = content + (dl.get("content") or ""), thinking + (dl.get("reasoning_content") or "")
                    for x in dl.get("tool_calls") or []:
                        call = calls.setdefault(x["index"], {"id": x.get("id"), "type": "function", "function": {"name": "", "arguments": ""}})
                        call["function"]["name"] += x["function"].get("name") or ""
                        call["function"]["arguments"] += x["function"].get("arguments") or ""
            calls = [calls[i] for i in sorted(calls)]
        else:
            m = json.loads(raw)["choices"][0]["message"]
            content, thinking, calls = m.get("content") or "", m.get("reasoning_content") or "", m.get("tool_calls") or []
        back = {"role": "assistant", "content": content or None}
        if self.thinking and thinking:
            back["reasoning_content"] = thinking
        if calls:
            back["tool_calls"] = [dict(x, function=dict(x["function"], arguments=json.dumps(json.loads(x["function"]["arguments"])) if self.respace else x["function"]["arguments"])) for x in calls]
        self.msgs.append(back)
        for x in calls:
            self.msgs.append({"role": "tool", "tool_call_id": x["id"], "content": self.tools(x["function"]["name"], json.loads(x["function"]["arguments"]))})
        return body, time.monotonic() - t


def wait(what, seconds=3):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not what():
        time.sleep(0.01)
    return what()


def start(folders=()):
    said = []
    engine = Engine()
    proxy = A.Server(("127.0.0.1", 0), ("127.0.0.1", engine.server_address[1]), A.Ahead(folders, said.append))
    for s in (engine, proxy):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    return engine, proxy, said


def settle(proxy):
    """lets a guess start, if one is due, and end"""
    time.sleep(0.08)
    wait(lambda: proxy.reading is None)


def aheads(engine):
    return [x for x in engine.asked if x["ahead"]]


def state(proxy):
    c = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=10)
    c.request("GET", "/ahead")
    return json.loads(c.getresponse().read())


with tempfile.TemporaryDirectory() as d:
    os.makedirs(d + "/repo/src")
    os.makedirs(d + "/private")
    files = {"repo/a.py": text, "repo/b.py": other, "repo/src/c.py": "def c():\n    return 3\n", "repo/src/d.py": "def d():\n    return 4\n", "private/key.txt": "line one\nline two\n"}
    for name, content in files.items():
        with open(d + "/" + name, "w") as f:
            f.write(content)
    os.symlink(d + "/private/key.txt", d + "/repo/link.txt")
    opened = []

    def tools(name, args):
        if name == "status":
            return "clean" if args.get("n", 0) < 2 else "changed %d" % len(opened)
        path = os.path.join(d + "/repo", args["path"])
        opened.append(args["path"])
        with open(path) as f:
            lines = f.read().split("\n")[:-1]
        return "File: %s\n%s\n(%s ends)" % (args["path"], "\n".join("%6d\t%s" % (i + 1, x) for i, x in enumerate(lines)), args["path"])

    read = lambda i, path: (i, "read", json.dumps({"path": path}, separators=(",", ":")))

    # --- going through ---
    engine, proxy, said = start([d + "/repo"])
    port = proxy.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/v1/models")
    check("any other request goes to the engine and its answer back", c.getresponse().read() == b'{"data":[{"id":"qwen4"}]}')
    p = Program(port, tools)
    engine.plan = [([], "hello there")]
    body, _ = p.turn()
    got = engine.asked[-1]
    def raw(method, path, **headers):
        """one request as a browser or a program would send it; (status, what the engine was asked last)"""
        before = len(engine.asked)
        k = socket.create_connection(("127.0.0.1", port))
        data = b'{"model":"qwen4","messages":[{"role":"user","content":"hi"}]}' if method == "POST" else b""
        head = dict({"Host": "127.0.0.1:%d" % port, "Content-Type": "application/json", "Content-Length": str(len(data))}, **headers)
        k.sendall(("%s %s HTTP/1.1\r\n" % (method, path) + "".join("%s: %s\r\n" % x for x in head.items()) + "\r\n").encode() + data)
        answer = b""
        while chunk := k.recv(65536):
            answer += chunk
        k.close()
        return int(answer.split()[1]), engine.asked[before:]

    engine.plan = [([], "one")]
    code, asked = raw("POST", "/v1/chat/completions")
    check("the engine is told that a request came through a server, so it keeps its owner's pages shut", code == 200 and asked and asked[0]["forwarded"] == "127.0.0.1", (code, asked))
    for what, path, headers in (("a web page under a foreign name that points at this PC", "/v1/chat/completions", {"Host": "evil.example:%d" % port}),
                                ("a web page of another site", "/v1/chat/completions", {"Origin": "https://evil.example"}),
                                ("a page without an origin of its own", "/v1/chat/completions", {"Origin": "null"})):
        code, asked = raw("POST", path, **headers)
        check("%s is refused and reaches no engine" % what, code == 403 and not asked, (code, asked))
    for path in ("/api/sandbox/run", "/api/chats", "/api/mcp/call", "/", "/v1/../api/chats"):
        code, asked = raw("POST", path)
        check("%s does not go through: only the API does" % path, (code == 404 and not asked) if "v1" not in path else all(a["path"] == path for a in asked), (code, asked))
    code, asked = raw("POST", "/v1/chat/completions", Origin="http://localhost:3000")
    check("a page of this PC itself may ask", code == 200 and len(asked) == 1, (code, asked))
    code, asked = raw("POST", "/v1/chat/completions", **{"Content-Length": str(A.front.MAX_BODY + 1)})
    check("a body beyond the limit is refused before it is read", code == 413 and not asked, (code, asked))
    check("a chat request arrives unchanged, with its key and for the engine's address; the gzip wish stays here", got["body"] == body and got["key"] == "Bearer secret-key-123"
          and got["host"] == "127.0.0.1:%d" % engine.server_address[1] and p.msgs[-1] == {"role": "assistant", "content": "hello there", "reasoning_content": "let me see"}, got)

    # --- files: two are watched, the third is read ahead ---
    engine.plan = [([read("c1", "a.py")], ""), ([read("c2", "b.py")], ""), ([read("c3", "src/c.py"), read("c4", "src/d.py")], "now two"), ([], "done")]
    so_far = len(engine.asked)
    p.turn()
    check("nothing is guessed for the first file: nothing is known yet", wait(lambda: len(engine.asked) == so_far + 1, 0.3) and not aheads(engine))
    p.turn()
    time.sleep(0.2)
    check("nor for the second: one file's shape could be chance", not aheads(engine), aheads(engine))
    p.turn()
    check("the third reply asks for two files: the engine gets them before the program does", wait(lambda: len(aheads(engine)) == 1), said)
    if not aheads(engine):
        print(state(proxy), proxy.ahead.echo, {k: (vars(v[0]), v[1]) for k, v in proxy.ahead.shapes.items()}, list(proxy.ahead.seen))
        sys.exit(1)
    guess = aheads(engine)[0]
    check("what the engine reads ahead is the request the program sends next, word for word, for one token and with the program's key",
          guess["body"]["messages"] == p.msgs and guess["body"]["max_tokens"] == 1 and guess["body"]["tools"] == body["tools"] and guess["key"] == "Bearer secret-key-123"
          and guess["path"] == "/v1/chat/completions" and guess["forwarded"] == "127.0.0.1", json.dumps(guess["body"]["messages"][-3:], indent=1) + "\n" + json.dumps(p.msgs[-3:], indent=1))
    settle(proxy)
    p.turn()
    st = state(proxy)
    check("the guess is counted as right, by files", (st["guesses"], st["right"], st["wrong"], st["files"], st["tool turns"]) == (1, 1, 0, 2, 3)
          and st["seconds to the first word (median)"]["right"] is not None and any("was right" in x for x in said), (st, said))
    check("no line that is printed holds the key or a file's text", not any("secret" in x or "import os" in x or "return 3" in x for x in said), said)

    # --- what must not be opened ---
    n = len(aheads(engine))
    for i, path in enumerate(("../private/key.txt", "link.txt", d + "/private/key.txt", "missing.py")):
        q = Program(port, lambda name, args: "refused")
        q.msgs = list(p.msgs[:2]) + [{"role": "user", "content": "more %d" % i}]
        engine.plan = [([read("x%d" % i, path)], "")]
        q.turn()
    time.sleep(0.3)
    check("a file outside the folder, behind a link out of it or missing is not read ahead", len(aheads(engine)) == n and A.Ahead([d + "/repo"]).file("../private/key.txt") is None
          and A.Ahead([d + "/repo"]).file("link.txt") is None and A.Ahead([d + "/repo"]).file(d + "/private/key.txt") is None and A.Ahead([d + "/repo"]).file("src/c.py"))
    a = A.Ahead([d + "/repo"])
    ask = lambda i, path: {"role": "assistant", "content": None, "tool_calls": [{"id": i, "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": path})}}]}
    says = lambda i, path: {"role": "tool", "tool_call_id": i, "content": tools("read", {"path": path})}
    a.learn("one", [ask("1", "a.py"), says("1", "a.py"), ask("2", "b.py"), says("2", "b.py"), ask("3", "a.py"), says("3", "a.py")])
    with open(d + "/repo/a.py", "a") as f:
        f.write("# changed by the model\n")
    m, how = a.result("one", {"id": "9", "name": "read", "arguments": '{"path": "a.py"}'})
    check("a file that was read before and changed since is read ahead as it is now", how == "files" and m == says("9", "a.py") and "changed by the model" in m["content"], (how, m))
    b = A.Ahead()
    b.learn("one", [ask("1", "a.py"), says("1", "a.py"), ask("2", "a.py"), says("2", "a.py")])
    call = {"id": "9", "name": "read", "arguments": '{"path": "a.py"}'}
    check("what a tool said in one chat is not guessed in another", b.result("one", call)[1] == "again" and b.result("two", call) is None)
    was, A.RESULTS, A.ROOM = (A.RESULTS, A.ROOM), 3, 100
    for i in range(9):
        b.keep(("one", "t", str(i)), {"content": "x" * 40})
    check("the results it keeps have a limit in number and size", len(b.seen) == 2 and b.size == 80, (len(b.seen), b.size))
    A.RESULTS, A.ROOM = was
    check("without --files no file is opened at all", A.Ahead().named('{"path":"%s/repo/a.py"}' % d) is None)
    engine.shutdown(), proxy.shutdown()

    # --- again: a tool that answers the same when asked the same; a program that leaves the thinking out and writes the arguments anew ---
    engine, proxy, said = start()
    port = proxy.server_address[1]
    p = Program(port, tools, thinking=False, respace=True)
    st1 = ("s", "status", '{"n":1}')
    engine.plan = [([("s1",) + st1[1:]], ""), ([("s2",) + st1[1:]], ""), ([("s3",) + st1[1:]], ""), ([], "ok")]
    p.turn(), p.turn()
    time.sleep(0.2)
    check("a tool asked twice has not yet answered the same twice: no guess", not aheads(engine))
    p.turn()
    check("asked the same a third time after two equal answers: read ahead, in the program's own way of sending replies back",
          wait(lambda: len(aheads(engine)) == 1) and aheads(engine)[0]["body"]["messages"] == p.msgs and "reasoning_content" not in p.msgs[-2]
          and p.msgs[-2]["tool_calls"][0]["function"]["arguments"] == '{"n": 1}', (said, aheads(engine)[-1:] and aheads(engine)[-1]["body"]["messages"][-2:], p.msgs[-2:]))
    settle(proxy)
    p.turn()
    check("counted as right, by a repeated call", (state(proxy)["right"], state(proxy)["again"]) == (1, 1), state(proxy))

    # --- wrong guesses stop the guessing ---
    asked = []
    p = Program(port, lambda name, args: "clean" if asked.append(1) or len(asked) <= 3 else "dirty %d" % len(asked))
    plan = lambda n: [([("w%d" % i, "status", '{"n":7}')], "") for i in range(n)]
    engine.plan, before = plan(14), state(proxy)
    for n in range(14):
        p.turn()
        settle(proxy)
        if n == 5:
            middle = state(proxy)
    st = state(proxy)
    check("a tool that answered the same three times and then never again: two wrong guesses, then none (it has answered otherwise too often), and the wait after them is told",
          st["right"] - before["right"] == 2 and st["wrong"] - before["wrong"] == 2 and st["guesses"] == middle["guesses"]
          and st["seconds to the first word (median)"]["wrong"] is not None and any("was wrong" in x for x in said), (before, middle, st, said))
    a = A.Ahead()
    a.recent.extend([False, False, False, True])
    lines = []
    a.say = lines.append
    key = A.chat_key({"model": "m", "messages": [{"role": "user", "content": "u"}]})
    back = {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]}
    a.pending = {key: {"base": 1, "before": [A.norm({"role": "user", "content": "u"})], "fields": {"content": "", "reasoning": "", "calls": [{"id": "1", "name": "t", "arguments": "{}"}]},
                       "guess": [back, {"role": "tool", "tool_call_id": "1", "content": "guessed"}], "how": ["again"], "sent": True}}
    verdict = a.arrive({"model": "m", "messages": [{"role": "user", "content": "u"}, back, {"role": "tool", "tool_call_id": "1", "content": "real"}]})
    check("with fewer than half of the last guesses right it pauses for 20 tool calls", verdict == "wrong" and a.rest == A.REST and any("no guesses for the next 20" in x for x in lines), (verdict, a.rest, lines))
    engine.shutdown(), proxy.shutdown()

    # --- a request of the program ends the reading ahead; a program that hangs up is passed on ---
    engine, proxy, said = start()
    port = proxy.server_address[1]
    engine.slow = 5
    p = Program(port, tools, stream=False)
    engine.plan = [([("s%d" % i,) + st1[1:]], "") for i in range(3)] + [([], "ok")]
    p.turn(), p.turn(), p.turn()
    check("a program without streaming: learned from just the same, and the engine starts to read ahead", wait(lambda: len(aheads(engine)) == 1 and proxy.reading is not None), said)
    _, seconds = p.turn()
    check("the program's request ends the reading ahead at once: the engine sees it hang up, and the answer does not wait for it",
          seconds < 2 and wait(lambda: engine.gone == [True]) and state(proxy)["ended early"] == 1 and p.msgs[-1]["content"] == "ok", (seconds, engine.gone, state(proxy)))
    s = socket.create_connection(("127.0.0.1", port))
    data = json.dumps({"model": "qwen4", "slow": True, "messages": [{"role": "user", "content": "long prompt"}]}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
    wait(lambda: engine.asked[-1]["body"].get("slow"))
    s.close()
    check("a program that hangs up while its prompt is read: the engine sees that through this server (STRATA_DROP_GONE)", wait(lambda: engine.gone == [True, False]), engine.gone)
    engine.slow, engine.plain = 0, True
    p = Program(port, tools)
    engine.plan = [([], "not chunked")]
    p.turn()
    check("a stream that ends with the connection instead of chunks goes through too", p.msgs[-1]["content"] == "not chunked", p.msgs[-1])
    engine.shutdown(), engine.server_close()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/v1/chat/completions", "{}", {"Content-Type": "application/json"})
    check("no engine: 502, not a hanging program", c.getresponse().status == 502)
    proxy.shutdown()

print("%d failed" % len(failed))
sys.exit(1 if failed else 0)

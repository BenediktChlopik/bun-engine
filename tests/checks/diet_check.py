#!/usr/bin/env python3
"""Check of scripts/servers/diet.py without a model: the chat model and the embedding model are stand-ins. python3 tests/checks/diet_check.py"""
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
DIET = HERE + "/../../scripts/servers/diet.py"
SAME = {"harbour": "port", "docks": "port"}  # what the stand-in of the embedding model takes for the same thing


class Quiet(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def body(self):
        return json.loads(self.rfile.read(int(self.headers["Content-Length"])))

    def answer(self, value, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(value).encode())

    def do_GET(self):
        self.answer({"status": "ok"})


class Embed(Quiet):
    """a vector counts the words"""
    def do_POST(self):
        data = []
        for i, text in enumerate(self.body()["input"]):
            v = [0.001] * 256
            for w in text.lower().replace("\n", " ").split():
                w = w.strip(".,:?!()")
                v[zlib.crc32(SAME.get(w, w).encode()) % 256] += 1
            data.append({"index": i, "embedding": v})
        self.answer({"data": data})


if sys.argv[1:2] == ["--embed"]:
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Embed).serve_forever()

seen = []
script = []  # answers that the stand-in of the chat model gives next; "stays": again and again


def turn(*calls, **more):
    """one scripted answer: turn(("recall", {"query": "x"}), content="..."); split: the names of the calls come in two pieces"""
    finish = more.pop("finish", "tool_calls" if calls else "stop")
    return dict(more, finish=finish, calls=[{"id": "m%d%s" % (i, name), "type": "function", "function": {"name": name, "arguments": json.dumps(a)}}
                                           for i, (name, a) in enumerate(calls)])


def tokens(body):
    """the count that the stand-in reports: near the diet's own first guess, so that it does not move where a chat is shortened"""
    return int(sum(len(json.dumps(m)) for m in body["messages"]) / 3.5)


class Model(Quiet):
    def do_POST(self):
        try:
            body = self.body()
        except ValueError:
            return self.answer({"error": {"message": "no JSON"}}, 400)
        seen.append(body)
        said = sum(len(json.dumps(m)) for m in body.get("messages", []))
        if script and body.get("max_tokens") != 1:
            return self.scripted(body, script[0] if script[0].get("stays") else script.pop(0), tokens(body))
        if not body.get("stream"):
            return self.answer({"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"prompt_tokens": int(said / 3.5)}})
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"o"}}]}\n\n')
        self.wfile.flush()
        time.sleep(1)
        self.wfile.write(b"data: [DONE]\n\n")

    def scripted(self, body, t, prompt):
        if t.get("status"):
            return self.answer({"error": {"message": "too long"}}, t["status"])
        usage = {"prompt_tokens": prompt, "completion_tokens": 7, "total_tokens": prompt + 7}
        if not body.get("stream"):
            message = {"role": "assistant", "content": t.get("content"), "reasoning_content": t.get("thought")}
            if t["calls"]:
                message["tool_calls"] = t["calls"]
            return self.answer({"id": "r%d" % len(seen), "choices": [{"index": 0, "message": message, "finish_reason": t["finish"]}], "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def event(delta=None, finish=None, **more):
            chunk = dict(more, id="s%d" % len(seen), choices=[] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}])
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")

        event({"role": "assistant", "content": None})
        for key, name in (("reasoning_content", "thought"), ("content", "content")):
            if t.get(name):
                event({key: t[name][:3]})
                event({key: t[name][3:]})
        for i, c in enumerate(t["calls"]):
            name, arguments = c["function"]["name"], c["function"]["arguments"]
            cut = 3 if t.get("split") else len(name)
            event({"tool_calls": [{"index": i, "id": c["id"], "type": "function", "function": {"name": name[:cut], "arguments": ""}}]})
            if name[cut:]:
                event({"tool_calls": [{"index": i, "function": {"name": name[cut:]}}]})
            for part in (arguments[:4], arguments[4:]):
                event({"tool_calls": [{"index": i, "function": {"arguments": part}}]})
        event({}, t["finish"])
        if (body.get("stream_options") or {}).get("include_usage"):
            event(usage=usage)
        self.wfile.write(b"data: [DONE]\n\n")


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


failed = 0


def check(name, ok, more=""):
    global failed
    failed += not ok
    print(("ok      " if ok else "FAILED  ") + name + ("" if ok else "\n" + str(more)[:3000]), flush=True)


def read_stream(raw):
    """what a program makes of a stream: (message, finish reasons, ids, usage, how often [DONE] came)"""
    message, finishes, ids, usage, done = {"content": "", "reasoning_content": "", "tool_calls": {}}, [], set(), None, 0
    for line in raw.decode().split("\n"):
        if line == "data: [DONE]":
            done += 1
        elif line.startswith("data: "):
            chunk = json.loads(line[6:])
            if "error" in chunk:
                message["error"] = chunk["error"]
                continue
            ids.add(chunk["id"])
            usage = chunk.get("usage") or usage
            for choice in chunk["choices"]:
                finishes += [choice["finish_reason"]] if choice.get("finish_reason") else []
                for key in ("content", "reasoning_content"):
                    message[key] += choice["delta"].get(key) or ""
                for c in choice["delta"].get("tool_calls") or []:
                    have = message["tool_calls"].setdefault(c["index"], {"id": c.get("id"), "name": "", "arguments": ""})
                    for key in ("name", "arguments"):
                        have[key] += c["function"].get(key) or ""
    return message, finishes, ids, usage, done


def recall_checks(model_port, env, d):
    """a second diet with --recall; --share 0: nothing of the older chat is in front, only recall brings it back"""
    here = port()
    cmd = [sys.executable, DIET, "--url", "http://127.0.0.1:%d/v1" % model_port, "--port", str(here), "--budget", "4096", "--share", "0", "--no-embed", "--recall",
           "--db", d + "/recall.sqlite"]
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = "http://127.0.0.1:%d" % here

    def chat_of(who, secret, topics=14):
        chat = [{"role": "system", "content": "You are careful."}, {"role": "user", "content": "I am %s. The password of the boathouse is %s." % (who, secret)},
                {"role": "assistant", "content": "Noted."}]
        for i in range(topics):
            chat += [{"role": "user", "content": "Topic %d of %s: " % (i, who) + ("filler%d " % i) * 80}, {"role": "assistant", "content": ("reply%d " % i) * 80}]
        return chat + [{"role": "user", "content": "What did I say at the start?"}]

    def post(messages, *turns, **more):
        """(what the program got, the requests that the model got for it)"""
        script[:], before = turns, len(seen)
        r = urllib.request.Request(base + "/v1/chat/completions", json.dumps(dict(more, model="qwen", messages=messages)).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=30) as a:
                raw = a.read()
        except urllib.error.HTTPError as e:
            return (e.code, e.read()), [b for b in seen[before:] if b.get("max_tokens") != 1]
        script[:] = []
        got = read_stream(raw) if more.get("stream") else json.loads(raw)
        return got, [b for b in seen[before:] if b.get("max_tokens") != 1]

    def names(body):
        return [t["function"]["name"] for t in body.get("tools") or []]

    def results(body):
        return [m["content"] for m in body["messages"] if m["role"] == "tool"]

    own = [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}} for n in ("look", "re")]
    ask_for = ("recall", {"query": "boathouse password"})
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/health").close()
                break
            except OSError:
                time.sleep(.1)
        a, b = chat_of("Ann", "kingfisher"), chat_of("Bob", "heron")
        got, asked = post(a[:2])
        check("recall: a short chat gets no tool", asked[0]["messages"] == a[:2] and "tools" not in asked[0], asked)

        got, asked = post(a, turn(ask_for, content="Looking. ", thought="Old. "), turn(content="kingfisher", thought="Found."))
        check("recall: a shortened chat gets the tool and a note with the numbers", names(asked[0]) == ["recall"] and "kingfisher" not in json.dumps(asked[0]) and "recall(query)" in json.dumps(asked[0]), asked[0])
        check("... the call is answered with the left-out text, behind what the model has read",
              len(asked) == 2 and asked[1]["messages"][:len(asked[0]["messages"])] == asked[0]["messages"] and "kingfisher" in results(asked[1])[-1]
              and asked[1]["messages"][-2]["reasoning_content"] == "Old. " and asked[1]["messages"][-2]["tool_calls"][0]["id"] == asked[1]["messages"][-1]["tool_call_id"], asked[-1])
        choice = got["choices"][0]
        check("... the program gets one answer without the call, the counts of both", choice["message"]["content"] == "Looking. kingfisher" and choice["message"]["reasoning_content"] == "Old. Found."
              and "tool_calls" not in choice["message"] and choice["finish_reason"] == "stop" and got["usage"]["prompt_tokens"] == tokens(asked[0]) < tokens(asked[1]) and got["usage"]["completion_tokens"] == 14, got)

        got, asked = post(a, turn(ask_for, content="Looking. ", thought="Old. "), turn(content="kingfisher", thought="Found."), stream=True, stream_options={"include_usage": True})
        message, finishes, ids, usage, done = got
        check("recall, streamed: one answer under one name, no trace of the call", len(asked) == 2 and "kingfisher" in results(asked[1])[-1] and message["content"] == "Looking. kingfisher"
              and message["reasoning_content"] == "Old. Found." and not message["tool_calls"] and finishes == ["stop"] and len(ids) == 1 and done == 1, got)
        check("... and the counts of both", usage["completion_tokens"] == 14 and usage["prompt_tokens"] == tokens(asked[0]), usage)
        got, asked = post(a, turn(ask_for, split=True), turn(content="yes"), stream=True)
        check("... also when the name comes in pieces", len(asked) == 2 and not got[0]["tool_calls"] and got[0]["content"] == "yes", got)

        for streamed in (False, True):
            how = ", streamed" if streamed else ""
            got, asked = post(a, turn(("look", {"n": 1}), ("re", {"n": 2})), tools=own, stream=streamed)
            calls = [(c["name"], c["arguments"]) for c in got[0]["tool_calls"].values()] if streamed else [(c["function"]["name"], c["function"]["arguments"]) for c in got["choices"][0]["message"]["tool_calls"]]
            check("the program's own tools stay and their calls pass through" + how, len(asked) == 1 and names(asked[0]) == ["look", "re", "recall"] and calls == [("look", '{"n": 1}'), ("re", '{"n": 2}')], got)
            got, asked = post(a, turn(ask_for, ("look", {"n": 1})), tools=own, stream=streamed)
            if streamed:
                calls, finish = [(i, c["name"]) for i, c in got[0]["tool_calls"].items()], got[1]
            else:
                calls, finish = list(enumerate(c["function"]["name"] for c in got["choices"][0]["message"]["tool_calls"])), [got["choices"][0]["finish_reason"]]
            check("its call and recall at once: it gets its own only" + how, len(asked) == 1 and calls == [(0, "look")] and finish == ["tool_calls"], got)

            got, asked = post(a, dict(turn(ask_for, content="again "), stays=True), stream=streamed)
            calls = got[0]["tool_calls"] if streamed else got["choices"][0]["message"].get("tool_calls")
            check("a model that only asks is stopped after 3 answers and one refusal" + how, len(asked) == 5 and sum("kingfisher" in r for r in results(asked[-1])) == 3
                  and results(asked[-1])[-1].startswith("No more") and not calls and (got[1] if streamed else [got["choices"][0]["finish_reason"]]) == ["stop"], (len(asked), got))

        got, asked = post(a, turn(*[ask_for] * 30), turn(content="ok"))
        check("thirty calls at once get three texts and one refusal", len(results(asked[1])) == 4 and results(asked[1])[-1].startswith("No more"), results(asked[1]))

        long = chat_of("Cy", "osprey")
        long[1] = {"role": "user", "content": "start " + "word " * 4000 + "end-of-the-long-one"}
        got, asked = post(long, turn(("recall", {"message": 2})), turn(("recall", {"message": 2, "part": 99})), turn(content="ok"))
        first, last = results(asked[2])
        check("a long message comes in parts of bounded size", "part 1 of 7" in first and "part 7 of 7" in last and last.endswith("end-of-the-long-one")
              and max(len(first), len(last)) < 1024 * 3 + 100, (first[:100], last[:100], len(first)))
        got, asked = post(long, turn(("recall", {"query": "word start " * 500})), turn(content="ok"))
        check("... and so does what a search finds", len(results(asked[1])[0]) < 1024 * 3 + 200, len(results(asked[1])[0]))
        got, asked = post(a, turn(("recall", {"message": 1})), turn(("recall", {"message": len(a)})), turn(("recall", {"message": "x"})), turn(content="ok"))
        check("what is not left out is not given, and nonsense is answered", ["not among" in r for r in results(asked[3])[:2]] == [True, True] and results(asked[3])[2].startswith("recall needs")
              and "You are careful" not in "".join(results(asked[3])), results(asked[3]))

        # Ann's chat has been seen by now; Bob asks for her words, and for every message
        got, asked = post(b, turn(("recall", {"query": "Ann kingfisher boathouse password"}), ("recall", {"message": 2}), ("recall", {"message": 4})), turn(content="ok"))
        check("one program's left-out text is out of another one's reach", "kingfisher" not in "".join(results(asked[1])) and "Ann" not in "".join(results(asked[1]))
              and "heron" in "".join(results(asked[1])), results(asked[1]))

        for more, why in (({"tool_choice": "none"}, "tool_choice none"), ({"n": 2}, "several answers"), ({"response_format": {"type": "json_object"}}, "a prescribed form")):
            got, asked = post(a, **more)
            check("no tool with " + why, "tools" not in asked[0] and "recall(query)" not in json.dumps(asked[0]), asked[0])
        mine = [{"type": "function", "function": {"name": "recall", "parameters": {"type": "object"}}}]
        got, asked = post(a, turn(("recall", {"x": 1})), tools=mine)
        check("a tool of the program's own with that name is left to it", len(asked) == 1 and names(asked[0]) == ["recall"] and got["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "recall", got)

        got, asked = post(a, turn(ask_for), turn(content="ok"), max_tokens=100)
        check("max_tokens holds for the whole reply", asked[1]["max_tokens"] == 93, asked[1].get("max_tokens"))
        got, asked = post(a, turn(ask_for), max_tokens=7)
        check("... and ends it when it is used up", len(asked) == 1 and got["choices"][0]["finish_reason"] == "length" and "tool_calls" not in got["choices"][0]["message"], got)

        got, asked = post(a, turn(ask_for), {"status": 400})
        check("a refusal after a recall reaches the program", got[0] == 400 and b"too long" in got[1], got)
        got, asked = post(a, turn(ask_for, content="Looking."), {"status": 400}, stream=True)
        check("... also in a stream that has begun", got[0]["error"]["message"] == "too long" and got[4] == 0, got)

        near = a[:3] + a[3:21]
        early, before = [], len(seen)
        post(near)
        for _ in range(100):
            early = [x for x in seen[before:] if x.get("max_tokens") == 1]
            if early:
                break
            time.sleep(.1)
        check("reading ahead reads the tool too", early and names(early[-1]) == ["recall"], early)
        time.sleep(.5)
        got, asked = post(near + [{"role": "assistant", "content": "Fine."}, {"role": "user", "content": "And now?"}])
        check("... so the next request starts with what was read", early and asked[0]["tools"] == early[-1]["tools"] and asked[0]["messages"][:len(early[-1]["messages"])] == early[-1]["messages"], asked)
    finally:
        script[:] = []
        p.send_signal(signal.SIGTERM)
        out = p.communicate(timeout=20)[0]
    check("recall: the server said nothing bad", "Traceback" not in out, out[-3000:])


def main():
    model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as d:
        here, embed = port(), port()
        env = dict(os.environ, DIET_EMBED="%s %s --embed" % (sys.executable, os.path.abspath(__file__)))
        env.pop("Q4_HOST", None)
        env["SOURCES_DIR"] = d + "/sources"  # not the sources of this PC
        cmd = [sys.executable, DIET, "--url", "http://127.0.0.1:%d/v1" % model.server_port, "--port", str(here), "--embed-port", str(embed), "--budget", "4096",
               "--db", d + "/memory.sqlite"]
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        base = "http://127.0.0.1:%d" % here

        def ask(messages, **more):
            r = urllib.request.Request(base + "/v1/chat/completions", json.dumps(dict(more, model="qwen", messages=messages)).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=30) as a:
                a.read()
            return [b for b in seen if b.get("max_tokens") != 1][-1]["messages"]

        def settle():
            for _ in range(100):
                time.sleep(.1)
                with urllib.request.urlopen(base + "/health") as r:
                    if not json.load(r)["diet"]["waiting"]:
                        return time.sleep(.3)

        try:
            for _ in range(100):
                try:
                    urllib.request.urlopen(base + "/health").close()
                    break
                except OSError:
                    time.sleep(.1)
            chat = [{"role": "system", "content": "You are careful."}, {"role": "user", "content": "Hello there."}]
            check("a short chat goes through as it is", ask(chat) == chat, seen[-1])
            chat += [{"role": "assistant", "content": "Hello."}, {"role": "user", "content": "The harbour opens at 6:15, the docks close at noon."}, {"role": "assistant", "content": "Noted."}]
            for i in range(12):
                chat += [{"role": "user", "content": "Topic %d: " % i + ("filler%d " % i) * 60},
                         {"role": "assistant", "content": None, "tool_calls": [{"id": "c%d" % i, "type": "function", "function": {"name": "look", "arguments": '{"n": %d}' % i}}]},
                         {"role": "tool", "tool_call_id": "c%d" % i, "content": ("result%d " % i) * 60}, {"role": "assistant", "content": "Done with %d." % i}]
            ask(chat[:21])
            settle()
            long = chat + [{"role": "user", "content": "When does the port open?"}]
            got = ask(long)
            text = json.dumps(got)
            check("a long chat is shortened, the system prompt and the newest message stay", len(got) < len(long) and got[0] == long[0] and got[-1]["content"].endswith("When does the port open?"), text)
            check("the passage with other words for the same thing is found by its vector", "6:15" in text, text)
            check("the model is told how much is missing", "messages are left out" in text, text)
            size = len(text) / 3.5
            check("it stays in the budget", size < 4096 * 1.15, size)
            calls = {c["id"] for m in got for c in m.get("tool_calls") or []}
            check("no result without its tool call", all(m["tool_call_id"] in calls for m in got if m["role"] == "tool"), text)
            front = got[1]["content"].split("--- end of the passages")[0]
            check("found passages take a good part of their share", len(front) > 0.6 * 0.25 * 4096 * 3.5, len(front))
            more = long + [{"role": "assistant", "content": "At 6:15."}, {"role": "user", "content": "Thanks, go on."}]
            then = ask(more)
            check("the next request only adds to it, so the engine reads just the new part", then[:len(got)] == got and len(then) == len(got) + 2, json.dumps(then))
            named = [dict(long[0], role="developer"), *long[1:]]
            got = ask(named)
            check("instructions of the role developer stay too", len(got) < len(named) and got[0] == named[0], json.dumps(got[:2]))
            # a chat that nears the budget: after the answer the model gets the next version to read
            near = [chat[0], {"role": "user", "content": "Another chat."}, *chat[2:42]]
            check("a chat that still fits goes whole", ask(near) == near)
            for _ in range(100):
                early = [b for b in seen if b.get("max_tokens") == 1]
                if early:
                    break
                time.sleep(.1)
            check("the next version is read ahead, shortened, one token long", early and len(early[-1]["messages"]) < len(near) and not early[-1].get("stream"), len(early))
            time.sleep(.5)
            got = ask(near + [{"role": "assistant", "content": "Fine."}, {"role": "user", "content": "And now?"}])
            check("... and the next message goes on from it: nothing but the new part is left to read", early and got[:-2] == early[-1]["messages"] and got[-1]["content"].endswith("And now?"), json.dumps(got))
            with urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps({"messages": chat[:2], "stream": True}).encode(),
                                                               {"Content-Type": "application/json"})) as r:
                t0 = time.monotonic()
                first = r.read1(100)
                check("a stream arrives piece by piece", first.startswith(b"data") and time.monotonic() - t0 < .8, first)
                r.read()
            settle()
            check("without --recall there is no tool and no word of it", not any("tools" in b or "recall(" in json.dumps(b) for b in seen))
            script[:] = [turn(("recall", {"query": "harbour"}))]
            body = {"model": "qwen", "messages": long}
            with urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=30) as r:
                reply = json.load(r)
            check("... and a call of that name goes to the program", reply["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "recall" and set(seen[-1]) == {"model", "messages"}, reply)
            db = sqlite3.connect(d + "/memory.sqlite")
            n = db.execute("SELECT count(*) FROM vector").fetchone()[0]
            with open(d + "/memory.sqlite", "rb") as f:
                raw = f.read()
            check("the database holds vectors and no text", n > 10 and b"harbour" not in raw and os.stat(d + "/memory.sqlite").st_mode & 0o77 == 0, n)
            try:
                urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", b"no json", {"Content-Type": "application/json"})).close()
                check("what is no chat goes to the model's server, which says what is wrong", False)
            except (urllib.error.HTTPError, OSError):
                check("what is no chat goes to the model's server, which says what is wrong", True)
        finally:
            p.send_signal(signal.SIGTERM)
            out = p.communicate(timeout=20)[0]
        recall_checks(model.server_port, env, d)
        time.sleep(.3)
        with socket.socket() as s:
            check("stop ends the embedding model too", p.returncode == 0 and s.connect_ex(("127.0.0.1", embed)) != 0, out)
        r = subprocess.run([sys.executable, DIET, "--on", "me@laptop", "--url", "http://127.0.0.1:8080/v1", "--dry-run"], env=env, stdout=subprocess.PIPE, text=True)
        check("--on: that PC runs it, the address stays here", r.returncode == 0 and "-L 127.0.0.1:8088:127.0.0.1:8088" in r.stdout and "-R 127.0.0.1:18088:127.0.0.1:8080" in r.stdout
              and "--url http://127.0.0.1:18088/v1" in r.stdout and "me@laptop" in r.stdout and "--recall" not in r.stdout, r.stdout)
        r = subprocess.run([sys.executable, DIET, "--on", "me@laptop", "--recall", "--dry-run"], env=env, stdout=subprocess.PIPE, text=True)
        check("... --recall goes there with it", "--recall" in r.stdout, r.stdout)
    print("%d failed" % failed if failed else "all ok")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())

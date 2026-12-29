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


class Model(Quiet):
    def do_POST(self):
        try:
            body = self.body()
        except ValueError:
            return self.answer({"error": {"message": "no JSON"}}, 400)
        seen.append(body)
        said = sum(len(json.dumps(m)) for m in body.get("messages", []))
        if not body.get("stream"):
            return self.answer({"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"prompt_tokens": int(said / 3.5)}})
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"o"}}]}\n\n')
        self.wfile.flush()
        time.sleep(1)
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


def main():
    model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as d:
        here, embed = port(), port()
        env = dict(os.environ, DIET_EMBED="%s %s --embed" % (sys.executable, os.path.abspath(__file__)))
        env.pop("Q4_HOST", None)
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
        time.sleep(.3)
        with socket.socket() as s:
            check("stop ends the embedding model too", p.returncode == 0 and s.connect_ex(("127.0.0.1", embed)) != 0, out)
        r = subprocess.run([sys.executable, DIET, "--on", "me@laptop", "--url", "http://127.0.0.1:8080/v1", "--dry-run"], env=env, stdout=subprocess.PIPE, text=True)
        check("--on: that PC runs it, the address stays here", r.returncode == 0 and "-L 127.0.0.1:8088:127.0.0.1:8088" in r.stdout and "-R 127.0.0.1:18088:127.0.0.1:8080" in r.stdout
              and "--url http://127.0.0.1:18088/v1" in r.stdout and "me@laptop" in r.stdout, r.stdout)
    print("%d failed" % failed if failed else "all ok")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())

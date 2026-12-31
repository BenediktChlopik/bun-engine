#!/usr/bin/env python3
"""Several people at the same time.

users_check.py                              the gate of scripts/servers/users.py in front of a stand-in server: keys, turns, closed paths, hang-ups
users_check.py --bin LLAMA_BIN --model M    also the engine patch: two answers run while a third person's long prompt is read, with and without it
"""
import argparse
import http.client
import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
USERS = os.path.join(HERE, "..", "..", "scripts", "servers", "users.py")


def stand_in(args):
    """answers after 0.3 s (max_tokens tenths of a second), with "silent" that much later; /slots tells what it saw"""
    state, lock = {"now": 0, "most": 0, "order": [], "cut": 0}, threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self.send({"status": "ok"} if self.path == "/health" else state if self.path == "/slots" else {"data": [{"id": "stand-in"}]})

        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                state["now"] += 1
                state["most"] = max(state["most"], state["now"])
                state["order"].append(b["messages"][0]["content"])
            try:
                for _ in range(b.get("silent", 0)):  # as while it reads a prompt
                    time.sleep(0.1)
                    if select.select([self.connection], [], [], 0)[0]:
                        raise OSError
                self.send_response(200)
                self.end_headers()
                for _ in range(b.get("max_tokens", 3)):
                    time.sleep(0.1)
                    self.wfile.write(b"data: x\n\n")
                    self.wfile.flush()
            except OSError:
                state["cut"] += 1
            with lock:
                state["now"] -= 1

    open(os.environ["SEEN"], "w").write(args[args.index("--port") + 1] + " " + " ".join(args))
    if "--dry-run" in args:
        sys.exit(0)
    ThreadingHTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), H).serve_forever()


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(p, path, body=None, key=None):
    c = http.client.HTTPConnection("127.0.0.1", p, timeout=60)
    c.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None, {"Authorization": "Bearer " + key} if key else {})
    r = c.getresponse()
    return r.status, r.read()


def wait_ready(p, proc, path="/health"):
    for _ in range(600):
        try:
            if call(p, path)[0] == 200:
                return
        except OSError:
            pass
        if proc.poll() is not None:
            sys.exit("server ended")
        time.sleep(0.5)


def chat(text, n=3, **more):
    return dict({"messages": [{"role": "user", "content": text}], "max_tokens": n}, **more)


def check_gate():
    ok = True

    def expect(what, value):
        nonlocal ok
        ok &= bool(value)
        print("  %-62s %s" % (what, "ok" if value else "WRONG"))

    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, USERS_FILE=d + "/users.txt", SEEN=d + "/seen", USERS_LAUNCH="%s %s --stand-in" % (sys.executable, os.path.abspath(__file__)))
        run = lambda *a, **k: subprocess.run([sys.executable, USERS, *a], env=dict(env, **k), capture_output=True, text=True, timeout=60)
        expect("no keys: refuses to listen on the network", run("serve", Q4_HOST="0.0.0.0").returncode != 0)
        key = {n: run("add", n).stdout.split()[1] for n in ("anna", "ben", "cem")}
        expect("key file readable by its owner only", os.stat(d + "/users.txt").st_mode & 0o77 == 0)
        expect("the same name twice is refused", run("add", "anna").returncode != 0)
        run("serve", "--muse", "--users", "3", "--ctx", "100", "--dry-run")
        expect("--muse starts muse with the context of all users", "muse --users 3 --ctx 300" in open(d + "/seen").read())
        p = port()
        proc = subprocess.Popen([sys.executable, USERS, "serve", "--users", "2", "--ctx", "1000", "--port", str(p), "--mtp"], env=env, stdout=subprocess.DEVNULL)
        try:
            wait_ready(p, proc)
            inner, args = open(d + "/seen").read().split(" ", 1)
            inner = int(inner)
            expect("cluster gets --users 2 --ctx 2000 --mtp", all(x in args for x in ("cluster --llama --users 2", "--ctx 2000", "--mtp")))
            expect("without a key: 401", call(p, "/v1/chat/completions", chat("x"))[0] == 401)
            expect("wrong key: 401", call(p, "/v1/models", key="nonsense")[0] == 401)
            expect("/slots (chats of others) is closed", call(p, "/slots", key=key["anna"])[0] == 404)
            expect("several answers in one request are refused", call(p, "/v1/chat/completions", chat("x", n=3) | {"n": 4}, key["anna"])[0] == 400)
            # anna sends 5 requests, then ben and cem one each: they must not wait behind all of hers
            ts = []
            for who, text in [("anna", "a%d" % i) for i in range(5)] + [("ben", "b"), ("cem", "c")]:
                ts.append(threading.Thread(target=call, args=(p, "/v1/chat/completions", chat(text, 5), key[who])))
                ts[-1].start()
                time.sleep(0.03)
            for t in ts:
                t.join()
            seen = json.loads(call(inner, "/slots")[1])
            print("  order: " + " ".join(seen["order"]))
            expect("never more than 2 at a time", seen["most"] == 2)
            expect("ben and cem are served before anna's third request", max(seen["order"].index("b"), seen["order"].index("c")) < 3)
            expect("everything was answered", len(seen["order"]) == 7)
            # a client that hangs up frees its slot
            c = http.client.HTTPConnection("127.0.0.1", p)
            c.request("POST", "/v1/chat/completions", json.dumps(chat("long", 300)), {"Authorization": "Bearer " + key["anna"]})
            c.getresponse().read(9)
            c.sock and c.sock.close()
            c.close()
            time.sleep(1.5)
            seen = json.loads(call(inner, "/slots")[1])
            expect("hang-up stops the answer", seen["now"] == 0 and seen["cut"] == 1)
            c = http.client.HTTPConnection("127.0.0.1", p)
            c.request("POST", "/v1/chat/completions", json.dumps(chat("quiet", silent=300)), {"Authorization": "Bearer " + key["anna"]})
            time.sleep(0.5)
            before = json.loads(call(inner, "/slots")[1])["now"]
            c.close()
            time.sleep(1.5)
            seen = json.loads(call(inner, "/slots")[1])
            expect("... also before its first word", before == 1 and seen["now"] == 0 and seen["cut"] == 2)
            run("remove", "cem")
            expect("a removed key stops working at once", call(p, "/v1/models", key=key["cem"])[0] == 401 and call(p, "/v1/models", key=key["ben"])[0] == 200)
        finally:
            proc.send_signal(signal.SIGTERM)
            proc.wait(90)
        time.sleep(0.3)
        with socket.socket() as s:
            expect("stopping it stops the model server too", s.connect_ex(("127.0.0.1", inner)) != 0)
    return ok


def stream(p, prompt, n, times):
    c = http.client.HTTPConnection("127.0.0.1", p, timeout=1800)
    c.request("POST", "/completion", json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "ignore_eos": True, "stream": True, "cache_prompt": False}))
    for line in c.getresponse():
        if line.startswith(b"data: ") and b'"stop":false' in line:
            times.append(time.time())


def check_engine(o):
    """share of the wall time of the third person's prompt, seen as tokens the two others get meanwhile"""
    rate = {}
    for fair in ("0", "8"):
        p = port()
        proc = subprocess.Popen([o.bin + "/llama-server", "-m", o.model, "-cmoe", "-c", "4096", "-np", "3", "-kvu", "-t", "2", "--fit", "off", "-b", "64", "-ub", "64", "--port", str(p),
                                 "--cache-ram", "0", "--no-repack", "-ctxcp", "0"], env=dict(os.environ, LLAMA_FAIR_PROMPT=fair), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_ready(p, proc)
            a, b, c = [], [], []
            two = [threading.Thread(target=stream, args=(p, [100 + i for i in range(8)], 400, a), daemon=True), threading.Thread(target=stream, args=(p, [900 + i for i in range(8)], 400, b), daemon=True)]
            for t in two:
                t.start()
            while min(len(a), len(b)) < 12:
                time.sleep(0.1)
            before = 8 / (a[11] - a[3])
            t0 = time.time()
            stream(p, [1000 + i % 5000 for i in range(o.prompt)], 1, c)
            t1 = time.time()
            during = [sum(t0 <= t <= t1 for t in x) / (t1 - t0) for x in (a, b)]
            gap = max(y - x for x, y in zip([t0] + [t for t in a if t0 <= t <= t1], [t for t in a if t0 <= t <= t1] + [t1]))
            rate[fair] = min(during) / before
            print("  LLAMA_FAIR_PROMPT=%-3s: two answers %.1f tok/s each before, %.1f and %.1f during %d prompt tokens (%.0f s), longest pause %.1f s"
                  % (fair, before, *during, o.prompt, t1 - t0, gap), flush=True)
        finally:
            proc.terminate()
            proc.wait()
    # two of three people generate: they should keep about two thirds of their speed
    return 0.45 < rate["8"] < 0.85 and rate["0"] < rate["8"]


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stand-in"]:
        stand_in(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin")
    ap.add_argument("--model")
    ap.add_argument("--prompt", type=int, default=128)
    o = ap.parse_args()
    good = check_gate()
    if o.bin:
        good &= check_engine(o)
    print("[PASS] users" if good else "[FAIL] users")
    sys.exit(not good)

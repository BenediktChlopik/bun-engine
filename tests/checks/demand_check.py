#!/usr/bin/env python3
"""Check of models on request (scripts/pool/pools_demand.py, "pool auto on") with stand-ins for the engines and for nvidia-smi: a pool with two made-up
cards. No engine, no card, no model. About a minute."""
import http.server
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else "   " + str(more)[:900]), flush=True)


def stand_in(a):
    """an engine: loads for a second, answers with its process number; "seconds" in a request: so long it takes"""
    if "--broken" in a:
        sys.exit("no such file")
    ready = time.time() + 1

    class Engine(http.server.BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def do_GET(self):
            self.send_response(200 if time.time() > ready else 503)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(body.get("seconds", 0))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'data: {"choices": [{"delta": {"content": "hello"}}]}\n\ndata: [DONE]\n\n' if body.get("stream") else json.dumps({"pid": os.getpid(), "muse": "--muse" in a}).encode())
    http.server.ThreadingHTTPServer(("127.0.0.1", int(a[a.index("--port") + 1])), Engine).serve_forever()


class Pool:
    """the tool with a folder of its own, and what is asked of its pool"""

    def __init__(self, d):
        self.d = d
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        with open(d + "/nvidia-smi", "w") as f:
            f.write('#!/bin/sh\ncase "$*" in *memory.used,memory.total*nounits*) cat %s/used;; *index,name,memory.total*) printf "0, GTX 1660, 6144\\n1, RTX 2060, 6144\\n";;\n'
                    '*index,memory.total*) printf "0, 6144\\n1, 6144\\n";; *) exit 1;; esac\n' % d)
        os.chmod(d + "/nvidia-smi", 0o755)
        self.others(0, 0)
        launch = shlex.join([sys.executable, os.path.abspath(__file__), "--stand-in"])
        self.env = dict({k: v for k, v in os.environ.items() if k not in ("Q4_HOST", "MUSE_MODEL")}, PATH=d + ":" + os.environ["PATH"], BUN_ENGINE_STATE=d + "/state", BUN_ENGINE_POOLS=d + "/pools.json",
                        RUSTING_DIR=d + "/rusting", STRATA_DIR=d + "/strata", USERS_FILE=d + "/none", POOLS_LAUNCH=launch, BUN_ENGINE_LAUNCH=launch, BUN_ENGINE_STOP_WAIT="3",
                        PYTHONDONTWRITEBYTECODE="1", POOLS_BEAT="1", POOLS_RAM_GIB="64")

    def others(self, *used):
        """MiB that other programs hold on the cards"""
        with open(self.d + "/used", "w") as f:
            f.write("".join("%d, %d, 6144\n" % (i, u) for i, u in enumerate(used)))

    def cli(self, *args):
        r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", *args], env=self.env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        return r.stdout + r.stderr

    def write(self, pools, **more):
        with open(self.d + "/pools.json", "w") as f:
            json.dump({"port": self.port, "pools": pools, **more}, f)

    def models(self):
        return {m["name"]: m for m in json.loads(self.cli("status", "--json"))["pool"]["models"]}

    def ask(self, model, timeout=60, **more):
        """(HTTP code, answer, seconds)"""
        began = time.time()
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % self.port, json.dumps(dict({"model": model, "messages": [{"role": "user", "content": "hi"}]}, **more)).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with LOCAL.open(req, timeout=timeout) as r:
                text = r.read().decode()
                return r.status, text if more.get("stream") else json.loads(text), time.time() - began
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())["error"]["message"], time.time() - began
        except OSError as e:
            return 0, str(e), time.time() - began

    def later(self, *a, **k):
        """asks in the background; the returned function waits for the answer"""
        box = []
        t = threading.Thread(target=lambda: box.append(self.ask(*a, **k)), daemon=True)
        t.start()
        return lambda: (t.join(70), box[0] if box else None)[1]

    def until(self, ok, seconds=15):
        end = time.time() + seconds
        while time.time() < end:
            now = self.models()
            if ok(now):
                return now
            time.sleep(0.3)
        return self.models()


QWEN = {"engine": "rusting", "gpus": [0]}
MUSE = {"engine": "rusting", "gpus": [1], "args": ["--muse"]}


def requests(p):
    p.write({"qwen": dict(QWEN, off=True), "muse": dict(MUSE, off=True), "third": dict(QWEN, off=True), "far": {"url": "http://127.0.0.1:9"}}, auto={"idle": 4, "wait": 40})
    out = p.cli("start", "pool")
    check("a pool in which nothing is loaded starts", "a model starts when somebody asks for it" in out, out)
    with LOCAL.open("http://127.0.0.1:%d/v1/models" % p.port) as r:
        names = [m["id"] for m in json.load(r)["data"]]
    check("programs see the models that a request would start", names == ["qwen", "muse", "third"], names)
    first, second = p.later("qwen"), p.later("muse")
    (a, qwen, took), (b, muse, _) = first(), second()
    check("two requests start two models at the same time, both are answered", a == b == 200 and muse["muse"] and not qwen["muse"] and took < 15, (a, qwen, b, muse, took))
    check("... the next request is answered at once by the same process", p.ask("qwen")[1] == qwen and p.ask("qwen")[2] < 1)
    check("a server on another PC that is away is refused at once", p.ask("far")[0] == 503 and p.ask("far")[2] < 2)
    check("an unknown name, too", p.ask("nobody")[0] == 404)

    slow = p.later("qwen", seconds=6)
    time.sleep(0.5)
    code, third, took = p.ask("third")
    check("a model on a taken card waits for the running answer, then takes its place", code == 200 and slow()[0] == 200 and 6 < took < 25, (code, third, took, slow()))
    now = p.models()
    check("... the one on the other card stays", now["qwen"]["state"] == "not loaded" and now["third"]["state"] == "ready" and p.ask("muse")[1] == muse, now)
    code, text, _ = p.ask("qwen", stream=True)
    check("a streamed request gets a sign of life while it waits, then its answer", code == 200 and ": waiting for qwen" in text and text.endswith("data: [DONE]\n\n") and "error" not in text, text)
    return muse


def room(p, muse):
    p.cli("pool", "unload", "qwen")
    check("\"pool unload\" ends a model that a request started", p.models()["qwen"]["state"] == "not loaded")
    p.others(4900, 0)
    waits = p.later("qwen")
    now = p.until(lambda m: m["qwen"]["why"])["qwen"]
    check("a game on the card: it waits and says why", now["state"] == "waiting" and "GPU 0 is in use by another program (4,900 of 6,144 MiB)" in now["why"] and now["asked"] == 1, now)
    check("... \"pool\" shows it", "waits (1 request): GPU 0 is in use" in p.cli("pool"), p.cli("pool"))
    p.others(300, 0)
    check("... and starts when the card is free", waits()[0] == 200)
    p.cli("pool", "unload", "qwen")
    p.others(4900, 0)
    with socket.create_connection(("127.0.0.1", p.port)) as s:
        data = json.dumps({"model": "qwen", "messages": []}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nContent-Length: %d\r\n\r\n%s" % (len(data), data))
        p.until(lambda m: m["qwen"]["state"] == "waiting")
    now = p.until(lambda m: m["qwen"]["state"] == "not loaded", 5)["qwen"]
    check("a program that hangs up is taken off the list, nothing starts for it", now["state"] == "not loaded", now)
    p.others(0, 0)

    out = p.cli("pool", "keep", "muse")
    check("changing the file ends nothing that runs", p.ask("muse")[1] == muse, out)
    p.cli("pool", "load", "third")
    out = p.cli("pool", "load", "qwen", "--when-free")
    now = p.until(lambda m: m["qwen"]["why"])
    check("--when-free: in the queue, and no other model is stopped for it", now["qwen"]["state"] == "waiting" and "third runs there" in now["qwen"]["why"] and now["third"]["state"] == "ready", (out, now))
    p.cli("pool", "unload", "third")
    now = p.until(lambda m: m["qwen"]["state"] == "ready")
    check("... it starts when the card is given back", now["qwen"]["state"] == "ready", now)
    p.cli("pool", "unload", "qwen")
    check("... and leaves the queue with \"pool unload\"", p.until(lambda m: m["qwen"]["state"] == "not loaded")["qwen"]["state"] == "not loaded" and "wanted" not in open(p.d + "/pools.json").read())


def failing(p):
    cfg = json.load(open(p.d + "/pools.json"))
    p.write(dict(cfg["pools"], broken=dict(QWEN, off=True, args=["--broken"]), fourth=dict(MUSE, off=True)), auto={"idle": 1, "wait": 5})
    p.cli("pool", "reload")
    code, text, took = p.ask("broken")
    check("a model that does not start: the reason, and not a second try at once", code == 503 and "ended while it was loading" in text and p.ask("broken")[2] < 2, (code, text, took))
    with LOCAL.open("http://127.0.0.1:%d/v1/models" % p.port) as r:
        listed = {m["id"]: m for m in json.load(r)["data"]}
    check("... /v1/models does not offer it any more, and says of the others what they are", "broken" not in listed and listed["muse"]["kind"] == "model"
          and listed["muse"]["state"] == "ready" and any(m["state"] == "on request" for m in listed.values()), listed)
    code, text, took = p.ask("fourth")
    check("\"keep\": the model stays, the request ends after its time with the reason", code == 503 and "set to stay" in text and 4 < took < 12, (code, text, took))
    out = p.cli("pool", "auto", "off")
    check("pool auto off: refused at once again", p.ask("qwen")[0] == 503 and p.ask("qwen")[2] < 1, out)


def little_ram():
    """the estimate of the RAM, without a pool"""
    sys.path.insert(0, ROOT + "/scripts")
    import script_folders  # noqa: F401
    import pools_demand as D
    gpus, both = {0: 6144, 1: 6144}, {"pools": {"qwen": QWEN, "muse": MUSE}}
    had = D.ram_gib
    try:
        out = {}
        for gib in (16, 32, 0):
            D.ram_gib = lambda: gib
            out[gib] = D.too_much(both, gpus)
        check("16 GB of RAM: Qwen4 and Muse not at once, 32 GB: yes, unknown: yes", "GB of RAM" in out[16] and out[32] == out[0] == "", out)
        D.ram_gib = lambda: 8
        check("... one alone always, also with the small ones", D.too_much({"pools": {"qwen": QWEN, "embed": {"engine": "embed"}}}, gpus) == "")
    finally:
        D.ram_gib = had


def main():
    little_ram()
    with tempfile.TemporaryDirectory() as d:
        p = Pool(d)
        try:
            muse = requests(p)
            room(p, muse)
            failing(p)
        finally:
            p.cli("stop")
            if bad:
                print(open(d + "/state/pool.log").read()[-3500:] if os.path.exists(d + "/state/pool.log") else "no log")
    print("all passed" if not bad else "%d failed" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stand-in"]:
        stand_in(sys.argv[2:])
    else:
        main()

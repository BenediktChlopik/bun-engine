#!/usr/bin/env python3
"""scripts/launchers/glimmer15.py without the engine, model or GPU: card choice, the command it starts, and its two changes to the engine's server.

A stand-in takes the place of the engine's glimmer_serve.py, so this test cannot see whether the pinned fork still works that way.
"""
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import glimmer15 as G  # noqa: E402

SERVER = """
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

class Runner:
    def complete(self, request, send=None):
        time.sleep(request.get("sleep", 0))
        return {"got": request}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"status": "ok"})

    def do_POST(self):
        self.reply(Runner().complete(json.loads(self.rfile.read(int(self.headers["Content-Length"])))))

def main():
    HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
"""
SMI = """#!/bin/sh
if [ "$SMALL" ]; then printf '0, 7.5, 6144\\n1, 7.5, 6144\\n'; else printf '0, 7.5, 6144\\n1, 7.5, 6144\\n2, 8.6, 12288\\n'; fi
"""
failed = 0


def check(name, good, detail=""):
    global failed
    failed += not good
    print("[%s] %s%s" % ("PASS" if good else "FAIL", name, "" if good else "\n" + str(detail)))


def said(argv, **env):
    """what run() prints, or why it ends"""
    old = dict(os.environ)
    os.environ.update(env)
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            G.run(argv)
        return out.getvalue()
    except SystemExit as e:
        return "ended: %s" % e
    finally:
        os.environ.clear()
        os.environ.update(old)


with tempfile.TemporaryDirectory() as d:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ.pop("MUSE_MODEL", None)
    os.environ.pop("Q4_HOST", None)
    with open(d + "/nvidia-smi", "w") as f:
        f.write(SMI)
    os.chmod(d + "/nvidia-smi", 0o755)
    os.environ["PATH"] = d + ":" + os.environ["PATH"]
    G.MODELS, G.MODEL, G.RUNNER = d + "/models", d + "/models/m.gguf", d + "/runner"
    r = said(["--dry-run"])
    check("without the files it says how to get them", "download muse-glimmer15" in r, r)
    os.makedirs(G.MODELS + "/packed-int4")
    for f in [G.MODEL] + [G.MODELS + "/packed-int4/" + x for x in G.TOKENIZER]:
        open(f, "w").close()
    r = said(["--dry-run"])
    check("without the engine it says how to build it", "glimmer15 build" in r, r)
    open(G.RUNNER, "w").close()
    r = said(["--dry-run"])
    check("the RTX 30 card, 256K, no draft model, a 12 GB budget", all(x in r for x in
          ("CUDA_VISIBLE_DEVICES=2 ", "--capacity 262144", "--no-draft", "--vram-budget 12G", "--host 127.0.0.1", "--port 8080")) and "warning" not in r, r)
    r = said(["--ctx", "65536", "--port=9000", "--dry-run"])
    check("window and port as given", "--capacity 65536" in r and "--port 9000" in r, r)
    r = said(["--dry-run"], SMALL="1")
    check("refused: no RTX 30 card", "no RTX 30 card" in r, r)
    r = said(["--dry-run"], CUDA_VISIBLE_DEVICES="0,1")
    check("refused: the pool gave it other cards only", "no RTX 30 card" in r and "0,1" in r, r)
    r = said(["--dry-run"], CUDA_VISIBLE_DEVICES="2,0")
    check("of the pool's cards it takes the RTX 30", "CUDA_VISIBLE_DEVICES=2 " in r, r)
    r = said(["--dry-run"], Q4_HOST="0.0.0.0")
    check("an open address is pointed out: this server asks for no key", "warning" in r and "no key" in r, r)
    for argv, text in ((["--users", "2"], "takes --ctx"), (["--ctx", "300000"], "262144"), (["--ctx"], "wants a value"), (["--port", "x"], "wants a number")):
        r = said(argv)
        check("refused: %s" % " ".join(argv), "ended" in r and text in r, r)
    r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "muse", "--users", "2", "--glimmer15"], capture_output=True, text=True)
    check("bun-engine muse --glimmer15 reaches this engine", r.returncode != 0 and "glimmer15: --users" in r.stderr, r.stdout + r.stderr)

    # the engine's server: any model name, and /health beside a running request
    src = d + "/state/src/engine/src/glimmer15"
    os.makedirs(src)
    with open(src + "/glimmer_serve.py", "w") as f:
        f.write(SERVER)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, ROOT + "/scripts/launchers/glimmer15.py", "serve", "serve", "--port", str(port)],
                              env=dict(os.environ, STRATA_DIR=d + "/state", PYTHONDONTWRITEBYTECODE="1"), stderr=subprocess.DEVNULL)
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = "http://127.0.0.1:%d" % port
    ask = lambda body: json.load(local.open(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode()), timeout=30))
    try:
        for _ in range(100):
            try:
                local.open(url + "/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        got = ask({"model": "muse", "messages": []})["got"]
        check("the pool's model name does not reach the engine", "model" not in got and got == {"messages": []}, got)
        slow = threading.Thread(target=ask, args=({"sleep": 3},))
        slow.start()
        time.sleep(0.5)
        t = time.time()
        ok = json.load(local.open(url + "/health", timeout=10))["status"] == "ok"
        check("/health answers while a request computes", ok and time.time() - t < 1.5, time.time() - t)
        slow.join()
    finally:
        server.kill()
        server.wait()

sys.exit(1 if failed else 0)

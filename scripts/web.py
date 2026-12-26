#!/usr/bin/env python3
"""The web page of bin/bun-engine; start it with "bun-engine web". It shows "status --json" and runs the commands of the tool.

It listens on 127.0.0.1 only. Every request for data or for a command needs the key from the link ("#..."), and the Host header has to name
this PC, so that another web page open in the browser can neither read nor start anything.
"""
import argparse
import hmac
import json
import os
import shlex
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = [sys.executable, ROOT + "/bin/bun-engine"]
PAGE = ROOT + "/scripts/web.html"
SERVERS = ("muse", "qwen", "embed", "pool")
COMMANDS = {"start": SERVERS, "stop": SERVERS, "pool": ("add", "remove", "reload"), "model": ("add", "remove", "load", "unload", "switch")}
ONE_AT_A_TIME = threading.Lock()  # two commands must not write the pool file at once


def cli(args):
    try:
        r = subprocess.run(CLI + args, capture_output=True, text=True, errors="replace", timeout=600, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return 1, "bun-engine: no answer after 600 s"
    return r.returncode, r.stdout + r.stderr


def command(body):
    """the arguments for the tool, or a reason to refuse. body: {"args": [...], "options": "text for the server or engine"}"""
    args, extra = body.get("args"), body.get("options", "")
    if not isinstance(args, list) or len(args) < 2 or not all(isinstance(a, str) and len(a) < 500 for a in args) or not isinstance(extra, str):
        return None, "args: a list of at least two words; options: text"
    if args[0] not in COMMANDS or args[1] not in COMMANDS[args[0]] or "--" in args:
        return None, "this page does not run that"
    try:
        extra = shlex.split(extra)
    except ValueError as e:
        return None, "options: %s" % e
    if args[0] == "stop":
        return args[:2], None
    # the page does not sit and wait for a model: it shows the state as it changes
    if extra and args[0] == "model":
        extra = ["--"] + extra
    return args[:2] + ["--no-wait"] + args[2:] + extra, None


def handler(key):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60

        def log_message(self, *a):
            pass

        def send(self, code, kind, data):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                                        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(data)

        def answer(self, code, value):
            self.send(code, "application/json", json.dumps(value).encode())

        def refuse(self, code, text):
            self.close_connection = True  # an unread body must not be taken for the next request
            self.answer(code, {"error": text})

        def local(self):
            """the name the browser used has to be this PC; a foreign name that resolves to 127.0.0.1 is turned away"""
            try:
                return urlsplit("//" + self.headers.get("Host", "")).hostname in ("127.0.0.1", "localhost", "::1")
            except ValueError:
                return False

        def allowed(self):
            return hmac.compare_digest(self.headers.get("X-Bun-Key", "").encode(), key.encode())

        def do_GET(self):
            url = urlsplit(self.path)
            if not self.local():
                return self.refuse(403, "open this page as http://127.0.0.1")
            if url.path == "/health":
                return self.answer(200, {"status": "ok"})
            if url.path == "/":
                with open(PAGE, "rb") as f:
                    return self.send(200, "text/html; charset=utf-8", f.read())
            if not self.allowed():
                return self.refuse(401, "the key is missing: use the link that \"bun-engine web\" prints")
            if url.path == "/api/state":
                code, out = cli(["status", "--json"])
                if code:
                    return self.refuse(500, out)
                return self.send(200, "application/json", out.encode())
            if url.path == "/api/logs":
                name = parse_qs(url.query).get("name", [""])[0]
                if name not in SERVERS + ("web",):
                    return self.refuse(404, "no such log")
                code, out = cli(["logs", name, "-n", "200"])
                return self.answer(200, {"text": out})
            self.refuse(404, "not here")

        def do_POST(self):
            if not self.local() or not self.allowed():
                return self.refuse(401, "the key is missing: use the link that \"bun-engine web\" prints")
            n = self.headers.get("Content-Length", "")
            if self.path != "/api/run" or self.headers.get("Content-Type", "").split(";")[0] != "application/json" or not n.isdigit() or int(n) > 65536:
                return self.refuse(400, "not a command")
            try:
                args, why = command(json.loads(self.rfile.read(int(n))))
            except (ValueError, AttributeError):
                args, why = None, "not a JSON object"
            if why:
                return self.refuse(400, why)
            with ONE_AT_A_TIME:
                code, out = cli(args)
            self.answer(200, {"code": code, "command": "bun-engine " + shlex.join(args), "output": out})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--key-file", required=True)
    a = ap.parse_args()
    with open(a.key_file) as f:
        key = f.read().strip()
    if len(key) < 16:
        sys.exit("web: the key in %s is too short; delete the file and start again" % a.key_file)

    class Server(ThreadingHTTPServer):
        daemon_threads = True

    Server(("127.0.0.1", a.port), handler(key)).serve_forever()


if __name__ == "__main__":
    main()

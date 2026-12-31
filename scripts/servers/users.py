#!/usr/bin/env python3
"""One model for several people at the same time, everybody with the same share of the speed.

  bin/bun-engine users add NAME               make a key for a person (printed once more by "users list")
  bin/bun-engine users remove NAME
  bin/bun-engine users list
  bin/bun-engine serve --users N [--ctx TOKENS PER PERSON] [--port P] [cluster options, e.g. --mtp]
  bin/bun-engine serve --muse --users N [--ctx TOKENS PER PERSON] [--port P] [muse options]

serve starts "cluster" (--muse: "muse") with N slots on a local port and a gate in front of it on --port (default 8080, address: Q4_HOST):
  - the engine gives every slot one step in turn, and splits the time between people who read a prompt and people who get an answer
  - the gate runs one request per person (more only while at least one slot stays free), so that nobody gets more by sending more
  - without keys a person is an IP address, and the gate listens on this machine only
Plain HTTP: keys and chats can be read in the network. Use it in a trusted LAN or behind a VPN / HTTPS proxy.
"""
import collections
import http.client
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import ports  # noqa: E402  every standard port, in one place (scripts/tools/ports.py)
import front  # noqa: E402  what the servers in front of an engine share
from front import FOREIGN, MAX_BODY, answer_for, forwarded, gone, passes, this_pc, watch_peer  # noqa: E402,F401  (also for those who ask users.py)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KEYS = os.environ.get("USERS_FILE") or ROOT + "/runs/bantam/users.txt"
LAUNCH = os.environ.get("USERS_LAUNCH", "").split() or [ROOT + "/bin/bun-engine"]  # the tests replace it
# everything else stays closed: /slots, for example, shows the chats of the others
GENERATE = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses")
READ = ("/v1/models", "/health")
MAX_WAITING = 8  # per person


def load_keys():
    """{key: name}"""
    try:
        with open(KEYS) as f:
            return {k: n for n, k in (line.split() for line in f if line.strip())}
    except FileNotFoundError:
        return {}


def save_keys(keys):
    os.makedirs(os.path.dirname(os.path.abspath(KEYS)), exist_ok=True)
    tmp = KEYS + ".new"
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.writelines("%s %s\n" % (n, k) for k, n in keys.items())
    os.replace(tmp, KEYS)


class Turns:
    """who may use a slot: people without a running request first, among them the one whose last turn is the longest ago"""

    def __init__(self, slots):
        self.free, self.lock = slots, threading.Lock()
        self.running = collections.Counter()
        self.waiting = {}  # person: their requests, oldest first
        self.last, self.count = {}, 0  # person: number of their last turn

    def enter(self, who):
        """an event that is set when it is this request's turn; None: too many waiting"""
        e = threading.Event()
        with self.lock:
            q = self.waiting.setdefault(who, collections.deque())
            if len(q) >= MAX_WAITING:
                return None
            q.append(e)
            self.next()
        return e

    def next(self):
        while self.free and self.waiting:
            who = min(self.waiting, key=lambda w: (self.running[w], self.last.get(w, 0)))
            # a second request of the same person only while a slot stays free for somebody new
            if self.running[who] and self.free < 2:
                return
            q = self.waiting[who]
            q.popleft().set()
            if not q:
                del self.waiting[who]
            self.count += 1
            self.last[who] = self.count
            self.running[who] += 1
            self.free -= 1

    def leave(self, who, e):
        with self.lock:
            if e.is_set():
                self.running[who] -= 1
                self.running += collections.Counter()  # drop zeros
                self.free += 1
            else:
                q = self.waiting[who]
                q.remove(e)
                if not q:
                    del self.waiting[who]
            self.next()


def gate(address, backend_port, slots, open_door):
    turns = Turns(slots)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 600

        def setup(self):
            watch_peer(self.request)
            super().setup()

        def log_message(self, *a):
            pass

        def refuse(self, code, text):
            front.refuse(self, code, text, "gate", code_too=True)

        def person(self):
            return self.client_address[0] if open_door else front.key_name(self.headers, load_keys())  # read again each time: "users add / remove" work while the server runs

        def relay(self, body):
            c = http.client.HTTPConnection("127.0.0.1", backend_port, timeout=7200)
            try:
                front.pass_back(self, c, self.command, self.path, body, {"Content-Type": "application/json"} if body is not None else {})
            except front.NoAnswer:
                self.refuse(502, "the model server does not answer")
            finally:
                c.close()  # the client left: closing the connection stops the generation too

        def do_GET(self):
            path = self.path.split("?")[0]
            if front.shut(self, open_door, refuse=type(self).refuse):
                return
            if path not in READ:
                return self.refuse(404, "not available here")
            if path != "/health" and not self.person():
                return self.refuse(401, "unknown key")
            self.relay(None)

        def do_POST(self):
            if front.shut(self, open_door, refuse=type(self).refuse):
                return
            who = self.person()
            if not who:
                return self.refuse(401, "unknown key")
            if self.path.split("?")[0] not in GENERATE:
                return self.refuse(404, "not available here")
            n = self.headers.get("Content-Length", "")
            if not n.isdigit() or int(n) > MAX_BODY:
                return self.refuse(413, "a Content-Length of at most %d bytes is needed" % MAX_BODY)
            try:
                body = json.loads(self.rfile.read(int(n)))
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self.refuse(400, "not a JSON object")
            body.pop("id_slot", None)  # the slot is the gate's business
            for many in ("n", "n_cmpl", "best_of"):  # several answers at once would take several slots
                if body.get(many) not in (None, 1):
                    return self.refuse(400, '"%s" must be 1 here' % many)
            if isinstance(body.get("prompt"), list) and any(isinstance(p, (str, list)) for p in body["prompt"]):
                return self.refuse(400, "one prompt per request here")
            turn = turns.enter(who)
            if not turn:
                return self.refuse(429, "%d of your requests are already waiting" % MAX_WAITING)
            try:
                while not turn.wait(1):
                    if gone(self.connection):
                        return
                self.relay(json.dumps(body).encode())
            finally:
                turns.leave(who, turn)

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 64

    return Server(address, Handler)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def healthy(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        c.request("GET", "/health")
        return c.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        c.close()


def serve(argv):
    opt, rest = {"--users": "2", "--ctx": "16384", "--port": str(ports.ENGINE)}, []
    model = "cluster"
    while argv:
        k = argv.pop(0)
        if k == "--":
            rest += [k] + argv
            break
        if k == "--muse":
            model = "muse"
            continue
        if k in opt:
            if not argv or not argv[0].isdigit() or int(argv[0]) < 1:
                raise SystemExit("serve: a number is missing at " + k)
            opt[k] = argv.pop(0)
        else:
            rest.append(k)
    users, ctx, port = int(opt["--users"]), int(opt["--ctx"]), int(opt["--port"])
    host, open_door = os.environ.get("Q4_HOST", "127.0.0.1"), not load_keys()
    if open_door and host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("serve: make keys before you open this to the network: bin/bun-engine users add NAME")
    inner = free_port()
    cmd = LAUNCH + [model] + (["--llama"] if model == "cluster" else []) + ["--users", str(users), "--ctx", str(users * ctx), "--port", str(inner)] + rest
    env = dict(os.environ, Q4_HOST="127.0.0.1")
    if "--dry-run" in rest:
        raise SystemExit(subprocess.run(cmd, env=env).returncode)

    def interrupted(*_):
        raise KeyboardInterrupt

    door = gate((host, port), inner, users, open_door)  # first, so that a busy port shows before the model is loaded
    signal.signal(signal.SIGTERM, interrupted)
    p = subprocess.Popen(cmd, env=env, start_new_session=True)
    code = 0
    try:
        while not healthy(inner):
            if p.poll() is not None:
                raise SystemExit("serve: the model server ended (exit code %d)" % p.returncode)
            time.sleep(1)
        threading.Thread(target=door.serve_forever, daemon=True).start()
        print("ready   : http://%s:%d/v1, %d people at a time, %d tokens each, %s"
              % (host, port, users, ctx, "a person = an IP address" if open_door else "%d keys" % len(load_keys())), flush=True)
        code = p.wait()
        print("serve: the model server ended (exit code %d)" % code, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
    raise SystemExit(1 if code else 0)


def main():
    argv = sys.argv[1:]
    if argv[:1] == ["serve"] and not {"-h", "--help"} & set(argv):
        return serve(argv[1:])
    keys = load_keys()
    if argv[:1] == ["add"] and len(argv) == 2:
        if not re.fullmatch(r"[\w.-]{1,40}", argv[1]) or argv[1] in keys.values():
            raise SystemExit("users: %s exists already or is not a plain name" % argv[1])
        key = "tf-" + secrets.token_urlsafe(24)
        keys[key] = argv[1]
        save_keys(keys)
        print("%s  %s" % (argv[1], key))
    elif argv[:1] == ["remove"] and len(argv) == 2:
        if argv[1] not in keys.values():
            raise SystemExit("users: no " + argv[1])
        save_keys({k: n for k, n in keys.items() if n != argv[1]})
    elif argv == ["list"]:
        for k, n in keys.items():
            print("%s  %s" % (n, k))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

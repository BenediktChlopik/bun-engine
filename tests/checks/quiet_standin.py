"""For door_check.py, later_check.py and night_check.py: a stand-in for the engine, the front door before it, and what asks them. As a program ("rusting run ... --port N" and
"rusting tune ...", put in place of bin/bun-engine by BUN_ENGINE_LAUNCH) it is the engine that night_check.py starts and stops. In the pool (POOLS_LAUNCH) it is also
"cluster --rusting ... --port N", one model over several PCs, and as BUN_ENGINE_LAUNCH "cluster tune"."""
import http.client
import http.server
import json
import os
import signal
import socket
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("DOOR_BEAT", "0.4")
os.environ.pop("Q4_HOST", None)
sys.path.insert(0, ROOT + "/scripts")
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
import door as D  # noqa: E402


def until(done, seconds=10):
    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        time.sleep(0.02)
    return done()


class Engine:
    """a stand-in: `state` is what /health says; `deaths`: how the next requests end ("before", "head", "middle"); asked: every request that arrived"""

    def __init__(self, port=None):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = port or s.getsockname()[1]
        self.state, self.deaths, self.asked, self.pace, self.left, self.server, self.recent, self.busy, self.stats = "ok", [], [], 0, 0, None, [], 0, True
        self.long, self.refuse, self.line = 3, False, 0  # line: requests that stand in line
        self.slots = None  # chats at once, where /health says it

    def up(self):
        me = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def answer(self, code, body, kind="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("X-Engine", "stand-in")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    return self.answer(200 if me.state == "ok" else 503, {"status": me.state, "waiting": me.busy + me.line} | ({"slots": me.slots} if me.slots else {}))
                if self.path == "/api/stats":
                    return self.answer(200, {"state": "generating" if me.busy else "idle", "busy": me.busy, "live_prompt": 0, "recent": me.recent}) if me.stats else self.answer(401, {})
                self.answer(200, {"data": [{"id": "m"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                me.asked.append((self.path, dict(self.headers.items()), body))
                death = me.deaths.pop(0) if me.deaths else None
                if death == "before":
                    self.close_connection = True
                    return self.connection.shutdown(socket.SHUT_RDWR)
                if body.get("no") or me.refuse:
                    return self.answer(400, {"error": {"message": "no such thing"}})
                if not body.get("stream"):
                    return self.answer(200, {"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}]})
                me.busy += 1
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for i in range(body.get("pieces", me.long)):
                        if death == "middle" and i == 1:
                            self.close_connection = True
                            return self.connection.shutdown(socket.SHUT_RDWR)
                        piece = b"data: %s\n\n" % json.dumps({"choices": [{"delta": {"content": "w%d " % i}}]}).encode()
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                        time.sleep(me.pace)
                    piece = b"data: %s\n\ndata: [DONE]\n\n" % json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}).encode()
                    self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(piece), piece))
                except OSError:
                    me.left += 1
                finally:
                    me.busy -= 1

        class S(http.server.ThreadingHTTPServer):
            daemon_threads, allow_reuse_address = True, True

            def handle_error(self, *a):
                pass

        self.server = S(("127.0.0.1", self.port), H)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return self

    def down(self):
        self.server.shutdown()
        self.server.server_close()


def front_door(engine, wait=20, open_door=True):
    s = D.Door(("127.0.0.1", 0), ("127.0.0.1", engine.port), wait, open_door)
    threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    return s


def ask(port, body=None, path="/v1/chat/completions", method=None, **headers):
    """(status, headers, bytes, seconds, did it break off?)"""
    c, began = http.client.HTTPConnection("127.0.0.1", port, timeout=30), time.monotonic()
    c.request(method or ("GET" if body is None else "POST"), path, None if body is None else json.dumps(body), {k.replace("_", "-"): v for k, v in headers.items()})
    r = c.getresponse()
    try:
        data, broken = r.read(), False
    except http.client.IncompleteRead as e:
        data, broken = e.partial, True
    c.close()
    return r.status, dict(r.getheaders()), data, time.monotonic() - began, broken


def aside(f, *a, **k):
    got = []
    t = threading.Thread(target=lambda: got.append(f(*a, **k)), daemon=True)
    t.start()
    return t, got


def write_child(folder, pid):
    """$STANDIN/child, in one step: the check reads it as soon as it is there"""
    with open(folder + "/child.new", "w") as f:
        f.write(str(pid))
    os.replace(folder + "/child.new", folder + "/child")


def cluster_tune(folder):
    """"cluster tune": one slice. $STANDIN/tune says "slice", "done", "fail", "fail-playing", "game" (a game spoils it, then "done"), or "long" (with a process of its own, which
    only Ctrl-C ends)"""
    with open(folder + "/tune") as f:
        what = f.read().strip()
    print("stand-in: cluster tune does " + what, flush=True)
    if what == "fail-playing":  # a game starts on a helper during the slice
        open(folder + "/playing", "w").close()
    if what.startswith("fail"):
        sys.exit("a PC broke off")
    if what == "game":
        with open(folder + "/tune", "w") as f:
            f.write("done")
        print("game    : cs2 on me@gaming: it is left out until it is over", flush=True)
        sys.exit(1)
    if what == "long":
        import subprocess
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)  # as an engine on another PC
        write_child(folder, child.pid)
        try:
            time.sleep(600)
        except KeyboardInterrupt:
            child.kill()
            child.wait()
            sys.exit(130)
    time.sleep(0.5)
    os.makedirs(os.environ["POOL_TUNE_DIR"], exist_ok=True)
    with open(os.environ["POOL_TUNE_DIR"] + "/best.json", "w") as f:
        json.dump({"finished": what == "done"}, f)


def program(argv):
    """the engine as "bun-engine start" runs it, and "rusting tune". What tune does is in the file $STANDIN/tune: "slice", "done", "fail" or "long"; every call is written down"""
    folder = os.environ["STANDIN"]
    with open(folder + "/calls", "a") as f:
        f.write(json.dumps({"argv": argv, "quant": os.environ.get("QUANT_NAME"), "pid": os.getpid(), "at": time.time()}) + "\n")
    if argv[:2] == ["cluster", "tune"]:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        return cluster_tune(folder)
    if argv[:2] == ["rusting", "tune"]:
        with open(folder + "/tune") as f:
            what = f.read().strip()
        with open(folder + "/rusting/tune-state.json", "w") as f:
            json.dump({"done": what not in ("slice", "fail", "long")}, f)
        print("stand-in: tune does " + what, flush=True)
        if what == "fail":
            sys.exit("no model")
        if what == "long":  # with an engine of its own beside it, as the real one has; and it does not end at once when asked to
            import subprocess
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            write_child(folder, child.pid)
            signal.signal(signal.SIGTERM, lambda *_: (time.sleep(0.3), sys.exit(130)))
            time.sleep(600)
        time.sleep(0.5)
        return
    if argv[0] in ("bench", "math", "pool") or argv[:2] in (["rusting", "check"], ["rusting", "load"]):  # measured and checked at night
        time.sleep(0.2)
        return
    if argv[0] == "idletest":
        time.sleep(0.3)
        return
    if argv[0] in ("fieldtest", "featuretest", "cardtest"):  # "night --tests": $STANDIN/tune says "done", "findings", "broken" or "long-test"
        with open(folder + "/tune") as f:
            what = f.read().strip()
        if what == "broken":
            sys.exit("no model")
        if what == "findings":
            sys.exit("not measured: tune" if argv[0] == "fieldtest" else "FAILED: door")
        if what == "long-test":
            import subprocess
            write_child(folder, subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True).pid)  # as a test's server
            time.sleep(600)
        time.sleep(0.5)
        return
    split = argv[:2] == ["cluster", "--rusting"]  # one model over several PCs: nothing listens at its port until it is ready
    mark = folder + ("/no-cluster" if split else "/no-start")
    if os.path.exists(mark) and (split or "--rpc" not in argv):  # the card is not free yet
        os.remove(mark)
        sys.exit("no video memory")
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    e = Engine(int(argv[argv.index("--port") + 1]))
    if split:
        time.sleep(1.5)
    else:
        e.state = "loading"
        e.up()
        time.sleep(0.5)
    e.state = "ok"
    if split:
        e.up()
    while True:
        time.sleep(60)


if __name__ == "__main__":
    program(sys.argv[1:])

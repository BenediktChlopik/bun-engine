#!/usr/bin/env python3
"""scripts/dual.py and "bench --with" against two stand-in servers. No model, GPU or board needed."""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = HERE + "/../../scripts"


def serve(kind, args):
    """gpu: 40 tok/s, boards: 20; 10 % less while the other one works (seen through a shared directory)"""
    d = os.environ["DUAL_TEST_DIR"]
    port = int(args[args.index("--port") + 1]) if kind == "gpu" else int(os.environ["PORT"])
    other = d + ("/busy-board" if kind == "gpu" else "/busy-gpu")
    json.dump({"cpus": sorted(os.sched_getaffinity(0)), "args": args, "env": {k: os.environ.get(k) for k in ("CARDS", "THREADS", "NUMA", "BACKEND")}},
              open(d + "/" + kind + ".json", "w"))
    signal.signal(signal.SIGTERM, lambda *_: (open(d + "/stopped-" + kind, "w").close(), os._exit(0)))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self.reply({"status": "ok"})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            mine = d + "/busy-" + kind
            open(mine, "w").close()
            time.sleep(0.1 if kind == "gpu" else 0.25)
            v = (40 if kind == "gpu" else 20) * (0.9 if os.path.exists(other) else 1)
            os.remove(mine)
            self.reply({"timings": {"predicted_per_second": v, "predicted_n": 1, "prompt_per_second": 100, "prompt_n": 1, "prompt_ms": 10}})

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def dual(d, *args, **env):
    me = "%s %s --serve " % (sys.executable, os.path.abspath(__file__))
    e = dict(os.environ, CARDS="4", DUAL_TEST_DIR=d, DUAL_GPU_LAUNCH=me + "gpu", DUAL_BOARD_LAUNCH=me + "board", PYTHONDONTWRITEBYTECODE="1", **env)
    return subprocess.Popen([sys.executable, SCRIPTS + "/dual.py", *args], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def until(cond):
    end = time.time() + 20
    while not cond() and time.time() < end:
        time.sleep(0.1)
    return cond()


def main():
    results = []

    def check(name, ok):
        results.append(ok)
        print("[%s] %s" % ("PASS" if ok else "FAIL", name))

    sys.dont_write_bytecode = True
    sys.path.insert(0, SCRIPTS)  # dual.py takes ports.py from there
    spec = importlib.util.spec_from_file_location("dual", SCRIPTS + "/dual.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    two_sockets = [(0, [0, 4]), (0, [1, 5]), (1, [2, 6]), (1, [3, 7])]
    gpu, board = m.split(two_sockets, 2, 1)
    check("the boards get the cores of their own socket", m.cpu_list(board) == "2,3,6,7" and m.cpu_list(gpu) == "0,1,4,5")

    ports = "--port", "18480", "--board-port", "18481"
    urls = "http://127.0.0.1:18480", "http://127.0.0.1:18481"
    p = subprocess.run([sys.executable, SCRIPTS + "/dual.py"], env=dict(os.environ, CARDS="0"), capture_output=True, text=True)
    check("refuses to start without a board", p.returncode != 0 and "no board" in p.stderr)
    if len(m.cores()) < 2:
        print("[SKIP] the rest needs two physical cores")
        sys.exit(not all(results))
    with tempfile.TemporaryDirectory() as d:
        out = dual(d, *ports, "--dry-run").communicate(timeout=20)[0]
        check("--dry-run starts nothing", "CARDS=4" in out and not os.path.exists(d + "/gpu.json"))
        out = dual(d, *ports, "--dry-run", "--strata", "--ctx", "32768", STRATA_DIR=d).communicate(timeout=20)[0]
        check("--strata: the other GPU engine", "bin/bun-engine strata run --port 18480 --ctx 32768" in out)
        open(d + "/start-tuned.sh", "w").close()
        out = dual(d, *ports, "--dry-run", "--strata", STRATA_DIR=d).communicate(timeout=20)[0]
        check("--strata: with the settings that tune found", d + "/start-tuned.sh --port 18480" in out)
        p = dual(d, *ports, "--ctx", "1024", "--mtp")
        log = []
        reader = threading.Thread(target=lambda: log.extend(p.stdout), daemon=True)
        reader.start()
        up = until(lambda: sum("ready" in x for x in log) == 2)
        check("both servers become ready", up)
        if up:
            g, b = (json.load(open(d + "/%s.json" % k)) for k in ("gpu", "board"))
            check("no CPU is shared", not set(g["cpus"]) & set(b["cpus"]))
            check("options reach the right server", g["args"] == ["--port", "18480", "--ctx", "1024", "--mtp"] and g["env"]["CARDS"] == "0"
                  and b["env"]["CARDS"] == "4" and b["env"]["BACKEND"] == "fpga" and b["env"]["NUMA"] == "off")
            r = subprocess.run([sys.executable, SCRIPTS + "/../benchmarks/bench_tps.py", urls[0], "--with", urls[1]], capture_output=True, text=True, timeout=60)
            print(r.stdout + r.stderr)
            check("bench --with sees the slowdown", r.returncode == 0 and "alone   40.0" in r.stdout and "alone   20.0" in r.stdout
                  and "together   18.0" in r.stdout and "together   40.0" not in r.stdout)
            q = dual(d, *ports)
            check("a used port is refused", "is in use" in q.communicate(timeout=20)[0] and q.returncode != 0)
        p.send_signal(signal.SIGINT)
        p.wait(20)
        check("Ctrl-C stops both", p.returncode == 0 and all(os.path.exists(d + "/stopped-" + k) for k in ("gpu", "board")))
    with tempfile.TemporaryDirectory() as d:
        p = dual(d, *ports, DUAL_FAIL="1")
        until(lambda: os.path.exists(d + "/gpu.json"))
        out = p.communicate(timeout=20)[0]
        check("one server fails: the other is stopped", p.returncode != 0 and "for the boards ended" in out and os.path.exists(d + "/stopped-gpu"))
    sys.exit(not all(results))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        if sys.argv[2] == "board" and os.environ.get("DUAL_FAIL"):
            time.sleep(2)
            sys.exit(3)
        serve(sys.argv[2], sys.argv[3:])
    main()

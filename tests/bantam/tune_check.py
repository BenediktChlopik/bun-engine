#!/usr/bin/env python3
"""scripts/tune.py against a stand-in server whose speed depends on its options: does it keep the right ones? No model needed."""
import json
import os
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


def serve(args):
    """the stand-in: --mtp and --cache-cpu-share 0.92 help, --experts main helps most, --ub 2048 reads faster, misses fails"""
    opt = lambda k: args[args.index(k) + 1] if k in args else None
    if opt("--experts") == "misses":
        sys.exit("--experts misses needs a board")
    gen = 20 if os.environ["ENGINE"] == "bantam" else 24
    gen += {"main": 6, "cache": 3, "place": -4, None: 0}[opt("--experts")] + 4 * ("--mtp" in args) + 8 * ("--dflash" in args) + 2 * (opt("--cache-cpu-share") == "0.92")
    prompt = {"1024": 130, "2048": 180, None: 100}[opt("--ub")]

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
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            n = len(body["messages"][0]["content"]) // 4  # about 4 letters per token
            self.reply({"timings": {"predicted_per_second": gen, "predicted_n": body["max_tokens"], "prompt_per_second": prompt,
                                    "prompt_n": n, "prompt_ms": 1000 * n / prompt}})

    HTTPServer(("127.0.0.1", int(opt("--port"))), H).serve_forever()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve(sys.argv[2:])
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, TUNE_DIR=d, DFLASH_MODEL=os.path.abspath(__file__), CARDS="0", TUNE_LAUNCH="%s %s --serve" % (sys.executable, os.path.abspath(__file__)), PYTHONDONTWRITEBYTECODE="1")
        t = time.time()
        r = subprocess.run([sys.executable, here + "/../../scripts/tune.py", "--ctx", "1024", "--tokens", "4"], env=env, capture_output=True, text=True, timeout=600)
        print(r.stdout + r.stderr[-2000:])
        start = open(d + "/start-tuned.sh").read() if os.path.exists(d + "/start-tuned.sh") else ""
        print(start)
        ok = r.returncode == 0 and all(x in start for x in ("ENGINE=fast", "--experts main", "--cache-cpu-share 0.92", "--dflash", "--ub 2048", "CARDS=0")) and "--port" not in start
        ok &= subprocess.run(["bash", "-n", d + "/start-tuned.sh"]).returncode == 0 if start else False
    print("[PASS] tune" if ok else "[FAIL] tune")
    sys.exit(not ok)

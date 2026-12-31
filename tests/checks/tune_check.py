#!/usr/bin/env python3
"""scripts/launchers/tune.py against a stand-in server whose speed depends on its options: does it keep the right ones? No model needed."""
import json
import os
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer


def serve(args):
    """the stand-in: --mtp and --cache-cpu-share 0.92 help, --experts main helps most (misses with boards, at --miss-share 0.65),
    --ub 2048 reads faster, misses fails without boards"""
    opt = lambda k: args[args.index(k) + 1] if k in args else None
    boards = os.environ["CARDS"] != "0"
    if opt("--experts") == "misses" and not boards:
        sys.exit("--experts misses needs a board")
    gen = 24
    gen += {"misses": 9, "main": 6, "cache": 3, "place": -4, None: 0}[opt("--experts")] + 4 * ("--mtp" in args) + 8 * ("--dflash" in args) + 2 * (opt("--cache-cpu-share") == "0.92")
    gen += 3 * ("--spec-ngram-mod-n-max" in args)
    gen += 3 * ("--lazy-mode" in args)
    gen += 5 * (opt("--kv") == "q4_0")  # changes answers: only tried with --lossy
    if opt("--experts") == "misses":
        gen += 2 * (opt("--miss-share") == "0.65")
        print("FPGA    : %s board(s): cache misses of 4 layers" % os.environ["CARDS"], flush=True)
    if boards:
        gen += 3 * (os.environ.get("BUN_ENGINE_SPIN_US") == "200") - 3 * (os.environ.get("CPU_BW") == "0")
    if os.environ.get("LLAMA_MOE_CACHE_IN_GRAPH") == "0":
        gen += 3
    else:
        print("fill the cache within the graph", flush=True)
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
    ok = True
    for cards, more, want, refuse in (("0", [], ("--experts main", "--cache-cpu-share 0.92", "--dflash", "--ub 2048", "--spec-ngram-mod-n-max 7", "--lazy-mode on", "LLAMA_MOE_CACHE_IN_GRAPH=0"), ("SPIN", "q4_0", "LOSSY")),
                                      ("2", [], ("--experts misses", "BUN_ENGINE_SPIN_US=200", "--miss-share 0.65"), ("CPU_BW", "q4_0", "LOSSY")),
                                      ("0", ["--lossy"], ("--kv q4_0", "BUN_ENGINE_LOSSY=", "(answers can differ: --kv q4_0)"), ("SPIN",))):
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, TUNE_DIR=d, DFLASH_MODEL=os.path.abspath(__file__), CARDS=cards, TUNE_LAUNCH="%s %s --serve" % (sys.executable, os.path.abspath(__file__)), PYTHONDONTWRITEBYTECODE="1")
            r = subprocess.run([sys.executable, here + "/../../scripts/launchers/tune.py", "--ctx", "1024", "--tokens", "4", *more], env=env, capture_output=True, text=True, timeout=600)
            print(r.stdout + r.stderr[-2000:])
            start = open(d + "/start-tuned.sh").read() if os.path.exists(d + "/start-tuned.sh") else ""
            print(start)
            ok &= r.returncode == 0 and all(x in start for x in want + ("CARDS=" + cards,)) and not any(x in start for x in refuse) and "--port" not in start
            ok &= start != "" and subprocess.run(["bash", "-n", d + "/start-tuned.sh"]).returncode == 0
    print("[PASS] tune" if ok else "[FAIL] tune")
    sys.exit(not ok)

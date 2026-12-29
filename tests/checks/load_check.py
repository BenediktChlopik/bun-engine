#!/usr/bin/env python3
"""benchmarks/load.py ("rusting load") with a stand-in server and nvidia-smi: what it asks, reads and says. No GPU, no model."""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/benchmarks")
import bench_tps  # noqa: E402

failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + note))
    if not ok:
        failed.append(name)


def server(slots, counts=True, clock=True):
    """a server that writes 30 tok/s alone and 20 for each of several chats; 7 of 10 picked experts are on its card.
    clock: it tells what its CPU computed, as an engine with patch 41: 30 % of the time while it writes, 40 % while it reads"""
    seen = {"hits": 1000, "misses": 500, "asked": [], "now": 0, "cpu": 12.0, "pf": 3.0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            if self.path == "/api/stats":
                self.reply(dict({"model": "qwen4", "backend": "cuda", "device": "NVIDIA GeForce GTX 1660", "slots": slots, "vram": [5 * 2**30, 6 * 2**30], "drafts": [seen["hits"] // 10, seen["hits"] // 20]},
                                **({"experts": [seen["hits"], seen["misses"]]} if counts else {}), **({"cpu_secs": seen["cpu"], "cpu_prefill_secs": seen["pf"]} if clock else {})))
            else:
                self.reply({"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = body["messages"][0]["content"]
            seen["asked"].append((text, body["max_tokens"]))
            seen["now"] += 1
            together = seen["now"] > 1 or text.startswith("Chat ") and len([t for t, _ in seen["asked"] if t.startswith("Chat ")]) > 1
            if body["max_tokens"] > 1:
                seen["hits"] += 700
                seen["misses"] += 300
                seen["cpu"] += 0.3 * body["max_tokens"] / (20.0 if together else 30.0)
            seen["pf"] += 0.4 * (len(text) // 4) / 300.0
            self.reply({"choices": [{"message": {"content": "ok"}, "finish_reason": "length"}],
                        "timings": {"prompt_n": len(text) // 4, "prompt_ms": 10.0, "prompt_per_second": 300.0, "predicted_n": body["max_tokens"], "predicted_per_second": 20.0 if together else 30.0}})
            seen["now"] -= 1

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, seen


with tempfile.TemporaryDirectory() as d:
    with open(d + "/nvidia-smi", "w") as f:  # two lines, then it waits as "-lms" does
        f.write('#!/bin/sh\necho "0, 97, 5400, 6144, ${WATTS:-88.5}, 125.0"\necho "0, 99, 5400, 6144, ${WATTS:-91.5}, 125.0"\nexec sleep 30\n')
    os.chmod(d + "/nvidia-smi", 0o755)
    env = dict(os.environ, PATH=d + ":" + os.environ["PATH"])

    def load(*args, **more):
        r = subprocess.run([sys.executable, ROOT + "/scripts/launchers/rusting.py", "load", *args], capture_output=True, text=True, env=dict(env, **more), timeout=120)
        return r.returncode, r.stdout + r.stderr

    s, seen = server(1)
    code, out = load("--port", str(s.server_address[1]), "--fill", "2000", "--tokens", "50")
    check("one chat: reads a new prompt, writes, and says what the PC did", code == 0 and "reading : " in out and "at 300 tok/s" in out and "writing : 50 tokens at 30.0 tok/s" in out, out)
    check("the prompt is about as long as asked and unseen", any(1500 < len(t) // 4 < 2600 and n == 1 for t, n in seen["asked"]) and len({t.split("\n")[0] for t, _ in seen["asked"]}) == len(seen["asked"]), str([(len(t), n) for t, n in seen["asked"]]))
    check("the card: utilization, watts against its limit, memory", 'card 0: 98 % "utilization", 90 W of 125, 5.3 of 6.0 GB' in out, out)
    check("the CPU and the SSD", 'CPU: ' in out and '"busy" of' in out and "MB/s read" in out, out)
    check("the experts on the card while it wrote", "experts : 70 % of those that the tokens picked were on the card; the CPU computed the other 30 %" in out, out)
    check("drafts, memory, and why 100 % says little", "drafts  : 35 of 70 were right" in out and "memory  : card 5.0 of 6.0 GB, RAM " in out and "waiting in a loop" in out, out)
    check("one chat: says that it cannot load the PC, and how to see the rest", "start qwen --users 4" in out and "chats :" not in out, out)
    check("what the CPU really computed, by the engine's clock: while it read and for each token (patch 41)", "CPU work: it computed experts for 40 % of that time" in out
          and "CPU work: it computed experts for 30 % of that time, 10.0 of the 33.3 ms of a token" in out and '"CPU work" and the lines below' in out and "patch 41" not in out, out)
    code, out = load("--port", str(s.server_address[1]), "--fill", "2000", "--tokens", "50", WATTS="[N/A]")
    check("a card that does not tell its watts", code == 0 and 'card 0: 98 % "utilization", 5.3 of 6.0 GB' in out, out)
    code, out = load("--port", str(s.server_address[1]), "--tokens", "20", PATH="/usr/bin:/bin")
    check("without nvidia-smi: the rest", code == 0 and "card 0" not in out and "writing : 20 tokens" in out and "CPU: " in out, out)
    s.shutdown()
    s, seen = server(4)
    code, out = load("--port", str(s.server_address[1]), "--fill", "1000", "--tokens", "40")
    check("a server for four chats: they write at once", code == 0 and (m := re.search(r"4 chats : ([\d.]+) tok/s together", out)) and 76 < float(m[1]) <= 80 and len([t for t, n in seen["asked"] if n == 40]) == 5, out)
    check("... and one chat's share of the PC", re.search(r"one chat alone writes 30.0 tok/s, 4 at once [\d.]+ together: a single chat uses about (38|39) %", out), out)
    ten = {"predicted_n": 100, "predicted_per_second": 10.0}
    check("chats together are counted by the clock: at once 20 tok/s, one after the other 10, not 20", [round(bench_tps.total_speed(x), 1) for x in ([(50, ten), (50, ten)], [(50, ten), (60, ten)], [])] == [20.0, 10.0, 0.0])
    s.shutdown()
    s, seen = server(1, clock=False)
    code, out = load("--port", str(s.server_address[1]), "--tokens", "20")
    check("an engine without patch 41: no line about the CPU's work, and how to get it", code == 0 and "CPU work:" not in out and "patch 41: bin/bun-engine rusting build" in out and "experts : 70 %" in out, out)
    s.shutdown()
    s, seen = server(1, counts=False, clock=False)
    code, out = load("--port", str(s.server_address[1]), "--tokens", "20")
    check("a server that does not count experts", code == 0 and "experts :" not in out and "result  :" in out and "patch 41" not in out, out)
    port = s.server_address[1]
    s.shutdown()
    s.server_close()
    code, out = load("--port", str(port))
    check("no server: says how to start one", code != 0 and "bin/bun-engine start qwen" in out, out)
    code, out = load("--help")
    check("--help explains the lines", code == 0 and "waiting in a loop" in out and "--fill" in out, out)

print("load_check: %s" % ("%d failed" % len(failed) if failed else "all passed"))
sys.exit(1 if failed else 0)

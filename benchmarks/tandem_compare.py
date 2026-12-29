#!/usr/bin/env python3
"""llama.cpp with and without tandem.cpp's changes on one model file: tok/s of both, and whether they answer the same.

usage: bin/bun-engine tandem MODEL.gguf [--ctx N] [--tokens N] [--port N] [-- options for both servers]

The same build holds both: llama-server (llama.cpp's defaults) and tandem-server (tandem.cpp's, its own defaults for what you do
not set). One server runs at a time. Answers are greedy, so a difference is a difference in the arithmetic. Build first:
bin/bun-engine llama build. Nothing here has been run on a GPU yet.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = ["Write a Python function that merges two sorted lists, with a short explanation.",
           "Explain in five sentences why the sky is blue.",
           "def fibonacci(n):\n    "]


def ask(url, data=None, timeout=1800):
    request = urllib.request.Request(url, data=json.dumps(data).encode() if data else None, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.load(answer)


def run(name, a, more):
    """(prompt tok/s, answer tok/s, answers) of one server, or None when it does not come up"""
    exe = (os.environ.get("Q4_BIN") or ROOT + "/runs/llama.cpp/build/bin") + "/" + name
    if not os.path.isfile(exe):
        raise SystemExit("tandem: %s is missing: bin/bun-engine llama build" % exe)
    log = "%s/runs/tandem-%s.log" % (ROOT, name)
    os.makedirs(ROOT + "/runs", exist_ok=True)
    url = "http://127.0.0.1:%d" % a.port
    print("tandem: starting %s (log: %s)" % (name, log), flush=True)
    with open(log, "w") as out:
        server = subprocess.Popen([exe, "-m", a.model, "-c", str(a.ctx), "--port", str(a.port), *more], stdout=out, stderr=out)
    try:
        for _ in range(1800):
            if server.poll() is not None:
                print("tandem: %s stopped while loading, see %s" % (name, log))
                return None
            try:
                ask(url + "/health", timeout=5)
                break
            except OSError:
                time.sleep(1)
        else:
            print("tandem: %s did not answer within 30 minutes" % name)
            return None
        read = wrote = read_ms = wrote_ms = 0
        answers = []
        for prompt in PROMPTS:
            r = ask(url + "/completion", dict(prompt=prompt, n_predict=a.tokens, temperature=0, seed=1, cache_prompt=False))
            t = r["timings"]
            read, read_ms = read + t["prompt_n"], read_ms + t["prompt_ms"]
            wrote, wrote_ms = wrote + t["predicted_n"], wrote_ms + t["predicted_ms"]
            answers.append(r["content"])
        return 1000 * read / max(read_ms, 1e-9), 1000 * wrote / max(wrote_ms, 1e-9), answers
    finally:
        server.terminate()
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def main(argv):
    more = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser(prog="bun-engine tandem", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="a GGUF file (the first part of a split one)")
    p.add_argument("--ctx", type=int, default=16384)
    p.add_argument("--tokens", type=int, default=256, help="length of each of the %d answers" % len(PROMPTS))
    p.add_argument("--port", type=int, default=8089)
    a = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    if not os.path.isfile(a.model):
        raise SystemExit("tandem: no such model file: " + a.model)
    results = {name: run(name, a, more) for name in ("llama-server", "tandem-server")}
    print("\n%-14s %14s %14s" % ("", "prompt tok/s", "answer tok/s"))
    for name, r in results.items():
        print("%-14s %14s %14s" % ((name,) + (("%.1f" % r[0], "%.1f" % r[1]) if r else ("failed", "failed"))))
    plain, tandem = results.values()
    if not (plain and tandem):
        return 1
    same = sum(x == y for x, y in zip(plain[2], tandem[2]))
    print("same answers  : %d of %d%s" % (same, len(PROMPTS), "" if same == len(PROMPTS) else " (read both before trusting the faster one)"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

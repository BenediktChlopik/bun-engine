#!/usr/bin/env python3
"""benchmarks/bench_tps.py against a stand-in server that plays speculative decoding pass by pass and counts the passes. No model needed."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = HERE + "/../../benchmarks/bench_tps.py"
# per text: speed of the warm-up, then of the counted runs; passes as (drafted, accepted), repeated until the answer is full
SPEED = {"prose": [5, 20, 26, 21], "code": [6, 40, 41, 45], "edit": [7, 60, 90, 61], "german": [8, 10, 12, 17]}
PASSES = {"prose": [(4, 1), (0, 0), (4, 0)], "code": [(4, 2), (4, 3)], "edit": [(7, 7), (7, 3, "again")], "german": [(3, 0), (3, 1)]}


def kind(text):
    for word, k in (("Summarize", "log"), ("Ignore the log", "log"), ("Leuchtturm", "german"), ("lighthouse", "prose"), ("binary search", "code"), ("Repeat this", "edit")):
        if word in text:
            return k


def generate(passes, limit):
    """tokens, drafted, accepted, passes of the model, by the rules of llama.cpp's server-context.cpp"""
    n, drafted, accepted, steps, i = 1, 0, 0, 0, 0  # the first token comes with the prompt
    while n < limit:
        d, a, *again = passes[i % len(passes)]
        d = min(d, limit - n - 1)  # get_n_draft_max()
        a = min(a, d)
        if again and a < d:  # back to the checkpoint, then the accepted tokens and the model's own one once more, which gives another one
            steps, n = steps + 2, n + a + 2
        else:
            steps, n = steps + 1, n + a + 1
        drafted, accepted, i = drafted + d, accepted + a, i + 1
    return n, drafted, accepted, steps


WHOLE = []  # every prompt that a server() got


def server(draft, props=True):
    """(url, the texts asked for, {text: [drafted, accepted, passes, tokens after the first] of the counted runs}); WHOLE gets every prompt in full"""
    asked, truth, lock = [], {}, threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, code=200):
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            if self.path != "/props" or not props:
                return self.reply({"error": "none"}, 404)
            self.reply({"model_alias": "stand-in", "model_path": "/m/x.gguf", "model_ftype": "IQ3_S", "build_info": "b1-abc", "total_slots": 2,
                        "default_generation_settings": {"n_ctx": 4096, "params": {"top_k": 40, "speculative.types": "none"}}})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            k = kind(body["messages"][0]["content"])
            with lock:
                WHOLE.append(body["messages"][0]["content"])
                nth = asked.count(k)
                asked.append(k)
            t = {"prompt_n": 1000, "prompt_ms": 5000, "prompt_per_second": 200, "predicted_n": body["max_tokens"], "predicted_per_second": 1}
            if k in SPEED:
                t["predicted_per_second"] = SPEED[k][nth % 4]
                n, drafted, accepted, steps = generate(PASSES[k] if draft else [(0, 0)], body["max_tokens"])
                t["predicted_n"] = n
                if drafted:  # server_slot_stats::to_json()
                    t.update(draft_n=drafted, draft_n_accepted=accepted)
                if nth:
                    truth[k] = [x + y for x, y in zip(truth.get(k, [0] * 4), (drafted, accepted, steps, n - 1))]
            self.reply({"choices": [{"finish_reason": "length"}], "timings": t})

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return "http://127.0.0.1:%d" % s.server_port, asked, truth


def other_server(rate, need_model):
    """an OpenAI-compatible server that is not llama.cpp: no "timings"; two tokens per piece, `rate` tok/s; may insist on the right model name"""
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, code=200):
            self.send_response(code)
            self.end_headers()
            self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

        def do_GET(self):
            self.reply({"data": [{"id": "their-model"}]}) if self.path == "/v1/models" else self.reply({}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            if need_model and body.get("model") != "their-model":
                return self.reply({"error": "model"}, 400)
            if not body.get("stream"):
                return self.reply({"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]})
            n = min(body["max_tokens"], 101)
            self.send_response(200)
            self.end_headers()
            out = lambda x: (self.wfile.write(b"data: " + json.dumps(x).encode() + b"\n\n"), self.wfile.flush())
            out({"choices": [{"delta": {"role": "assistant"}}]})
            time.sleep(0.2)                                    # reads the prompt
            out({"choices": [{"delta": {"reasoning_content": "a"}}]})
            t0 = time.time()
            for i in range(2, n + 1, 2):
                time.sleep(max(0, t0 + i / rate - time.time()))
                out({"choices": [{"delta": {"content": "b c"}, "finish_reason": "stop" if i + 2 > n else None}]})
            out({"choices": [], "usage": {"completion_tokens": n, "prompt_tokens": 50}})
            self.wfile.write(b"data: [DONE]\n\n")

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return "http://127.0.0.1:%d" % s.server_port, seen


def main():
    results = []

    def check(name, ok, note=""):
        results.append(bool(ok))
        print("[%s] %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "\n%s" % note))

    near = lambda a, b: a is not None and abs(a - b) < 1e-9
    with tempfile.TemporaryDirectory() as d:
        smi = d + "/nvidia-smi"
        with open(smi, "w") as f:
            f.write("#!/bin/sh\necho 'NVIDIA GeForce RTX 2060, 595.10'\necho 'NVIDIA GeForce GTX 1660, 595.10'\n")
        os.chmod(smi, 0o755)
        env = dict(os.environ, PATH=d + ":" + os.environ["PATH"], PYTHONDONTWRITEBYTECODE="1")

        def bench(*args, **more):
            return subprocess.run([sys.executable, BENCH, *args], env=dict(env, **more), capture_output=True, text=True, timeout=120)

        def result(name="out.json"):
            with open(d + "/" + name) as f:
                return json.load(f)

        url, asked, _ = server(False)
        r = bench(url)
        want = "".join("%-7s %-5s %6.1f tok/s,  512 tokens\n" % ("" if i else "warm-up", k, SPEED[k][i]) for i in (0, 1) for k in ("prose", "code", "edit"))
        check("default output is the old one", r.returncode == 0 and r.stdout == want + "mean    40.0 tok/s, reading a long prompt 200 tok/s\n")
        check("default asks for three texts twice and one long prompt", asked == ["prose", "code", "edit"] * 2 + ["log"])

        url, asked, truth = server(True)
        r = bench(url + "/", "--runs", "3", "--german", "--json", d + "/out.json")
        print(r.stdout + r.stderr)
        j = result()
        texts = {x["text"]: x for x in j["texts"]}
        head = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        check("commit, URL and GPUs", j["commit"] == (head or None) and j["servers"][0]["url"] == url
              and j["gpus"] == [{"name": "NVIDIA GeForce RTX 2060", "driver": "595.10"}, {"name": "NVIDIA GeForce GTX 1660", "driver": "595.10"}])
        p = j["servers"][0]["props"]
        check("model and options from /props, without its wrong draft type", (p["model_alias"], p["model_ftype"], p["n_ctx"], p["total_slots"]) == ("stand-in", "IQ3_S", 4096, 2)
              and p["default_params"] == {"top_k": 40})
        check("every run is there, the warm-up is not counted", [x["text"] for x in j["runs"]] == asked and len(asked) == 17
              and [x["timings"]["predicted_per_second"] for x in j["runs"] if not x["counted"]] == [5, 6, 7, 8])
        check("median and spread", all((texts[k]["median"], texts[k]["min"], texts[k]["max"], texts[k]["runs"]) == v for k, v in
                                       {"prose": (21, 20, 26, 3), "code": (41, 40, 45, 3), "edit": (61, 60, 90, 3), "german": (12, 10, 17, 3)}.items())
              and near(texts["code"]["stdev"], 7 ** 0.5))
        check("acceptance is accepted / drafted", all(near(texts[k]["draft_acceptance"], a / n) for k, (n, a, _, _) in truth.items()) and len(truth) == 4)
        check("tokens per step match the passes the server counted", all(near(texts[k]["tokens_per_step"], n / steps) for k, (_, _, steps, n) in truth.items()))
        check("both are printed", all("draft   %-5s %5.1f %% accepted, %.2f tokens per step" % (k, 100 * a / n, m / steps) in r.stdout
                                      for k, (n, a, steps, m) in truth.items()))
        mean = sum(sum(SPEED[k][1:]) for k in ("prose", "code", "edit")) / 9
        check("the German text is not in the mean", near(j["mean"][0]["tok_s"], mean) and "mean    %.1f tok/s" % mean in r.stdout
              and [k for k, x in texts.items() if not x["in_mean"]] == ["german"])

        second = server(False, props=False)[0]
        r = bench(server(False)[0], "--with", second, "--json", d + "/with.json")
        j = result("with.json")
        check("--with: both servers, alone and together; no /props is no error", r.returncode == 0 and len(j["servers"]) == 2 and j["servers"][1]["props"] is None
              and {(x["url"] == second, x["phase"]) for x in j["texts"]} == {(a, b) for a in (True, False) for b in ("alone", "together")}
              and all(x["draft_acceptance"] is None and x["stdev"] is None for x in j["texts"] if x["phase"] == "alone"))
        with open(smi, "w") as f:
            f.write("#!/bin/sh\nexit 9\n")
        r = bench(server(True)[0], "--fill", "2000", "--json", d + "/fill.json")
        j = result("fill.json")
        check("--fill: every text behind the prompt; no working nvidia-smi is no error", r.returncode == 0 and j["gpus"] is None and j["fill"] == 2000
              and [x["text"] for x in j["runs"]] == ["log", "prose", "code", "edit"])
        url = server(False)[0]
        runs = []
        for _ in range(2):  # the same server twice: its cache has the first run's prompts
            del WHOLE[:]
            r = bench(url, "--fill", "2000")
            runs.append([WHOLE[0], next(x for x in WHOLE if x.endswith("Say OK.")), *(x for x in WHOLE if "Ignore the log above." in x)])
        (probe, log, *behind), (probe2, log2, *_) = runs
        start = lambda a, b: len(os.path.commonprefix([a, b]))
        check("--fill: neither the long prompt nor the one that counts its lines can come out of the cache of an earlier run",
              r.returncode == 0 and start(probe, probe2) < 20 and start(log, log2) < 20 and start(probe, log) < 20)
        check("--fill: the three texts still go on from the long prompt", len(behind) == 3 and all(x.startswith(log[:-len("Say OK.")]) for x in behind))
        url = server(False)[0]
        del WHOLE[:]
        bench(url)
        bench(url)
        longs = [x for x in WHOLE if "Summarize this log" in x]
        check("... and so is the long prompt without --fill", len(longs) == 2 and start(*longs) < 20)
        url = server(False)[0]
        r = bench(url, "--users", "3")
        said = r.stdout.split() if r.returncode == 0 else []
        slowest, total = (float(said[said.index("together") + 1]), float(said[-3])) if "together" in said else (1, 0)
        # answers come at once here, each said to have written 256 tokens: by the clock of the words all three are done when the slowest is, 3 times its speed
        check("--users: \"in total\" is counted by the clock of the words, as everywhere else", abs(total - 3 * slowest) < 1, r.stdout + r.stderr)
        url, asked, _ = server(False)
        check("a file that cannot be written is refused before the measurement", bench(url, "--json", d + "/none/x.json").returncode != 0 and not asked)
        for need_model in (False, True):
            url, seen = other_server(200, need_model)
            r = bench(url, "--json", d + "/other.json")
            j = result("other.json") if r.returncode == 0 else {"texts": []}
            v = [x["median"] for x in j["texts"]]
            print(r.stderr[-300:], v)
            check("another engine without timings%s: measured from the stream, tokens and not pieces" % (", model name required" if need_model else ""),
                  len(v) == 3 and all(180 < x < 210 for x in v) and sum(not b.get("stream") for b in seen) == 1)
    sys.exit(not all(results))


if __name__ == "__main__":
    main()

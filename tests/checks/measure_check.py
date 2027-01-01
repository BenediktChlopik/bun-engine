#!/usr/bin/env python3
"""benchmarks/measure.py against a stand-in server: the settings it starts, what a failed and a missing one leave in the report. No model needed."""
import json
import os
import shlex
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def serve(args):
    """the stand-in: a llama-server that fails at 256K without --kv-host and keeps a note of how it was started"""
    opt = lambda k: args[args.index(k) + 1] if k in args else None
    with open(os.environ["STARTS"], "a") as f:
        f.write(json.dumps({"args": args, "env": {k: os.environ[k] for k in ("MUSE_MODEL", "DFLASH_N", "LLAMA_TANDEM", "STRATA_DECODE_TIMING", "CUDA_VISIBLE_DEVICES") if k in os.environ}}) + "\n")
    if opt("--ctx") == "262144" and "--kv-host" not in args and args[0] == "muse":
        sys.exit("error: not even attention and KV cache fit the GPUs")
    print("plan    : --kv q4_0 --ub 512\nCPU     : feed-forward weights of %d layers, 0.0 GB" % (3 if "--kv-host" in args else 0), flush=True)
    print("gpu: 4000 MiB in the weight budget (7 expert slots)", flush=True)

    def counters(sectors, pages):  # what the disks have read and the swap brought back
        if "MEASURE_DISKSTATS" in os.environ:
            with open(os.environ["MEASURE_DISKSTATS"], "w") as f:
                f.write("259 0 nvme0n1 9 0 %d 0 0\n259 1 nvme0n1p1 9 0 %d 0 0\n" % (sectors, sectors))
            with open(os.environ["MEASURE_VMSTAT"], "w") as f:
                f.write("pgpgin 5\npswpin %d\n" % pages)

    counters(0, 0)

    print("strata decode timing: 7 windows, stand-in" if "STRATA_DECODE_TIMING" in os.environ else "", flush=True)
    speed = 25.0 if "LLAMA_TANDEM" in os.environ else 20.0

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
            text = body["messages"][0]["content"]
            prompt = len(text) // 4 + 1
            counters(3 * 2**21, 2**30 // os.sysconf("SC_PAGE_SIZE"))  # 3 GiB read, 1 GiB swapped in
            other = "--bridge" in args and text.startswith("Repeat this function, renaming total")
            self.reply({"choices": [{"message": {"content": "another answer" if other else "stand-in answer"}, "finish_reason": "length"}],
                        "timings": {"prompt_n": prompt, "prompt_ms": 10.0 * prompt, "prompt_per_second": 100.0, "predicted_n": body["max_tokens"],
                                    "predicted_ms": 1000.0, "predicted_per_second": speed, "draft_n": 10, "draft_n_accepted": 6}})

    ThreadingHTTPServer(("127.0.0.1", int(opt("--port"))), H).serve_forever()


failed = 0


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print("%s  %s" % ("ok  " if ok else "FAIL", name) + ("" if ok else "\n%s" % detail))


def main():
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(d + "/models")
        for f in ("INT4-FFN-1.58bit-hybrid-TQ1_0", "GSQ-RCO-IQ3_XXS"):
            open("%s/models/Muse-Glimmer-1.5-30B-%s.gguf" % (d, f), "w").close()
        env = dict(os.environ, MEASURE_LAUNCH=shlex.join([sys.executable, os.path.abspath(__file__), "--serve"]), MEASURE_MODELS=d + "/models",
                   MEASURE_DIR=d + "/out", STRATA_DIR=d + "/strata", RUSTING_DIR=d + "/rusting", STARTS=d + "/starts", MUSE_MODEL="/left/over/from/before.gguf",
                   MEASURE_MEMINFO=d + "/meminfo", Q4_MODELS=d + "/ud", BUN_ENGINE_ENGINES=d + "/engines.json")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        with open(d + "/meminfo", "w") as f:  # 16 GB, 6 free, 2 of 8 GB swap in use
            f.write("MemTotal: 16777216 kB\nMemAvailable: 6291456 kB\nSwapTotal: 8388608 kB\nSwapFree: 6291456 kB\n")

        def run(*args):
            open(d + "/starts", "w").close()
            p = subprocess.run([sys.executable, ROOT + "/benchmarks/measure.py", *args], env=env, capture_output=True, text=True, timeout=600)
            with open(d + "/starts") as f:
                return p, [json.loads(x) for x in f]

        def read(path):
            with open(path) as f:
                return f.read()

        p, starts = run("muse", "--list")
        check("--list starts nothing and names the missing downloads", p.returncode == 0 and not starts and "download muse-iq3" in p.stdout
              and "download muse-fast" in p.stdout and "hybrid 16K                     ready" in p.stdout)
        p, starts = run("muse", "--fill", "2000", "--", "--more", "option")
        result = json.loads(read(d + "/out/muse.json"))
        by = {r["name"]: r for r in result["results"]}
        report = read(d + "/out/muse.md")
        check("muse: every setting with its files ran", p.returncode == 0 and list(by) == [
            "hybrid 16K", "hybrid 64K", "hybrid 128K", "hybrid 256K", "hybrid 256K, cache in RAM", "3-bit fast, no draft model"])
        check("a MUSE_MODEL left in the shell does not reach the hybrid runs",
              all("MUSE_MODEL" not in s["env"] for s in starts[:5]) and starts[5]["env"]["MUSE_MODEL"].endswith("GSQ-RCO-IQ3_XXS.gguf"))
        check("options behind -- reach every start", all(s["args"][-2:] == ["--more", "option"] for s in starts))
        check("a setting that does not start is reported and the next ones still run",
              "not even attention" in by["hybrid 256K"]["error"] and "filled" in by["hybrid 256K, cache in RAM"])
        check("behind a long prompt only where asked", "filled" in by["hybrid 64K"] and "filled" not in by["hybrid 16K"])
        check("answers once, from the first setting", len(by["hybrid 16K"]["answers"]) == 3 and not by["hybrid 64K"].get("answers")
              and "stand-in answer" in report)
        check("the report has speed, drafts, layers, the plan and what was left out", "| hybrid 16K | 20.0 | 100 |  |  | 60 % | 0 layers, 0.0 GB |" in report
              and "| hybrid 256K, cache in RAM | 20.0 | 100 | 100 (2.0K) | 20.0 (2K) | 60 % | 3 layers, 0.0 GB |" in report
              and "plan    : --kv q4_0 --ub 512" in report and "download muse-iq3" in report)
        p, starts = run("qwen", "--lookup", d, "--fill", "0")
        by = {r["name"]: r for r in json.loads(read(d + "/out/qwen.json"))["results"]}
        check("qwen: plain, with lookup, the window in 4 bits, two at once", p.returncode == 0
              and list(by) == ["strata", "strata, lookup", "strata, window in 4 bits", "strata, experts copied into RAM", "strata, 2 at once",
                               "strata, where the time goes"]
              and starts[0]["args"][:2] == ["strata", "run"] and "--lookup" in starts[1]["args"] and "q4_0" in starts[2]["args"]
              and "in total" in by["strata, 2 at once"]["together"])
        report = read(d + "/out/qwen.md")
        check("qwen: the most RAM and swap in use, and answers of the 4-bit window beside the first ones",
              "- strata: RAM 10.0 (10.0), swap 2.0 (2.0)" in report and "## Answers (strata)" in report
              and "## Answers (strata, window in 4 bits)" in report and "## Answers (strata, lookup)" not in report, report)
        p, starts = run("qwen", "--only", "=strata", "--fill", "2000")
        report = read(d + "/out/qwen.md")
        check("qwen: --only =NAME takes exactly that setting; the long prompt's own reading speed is in the report",
              p.returncode == 0 and len(starts) == 1 and "| strata | 20.0 | 100 | 100 (2.0K) | 20.0 (2K) |" in report, p.stdout + p.stderr + report)
        os.makedirs(d + "/strata/own/build")
        open(d + "/strata/own/build/strata", "w").close()
        p, starts = run("qwen", "--only", "our build", "--fill", "0")
        check("qwen: after \"strata build\" our engine is measured beside the installed one", p.returncode == 0 and len(starts) == 1 and "--own" in starts[0]["args"])
        os.makedirs(d + "/strata/src/terminal")
        p, _ = run("muse", "--list")
        check("muse: no Strata setting before \"strata setup --muse\"", "in Strata" not in p.stdout)
        open(d + "/strata/src/terminal/strata-glimmer-gsq-rco-iq3_xxs.json", "w").close()
        p, starts = run("muse", "--only", "in strata")
        by = {r["name"]: r for r in json.loads(read(d + "/out/muse.json"))["results"]}
        check("muse: after it, Muse on Strata with the 3-bit file and the same questions", p.returncode == 0 and list(by) == ["3-bit in Strata"]
              and starts[0]["args"][:4] == ["muse", "--strata", "--ctx", "16384"] and starts[0]["env"]["MUSE_MODEL"].endswith("GSQ-RCO-IQ3_XXS.gguf")
              and len(by["3-bit in Strata"]["answers"]) == 3, p.stdout + p.stderr)
        os.makedirs(d + "/ud/UD-IQ3_XXS")
        for i in (1, 2):
            open("%s/ud/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-0000%d-of-00002.gguf" % (d, i), "w").close()
        p, starts = run("qwen", "--fill", "0", "--", "--main", "1", "--helpers", "none")
        report, choice = read(d + "/out/qwen.md"), json.loads(read(d + "/engines.json"))["qwen"]
        llama = [s for s in starts if s["args"][0] == "cluster"]
        check("qwen: llama.cpp on the same model, on the same one card", p.returncode == 0 and len(llama) == 2 and "--helpers" not in llama[0]["args"]
              and all(s["env"]["CUDA_VISIBLE_DEVICES"] == "1" and "262144" in s["args"] for s in llama), p.stdout + p.stderr)
        rust = [s["args"] for s in starts if s["args"][:2] == ["rusting", "run"]]
        check("qwen: RustingStrata beside them, on the same card with its own words", len(rust) == 1 and rust[0][-2:] == ["--main", "1"]
              and "--helpers" not in rust[0] and "rustingstrata" in choice["measured"], (rust, choice))
        check("... where the time goes is in the report", "## Where the time goes" in report and "strata decode timing: 7 windows" in report
              and "Time until the server answers" in report, report)
        check("... the faster engine is noted, with the card it was measured on", choice["engine"] == "tandem" and choice["gpu"] == "1"
              and choice["measured"]["llama.cpp, tandem"]["gen"] == 25 and "strata, where the time goes" not in choice["measured"], choice)
        p, _ = run("qwen", "--only", "tandem", "--fill", "0")
        check("... one engine alone decides nothing", p.returncode == 0 and "fastest:" not in p.stdout, p.stdout)
        open(d + "/qwen4.gguf", "w").close()
        env.update(RUSTING_MODEL=d + "/none.gguf", MEASURE_DISKSTATS=d + "/diskstats", MEASURE_VMSTAT=d + "/vmstat")
        p, starts = run("rusting")
        check("rusting: a missing model is named", p.returncode == 1 and not starts and "download UD-IQ3_XXS" in p.stderr, p.stderr)
        env.update(RUSTING_MODEL=d + "/qwen4.gguf", STRATA_DRAFTBRIDGE="1")
        p, starts = run("rusting", "--", "--main", "1", "--", "--threads", "6")
        result = json.loads(read(d + "/out/rusting.json"))
        by = {r["name"]: r for r in result["results"]}
        report = read(d + "/out/rusting.md")
        check("rusting: nine settings", p.returncode == 0 and list(by) == [
            "plain", "kv q4", "mtp 1", "context drafts", "fast", "fast, bridge", "mtp 4", "mtp 4, specfit", "mtp 3 while sure"], p.stdout + p.stderr)
        first, context = starts[0]["args"], starts[3]["args"]
        check("rusting: the window, then the port, own run options before \"--\", engine options behind it",
              first[:6] == ["rusting", "run", "--ctx", "16384", "--mtp", "0"] and first[6] == "--port"
              and first[8:] == ["--main", "1", "--", "--threads", "6"]
              and context[context.index("--"):] == ["--", "--spec-type", "ngram-mod", "--threads", "6"], starts)
        check("rusting: the switches of the settings",
              "--fast" in starts[4]["args"] and "--bridge" not in starts[4]["args"] and "--bridge" in starts[5]["args"]
              and "--specfit" in starts[7]["args"] and "--specfit" not in starts[6]["args"])
        check("rusting: answers in every setting, with the question about text that comes back",
              all(len(r["answers"]) == 4 for r in by.values()) and "grand_total" in report)
        check("rusting: tok/s of each text, what was read from disks and swapped in",
              "| plain | 20.0 | 100 | 20.0 | 20.0 | 20.0 |  |  | 60 % | 3.0 | 1.0 | (to compare with) |" in report, report)
        check("rusting: answers are compared with the setting of the same KV cache",
              "4 of 4 as plain" in report and "4 of 4 as kv q4" in report and "| 3 of 4 as kv q4 |" in report, report)
        check("rusting: what the engine said about its memory", "(7 expert slots)" in report)
        p, starts = run("rusting", "--only", "plain", "--ctx", "65536", "--fill", "2000")
        check("rusting: the long prompt's own reading speed", "| 100 (2.0K) | 20.0 (2K) |" in read(d + "/out/rusting.md"), read(d + "/out/rusting.md"))
        check("rusting: behind a long prompt where asked", p.returncode == 0 and "filled" in json.loads(read(d + "/out/rusting.json"))["results"][0]
              and starts[0]["args"][3] == "65536", p.stdout + p.stderr)
        os.makedirs(d + "/rusting", exist_ok=True)

        def fill_of(*args):
            p, _ = run("rusting", "--only", "=plain", *args)
            return json.loads(read(d + "/out/rusting.json"))["results"][0]["fill"] if not p.returncode else p.stdout + p.stderr

        named = fill_of("--ctx", "262144")
        with open(d + "/rusting/start-tuned.sh", "w") as f:  # a window that "rusting tune" put into the file
            f.write("#!/usr/bin/env bash\n# tuned\nexec bun-engine rusting run --ctx 262144 \"$@\"\n")
        tuned = fill_of()
        check("rusting: the long prompt has one length, with --ctx and in the tuned window", named == tuned == 8000, (named, tuned))
        sys.path.insert(0, ROOT + "/benchmarks")
        import cardtest_cases  # noqa: E402

        rows = [c.split(" -- ")[0].split() for case in cardtest_cases.CASES for c in case["commands"] if "measure rusting " in c]
        word = lambda words, name: int(words[len(words) - words[::-1].index(name)]) if name in words else 0  # the last one counts
        small = [" ".join(w) for w in rows if word(w, "--fill") and word(w, "--ctx") < word(w, "--fill") + 6000]
        check("cardtest: every \"measure rusting\" with a long prompt names a window that holds it, tuned or not", len(rows) > 10 and not small, small)
        p, _ = run("muse", "--only", "no such setting")
        check("nothing to do is an error", p.returncode == 1 and "nothing to do" in p.stderr)
    print("[%s] measure" % ("FAIL" if failed else "PASS"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    serve(sys.argv[2:]) if sys.argv[1:2] == ["--serve"] else main()

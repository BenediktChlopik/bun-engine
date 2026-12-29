#!/usr/bin/env python3
"""benchmarks/server_day.py with a few log lines in the form of both engines: are requests, cut reads and the points a chat falls back to counted right?"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/benchmarks")
import server_day  # noqa: E402

ok = True


def check(name, good, note=""):
    global ok
    ok = ok and bool(good)
    print("%s %s%s" % ("ok  " if good else "FAIL", name, "" if good else "\n     " + str(note)))


# as Strata's server writes them (terminal/serve/server.py); the figures are those of issue #48, shortened
STRATA = """[strata] reading the prompt: 25,193 tokens, 10 s so far
[strata] request prompt 25193 cached 0 output 317 prompt_read 196836 ms total 206660 ms prefill 128.0 tok/s decode 32.3 tok/s
[strata] request prompt 25600 cached 25510 output 400 prompt_read 900 ms total 12900 ms prefill 100.0 tok/s decode 33.3 tok/s
[strata] request prompt 129574 cached 16896 output 0 prompt_read 114907 ms total 114907 ms prefill 147.0 tok/s decode 0.0 tok/s
[strata] request prompt 68077 cached 16896 output 1637 prompt_read 349000 ms total 399000 ms prefill 146.6 tok/s decode 32.7 tok/s
[strata] request prompt 91768 cached 16896 output 95 prompt_read 509400 ms total 512400 ms prefill 147.0 tok/s decode 31.7 tok/s
[strata] request prompt 42575 cached 37458 output 466 prompt_read 15500 ms total 29500 ms prefill 330.1 tok/s decode 33.3 tok/s
"""
rows = server_day.requests(STRATA)
f = server_day.figures(rows)
check("Strata: every request line is one request, other lines none", len(rows) == 6 and f["requests"] == 6, rows)
cut = [r for r in rows if r["cut"]]
check("Strata: a request that ended while its prompt was read counts with what it really read", len(cut) == 1 and cut[0]["read"] == 16891 and f["cut"] == {"requests": 1, "seconds": 114.907, "read": 16891}, f["cut"])
check("reading and writing apart, known tokens as a share", round(f["reading_s"]) == 1187 and round(f["writing_s"]) == 89 and f["sent"] == 382787 and f["cached"] == 113656, f)
check("the point that several long reads started from is found, once", [x[:2] for x in f["same_point"]] == [(16896, 3)], f["same_point"])
check("long reads: with nothing known and with a part known", f["long"]["nothing_known"][0] == 1 and f["long"]["part_known"][0] == 3, f["long"])
text = "\n".join(server_day.report(f))
check("the report names the shares, the point and what to do about it", all(x in text for x in ("93 % reading prompts", "back to  : 16,896 tokens, 3 long reads", "--chat-cache", "ended    : 1 requests")), text)

# as RustingStrata writes them (format_done_line in src/main.rs), and the line of our patch 39 for a request that ended early
RUSTING = """request 7: POST /v1/chat/completions key=- model=qwen4 prompt=16355 tok stream=true tools=0
done: key=- model=qwen4 prompt=16355 tok (0 cached) -> 500 tok in 18.45 s, decode 27.1 tok/s, prefill 447.0 tok/s, experts 68% on the card, finish=stop
done: key=- model=qwen4 prompt=19393 tok (16611 cached) -> 315 tok in 10.00 s, decode 31.5 tok/s, prefill 349.0 tok/s, finish=stop
the client left: 12288 of 30000 prompt tokens read
"""
rows = server_day.requests(RUSTING)
f = server_day.figures(rows)
check("RustingStrata: its lines are read too, the reading time from tokens and speed", len(rows) == 3 and abs(rows[0]["read_s"] - 16355 / 447.0) < 1e-6 and rows[1]["read"] == 2782 and rows[0]["write_s"] == 18.45, rows)
check("RustingStrata: a request that its program ended counts as ended, without a time", f["cut"]["requests"] == 1 and f["cut"]["read"] == 12288 and f["cut"]["seconds"] == 0, f["cut"])
CIRCLES = """request 7: loop guard: calls: "read" came 3 times in a row, with the same result
request 7: loop guard: a repeated tool call was refused 1 times
request 8: loop guard: thinking loops at token 4096 (period 61, nearly the same): closed; answer loops at token 1024 (period 1, exact): ended; thinking 3840+ tok, words of doubt 4.2 in 1000, last 2048 11.0, entropy 0.31, last 512 x0.40
request 9: loop guard: calls: "ls + read" came 3 times in a row, with the same result: the model is told
request 9: loop guard: thinking 2048+ tok, words of doubt 3.0 in 1000, last 2048 3.0
"""
lp = server_day.loops(CIRCLES)
check("RustingStrata: loops are counted (patch 43)", lp == {"replies": 1, "where": {"thinking": 1, "answer": 1}, "acted": 4, "calls": 2, "thinking": [[3840, 4.2, 11.0], [2048, 3.0, 3.0]]}, lp)
said = "\n".join(server_day.report(dict(f, loops=lp)))
check("... and told", "circles  : 1 replies repeated themselves (thinking 1, answer 1); 2 requests" in said and "in 1 of them words of doubt" in said, said)
check("... only where there are any", "circles" not in "\n".join(server_day.report(dict(f, loops=server_day.loops(RUSTING)))))
check("a log without requests says which lines it looks for", "no request in this log" in server_day.report(server_day.figures([]))[0])

with tempfile.TemporaryDirectory() as d:
    with open(d + "/day.log", "w") as log:
        log.write(STRATA)
    r = subprocess.run([sys.executable, ROOT + "/benchmarks/server_day.py", d + "/day.log"], capture_output=True, text=True)
    check("as a command", r.returncode == 0 and r.stdout.startswith("requests : 6,"), r.stdout + r.stderr)
    r = subprocess.run([sys.executable, ROOT + "/benchmarks/server_day.py", d + "/day.log", "--json"], capture_output=True, text=True)
    check("--json", r.returncode == 0 and '"requests": 6' in r.stdout, r.stdout + r.stderr)
    r = subprocess.run([sys.executable, ROOT + "/bin/bun-engine", "logs", "--day"], capture_output=True, text=True, env=dict(os.environ, BUN_ENGINE_STATE=d + "/none"))
    check("bin/bun-engine logs --day knows the option", "unknown" not in (r.stdout + r.stderr).lower() and "unrecognized" not in (r.stdout + r.stderr).lower(), r.stdout + r.stderr)

print("[%s] server_day" % ("PASS" if ok else "FAIL"))
raise SystemExit(not ok)

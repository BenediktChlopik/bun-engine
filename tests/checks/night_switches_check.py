#!/usr/bin/env python3
"""benchmarks/night_switches.py through "cardtest", as the night shift runs it: a stand-in server, card (nvidia-smi), build, model and second PCs (ssh).
Same and other answers, a PC that does not repeat its answers, what is missing, the PCs of a cluster, what is kept over an update, the minutes of a night. No model or card."""
import contextlib
import glob
import io
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SWITCH = ("STRATA_STAGE_EARLY=256", "STRATA_RPC_GUESS_FIRST=1", "STRATA_TURING_I8=1", "STRATA_PF_IDLE=1", "STRATA_IQ3S_WORDS=1")
KNOWN = ("STRATA_STAGE_MIN", "STRATA_STAGE_EARLY", "STRATA_RPC_GUESS_FIRST", "STRATA_PF_IDLE", "STRATA_IQ3S_WORDS")  # what this build knows: not STRATA_TURING_I8


def serve(args):
    """the stand-in engine. $STANDIN/mode says how it answers; with a switch of the night it writes faster"""
    d = os.environ["STANDIN"]
    with open(d + "/starts", "a") as f:
        f.write(json.dumps(args) + "\n")
    with open(d + "/starts") as f:
        number = len(f.read().splitlines())
    with open(d + "/mode") as f:
        mode = f.read()
    on, held = any(x in args for x in SWITCH), "--no-prefill-cpu" in args
    if mode == "same" and "STRATA_PF_IDLE=1" in args:
        print("pf_idle piece pos 0 t 512: 40 layers, stand-in", flush=True)
    if mode == "broken" and on:
        sys.exit("error: this start failed")
    if mode == "away" and args[0] == "cluster":
        print("warning : without me@gaming: busy", flush=True)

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
            answer = "stand-in answer"
            if mode == "differ" and on:
                answer = "another answer"
            if mode == "noisy" or mode == "clock" and not held:
                answer = "answer of start %d" % number
            prompt = len(text) // 4 + 1
            self.reply({"choices": [{"message": {"content": answer}, "finish_reason": "length"}],
                        "timings": {"prompt_n": prompt, "prompt_ms": 10.0 * prompt, "prompt_per_second": 100.0, "predicted_n": body["max_tokens"],
                                    "predicted_ms": 1000.0, "predicted_per_second": 36.0 if on else 30.0}})

    ThreadingHTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), H).serve_forever()


failed = []


def check(name, ok, got=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  %r" % (got,)), flush=True)
    if not ok:
        failed.append(name)


def write(path, text, executable=False):
    with open(path, "w") as f:
        f.write(text)
    if executable:
        os.chmod(path, 0o755)


def set_up(d):
    """the made-up PC: its variables hold for this process and for what it starts"""
    os.mkdir(d + "/bin")
    write(d + "/bin/nvidia-smi", "#!/bin/sh\ncat \"$STANDIN/cards\"\n", True)
    write(d + "/bin/ssh", "#!/bin/sh\nexit 0\n", True)
    write(d + "/cards", "NVIDIA GeForce GTX 1660, 6144\n")
    write(d + "/engine", "\0".join(KNOWN))
    write(d + "/cpuinfo", "flags : fpu avx2\n")
    write(d + "/model.gguf", "a model")
    write(d + "/meminfo", "MemTotal: 16777216 kB\nMemAvailable: 12582912 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n")
    for name in [x for x in os.environ if x.startswith("STRATA_") or x in ("QUANT_NAME", "CUDA_VISIBLE_DEVICES")]:
        del os.environ[name]
    os.environ.update(STANDIN=d, PATH=d + "/bin" + os.pathsep + os.environ["PATH"], CARDTEST_DIR=d + "/cardtest", RUSTING_DIR=d + "/rusting", RUSTING_BIN=d + "/engine",
                      RUSTING_MODEL=d + "/model.gguf", BUN_ENGINE_STATE=d + "/state", BUN_ENGINE_POOLS=d + "/pools.json", BUN_ENGINE_AUTOUPDATE="0",
                      BUN_ENGINE_ENGINES=d + "/engines.json", MEASURE_MEMINFO=d + "/meminfo",
                      BUN_ENGINE_CPUINFO=d + "/cpuinfo",
                      MEASURE_LAUNCH=shlex.join([sys.executable, os.path.abspath(__file__), "--serve"]), CARDTEST_LAUNCH="true")  # the tool's other tests


def night(d, mode, *words):
    """"cardtest" with these words, as the night shift calls it: (exit code, {test: entry}, the starts, output)"""
    write(d + "/mode", mode)
    write(d + "/starts", "")
    p = subprocess.run([sys.executable, ROOT + "/benchmarks/cardtest.py", "--fresh", *words], capture_output=True, text=True, timeout=600)
    with open(d + "/starts") as f:
        starts = [json.loads(x) for x in f]
    try:
        with open(d + "/cardtest/state.json") as f:
            tests = json.load(f)["tests"]
    except (OSError, ValueError):
        tests = {}
    return p.returncode, tests, starts, p.stdout + p.stderr


def one_card(d, S, cardtest):
    case = next(c for c in cardtest.CASES if c["id"] == "NEW-STAGE-256")
    options = []

    def kept():
        with contextlib.redirect_stdout(io.StringIO()):
            return cardtest.adopted(case, "a later commit", options)

    code, tests, starts, out = night(d, "same", "--only", "NEW-STAGE-256")
    got = tests.get("NEW-STAGE-256", {})
    check("same answers and faster: measured, and both are said", code == 0 and got["result"] == "measured" and "stage-256: faster" in got["reason"]
          and "answers: the same (5 of 5)" in got["reason"], (got, out))
    check("a start that does not count, two of each side; the switch only on its side", len(starts) == 5 and sum(SWITCH[0] in x for x in starts) == 2, starts)
    with open(d + "/cardtest/switches.jsonl") as f:
        line = json.loads(f.read().splitlines()[-1])
    check("the measurement is a line in switches.jsonl", line["switch"] == "stage-256" and line["answers"] == "same" and line["commit"] and len(line["runs"]["with"]) == 2, line)
    with open(d + "/cardtest/NEW-STAGE-256/0/stage-256.json") as f:
        result = json.load(f)
    check("... and its result has the command of every run", all(SWITCH[0] in x["command"] for x in result["runs"]["with"]) and not any(SWITCH[0] in x["command"] for x in result["runs"]["without"]), result)
    got = kept()
    check("an update that changed neither engine nor model nor settings takes the result over", got and got[0] == "measured" and "faster" in got[1], got)
    write(d + "/engine", "\0".join((*KNOWN, "built anew")))
    check("... another build does not", kept() is None)

    code, tests, starts, out = night(d, "differ", "--only", "NEW-STAGE-256")
    got = tests["NEW-STAGE-256"]
    check("other answers with the switch: failed, after looking again with the experts held still", code == 1 and got["result"] == "failed" and "DIFFERENT" in got["reason"]
          and "cardtest: FAILED: NEW-STAGE-256" in out and len(starts) == 8 and all("STRATA_FIXED_EXPERTS=1" in x for x in starts[5:]), (got, starts, out))
    check("... and such a result is not taken over", kept() is None)

    code, tests, starts, out = night(d, "clock", "--only", "NEW-STAGE-256")
    got = tests["NEW-STAGE-256"]
    check("answers that differ only with the CPU's share are the same held still", code == 0 and "same with the experts held still" in got["reason"], (got, out))
    code, tests, starts, out = night(d, "noisy", "--only", "NEW-STAGE-256")
    got = tests["NEW-STAGE-256"]
    check("a PC that does not repeat its answers: cannot tell, no failure, not taken over", code == 0 and got["result"] == "measured" and "cannot tell" in got["reason"] and kept() is None, (got, out))
    code, tests, starts, out = night(d, "broken", "--only", "NEW-STAGE-256")
    check("a switch that does not start is a failure", code == 1 and tests["NEW-STAGE-256"]["result"] == "failed", (tests, out))


def a_measurement(d):
    """a switch that only writes lines into the log: the last one stands in the result"""
    code, tests, starts, out = night(d, "same", "--only", "NEW-PF-IDLE")
    got = tests["NEW-PF-IDLE"]
    check("a measuring switch: the engine's line stands in the result", code == 0 and "log: pf_idle piece pos 0 t 512" in got["reason"], (got, out))
    code, tests, starts, out = night(d, "clock", "--only", "NEW-PF-IDLE")
    got = tests["NEW-PF-IDLE"]
    check("... and without such a line that is said", code == 0 and 'no line with "pf_idle piece"' in got["reason"], (got, out))


def what_is_missing(d):
    code, tests, starts, out = night(d, "same", "--only", "NEW-TURING-I8")
    check("no RTX 20: skipped, nothing starts", code == 0 and tests["NEW-TURING-I8"]["result"] == "skipped" and "RTX 20" in tests["NEW-TURING-I8"]["reason"] and not starts, (tests, out))
    write(d + "/cards", "NVIDIA GeForce RTX 2060, 6144\n")
    code, tests, starts, out = night(d, "same", "--only", "NEW-TURING-I8")
    check("a switch that the build does not know: skipped", tests["NEW-TURING-I8"]["result"] == "skipped" and "does not know STRATA_TURING_I8" in tests["NEW-TURING-I8"]["reason"] and not starts, tests)
    os.rename(d + "/model.gguf", d + "/model.away")
    code, tests, starts, out = night(d, "same", "--only", "NEW-STAGE-256")
    check("no model: skipped", tests["NEW-STAGE-256"]["result"] == "skipped" and "is not here" in tests["NEW-STAGE-256"]["reason"] and not starts, tests)
    os.rename(d + "/model.away", d + "/model.gguf")


def several_pcs(d, cardtest):
    code, tests, starts, out = night(d, "same", "--cluster")
    check("no PCs set up: skipped, and --cluster takes only tests over several PCs", code == 0 and tests["NEW-GUESS-FIRST"]["result"] == "skipped"
          and "needs 3 PCs" in tests["NEW-GUESS-FIRST"]["reason"] and not starts and "NEW-STAGE-256" not in tests and "RS-MATRIX" not in tests, (tests, out))
    write(d + "/pools.json", json.dumps({"pcs": {"files": "me@laptop", "helpers": ["me@gaming"]}}))
    os.rename(d + "/model.gguf", d + "/model.away")  # a server without the model files
    code, tests, starts, out = night(d, "same", "--cluster")
    got = tests["NEW-GUESS-FIRST"]
    check("three PCs, no model here: measured over them", code == 0 and got["result"] == "measured" and "the same" in got["reason"], (got, out))
    want = ["cluster", "--rusting", "me@laptop", "--helper", "me@gaming", "--users", "1"]
    both = ["--", "--mtp", "1", "--set", "STRATA_RPC_GUESS=1"]
    check("the cluster starts without and with the switch; it and the draft head it needs go to the PCs behind \"--\"", len(starts) == 5 and all(x[:7] == want for x in starts)
          and all(x[x.index("--"):][:5] == both for x in starts) and [x[-2:] == ["--set", SWITCH[1]] for x in starts].count(True) == 2 and sum(SWITCH[1] in x for x in starts) == 2, starts)
    code, tests, starts, out = night(d, "away", "--only", "NEW-GUESS-FIRST")
    got = tests["NEW-GUESS-FIRST"]
    check("a PC that the cluster leaves out: skipped, nothing is said about the switch", code == 0 and got["result"] == "skipped" and "left out" in got["reason"], (got, out))
    os.rename(d + "/model.away", d + "/model.gguf")


def fake_gguf(path, kind):
    """the header of a model file with one tensor of experts of this type"""
    name = b"blk.0.ffn_gate_exps.weight"
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQQ", 3, 1, 0, len(name)) + name + struct.pack("<IQIQ", 1, 256, kind, 0))


def iq3s(d):
    """the switch for IQ3_S experts runs only where it changes something"""
    def run():
        code, tests, starts, out = night(d, "same", "--only", "NEW-IQ3S-WORDS")
        return tests["NEW-IQ3S-WORDS"], starts

    got, starts = run()
    check("a model without IQ3_S experts: skipped", got["result"] == "skipped" and "no IQ3_S experts" in got["reason"] and not starts, got)
    fake_gguf(d + "/model.gguf", 18)  # IQ3_XXS
    got, starts = run()
    check("... also one with experts of another type", got["result"] == "skipped" and "no IQ3_S experts" in got["reason"] and not starts, got)
    fake_gguf(d + "/model.gguf", 21)
    got, starts = run()
    check("IQ3_S experts and a CPU without AVX-512: measured", got["result"] == "measured" and len(starts) == 5, got)
    write(d + "/cpuinfo", "flags : fpu avx2 avx512f avx512bw avx512vl\n")
    got, starts = run()
    check("... with AVX-512: skipped", got["result"] == "skipped" and "AVX-512" in got["reason"] and not starts, got)
    write(d + "/cpuinfo", "flags : fpu avx2\n")
    write(d + "/model.gguf", "a model")


def forget(d):
    """no result, no side without, no minutes: nothing that an earlier run left would be taken over"""
    for name in glob.glob(d + "/cardtest/NEW-*"):
        shutil.rmtree(name)
    for name in ("state.json", "base.json", "new-budget.json", "../pools.json"):
        if os.path.exists(d + "/cardtest/" + name):
            os.remove(d + "/cardtest/" + name)


def sound(tests):
    """no test NEW-... failed (other tests of "cardtest" find no real card here)"""
    return not any(x.startswith("NEW-") and t["result"] == "failed" for x, t in tests.items())


def the_side_without(d):
    """two switches with the very same side without: it is measured once a night"""
    forget(d)
    code, tests, starts, out = night(d, "same")
    got = tests["NEW-PF-IDLE"]
    check("the second switch takes the runs without from the first: a start that does not count and two with it", sound(tests) and len(starts) == 5 + 3
          and "without: the runs of stage-256" in got["reason"] and sum(SWITCH[3] in x for x in starts) == 2, (got, starts))


def the_budget(d, cardtest):
    """the minutes of a night for the tests NEW-..., with a minute of half a second"""
    def state():
        with open(d + "/cardtest/new-budget.json") as f:
            return json.load(f)

    def again(mode, *words):
        """without --fresh, which measures the side without anew"""
        write(d + "/mode", mode)
        write(d + "/starts", "")
        p = subprocess.run([sys.executable, ROOT + "/benchmarks/cardtest.py", *words], capture_output=True, text=True, timeout=600)
        with open(d + "/cardtest/state.json") as f:
            return p.stdout, json.load(f)["tests"]

    os.environ["CARDTEST_MINUTE"] = "0.5"
    forget(d)
    code, tests, starts, out = night(d, "same", "--new-minutes", "1")
    check("--new-minutes notes the number and starts nothing", code == 0 and "1 minutes a night" in out and not starts and cardtest.new_minutes() == 1, out)
    code, tests, starts, out = night(d, "same")
    check("the first switch of a night runs, the next ones stay open", sound(tests) and tests["NEW-STAGE-256"]["result"] == "measured" and "NEW-PF-IDLE" not in tests
          and "NEW-PF-IDLE" in out and "not in this night" in out and len(starts) == 5 and state()["open"] and state()["spent"] > 1 and cardtest.budget_waits(), (tests, out))
    check("... while what is not there is still said", tests["NEW-TURING-I8"]["result"] == "skipped" and tests["NEW-COPY-READY"]["result"] == "skipped", tests)
    out, tests = again("same")
    check("the same night: nothing more starts", "NEW-PF-IDLE" not in tests and "not in this night" in out, out)
    write(d + "/cardtest/new-budget.json", json.dumps(dict(state(), night="2000-01-01")))
    check("the next night: nothing to wait for", not cardtest.budget_waits())
    out, tests = again("same")
    check("... and the open one runs", tests["NEW-PF-IDLE"]["result"] == "measured", (tests, out))

    code, tests, starts, out = night(d, "same", "--new-minutes", "6")
    forget(d)
    write(d + "/cardtest/new-budget.json", json.dumps({"night": cardtest.night(), "spent": 5, "open": False, "took": {"NEW-STAGE-256": 1}}))
    out, tests = again("same")
    check("a test that the night's minutes end stays open, it did not fail", "NEW-STAGE-256" not in tests and "not in this night" in out and state()["open"]
          and state()["took"]["NEW-STAGE-256"] > 6, (tests, out, state()))
    code, tests, starts, out = night(d, "same", "--only", "NEW-STAGE-256")
    check("--only goes past the minutes", tests["NEW-STAGE-256"]["result"] == "measured", out)
    night(d, "same", "--new-minutes", "0")
    forget(d)
    code, tests, starts, out = night(d, "same")
    check("0 minutes: none of them runs, and the night waits for none", not any(x.startswith("NEW-") and t["result"] != "skipped" for x, t in tests.items())
          and not cardtest.budget_waits() and not starts, (tests, out))
    del os.environ["CARDTEST_MINUTE"]
    os.remove(d + "/cardtest/new-minutes.json")


def taken_by_tuner():
    """every variable that a tuning or a usual start sets by itself: the lists of "rusting tune", what "--lossy" takes too, "cluster tune" and the defaults"""
    import rusting_options
    import rusting_tune_tables as T
    taken = {k for table in (T.SWITCHES, T.OURS, T.PROMPTS, T.SYSTEM, T.KERNELS, T.KERNELS_ROUND, T.SHORT) for _, env in table for k in env}
    taken |= {k for _, env, _ in T.LOSSY for k in env} | set(rusting_options.RPC_ENV) | set(rusting_options.RPC_ONE)
    for file in ["scripts/launchers/rusting_tune.py", "scripts/launchers/rusting_tune_steps.py", *glob.glob("scripts/pool/pool_tune*.py", root_dir=ROOT)]:
        with open(os.path.join(ROOT, file)) as f:
            taken |= set(re.findall(r"STRATA_[A-Z0-9_]*[A-Z0-9]", f.read()))
    # the tuner names these, but only tells what they would give (offer=...); only the user's "tune --lossy" takes them
    return taken - {"STRATA_DRAFT_CUT", "STRATA_APTO"}


def may_be_taken(entries, taken):
    """entries that can change answers and that something would set by itself"""
    return [e["name"] for e in entries if e["answers"] != "same" and any(x.split("=")[0] in taken for x in e["sets"].split())]


def the_list(cardtest, night_switches):
    ids = [c["id"] for c in cardtest.CASES]
    new = ["NEW-" + e["name"].upper() for e in night_switches.SWITCHES]
    check("every entry of the list is a test of cardtest that the night runs", all(ids.count(x) == 1 for x in new) and all(cardtest.wanted(c) for c in cardtest.CASES if c["id"] in new), ids)
    taken = taken_by_tuner()
    check("no switch of the list that can change answers is set by a tuning or a usual start", "STRATA_COPRUNE" in taken and not may_be_taken(night_switches.SWITCHES, taken),
          may_be_taken(night_switches.SWITCHES, taken))
    planted = [night_switches.switch("x", "STRATA_COPRUNE=1", "-", "-", answers=kind) for kind in ("may", "changes", "same")]
    check("... such a one would be seen", may_be_taken(planted, taken) == ["x", "x"], may_be_taken(planted, taken))
    check("the tests NEW-... come last", ids[-len(new):] == new, ids)
    drafts = {e["name"]: e["both"] for e in night_switches.SWITCHES if e["name"] in ("guess-first", "guess-second", "draft-rounds")}
    check("the switches that work on drafts load the draft head", len(drafts) == 3 and all(x[0] == "--mtp" and int(x[1]) > 0 for x in drafts.values()), drafts)


def main():
    with tempfile.TemporaryDirectory() as d:
        set_up(d)
        sys.path.insert(0, ROOT + "/benchmarks")
        import cardtest
        import night_switches
        import switch_bench
        the_list(cardtest, night_switches)
        one_card(d, switch_bench, cardtest)
        a_measurement(d)
        what_is_missing(d)
        several_pcs(d, cardtest)
        iq3s(d)
        the_side_without(d)
        the_budget(d, cardtest)
    print("\n%d failed" % len(failed) if failed else "\nall ok")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    serve(sys.argv[2:]) if sys.argv[1:2] == ["--serve"] else main()

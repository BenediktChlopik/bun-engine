#!/usr/bin/env python3
"""benchmarks/unlock_gain.py (issue #125) against a stand-in nvidia-smi and a stand-in engine: what it says about a card, which kernels it
counts as FP16 on the tensor cores, its bound, one whole "measure", and both as tests of "cardtest", which the night shift runs: skipped
without an RTX 20 or RTX 3060, not measured twice, and no engine left when cardtest is stopped. No model, no card, nothing is downloaded."""
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT + "/benchmarks", ROOT + "/scripts"]
import script_folders  # noqa: E402,F401
import unlock_gain as U  # noqa: E402

failed = []

ENGINE = '''
import json, os, signal, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HEAD = "kprof: kernel                  total ms    calls    avg us      %"
HERE = os.path.dirname(os.path.abspath(__file__))


def end(*_):
    if "STRATA_KPROF" in os.environ:  # two tables: every card object prints one, the last is the fullest
        print(HEAD + "\\nkprof: gemm_iq3_xxs g1x1z1 b256   9999.00  1  9.00  100.0%\\nkprof: all kernels 9999.00 ms over 1 launches")
        print(HEAD + "\\nkprof: gemm_iq3_xxs g1x1z1 b256   300.00  10  9.00  30.0%\\nkprof: gemms_iq3_xxs g1x1z1 b256   100.00  10  9.00  10.0%\\n"
              "kprof: attn_gather_tc g8x1z1 b32   100.00  10  9.00  10.0%\\nkprof: gemm_splitk_sum g4x1z1 b256   100.00  10  9.00  10.0%\\n"
              "kprof: moe_guq_iq3_xxs g1x2z1 b256   400.00  10  9.00  40.0%\\nkprof: all kernels 1000.00 ms over 50 launches", flush=True)
    os._exit(0)


class Server(BaseHTTPRequestHandler):
    def reply(self, body):
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.reply({"status": "loading" if os.path.exists(HERE + "/hang") else "ok"})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply({"timings": {"prompt_n": 8000, "prompt_ms": 2000.0, "prompt_per_second": 4000.0}})

    def log_message(self, *a):
        pass


if os.environ.get("BUN_ENGINE_AUTOUPDATE") != "0":
    sys.exit("this start would leave \\"autoupdate watch\\" behind")
signal.signal(signal.SIGTERM, end)
with open(HERE + "/starts", "a") as f:
    f.write(json.dumps({"pid": os.getpid(), "argv": sys.argv[1:]}) + "\\n")
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Server).serve_forever()
'''


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def smi(tmp, *cards):
    """a stand-in nvidia-smi with these (name, PCI id) cards"""
    rows = "".join("echo '%d, NVIDIA GeForce %s, 0x%s10DE, 90.06.00.00.01'\n" % (i, n, d.upper()) for i, (n, d) in enumerate(cards))
    sizes = "".join("echo 'NVIDIA GeForce %s, 6144'\n" % n for n, _ in cards)
    with open(tmp + "/nvidia-smi", "w") as f:  # what cardtest asks, what unlock_gain asks; anything else gets nothing
        f.write('#!/bin/sh\ncase "$*" in\n*query-gpu=name,memory.total*)\n%s;;\n*pci.device_id*)\n%s;;\nesac\n' % (sizes, rows))
    os.chmod(tmp + "/nvidia-smi", 0o755)


def ran(argv):
    """(what it printed, how it ended: None or the text of die)"""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            U.main(argv)
    except SystemExit as e:
        return out.getvalue(), e.code
    return out.getvalue(), None


def check_cards(tmp):
    smi(tmp, ("RTX 2060", "1e89"), ("RTX 2060", "1f08"), ("GTX 1660", "2184"), ("GTX 1650", "1f0a"))
    said, err = ran(["cards"])
    blocks = ("\n" + said).split("\ncard ")[1:]
    check("cards: ID and VBIOS", err is None and "10de:1e89, VBIOS 90.06.00.00.01" in said, said)
    check("cards: TU104 2060 and the other one", "TU104" in blocks[0] and "TU104" not in blocks[1] and "30 -> 34 or 36" in blocks[1], said)
    check("cards: 1660 and the TU106 1650", "practically nothing" in blocks[2] and "big jump (14 -> 36 SM)" in blocks[3], said)
    smi(tmp, ("RTX 2060 SUPER", "1f06"))
    check("cards: not the 2060 figures for a SUPER", "says nothing" in ran(["cards"])[0])


def check_numbers():
    names = ["gemm_iq3_xxs", "gemms_q8_0", "gemmm_q4_k", "qsa_score_tc", "attn_gather_tc", "attn_prefill_256", "attn_prefill_paged_128"]
    others = ["gemm_splitk_sum", "gemmi_iq3_xxs", "gemv_q8_0", "moe_guq_iq3_xxs", "attn_prefill_gather", "qsa_score", "quant_q8"]
    check("FP16 kernels are told from the others", all(U.TENSOR.match(n) for n in names) and not any(U.TENSOR.match(n) for n in others))
    b = U.bound({"gemm_q8_0": 400.0, "gemv_q8_0": 300.0}, 800.0, 2000.0, 2.0)
    check("bound: what the table does not name counts as FP16", round(b["fp16"]) == 25 and round(b["other"]) == 15 and round(b["outside"]) == 60, b)
    check("bound: a quarter twice as fast is 14 % more", abs(b["gain"] - 100 * (1 / 0.875 - 1)) < 1e-6 and not b["over"], b)


def check_measure(tmp):
    with open(tmp + "/engine.py", "w") as f:
        f.write(ENGINE)
    U.LAUNCH, U.OUT, U.own_lists = [sys.executable, tmp + "/engine.py"], tmp + "/out", lambda: dict(os.environ)
    smi(tmp, ("GTX 1660", "2184"))
    err = ran(["measure"])[1]
    check("measure: not for a card without tensor cores", "RTX 20 or RTX 3060" in str(err), err)
    smi(tmp, ("RTX 3060", "2504"), ("RTX 2060", "1f08"))
    said, err = ran(["measure"])
    check("measure: with an RTX 20 and a 3060 it takes the RTX 20, with its factor", err is None and "card      : NVIDIA GeForce RTX 2060" in said and "1.51 times as fast" in said, (said, err))
    said, err = ran(["measure", "--", "--main", "0"])
    check("measure: the named RTX 3060 is measured, with its own factor", err is None and "card      : NVIDIA GeForce RTX 3060" in said and "1.80 times as fast, reading is at most 12.5 %" in said, (said, err))
    check("measure: the RTX 3060 hint points at the int8 experts", "lever     : most of this read is int8" in said, said)
    said, err = ran(["measure", "--", "--main", "1"])
    # 500 ms of FP16 in a read of 2000 ms (the first table, with 9999 ms, does not count)
    check("measure: the shares", err is None and "tensor cores 25 %, other kernels 25 %" in said and "waiting) 50 %" in said, (said, err))
    check("measure: the bound and the verdict", "at most 9.3 % faster" in said and "above the 8 %" in said, said)
    check("measure: the RTX 20 gets the measured int8 A/B (Patch 06) and the verdict stays last", "FP16 tensor kernels in one read:" in said and "Patch 06" in said and said.strip().splitlines()[-1].startswith("verdict"), said)
    check("measure: the report", os.path.isfile(tmp + "/out/report.md") and "verdict" in open(tmp + "/out/report.md").read())
    said = ran(["measure", "--noise", "20", "--", "--main", "1"])[0]
    check("measure: within the noise", "not above the 20 %" in said, said)
    smi(tmp, ("RTX 3060", "2504"))
    said, err = ran(["measure"])
    check("measure: an RTX 3060 on its own is measured", err is None and "card      : NVIDIA GeForce RTX 3060" in said and "1.80 times as fast" in said, (said, err))


def starts(tmp):
    try:
        with open(tmp + "/starts") as f:
            return [json.loads(x) for x in f]
    except OSError:
        return []


def cardtest(tmp, *words):
    """benchmarks/cardtest.py with its two unlock tests only, as a process of its own"""
    only = "import sys, cardtest; cardtest.CASES = tuple(c for c in cardtest.CASES if c['id'].startswith('UNLOCK')); cardtest.main(sys.argv[1:])"
    env = dict(os.environ, PYTHONPATH=ROOT + "/benchmarks", UNLOCK_LAUNCH="%s %s/engine.py" % (sys.executable, tmp), CARDTEST_LAUNCH="true",
               CARDTEST_DIR=tmp + "/cardtest", BUN_ENGINE_STATE=tmp + "/state", BUN_ENGINE_POOLS=tmp + "/pools.json", RUSTING_DIR=tmp + "/rusting",
               RUSTING_BIN=tmp + "/rustingstrata", RUSTING_MODEL=tmp + "/model.gguf")
    return subprocess.Popen([sys.executable, "-c", only, *words], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def night_of(tmp, *words):
    """(what it printed, exit code, {test: entry}) of a whole run; the state is dropped first, as after an update of the repository"""
    if os.path.exists(tmp + "/cardtest/state.json"):
        os.remove(tmp + "/cardtest/state.json")
    p = cardtest(tmp, *words)
    said = p.communicate(timeout=90)[0]
    with open(tmp + "/cardtest/state.json") as f:
        return said, p.returncode, json.load(f)["tests"]


def check_cardtest(tmp):
    for name in ("rustingstrata", "model.gguf"):
        with open(tmp + "/" + name, "w") as f:
            f.write("stand-in")
    os.remove(tmp + "/starts")
    smi(tmp, ("GTX 1660", "2184"))
    said, code, got = night_of(tmp)
    check("cardtest without an RTX 20: cards runs, the measurement is skipped, no failure", code == 0 and got["UNLOCK-CARDS"]["result"] == "measured"
          and got["UNLOCK-READ"]["result"] == "skipped" and "RTX 20" in got["UNLOCK-READ"]["reason"] and not starts(tmp), said)
    smi(tmp, ("RTX 3060", "2504"), ("RTX 2060", "1f08"))
    said, code, got = night_of(tmp, "--", "--", "--chunk", "512")
    argv = starts(tmp)[0]["argv"] if starts(tmp) else []
    report = open(tmp + "/cardtest/REPORT.md").read()
    check("cardtest: measured on the RTX 20 (3 starts: +int8 A/B), the report is in cardtest's", code == 0 and got["UNLOCK-READ"]["result"] == "measured" and len(starts(tmp)) == 3
          and "verdict   : above the 8 %" in report and "FP16 tensor kernels in one read:" in report and os.path.isfile(tmp + "/cardtest/unlock/report.md"), said)
    check("cardtest: --main of the RTX 20, and --port in front of the engine's options", argv[:2] == ["--main", "1"] and argv[2] == "--port"
          and argv[4:] == ["--", "--chunk", "512"], argv)
    said, code, got = night_of(tmp, "--", "--", "--chunk", "512")
    check("cardtest after a commit that changed nothing of it: not measured again", code == 0 and len(starts(tmp)) == 3
          and "not measured again" in got["UNLOCK-READ"]["reason"] and "verdict" in got["UNLOCK-READ"]["reason"], said)
    with open(tmp + "/rustingstrata", "a") as f:
        f.write(", built anew")
    night_of(tmp, "--", "--", "--chunk", "512")
    check("cardtest with another engine program: measured again", len(starts(tmp)) == 6)
    smi(tmp, ("RTX 3060", "2504"), ("RTX 2070", "1f02"))
    night_of(tmp, "--", "--", "--chunk", "512")
    check("cardtest with another card: measured again", len(starts(tmp)) == 9)
    os.environ["STRATA_TURING_I8"] = "1"
    night_of(tmp, "--", "--", "--chunk", "512")
    del os.environ["STRATA_TURING_I8"]
    check("cardtest with STRATA_TURING_I8 set: measured again, no extra int8 start (2, not 3)", len(starts(tmp)) == 11)
    smi(tmp, ("RTX 3060", "2504"))
    said, code, got = night_of(tmp, "--", "--", "--chunk", "512")
    check("cardtest on a 3060 alone: UNLOCK-READ is measured (2 starts, no int8)", code == 0 and got["UNLOCK-READ"]["result"] == "measured"
          and len(starts(tmp)) == 13 and "NVIDIA GeForce RTX 3060" in open(tmp + "/cardtest/unlock/report.md").read(), (said, got.get("UNLOCK-READ")))


def alive(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rsplit(") ", 1)[1][0] != "Z"
    except OSError:
        return False


def check_stopped(tmp):
    """somebody asks or uses the PC: the night shift ends cardtest with a signal, and the engine of the measurement has to go with it"""
    with open(tmp + "/hang", "w"):
        pass
    for sig in (signal.SIGINT, signal.SIGTERM):
        n = len(starts(tmp))
        p = cardtest(tmp, "--only", "UNLOCK-READ")
        end = time.time() + 40
        while len(starts(tmp)) == n and p.poll() is None and time.time() < end:
            time.sleep(0.1)
        engine = starts(tmp)[-1]["pid"] if len(starts(tmp)) > n else 0
        p.send_signal(sig)
        said = p.communicate(timeout=60)[0]
        time.sleep(0.5)
        check("cardtest stopped by %s: its engine is gone, no report counts as finished" % sig.name, engine and not alive(engine) and p.returncode == 130
              and not os.path.exists(tmp + "/cardtest/unlock/report.json"), said)
    os.remove(tmp + "/hang")


def main():
    os.environ.pop("STRATA_GEMM_FMA", None)
    os.environ.pop("STRATA_KPROF", None)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["PATH"] = tmp + os.pathsep + os.environ["PATH"]
        check_cards(tmp)
        check_numbers()
        check_measure(tmp)
        check_cardtest(tmp)
        check_stopped(tmp)
    sys.exit(1 if failed else 0)


main()

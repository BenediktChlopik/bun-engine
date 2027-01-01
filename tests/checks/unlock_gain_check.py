#!/usr/bin/env python3
"""benchmarks/unlock_gain.py (issue #125) against a stand-in nvidia-smi and a stand-in engine: what it says about a card, which kernels it
counts as FP16 on the tensor cores, its bound, and one whole "measure". No model, no card, nothing is downloaded."""
import contextlib
import io
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT + "/benchmarks", ROOT + "/scripts"]
import script_folders  # noqa: E402,F401
import unlock_gain as U  # noqa: E402

failed = []

ENGINE = '''
import json, os, signal, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HEAD = "kprof: kernel                  total ms    calls    avg us      %"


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
        self.reply({"status": "ok"})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply({"timings": {"prompt_n": 8000, "prompt_ms": 2000.0, "prompt_per_second": 4000.0}})

    def log_message(self, *a):
        pass


if os.environ.get("BUN_ENGINE_AUTOUPDATE") != "0":
    sys.exit("this start would leave \\"autoupdate watch\\" behind")
signal.signal(signal.SIGTERM, end)
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Server).serve_forever()
'''


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + str(note)))
    if not ok:
        failed.append(name)


def smi(tmp, *cards):
    """a stand-in nvidia-smi with these (name, PCI id) cards"""
    rows = "".join("echo '%d, NVIDIA GeForce %s, 0x%s10DE, 90.06.00.00.01'\n" % (i, n, d.upper()) for i, (n, d) in enumerate(cards))
    with open(tmp + "/nvidia-smi", "w") as f:
        f.write("#!/bin/sh\n" + rows)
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
    check("measure: not for a card without tensor cores", "RTX 20" in str(err), err)
    smi(tmp, ("RTX 3060", "2504"), ("RTX 2060", "1f08"))
    check("measure: several cards want --main", "--main" in str(ran(["measure"])[1]))
    said, err = ran(["measure", "--", "--main", "1"])
    # 500 ms of FP16 in a read of 2000 ms (the first table, with 9999 ms, does not count)
    check("measure: the shares", err is None and "tensor cores 25 %, other kernels 25 %" in said and "waiting) 50 %" in said, (said, err))
    check("measure: the bound and the verdict", "at most 9.3 % faster" in said and "above the 8 %" in said, said)
    check("measure: the report", os.path.isfile(tmp + "/out/report.md") and "verdict" in open(tmp + "/out/report.md").read())
    said = ran(["measure", "--noise", "20", "--", "--main", "1"])[0]
    check("measure: within the noise", "not above the 20 %" in said, said)


def main():
    os.environ.pop("STRATA_GEMM_FMA", None)
    os.environ.pop("STRATA_KPROF", None)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["PATH"] = tmp + os.pathsep + os.environ["PATH"]
        check_cards(tmp)
        check_numbers()
        check_measure(tmp)
    sys.exit(1 if failed else 0)


main()

#!/usr/bin/env python3
"""benchmarks/unlock_gain.py cards
benchmarks/unlock_gain.py measure [--fill N] [--reads N] [--factor F] [--noise PERCENT] [-- options of "rusting run"]

Is the GPU unlock of issue #125 worth asking about? Both words only read and measure: nothing of the card is changed, no foreign
program is used or fetched (docs/speed.md#gpu-unlock). The two starts of "measure" are ordinary "rusting run" starts (a running night
shift gives way), without the updates that come by themselves.

cards     every NVIDIA card's name, PCI device ID and VBIOS, and what the issue's table says about it (figures measured by others)
measure   RTX 20 or RTX 3060: how much of RustingStrata's reading of a prompt is FP16/BF16 products on the tensor cores, the only part
          that the unlock of the tensor cores speeds up. One start with STRATA_KPROF=1 (the card's time by kernel), one without it (the time
          that reading takes), and on an RTX 20 a third with STRATA_TURING_I8=1 (patch 06, int8), to show the FP16 tensor time the unlock
          targets fall away. From the first two the most that reading could gain is computed, not measured. Needs "rusting build" and the
          model; stop a running server first. The report is also in runs/unlock/report.md. On an RTX 3060 the quantized experts already
          run as int8 (gemmi_*), which the unlock does not speed up, so only the FP16/BF16 attention (and any BF16 stream) is left to count.
          Among several cards it takes the first RTX 20, else an RTX 3060 (another one: -- --main N).

Both are tests of "bin/bun-engine cardtest" (UNLOCK-CARDS, UNLOCK-READ), so the night shift runs them; there the report is in runs/cardtest.
"""
import argparse
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/scripts"]
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
import binaries  # noqa: E402  what this repository asks the engine to be
import rusting_files  # noqa: E402
from bench_tps import ask, lines  # noqa: E402
from rusting_tune_tables import LAUNCH as RUSTING_RUN  # noqa: E402
from rusting_tune_tries import own_lists  # noqa: E402
from tune import free_port  # noqa: E402

OUT = os.environ.get("UNLOCK_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/runs/unlock"
LAUNCH = shlex.split(os.environ.get("UNLOCK_LAUNCH", "")) or RUSTING_RUN  # the tests replace it
RTX20 = re.compile(r"RTX 20[678]0")  # not the "RTX 2000 Ada"
RTX3060 = re.compile(r"RTX 3060")  # GA106/GA104; the unlock speeds up its FP16/BF16 tensor kernels, not the int8 experts (gemmi_*)
FACTOR = 39.5 / 26.1  # FP16 TFLOPS of an RTX 2060 6 GB after and before, measured by others (nv-uefi-unlocker issue 460)
FACTOR_3060 = 1.80  # BF16 products on an RTX 3060, after against before, measured by others (issue 238): the faster of its 1.6-1.9x, so the bound errs high
NOISE = 8.0  # percent by which runs on the RTX 2060 differed last (docs/results.md#rtx-2060-measured); the RTX 3060's own noise is not measured, so this is the threshold there too


def factor_of(card):
    """how many times as fast the FP16/BF16 tensor products could run after the unlock, by card (others' figures; --factor overrides)"""
    return FACTOR_3060 if RTX3060.search(card["name"]) else FACTOR
# The kernels of kernels.cu and qsa_turing.cu that multiply FP16 on the tensor cores of an RTX 20 (they call mma16816)
TENSOR = re.compile(r"^(gemm[sm]?_(?!splitk)|qsa_score_tc$|attn_gather_tc$|attn_prefill_(paged_)?\d+$|nemo_attn_tc$|mla_attn_tc$|ink_attn_prefill_128_tc$)")


def die(text):
    sys.exit("unlock: " + text)


def read_cards():
    """[{index, name, id (PCI device, 4 hex digits), vbios}] as nvidia-smi says"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,pci.device_id,vbios_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        die("nvidia-smi does not run: %s" % e)
    out = []
    for row in r.stdout.splitlines():
        v = [x.strip() for x in row.split(",")]
        if len(v) == 4 and v[0].isdigit() and v[2].lower().startswith("0x"):
            out.append({"index": int(v[0]), "name": v[1], "id": "%04x" % (int(v[2], 16) >> 16), "vbios": v[3]})
    return out or die("nvidia-smi finds no card")


def verdict_of(card):
    """what issue #125 says about this card"""
    name = card["name"]
    if "RTX 2060" in name and "SUPER" not in name:
        head = "a small chance, more for reading. Tensor throttle: FP16 26.1 -> 39.5 TFLOPS on a 6 GB card; int8, FP32 and memory stay as they are"
        if card["id"] == "1e89":
            return head + ". This ID is the TU104 variant: waking a whole GPC could give 30 -> 44 SM"
        return head + ". Switched-off TPCs: 30 -> 34 or 36 SM on the TU106 (FP16 +9 %), differs from card to card"
    if "GTX 1660" in name:
        return "practically nothing: no tensor cores, dp4a is not throttled; at most 22 -> 24 SM, and only if the block is not marked as faulty"
    if "RTX 3060" in name:
        return "little to nothing for our int8 paths: only FP16/BF16 parts gain (1.6-1.9x in others' microbenchmarks); no TPC unlock"
    if "GTX 1650" in name:
        if card["id"] == "1f0a":
            return "the TU106 variant, the one with the big jump (14 -> 36 SM)"
        return "not the TU106 variant (10de:1f0a): the big jump does not apply"
    return "the issue says nothing about this card"


def cards():
    for c in read_cards():
        print("card %d   : %s, 10de:%s, VBIOS %s\n         %s" % (c["index"], c["name"], c["id"], c["vbios"], verdict_of(c)))
    print("Others' figures, mostly one card and one run each; none is measured by us. Nothing was changed.")


def measured_card(extra):
    """(the card to measure, the options of "rusting run" that take it). "nothing to do:" marks what cardtest counts as skipped"""
    found = read_cards()
    if "--cards" in extra:
        die("nothing to do: one card only: name it with -- --main N")
    if "--main" in extra:
        found = [c for c in found if str(c["index"]) == (extra + [""])[extra.index("--main") + 1]] or die("nothing to do: no card of that number")
    able = [c for c in found if RTX20.search(c["name"])] or [c for c in found if RTX3060.search(c["name"])]
    if not able:
        die("nothing to do: measure is for an RTX 20 or RTX 3060 (the cards whose FP16/BF16 kernels the unlock speeds up), this is: %s" % ", ".join(c["name"] for c in found))
    if os.environ.get("STRATA_GEMM_FMA"):
        die("nothing to do: STRATA_GEMM_FMA is set: the engine then does not use the tensor cores")
    return able[0], (["--main", str(able[0]["index"])] if len(found) > 1 else []) + extra


def trimmed(options):
    """without a "--" behind which nothing stands"""
    return options[:-1] if options[-1:] == ["--"] else list(options)


def measured_with(card, options):
    """what a report holds for: the engine this repository asks for and the built program, the card, the options, the model file and the
    STRATA_ switches of the environment; None without a program"""
    if not os.path.isfile(rusting_files.BIN):
        return None
    model = rusting_files.model()
    switches = sorted("%s=%s" % (k, v) for k, v in os.environ.items() if k.startswith("STRATA_") and not k.endswith("_DIR") and k != "STRATA_KPROF")
    return [binaries.wanted("rusting"), binaries.sha(rusting_files.BIN), card["name"], card["id"], card["vbios"], trimmed(options),
            model, os.path.getsize(model) if os.path.isfile(model) else 0, switches]


def kept(folder, options):
    """(result, reason) for "cardtest" if the finished report in folder still holds, else None: then it is measured again"""
    try:
        with open(folder + "/report.json") as f:
            old = json.load(f)
        if old["for"] != measured_with(measured_card(list(options))[0], options):
            return None
        return "measured", "not measured again, same engine, patches, card, model and options. %s" % old["verdict"]
    except (OSError, ValueError, KeyError, TypeError, SystemExit):
        return None


def served(extra, env, log, prompts):
    """starts RustingStrata, lets it read each prompt once and stops it: [timings]"""
    port = free_port()
    url = "http://127.0.0.1:%d" % port
    cut = extra.index("--") if "--" in extra else len(extra)  # behind it: options of the engine
    with open(log, "w") as f:
        # no "autoupdate watch" beside these starts: it would stay behind, and update the repository later
        p = subprocess.Popen(LAUNCH + extra[:cut] + ["--port", str(port)] + extra[cut:], env=dict(env, BUN_ENGINE_AUTOUPDATE="0"), stdout=f, stderr=f)
    try:
        end = time.time() + 1800
        while True:
            if p.poll() is not None:
                die("the engine ended before it was ready, see %s" % log)
            try:
                health = json.load(urllib.request.urlopen(url + "/health", timeout=2))
                if health.get("status") == "ok" and health.get("loaded", True):
                    break
            except (OSError, ValueError):
                pass
            if time.time() > end:
                die("not ready after 30 minutes, see %s" % log)
            time.sleep(0.2)
        return [ask(url, text, 1) for text in prompts]
    finally:
        p.terminate()  # the table of STRATA_KPROF is printed when the engine ends
        try:
            p.wait(120)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def kernel_table(log):
    """({kernel: ms}, ms of all kernels) of the last table that STRATA_KPROF=1 printed; the table names only the 30 longest"""
    last = re.split(r"^kprof: kernel .*$", log, flags=re.M)[-1]
    got = {}
    for name, ms in re.findall(r"^kprof: (\S+) g\d+x\d+z\d+ b\d+\s+([\d.]+)\s+\d+\s", last, re.M):
        got[name] = got.get(name, 0) + float(ms)
    every = re.search(r"^kprof: all kernels ([\d.]+) ms", last, re.M)
    return got, float(every.group(1)) if every else sum(got.values())


def bound(table, every, read_ms, factor):
    """shares of the reading time in percent, and the most that reading can gain if the FP16 products run `factor` times as fast.
    What the table does not name counts as FP16, so that the bound is not too low"""
    fp16 = sum(ms for name, ms in table.items() if TENSOR.match(name)) + max(0.0, every - sum(table.values()))
    share = min(1.0, fp16 / read_ms)
    return {"fp16": 100 * share, "other": 100 * min(1 - share, (every - fp16) / read_ms), "outside": 100 * max(0.0, 1 - every / read_ms),
            "gain": 100 * (1 / (1 - share * (1 - 1 / factor)) - 1), "over": every > read_ms}


def report(card, a, reads, table, every, table8=None):
    read_ms = statistics.median(t["prompt_ms"] for t in reads)
    b = bound(table, every, read_ms, a.factor)
    out = ["card      : %s, 10de:%s, VBIOS %s" % (card["name"], card["id"], card["vbios"]),
           "read      : %d tokens in %.1f s (median; single reads: %s s)" % (reads[0]["prompt_n"], read_ms / 1000, ", ".join("%.1f" % (t["prompt_ms"] / 1000) for t in reads)),
           "kernels   : the card's time while the same prompt is read once with STRATA_KPROF=1 (the engine's warm-up of 512 tokens is counted too: these err high)"]
    for name, ms in sorted(table.items(), key=lambda x: -x[1])[:10]:
        out.append("  %8.0f ms  %s%s" % (ms, name, "   (FP16, tensor cores)" if TENSOR.match(name) else ""))
    out += ["of the read: FP16 on the tensor cores %.0f %%, other kernels %.0f %%, outside the kernels (copies from RAM and SSD, CPU, waiting) %.0f %%" % (b["fp16"], b["other"], b["outside"]),
            "bound     : with the FP16 products %.2f times as fast, reading is at most %.1f %% faster (computed, not measured; writing is not looked at)" % (a.factor, b["gain"])]
    if b["over"]:
        out.append("warning   : the kernels take longer than the read (loading is counted in them): the shares are too high")
    if RTX3060.search(card["name"]):
        out.append("lever     : most of this read is int8 (gemmi_*), which the unlock does not speed up; only the FP16/BF16 share above could gain")
    elif table8 is not None:
        f0 = sum(ms for n, ms in table.items() if TENSOR.match(n))
        f8 = sum(ms for n, ms in table8.items() if TENSOR.match(n))
        out.append("lever     : FP16 tensor kernels in one read: %.0f ms by default, %.0f ms with Patch 06 (STRATA_TURING_I8=1, int8). The unlock can only speed up the first; Patch 06 needs no unlock (others: int8 ~2x even an unlocked FP16 path, issue #125)" % (f0, f8))
    elif not os.environ.get("STRATA_TURING_I8"):
        out.append("lever     : on an RTX 20 the int8 read (Patch 06, STRATA_TURING_I8=1) leaves this FP16 path out without any unlock; others put int8 at ~2x even an unlocked FP16 path (issue #125), so try it first")
    if b["gain"] > a.noise:
        out.append("verdict   : above the %g %% by which runs differ. An A/B with the unlock can be asked about; the owner's approvals of issue #125 come first" % a.noise)
    else:
        out.append("verdict   : not above the %g %% by which runs differ: an unlock of the tensor cores alone could not be seen in reading" % a.noise)
    return "\n".join(out) + "\n"


def measure(argv):
    ap = argparse.ArgumentParser(prog="unlock_gain.py measure")
    ap.add_argument("--fill", type=int, default=8000, help="tokens of the prompt, about")
    ap.add_argument("--reads", type=int, default=3)
    ap.add_argument("--factor", type=float, default=None, help="default: the card's figure from factor_of()")
    ap.add_argument("--noise", type=float, default=NOISE)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    if a.fill < 512 or a.reads < 1 or (a.factor is not None and a.factor <= 1):
        die("--fill from 512, --reads from 1, --factor above 1")
    if "--port" in extra:
        die("--port is chosen by itself")
    card, run = measured_card(extra)
    if a.factor is None:
        a.factor = factor_of(card)
    signal.signal(signal.SIGTERM, lambda *_: die("ended by SIGTERM"))  # as an exception: served() then stops its server
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(OUT + "/report.json"):  # a run that is stopped leaves no finished report
        os.remove(OUT + "/report.json")
    text = lambda i: "Log %d.\n%sSay OK." % (i, lines(a.fill // 16))  # about 16 tokens a line; each starts differently, so none is cached
    env = lambda: {k: v for k, v in own_lists().items() if k != "STRATA_KPROF"}  # each start with the same list of experts
    int8 = bool(RTX20.search(card["name"])) and not os.environ.get("STRATA_TURING_I8")  # the int8 A/B (patch 06) is an RTX 20 thing; a 3060 reads int8 anyway
    total = 3 if int8 else 2
    print("1 of %d    : one start with STRATA_KPROF=1" % total, flush=True)
    served(run, dict(env(), STRATA_KPROF="1"), OUT + "/kprof.log", [text(0)])  # first: it also brings the model file into the page cache
    with open(OUT + "/kprof.log", errors="replace") as f:
        table, every = kernel_table(f.read())
    if not table:
        die("no kernel table in %s/kprof.log (the engine prints it when it ends)" % OUT)
    print("2 of %d    : one start without it" % total, flush=True)
    reads = served(run, env(), OUT + "/plain.log", [text(i) for i in range(a.reads)])
    table8 = None
    if int8:  # patch 06: the same read in int8, to show the FP16 tensor work that the unlock targets fall away
        print("3 of %d    : one start with STRATA_TURING_I8=1 (patch 06, int8)" % total, flush=True)
        served(run, dict(env(), STRATA_KPROF="1", STRATA_TURING_I8="1"), OUT + "/kprof-int8.log", [text(0)])
        with open(OUT + "/kprof-int8.log", errors="replace") as f:
            table8 = kernel_table(f.read())[0] or None
    out = report(card, a, reads, table, every, table8)
    with open(OUT + "/report.md", "w") as f:
        f.write("```\n%s```\n" % out)
    with open(OUT + "/report.json", "w") as f:
        json.dump({"for": measured_with(card, extra), "verdict": out.strip().splitlines()[-1]}, f)
    print(out, end="")


def main(argv):
    if argv == ["cards"]:
        cards()
    elif argv[:1] == ["measure"]:
        measure(argv[1:])
    else:
        print(__doc__)
        sys.exit(0 if argv[:1] in (["-h"], ["--help"]) else 2)


if __name__ == "__main__":
    main(sys.argv[1:])

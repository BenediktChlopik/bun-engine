#!/usr/bin/env python3
"""scripts/rusting.py with a stand-in engine, cargo and nvidia-smi: the card, the command and the refusals. No GPU, no model."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
failed = []


def check(name, ok, note=""):
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "\n" + note))
    if not ok:
        failed.append(name)


def script(path, text):
    with open(path, "w") as f:
        f.write("#!/bin/sh\n" + text)
    os.chmod(path, 0o755)


with tempfile.TemporaryDirectory() as d:
    script(d + "/nvidia-smi", "echo '0, NVIDIA GeForce RTX 2060, 6144'\necho '1, NVIDIA GeForce GTX 1660 SUPER, 6144'\necho '2, NVIDIA GeForce RTX 3060, 12288'\n")
    script(d + "/engine", 'echo "cards=$CUDA_VISIBLE_DEVICES order=$CUDA_DEVICE_ORDER"\necho "args=$*"\n'
           'echo "drafts=$STRATA_DRAFTBRIDGE,$STRATA_SPECFIT,$STRATA_SNAP_DRAFTS"\n')
    script(d + "/cargo", 'echo "cargo $* in $PWD"\n')
    script(d + "/rustc", "echo 'rustc ${FAKE_RUST:-1.95.0} (x)'\n".replace("'", '"'))
    open(d + "/model.gguf", "w").close()
    base = dict(os.environ, PATH=d + ":" + os.environ["PATH"], RUSTING_DIR=d + "/state", RUSTING_BIN=d + "/engine",
                RUSTING_MODEL=d + "/model.gguf", CUDA_PATH="", RUSTING_SRC=d + "/source")
    os.mkdir(d + "/source")
    base.pop("Q4_HOST", None)
    for name in ("STRATA_DRAFTBRIDGE", "STRATA_SPECFIT", "STRATA_SNAP_DRAFTS"):
        base.pop(name, None)

    def rusting(*args, **env):
        r = subprocess.run([sys.executable, ROOT + "/scripts/rusting.py", *args], capture_output=True, text=True, env=dict(base, **env))
        return r.returncode, r.stdout + r.stderr

    code, out = rusting("run")
    check("the GTX 16 is taken by itself", code == 0 and "cards=1 order=PCI_BUS_ID" in out, out)
    check("local address, no web page, CUDA", "--addr 127.0.0.1:8080 --no-webui" in out and "--backend cuda --device 0" in out, out)
    check("256K on a 6 GB card: the settings that start (issue #24)", "--ctx 262144" in out and "--kv q8 --kv-host all --chunk 512" in out, out)
    code, out = rusting("run", "--main", "2")
    check("a larger card decides by itself", "--ctx 262144" in out and "--kv" not in out and "--chunk" not in out, out)
    code, out = rusting("run", "--ctx", "16384")
    check("a small window too", "--ctx 16384" in out and "--kv" not in out, out)
    code, out = rusting("run", "--", "--chunk", "256")
    check("256K: own values win", "--chunk 256" in out and "--chunk 512" not in out and "--kv q8" in out, out)
    code, out = rusting("run", Q4_HOST="0.0.0.0")
    check("Q4_HOST opens it to the network", "--addr 0.0.0.0:8080" in out, out)
    code, out = rusting("run")
    check("no drafting flag unless asked", "--mtp" not in out, out)
    code, out = rusting("run", "--main", "0", "--port", "8200", "--ctx", "4096", "--mtp", "1", "--parallel", "2", "--", "--kv", "q8")
    check("options and engine options arrive",
          code == 0 and "cards=0 " in out and "--ctx 4096" in out and ":8200" in out and "--mtp 1 --parallel 2 --kv q8" in out, out)
    code, out = rusting("run", "--main", "7")
    check("an unknown card is refused", code != 0 and "no card 7" in out, out)
    code, out = rusting("run", RUSTING_MODEL=d + "/none.gguf")
    check("a missing model is named", code != 0 and "no model at" in out and "download UD-IQ3_XXS" in out, out)
    code, out = rusting("run", "--dry-run", RUSTING_BIN=d + "/none", RUSTING_MODEL=d + "/none.gguf")
    check("--dry-run needs neither", code == 0 and "command :" in out, out)
    code, out = rusting("run", "--dry-run", RUSTING_MODEL="", Q4_MODELS="/m", QUANT_NAME="UD-IQ2_XXS")
    check("the downloaded file is found", "/m/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" in out, out)
    code, out = rusting("tune", "--minutes", "5", "--", "--kv", "q4")
    check("tune: calibrate on the same card and window, no server flags",
          code == 0 and "cards=1 " in out and "args=calibrate --backend cuda --device 0" in out
          and "--ctx 262144 --minutes 5" in out and out.count("--kv q4") == 2 and "--kv q8" not in out and "--kv-host all --chunk-values 512" in out and "--chunk 512" not in out and "--addr" not in out, out)
    code, out = rusting("run", "--fast")
    check("--fast: small KV, one draft, context drafts", "--kv q4 --kv-host all --chunk 512 --spec-type ngram-mod --mtp 1" in out and "--kv q8" not in out, out)
    check("--fast: context drafts may be longer than --mtp", "drafts=,,8" in out, out)
    code, out = rusting("run", "--fast", STRATA_SNAP_DRAFTS="3")
    check("--fast: an own draft length stays", "drafts=,,3" in out, out)
    code, out = rusting("run", "--bridge")
    check("--bridge: DraftBridge on, its drafter, one draft",
          "--spec-type ngram-mod --mtp 1" in out and "--kv q4" not in out and "drafts=1,," in out, out)
    code, out = rusting("run", "--specfit")
    check("--specfit: on, four drafts", "--mtp 4" in out and "--spec-type" not in out and "drafts=,1," in out, out)
    code, out = rusting("run", "--fast", "--bridge", "--specfit", "--mtp", "2")
    check("all three, own --mtp wins",
          "--mtp 2" in out and "--mtp 1" not in out and "--mtp 4" not in out and "drafts=1,1,8" in out, out)
    code, out = rusting("run")
    check("no switches unless asked", "drafts=,,\n" in out, out)
    code, out = rusting("run", "--bridge", "--mtp", "0")
    check("--bridge without the draft head is refused", code != 0 and "need the draft head" in out, out)
    code, out = rusting("run", "--specfit", "--parallel", "2")
    check("--specfit with more requests at once is refused", code != 0 and "need the draft head" in out, out)
    code, out = rusting("run", "--fast", "--mtp", "2", "--", "--kv=q8")
    check("--fast: own values win", "--mtp 2" in out and "--mtp 1" not in out and "--kv q4" not in out and "--kv=q8" in out, out)
    code, out = rusting("tune", "--fast")
    check("tune --fast: only the KV", "--kv q4" in out and "--spec-type" not in out and "--mtp" not in out, out)
    code, out = rusting("build")
    check("build: locked, inside the source folder", code == 0 and "build --release --locked" in out and "/source" in out, out)
    code, out = rusting("build", FAKE_RUST="1.86.0")
    check("an old Rust is refused", code != 0 and "too old" in out, out)

sys.exit("rusting_check: %d failed" % len(failed) if failed else 0)

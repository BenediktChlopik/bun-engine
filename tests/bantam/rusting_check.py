#!/usr/bin/env python3
"""scripts/rusting.py with a stand-in engine, cargo and nvidia-smi: the card, the command and the refusals. No GPU, no model."""
import fnmatch
import glob
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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


def serve(args):
    """the stand-in for tune and check: speeds and answers follow the settings"""
    value = lambda k: args[args.index(k) + 1] if k in args else None
    env, chunk = os.environ, value("--chunk")
    lent = "STRATA_PF_LEND" in env
    if lent and chunk == "dynamic":  # a prompt borrows the experts' room (patch 16): what counts is the most it takes at once
        chunk = env["STRATA_CHUNK_MAX"]
    if chunk == "4096":
        sys.exit("error: out of video memory")
    gen = 28 + {None: 0, "0": 0, "1": 3, "2": 2, "4": 0}.get(value("--mtp"), 1) + 2 * ("STRATA_DRAFTBRIDGE" in env) + 1.5 * (value("--vram-margin") == "256")
    gen += ({"512": -9} if lent else {"1024": -1, "dynamic": -9}).get(chunk, 0) + 10 * (env.get("STRATA_ROUTE_NEAR") == "1.5") + (env.get("STRATA_MOE_PREFETCH") == "1")
    gen += 1.5 * (env.get("STRATA_LEND_PREFILL") == "1") + 9 * ("STRATA_COPRUNE" in env) - 2 * ("STRATA_SWAP_DEFER" in env) - 3 * (env.get("STRATA_ADAPT_EVERY") == "4")
    reads = ({"512": 900, "1024": 420, "2048": 350} if lent else {"512": 350, "1024": 360, "2048": 420, "dynamic": 900})[chunk] * (1.4 if "STRATA_TURING_I8" in env else 1)
    if "STRATA_KPROF" in env:
        def end(*_):
            print("kprof: kernel      total ms    calls    avg us      %\nkprof: qsa_attn g4x2z1 b256   750.00  10  9.00  75.0%\n"
                  "kprof: qsa_attn g8x2z1 b256   50.00  10  9.00  5.0%\nkprof: gemm_iq3 g1x1z1 b256   200.00  10  9.00  20.0%", flush=True)
            os._exit(0)
        signal.signal(signal.SIGTERM, end)
    drafts, chats = value("--mtp") not in (None, "0"), int(value("--parallel") or 1)
    other = env.get("BREAK") == "1" and env.get("STRATA_MOE_PREFETCH") == "1" or env.get("LOOSE") == "1" and drafts
    if env.get("STRATA_FIXED_EXPERTS") and env.get("UNSTEADY"):
        other = os.getpid()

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
            n = len(text) // 4
            if n > 15000 and value("--vram-margin") == "256":  # the experts took the room that a long prompt needs
                os._exit(1)
            long = n > 5000
            speed = gen
            if chats > 1:  # 2 / 4 / 8 chats write 40 / 52 / 48 tok/s together
                speed = ({2: 40, 4: 52}.get(chats, 48) + 5 * ("STRATA_RIGHT_SIZE" in env) - 9 * (env.get("STRATA_STEP_ROWS") == "2")) / chats
                asks_again = text.endswith("the last one?")
                time.sleep(0.4 if long and not asks_again else 0.2 * ("STRATA_CKPT" not in env) if asks_again else 0.15 * ("STRATA_QUEUE" not in env) if text == "Say OK." else 0)
            pp = reads * (1.3 if long and env.get("STRATA_CUDA_QSA_GATHER") else 1)
            self.reply({"choices": [{"message": {"content": "%s %s" % (other, text)}}],
                        "timings": {"predicted_per_second": speed + 10 * (long and value("--kv") == "q4") + 2 * (long and env.get("STRATA_KV_BLOCK_CACHE") == "64"), "predicted_n": body["max_tokens"], "prompt_per_second": pp,
                                    "prompt_n": n, "prompt_ms": 1000 * n / pp}})

    ThreadingHTTPServer(("127.0.0.1", int(value("--addr").split(":")[1])), H).serve_forever()


if sys.argv[1:2] == ["--serve"]:
    serve(sys.argv[2:])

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
    base["TUNE_HEAD_START"] = "0.1"
    for name in ("STRATA_DRAFTBRIDGE", "STRATA_SPECFIT", "STRATA_SNAP_DRAFTS"):
        base.pop(name, None)

    def rusting(*args, **env):
        r = subprocess.run([sys.executable, ROOT + "/scripts/rusting.py", *args], capture_output=True, text=True, env=dict(base, **env))
        return r.returncode, r.stdout + r.stderr

    code, out = rusting("run")
    check("the GTX 16 is taken by itself", code == 0 and "cards=1 order=PCI_BUS_ID" in out, out)
    check("local address, no web page, CUDA", "--addr 127.0.0.1:8080 --no-webui" in out and "--backend cuda --device 0" in out, out)
    check("256K on a 6 GB card: the window in RAM, prompts borrow the experts' room", "--ctx 262144" in out and "--kv q8 --kv-host all --chunk dynamic" in out, out)
    check("6 GB card: the switches of our patches", all(x in out for x in ("STRATA_SAVED_HOST=1", "STRATA_IQ3_FAST=1", "STRATA_ROW_PF=1568", "STRATA_KV_STEPS=1",
          "STRATA_MTP_WINDOW=32768", "STRATA_PF_LEND=1", "STRATA_PF_PARK_MB=0", "STRATA_CHUNK_MAX=2048")) and "QSA_F16" not in out and "TURING_I8" not in out, out)
    code, out = rusting("run", STRATA_CHUNK_MAX="4096")
    check("a switch of your own wins", "STRATA_CHUNK_MAX" not in out and "STRATA_PF_LEND=1" in out, out)
    code, out = rusting("run", "--plain")
    check("--plain: none of them, and the settings that start without (issue #24)", "STRATA_" not in out and "--kv q8 --kv-host all --chunk 512" in out, out)
    code, out = rusting("run", STRATA_SAVED_HOST="0")
    check("STRATA_SAVED_HOST=0 leaves it on the card", "STRATA_SAVED_HOST" not in out, out)
    code, out = rusting("run", "--main", "2")
    check("a larger card keeps it on the card", "STRATA_SAVED_HOST" not in out, out)
    check("a larger card decides by itself", "--ctx 262144" in out and "--kv" not in out and "--chunk" not in out, out)
    code, out = rusting("run", "--ctx", "16384")
    check("a small window too", "--ctx 16384" in out and "--kv" not in out, out)
    check("a small window: only the switches that do not need the window in RAM", "STRATA_IQ3_FAST=1" in out and "STRATA_PF_LEND" not in out and "STRATA_KV_STEPS" not in out, out)
    code, out = rusting("run", "--", "--chunk", "256")
    check("256K: own values win", "--chunk 256" in out and "--chunk dynamic" not in out and "--kv q8" in out, out)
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
    hub = d + "/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/abc/UD-IQ3_XXS"
    os.makedirs(hub)
    for i in (1, 2):
        open(hub + "/Qwen4-35B-A3B-UD-IQ3_XXS-0000%d-of-00002.gguf" % i, "w").close()
    if not os.path.exists(ROOT + "/third_party/bantam/models/unsloth/UD-IQ3_XXS"):
        code, out = rusting("run", "--dry-run", RUSTING_MODEL="", Q4_MODELS="", QUANT_NAME="UD-IQ3_XXS", MODEL_PLACES=d + "/hub")
        check("model files of another program are found (issue #33)", hub + "/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf" in out, out)
    code, out = rusting("calibrate", "--minutes", "5", "--", "--kv", "q4")
    check("calibrate: the engine's own search on the same card and window, no server flags",
          code == 0 and "cards=1 " in out and "args=calibrate --backend cuda --device 0" in out
          and "--ctx 262144 --minutes 5" in out and out.count("--kv q4") == 2 and "--kv q8" not in out and "--kv-host all --chunk-values 512" in out and "--chunk 512" not in out and "--addr" not in out, out)
    code, out = rusting("run", "--fast")
    check("--fast: small KV, one draft, context drafts", "--kv q4 --kv-host all --chunk dynamic --spec-type ngram-mod --mtp 1" in out and "--kv q8" not in out, out)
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
    code, out = rusting("calibrate", "--fast")
    check("calibrate --fast: only the KV", "--kv q4" in out and "--spec-type" not in out and "--mtp" not in out, out)
    code, out = rusting("run", "--kv", "q4", "--chunk", "2048", "--spec", "ngram-mod", "--vram-margin", "256", "--pin", "--set", "STRATA_DRAFTBRIDGE=1")
    check("the engine's options without \"--\"", code == 0 and "--pin --kv q4 --kv-host all --chunk 2048 --spec-type ngram-mod --vram-margin 256" in out
          and "--kv q8" not in out and "drafts=1,," in out, out)
    code, out = rusting("run", "--tail-skip", "6")
    check("--tail-skip arrives", code == 0 and "--tail-skip 6" in out, out)
    code, out = rusting("run", "--kv-host", "none")
    check("--kv-host none leaves the window on the card", "--kv q8 --chunk dynamic" in out and "--kv-host" not in out and "STRATA_PF_LEND" not in out, out)

    # tune and check
    script(d + "/server", 'exec "%s" "%s" --serve "$@"\n' % (sys.executable, os.path.abspath(__file__)))
    fast = {"RUSTING_BIN": d + "/server", "TUNE_PROMPT_LINES": "4", "PYTHONDONTWRITEBYTECODE": "1"}
    tuned = lambda: open(d + "/state/start-tuned.sh").read() if os.path.exists(d + "/state/start-tuned.sh") else ""
    code, out = rusting("check", **fast)
    check("check before tune: says what to run", code != 0 and "rusting tune" in out, out)
    code, out = rusting("tune", "--dry-run", **fast)
    check("tune --dry-run starts nothing", code == 0 and "rusting run" in out and not tuned(), out)
    code, out = rusting("tune", "--dry-run", "--main", "0", "--mtp", "0", **fast)
    check("tune: card 0 and 0 drafts are values, not \"off\"", code == 0 and "--main 0" in out and "--mtp 0" in out, out)
    code, out = rusting("tune", "--plain", "--tokens", "8", **fast)
    line = tuned().splitlines()[-1] if tuned() else ""
    check("tune --plain: from the engine's own way on; experts in the prompt buffer (patches 03 and 10)", code == 0 and all(x in line for x in ("--plain", "--chunk 2048", "STRATA_LEND_PREFILL=1"))
          and all(x in out for x in ("pieces as big as each prompt needs", "prompt buffer between prompts", "buffers on the card grow with the chat")) and "PF_LEND" not in line, line + "\n" + out)
    code, out = rusting("tune", "--tokens", "8", **fast)
    line = tuned().splitlines()[-1] if tuned() else ""
    check("tune keeps what is faster", code == 0 and all(x in line for x in ("--mtp 1", "--bridge", "STRATA_CHUNK_MAX=1024", "STRATA_MOE_PREFETCH=1", "STRATA_CUDA_QSA_GATHER=auto")), line + "\n" + out)
    check("tune tries every switch of the patches", all(x in out for x in ("in a buffer of their own", "outside the pinned CPU threads", "in RAM while others load", "rows not fetched ahead",
          "n-gram table at once", "beside the next token", "experts on the card alone", "64 MB of it on the card", "128 MB of it", "in half floats", "LuckySpec", "CECAR", "--tail-skip")), out)
    users = open(d + "/state/start-tuned-users.sh").read().splitlines()[-1] if os.path.exists(d + "/state/start-tuned-users.sh") else ""
    check("tune: then with several chats at once, without drafts, into a file of its own", all(x in users for x in ("--parallel 4", "STRATA_QUEUE=1", "STRATA_CKPT=1", "STRATA_RIGHT_SIZE=1"))
          and not any(x in users for x in ("--mtp", "--bridge", "STEP_ROWS")) and "a short message waits" in out and "start rusting --users 4" in out, users + "\n" + out)
    check("tune: what is for several chats is not in the file for one", "--parallel" not in line and "STRATA_QUEUE" not in line, line)
    r = subprocess.run(["bash", d + "/state/start-tuned-users.sh", "--dry-run", "--parallel", "3"], capture_output=True, text=True, env=dict(base, **fast))
    check("the file for several users starts, a number of your own wins", r.returncode == 0 and "--parallel 3" in r.stdout and "STRATA_QUEUE=1" in r.stdout, r.stdout + r.stderr)
    check("tune tries the prompts layer by layer, the kernels, the CPU's part of the window", all(x in out for x in ("layer by layer, 8192", "kernels: wider loads", "window in RAM: its CPU part waits", "word by word")), out)
    known = "".join(open(ROOT + "/scripts/" + f).read() for f in ("rusting.py", "rusting_tune.py"))
    # every setting of the engine: tried, set by "run", or in LEFT_OUT with the reason
    sys.path.insert(0, ROOT + "/scripts")
    import rusting_tune  # noqa: E402
    left_out = " ".join(rusting_tune.LEFT_OUT.values()).split()
    source = ROOT + "/third_party/rustingstrata/src"
    if os.path.isdir(source):
        every = {n for p in glob.glob(source + "/**/*.rs", recursive=True) for n in re.findall(r'"STRATA_(\w+)"', open(p).read())}
        odd = sorted(n for n in every if not re.search("STRATA_" + n + r"\b", known) and not any(fnmatch.fnmatch(n, x) for x in left_out))
        check("tune: every setting of the engine is tried or left out for a reason", len(every) > 200 and not odd, str(odd))
        both = sorted(x for x in left_out if "*" not in x and x in every and re.search('"STRATA_' + x + r'"\s*:', open(ROOT + "/scripts/rusting_tune.py").read()))
        check("tune: nothing is tried and left out at once", not both, str(both))
    known += " " + " ".join("STRATA_" + x for x in left_out)
    names = {n for p in glob.glob(ROOT + "/patches/rustingstrata/*.patch") for n in re.findall(r'^\+.*var(?:_os)?\("(STRATA_\w+)"\)', open(p).read(), re.M)}
    known += " STRATA_DRAFTBRIDGE STRATA_SPECFIT"  # --bridge, --specfit
    known += " STRATA_LEND_CHECK STRATA_FORCE_AVX2 STRATA_IQ3_FAST_ALL STRATA_MTP_TRACE"  # for tests
    known += " STRATA_LORA_HOST STRATA_KV_WINDOW STRATA_NO_DP4A STRATA_SCALAR"  # the engine's own, in a line that a patch moves
    left = sorted(n for n in names if not re.search(n + r"\b", known))
    check("run or tune knows every switch that a patch reads", len(names) > 20 and not left, "%s missing of %s" % (left, sorted(names)))
    check("tune keeps ours where they are faster, not where they are slower",
          "STRATA_KV_BLOCK_CACHE=64" in line and not any(x in line for x in ("SWAP_DEFER", "CACHE_DRAFT")), line + "\n" + out)
    check("tune: leaving experts out is only told", "STRATA_COPRUNE" not in line and "changes the answers: your choice" in out, line + "\n" + out)
    check("tune: the int8 tensor cores are not tried on a GTX 16", "tensor cores" not in out, out)
    check("tune leaves out what is slower or slows something else down", not any(x in line for x in ("--chunk", "ADAPT_EVERY", "--specfit", "STRATA_ROW_PF"))
          and "not kept: slower elsewhere" in out, line + "\n" + out)
    check("tune: what changes the answers is told, not taken", "changes the answers a little: your choice" in out and "ROUTE_NEAR" not in line and "--kv q4" not in line, line + "\n" + out)
    check("tune: a try that fails is only a result", "4096 tokens at once" in out and "failed: error: out of video memory" in out, out)
    check("tune: less room kept free is taken back where a long prompt does not fit then", "again, with the usual 512 MB kept free" in out and "--vram-margin" not in line, line + "\n" + out)
    r = subprocess.run(["bash", d + "/state/start-tuned.sh", "--dry-run", "--port", "8300"], capture_output=True, text=True, env=dict(base, **fast))
    check("the script it writes starts these settings, and takes a port", r.returncode == 0 and ":8300" in r.stdout and "STRATA_CHUNK_MAX=1024" in r.stdout, r.stdout + r.stderr)
    check("tune counts its tries, warms up first and names the goal", "[1/" in out and "to fill the file cache" in out and "not counted" in out and "noise   : " in out
          and "goal    : 30 tok/s writing and 300 reading: reached" in out, out)
    state = d + "/state/tune-state.json"
    check("tune: a finished run is not used again", json.load(open(state))["done"] is True and "going on" not in rusting("tune", "--quick", "--tokens", "8", "--fill", "0", **fast)[1], out)
    p = subprocess.Popen([sys.executable, ROOT + "/scripts/rusting.py", "tune", "--tokens", "8"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(base, **fast))
    seen = []
    for text in p.stdout:
        seen.append(text)
        if text.startswith("[4/"):
            p.send_signal(signal.SIGTERM)
            break
    rest = p.communicate(timeout=60)[0]
    left = subprocess.run(["pgrep", "-f", d + "/model.gguf"], capture_output=True, text=True).stdout
    check("tune stopped with kill: ends its engine and says how to go on", p.returncode == 130 and "stopped : " in rest and "rusting tune --tokens 8" in rest and not left, "".join(seen) + rest + left)
    before = sum("error" not in x for x in json.load(open(state))["tries"].values())  # what failed is tried again
    code, again = rusting("tune", "--tokens", "8", **fast)
    check("tune: the same command goes on from there and ends the same way", code == 0 and before >= 4 and "going on: %d results" % before in again and "STRATA_CHUNK_MAX=1024" in tuned()
          and "--bridge" in tuned(), again)
    json.dump(dict(json.load(open(state)), done=False), open(state, "w"))
    code, again = rusting("tune", "--tokens", "8", "--fresh", **fast)
    check("tune --fresh starts over", code == 0 and "going on" not in again, again)
    json.dump(dict(json.load(open(state)), done=False), open(state, "w"))
    code, again = rusting("tune", "--quick", "--tokens", "8", **fast)
    check("tune --quick: other options, so nothing old counts; only the few tries that matter", code == 0 and "going on" not in again and "CPU: " not in again
          and all(x in again for x in ("DraftBridge", "4096 tokens at once", "only the chosen cells")) and again.count("\n[") < 16, again)
    rusting("tune", "--tokens", "8", **fast)
    code, out = rusting("tune", "--prompt", "--tokens", "8", "--goal", "5000", **fast)
    check("tune --prompt: from start-tuned.sh, says where the time goes and that the goal is missed",
          code == 0 and "from    : the settings of start-tuned.sh" in out and "qsa_attn 80 %, gemm_iq3 20 %" in out and "NOT reached" in out, out)
    check("tune --prompt keeps the tuned settings that it did not beat", "--bridge" in tuned() and "STRATA_CHUNK_MAX=1024" in tuned(), tuned() + out)
    code, out = rusting("tune", "--prompt", "--tokens", "8", "--goal", "100", **fast)
    check("tune --prompt stops at the goal", code == 0 and "goal    : reached" in out and "tokens at once" not in out, out)
    before = tuned()
    code, out = rusting("tune", "--prompt", "--main", "0", "--tokens", "8", **fast)
    check("tune --prompt on an RTX 2060: int8 tensor cores are told, not taken", code == 0 and "prompts on int8 tensor cores" in out and "rounds prompts another way: your choice" in out
          and "STRATA_TURING_I8" not in tuned(), out)
    with open(d + "/state/start-tuned.sh", "w") as f:
        f.write(before)
    code, out = rusting("check", **fast)
    check("check: same answers", code == 0 and "same answers" in out and out.count("3 of 3 answers are the same") == 3, out)
    code, out = rusting("check", BREAK="1", **fast)
    check("check: settings that change the answers are an error", code != 0 and "DIFFERENT answers" in out, out)
    code, out = rusting("check", LOOSE="1", **fast)
    check("check: only the drafts change some, as the engine allows", code == 0 and "with drafts some differ" in out, out)
    code, out = rusting("check", UNSTEADY="1", **fast)
    check("check: a PC that does not repeat its answers", code == 0 and "cannot tell" in out, out)
    code, out = rusting("build")
    check("build: locked, inside the source folder", code == 0 and "build --release --locked" in out and "/source" in out, out)
    code, out = rusting("build", FAKE_RUST="1.86.0")
    check("an old Rust is refused", code != 0 and "too old" in out, out)

sys.exit("rusting_check: %d failed" % len(failed) if failed else 0)

#!/usr/bin/env python3
"""scripts/launchers/rusting.py with a stand-in engine, cargo and nvidia-smi: the card, the command and the refusals. No GPU, no model."""
import fnmatch
import glob
import json
import os
import re
import shutil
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
    if "STRATA_CACHE_DRAFT" in env:  # drafts without layers (patch 42) are drafts by the model itself; without those the switch does nothing
        gen += float(env.get("TEST_SKIP_GAIN", 0)) * {"20-35": 1, "12-35": 0.5, "28-35": 1.25}.get(env.get("STRATA_DRAFT_SKIP"), 0)
    gen -= 2 * (env.get("STRATA_PF_LEND") == "0" and chunk != "512")  # a bigger buffer of the prompts' own takes room from the experts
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

    before = []  # the prompts of this server: the real one keeps a prompt in pieces of about 4096 tokens and starts from the longest that fits
    shelf = env.get("STRATA_SHELF")  # patch 37: what was read is there again after a restart
    if shelf:
        os.makedirs(shelf, exist_ok=True)
        before += [open(f).read() for f in sorted(glob.glob(shelf + "/*.txt"))]

    def reused(text):
        same = max((len(os.path.commonprefix([text, x])) // 4 for x in before), default=0)
        before.append(text)
        return same // 4096 * 4096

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
            text = "\n".join(m["content"] for m in body["messages"])
            if env.get("TUNE_VMSTAT", "").endswith("/vmstat"):  # the PC waits for the SSD: less with the window in 4 bits
                with open(env["TUNE_VMSTAT"]) as f:
                    waits = int(f.read().split()[1])
                with open(env["TUNE_VMSTAT"], "w") as f:
                    f.write("pgmajfault %d\n" % (waits + (300 if value("--kv") == "q4" else 3000)))
            n, had = len(text) // 4, reused(text)
            if shelf:
                with open("%s/%d.txt" % (shelf, len(before)), "w") as f:
                    f.write(text)
            if "STRATA_PF_PROF" in env and n > 5000:  # the engine's line for a piece of a prompt, part by part
                print("pf_prof part L0 pos 0 t 2048 total 100.0 in 1.0 pre 1.0 delta 8.0 attn_proj 4.0 qsa_idx 1.0 qsa_sel 2.0 (score 1.0) attn 8.0 post 1.0 moe 2.0 tail 1.0 out 1.0 "
                      "moe_setup 4.0 moe_shared 5.0 moe_gate 20.0 moe_up 20.0 moe_down 10.0 moe_copy 9.0 moe_shared_down 2.0 | wait_prev 0.0 wait_next 0.0 gap 2.0 setup 1.0 embed 1.0", flush=True)
            if n > 15000 and value("--vram-margin") == "256":  # the experts took the room that a long prompt needs
                os._exit(1)
            long = n > 5000
            speed = gen
            if chats > 1:  # 2 / 4 / 8 chats write 40 / 52 / 48 tok/s together
                speed = ({2: 40, 4: 52}.get(chats, 48) + 5 * ("STRATA_RIGHT_SIZE" in env) - 9 * (env.get("STRATA_STEP_ROWS") == "2")) / chats
                speed *= 1.3 if drafts and env.get("STRATA_PARALLEL_DRAFTS") == "1" and not text.startswith("Chat ") else 1  # a chat that writes alone (patch 33)
                asks_again = text.endswith("the last one?")
                time.sleep(0.4 if long and not asks_again else 0.2 * ("STRATA_CKPT" not in env) if asks_again else 0.15 * ("STRATA_QUEUE" not in env) if text == "Say OK." else 0)
            pp = reads * (1.3 if long and env.get("STRATA_CUDA_QSA_GATHER", "0") != "0" else 1)
            self.reply({"choices": [{"message": {"content": "%s %s" % (other, text[:1000])}}],
                        "timings": {"predicted_per_second": speed + 10 * (long and value("--kv") == "q4") + 2 * (long and env.get("STRATA_KV_BLOCK_CACHE") == "85"), "predicted_n": body["max_tokens"], "prompt_per_second": pp,
                                    "prompt_n": n - had, "cache_n": had, "prompt_ms": 1000 * (n - had) / pp}})

    ThreadingHTTPServer(("127.0.0.1", int(value("--addr").split(":")[1])), H).serve_forever()


if sys.argv[1:2] == ["--serve"]:
    serve(sys.argv[2:])

with tempfile.TemporaryDirectory() as d:
    script(d + "/nvidia-smi", "echo '0, NVIDIA GeForce RTX 2060, 6144'\necho '1, NVIDIA GeForce GTX 1660 SUPER, 6144'\necho '2, NVIDIA GeForce RTX 3060, 12288'\necho '3, NVIDIA GeForce RTX 4090, 24564'\n")
    script(d + "/engine", 'echo "cards=$CUDA_VISIBLE_DEVICES order=$CUDA_DEVICE_ORDER"\necho "args=$*"\n'
           'echo "drafts=$STRATA_DRAFTBRIDGE,$STRATA_SPECFIT,$STRATA_SNAP_DRAFTS"\n')
    script(d + "/cargo", 'echo "cargo $* in $PWD"\n')
    script(d + "/rustc", "echo 'rustc ${FAKE_RUST:-1.95.0} (x)'\n".replace("'", '"'))
    open(d + "/model.gguf", "w").close()
    base = dict(os.environ, PATH=d + ":" + os.environ["PATH"], RUSTING_DIR=d + "/state", RUSTING_BIN=d + "/engine", TUNE_VMSTAT=d + "/no-vmstat",
                RUSTING_MODEL=d + "/model.gguf", CUDA_PATH="", RUSTING_SRC=d + "/source")
    os.mkdir(d + "/source")
    for name in ("Q4_HOST", "Q4_MODELS", "QUANT_NAME"):  # settings of this PC, as its start-tuned.sh exports them
        base.pop(name, None)
    base["TUNE_HEAD_START"] = "0.1"
    with open(d + "/jepa.py", "w") as f:  # in place of hours of training
        f.write("import sys\nprint('JEPA', *sys.argv[1:])\nopen(sys.argv[-1], 'w').write('{}')\n")
    base["TUNE_JEPA"] = "%s %s/jepa.py" % (sys.executable, d)
    with open(d + "/report.py", "w") as f:  # in place of benchmarks/fieldtest.py
        f.write("import json, sys\ntold = json.load(open(sys.argv[2]))\nprint('REPORT', *sys.argv[1:2], *sys.argv[3:], '|', sum(x.startswith(('best ', 'patches ')) for x in told['output']))\n")
    base["TUNE_REPORT"] = "%s %s/report.py" % (sys.executable, d)
    base["TUNE_MATH"] = "0"  # that step has its own check: math_check.py
    base["TUNE_SHELF_WAIT"] = "0"
    base["RUSTING_RAM_GIB"] = "31"
    for name in ("STRATA_DRAFTBRIDGE", "STRATA_SPECFIT", "STRATA_SNAP_DRAFTS"):
        base.pop(name, None)

    def rusting(*args, **env):
        r = subprocess.run([sys.executable, ROOT + "/scripts/launchers/rusting.py", *args], capture_output=True, text=True, env=dict(base, **env))
        return r.returncode, r.stdout + r.stderr

    code, out = rusting("run")
    check("the GTX 16 is taken by itself", code == 0 and "cards=1 order=PCI_BUS_ID" in out, out)
    check("local address, no web page, CUDA", "--addr 127.0.0.1:8080 --no-webui" in out and "--backend cuda --device 0" in out, out)
    check("256K on a 6 GB card: the window in RAM, prompts borrow the experts' room", "--ctx 262144" in out and "--kv q8 --kv-host all --chunk dynamic" in out, out)
    check("6 GB card: the switches of our patches", all(x in out for x in ("STRATA_SAVED_HOST=1", "STRATA_IQ3_FAST=1", "STRATA_ROW_PF=1568", "STRATA_HC_FUSE=1", "STRATA_KEEP_TURNS=1", "STRATA_KV_STEPS=1",
          "STRATA_MTP_WINDOW=32768", "STRATA_PF_LEND=1", "STRATA_PF_PARK_MB=0", "STRATA_CHUNK_MAX=2048")) and not any(x in out for x in ("QSA_F16", "TURING_I8", "QSA_TC", "QSA_PAR", "PARALLEL_DRAFTS")), out)
    check("6 GB card: one draft; with much RAM 8 GB for chats put aside", "--mtp 1" in out and "--cache-ram 8192" in out, out)
    check("earlier replies keep the model's own tokens", "STRATA_KEEP_THINKING=1" in out, out)
    # nothing idles: the CPU helps to read, and a second free card joins
    check("6 GB card: the CPU computes a part of a prompt's experts, and the start says that answers can differ", out.count("--prefill-cpu") == 2 and "--no-prefill-cpu" in out and "differ" in out, out)
    check("a program that hangs up leaves the queue", "STRATA_DROP_GONE=1" in out, out)
    check("the server's statistics also tell what the CPU really computed, for \"rusting load\" (patch 41)", "STRATA_CPU_STATS=1" in out, out)
    check("replies that go in circles are counted, nothing is done about them", "STRATA_LOOP_GUARD=log" in out and "COUNT_TERM" not in out, out)
    code, out = rusting("run", "--loop-guard", "redraw", "--count-term", "1")
    check("--loop-guard, --count-term", "STRATA_LOOP_GUARD=redraw" in out and "STRATA_COUNT_TERM=1" in out, out)
    check("--loop-guard off, and not with --plain", not any("LOOP_GUARD" in rusting("run", *x)[1] for x in (("--loop-guard", "off"), ("--plain",))))
    trim = lambda *x, **env: re.findall("STRATA_TRIM_LOOPS=(.)", rusting("run", *x, **env)[1])
    check("thinking that looped is left out with Qwen4; --trim-loops off shows it", [trim(), trim("--trim-loops", "off"), trim("--loop-guard", "off"), trim("--plain")] == [["1"], ["0"], [], []])
    check("... --trim-loops said by name wins over --plain, --loop-guard off and the variable", [trim("--trim-loops", "on", "--plain"), trim("--trim-loops", "on", "--loop-guard", "off"),
          trim("--trim-loops", "off", STRATA_TRIM_LOOPS="1")] == [["1"], ["1"], ["0"]])
    code, out = rusting("run", "--set", "STRATA_DROP_GONE=0")
    check("... unless you do not want that", "STRATA_DROP_GONE=0" in out and "STRATA_DROP_GONE=1" not in out, out)
    plain = rusting("run", "--plain")[1] + rusting("run", "--dry-run", "--muse", MUSE_MODEL=d + "/model.gguf")[1]
    check("the CPU's clock: not with --plain, and not for Muse, whose part of the engine keeps no such clock", "STRATA_CPU_STATS" not in plain and "--alias muse" in plain, plain)
    for name, more, env in (("--no-prefill-cpu", ("--no-prefill-cpu",), {}), ("--plain", ("--plain",), {}), ("24 GB", ("--main", "3"), {}), ("--rpc", ("--rpc", "192.168.1.9:7000"), {}),
                            ("--boards", ("--boards", "1"), {"RUSTING_BOARDS_LIB": d + "/model.gguf"}), ("--muse", ("--muse",), {"MUSE_MODEL": d + "/model.gguf"})):
        code, out = rusting("run", "--dry-run", *more, **env)
        check("the CPU's help on prompts: not with %s" % name, code == 0 and " --prefill-cpu" not in out.split("command :")[1], out)
    code, out = rusting("run", "--dry-run", "--main", "2", "--prefill-cpu")
    check("--prefill-cpu asked for: given once, and nothing is said", out.split("command :")[1].count("--prefill-cpu") == 1 and "differ" not in out, out)
    code, out = rusting("run", "--dry-run", "--main", "2", "--parallel", "4")
    check("the CPU's help on 12 GB and with several chats too", " --prefill-cpu" in out.split("command :")[1], out)
    code, out = rusting("run")
    check("cards that do not say what they hold stay alone", "cards=1 " in out and "joined" not in out, out)
    os.mkdir(d + "/free")
    script(d + "/free/nvidia-smi", 'case "$*" in *index,memory.used*) printf "0, ${USED0:-300}\\n1, 20\\n2, ${USED2:-5000}\\n3, 10\\n";; *) exec "%s/nvidia-smi" "$@";; esac\n' % d)
    free = {"PATH": d + "/free:" + base["PATH"]}
    code, out = rusting("run", **free)
    check("a free second card joins: the GTX 16 first, not the card of a game, not the 24 GB one", code == 0 and "cards=1,0 " in out and "--device 0,1" in out and "joined by itself" in out, out)
    check("... with the settings of the smaller card", "--kv-host all" in out and "STRATA_CHUNK_MAX=2048" in out, out)
    code, out = rusting("run", **dict(free, USED2="12"))
    check("... every free one below 24 GB", "cards=1,0,2 " in out and "--device 0,1,2" in out, out)
    code, out = rusting("run", **dict(free, USED0="1500"))
    check("... a card that a program uses is left alone", "cards=1 " in out and "joined" not in out, out)
    for name, more, env in (("--main", ("--main", "1"), {}), ("--plain", ("--plain",), {}), ("several chats", ("--parallel", "2"), {}), ("--boards", ("--boards", "1"), {"RUSTING_BOARDS_LIB": d + "/model.gguf"}),
                            ("--loops", ("--loops", "2"), {}), ("--rpc", ("--rpc", "192.168.1.9:7000"), {}), ("the pool", (), {"RUSTING_INSTANCE": "qwen"}), ("drafts by the experts", ("--set", "STRATA_CACHE_DRAFT=2"), {})):
        code, out = rusting("run", "--dry-run", *more, **dict(free, **env))
        check("... not with %s" % name, code == 0 and "cards=" not in out and "card    : 1 " in out and "joined" not in out, out)
    code, out = rusting("run", "--cards", "0,2", **free)
    check("... --cards wins", "cards=0,2 " in out and "joined" not in out, out)
    code, out = rusting("run", "--keep-thinking")
    check("--keep-thinking: also the thinking that a program leaves out", "STRATA_KEEP_THINKING=2" in out, out)
    check("no longer chats than the window unless asked", "STRATA_ENDLESS" not in out, out)
    code, out = rusting("run", "--endless", **free)
    check("--endless: a chat may outgrow the window, and the draft layer counts its own rows", code == 0 and "STRATA_ENDLESS=1" in out and "STRATA_MTP_WINDOW=" in out, out)
    code, out = rusting("run", "--endless", "--rpc", "127.0.0.1:50060")
    check("... also with layers on another PC", code == 0 and "STRATA_ENDLESS=1" in out and "STRATA_MTP_WINDOW=" in out, out)
    code, out = rusting("run", "--chat-modes", "normal", **free)
    check("--chat-modes: requests name their mode; the model is loaded as for long chats, without making every chat one", code == 0 and "STRATA_CHAT_MODES=normal" in out
          and "STRATA_MTP_WINDOW=" in out and "STRATA_ENDLESS" not in out and "patch 77" in out, out)
    code, out = rusting("run", "--chat-modes", "normal", "--dflash", **free)
    check("... not with --dflash", code != 0 and "--chat-modes is for Qwen4" in out, out)
    script(d + "/old-engine", 'echo "got=$STRATA_SHELF"\n')
    script(d + "/new-engine", '# STRATA_SHELF_ONLY_DAILY\necho "got=$STRATA_SHELF"\n')
    os.makedirs(d + "/state/shelf")
    with open(d + "/state/shelf/kept", "w") as f:
        f.truncate(20 << 30)  # takes no room, and counts as kept: then there is a shelf on a full disk too
    daily = lambda engine: rusting("run", "--chat-modes", "normal", "--shelf", "8", STRATA_SHELF_ONLY_DAILY="1", RUSTING_BIN=d + "/" + engine, **free)[1]
    out = daily("old-engine")
    check("the shelf of \"daily\" agents: none with an engine from before patch 77, which would write every chat there", "older than patch 77" in out and "got=\n" in out, out)
    out = daily("new-engine")
    check("... with one that knows the switch there is one", "older than patch 77" not in out and "got=%s/state/shelf" % d in out, out)
    shutil.rmtree(d + "/state/shelf")
    code, out = rusting("run", "--keep-thinking")
    # a chat that loses its thinking is read again while nobody waits (patch 44)
    check("... a chat whose thinking is left out is read ahead; the thinking stays unless asked", "STRATA_READ_AHEAD=1" in out and "--preserve-thinking" not in out, out)
    code, out = rusting("run", "--drop-thinking")
    check("--drop-thinking: earlier thinking leaves the window, and the chat is read ahead", code == 0 and "--preserve-thinking false" in out and "STRATA_READ_AHEAD=1" in out, out)
    code, out = rusting("run", "--keep-thinking", "--drop-thinking")
    check("... not both", code != 0 and "--drop-thinking" in out, out)
    code, out = rusting("run", "--set", "STRATA_READ_AHEAD=0")
    check("... unless you do not want that", "STRATA_READ_AHEAD=0" in out and "STRATA_READ_AHEAD=1" not in out, out)
    check("chats are not kept on the SSD unless asked", "STRATA_SHELF" not in out and "shelf" not in out, out)
    for name, more, env in (("--shelf", ("--shelf", "1.5"), {}), ("RUSTING_SHELF", (), {"RUSTING_SHELF": "1.5"})):
        code, out = rusting("run", *more, **env)
        check(name + ": chats stay on the SSD, with the tokens of their replies", "STRATA_SHELF=%s/state/shelf STRATA_SHELF_GB=1.5" % d in out and "STRATA_KEEP_THINKING=1" in out and "unencrypted" in out, out)
    code, out = rusting("run", "--shelf", "0", RUSTING_SHELF="5")
    check("--shelf 0: not this time", "STRATA_SHELF" not in out, out)
    code, out = rusting("run", "--shelf", "1000000")
    size = re.search(r"STRATA_SHELF_GB=([\d.]+)", out)
    check("never the whole disk", size and float(size[1]) <= shutil.disk_usage(d).free / 2**30 - 9 or "too full" in out, out)
    code, out = rusting("run", "--shelf", "2", "--rpc", "192.168.1.9:7000")
    check("not over the network", code != 0 and "--shelf do not work with --rpc" in out, out)
    code, out = rusting("run", "--rpc", "192.168.1.9:7000", RUSTING_SHELF="2")
    check("... and the variable is passed over there", code == 0 and "STRATA_SHELF" not in out, out)
    code, out = rusting("run", "--", "--prompt-cache", "/tmp/x")
    check("not with a cache on the disk, which outlives the tokens", "KEEP_THINKING" not in out, out)
    code, out = rusting("run", RUSTING_RAM_GIB="15.5")
    check("16 GB of RAM: the window in 4 bits; a model that takes none of it leaves 8 GB for chats put aside", "--kv q4 --kv-host all" in out and "--cache-ram 8192" in out, out)
    code, out = rusting("run", "--smooth", RUSTING_RAM_GIB="15.5")
    check("--smooth: chats on the SSD, less RAM for those put aside, and they leave the RAM after ten minutes", code == 0 and "shelf   :" in out and "endless :" in out
          and "--cache-ram 512" in out and "STRATA_REST=600" in out and "STRATA_ENDLESS=1" in out, out)
    code, out = rusting("run", "--smooth", "--shelf", "0", "--set", "STRATA_WARM=0")
    check("... --shelf 0: they stay in the RAM", code == 0 and "STRATA_REST" not in out and "STRATA_WARM=0" in out and "STRATA_WARM=1" not in out, out)
    code, out = rusting("run", "--smooth", "--plain")
    check("... not with --plain", code != 0 and "--smooth is for" in out, out)
    code, out = rusting("run", "--parallel", "2")
    check("several chats: a short message goes between two pieces of a long prompt (patches 19 and 50)", "STRATA_QUEUE=1" in out, out)
    code, out = rusting("run", "--kv", "q8", RUSTING_RAM_GIB="15.5")
    check("16 GB of RAM: --kv q8 wins", "--kv q8" in out and "--kv q4" not in out, out)
    code, out = rusting("run", "--main", "0")
    check("RTX 2060: pieces of 4096 tokens, GTX 1660: 2048", "STRATA_CHUNK_MAX=4096" in out, out)
    code, out = rusting("run", STRATA_CHUNK_MAX="4096")
    check("a switch of your own wins", "STRATA_CHUNK_MAX" not in out and "STRATA_PF_LEND=1" in out, out)
    code, out = rusting("run", "--plain")
    check("--plain: none of them, and the settings that start without (issue #24)", "STRATA_" not in out and "--kv q8 --kv-host all --chunk 512" in out, out)
    code, out = rusting("run", STRATA_SAVED_HOST="0")
    check("STRATA_SAVED_HOST=0 leaves it on the card", "STRATA_SAVED_HOST" not in out, out)
    code, out = rusting("run", "--main", "2")
    check("RTX 3060: the window on the card in 8 bits, one draft", "--ctx 262144" in out and "--kv q8 --chunk dynamic --mtp 1" in out and "--kv-host" not in out, out)
    check("RTX 3060: our switches, and only the picked cells far into a prompt", all(x in out for x in ("STRATA_SAVED_HOST=1", "STRATA_PF_LEND=1", "STRATA_CHUNK_MAX=4096", "STRATA_CUDA_QSA_GATHER=65536"))
          and "STRATA_KV_STEPS" not in out, out)
    code, out = rusting("run", "--main", "2", "--plain")
    check("RTX 3060 --plain: the engine decides", not any(x in out for x in ("--kv", "--chunk", "--mtp", "STRATA_")), out)
    code, out = rusting("run", "--main", "2", "--kv-host", "all")
    check("RTX 3060 with the window in RAM: the switches for that", "--kv q8 --chunk dynamic" in out and "--kv-host all" in out and "STRATA_KV_STEPS=1" in out and "QSA_GATHER" not in out, out)
    code, out = rusting("run", "--main", "2", "--parallel", "4", "--ctx", "65536")
    check("RTX 3060, four chats of 64K: together a long window, drafts while one of them writes", "--kv q8 --chunk dynamic --mtp 1" in out and "STRATA_PARALLEL_DRAFTS=1" in out, out)
    code, out = rusting("run", "--main", "2", "--parallel", "4", RUSTING_RAM_GIB="31")
    check("... four of 256K do not fit beside the experts: their windows go to the RAM, and the start says so", "--kv q8 --kv-host all --chunk dynamic --mtp 1" in out and "STRATA_KV_STEPS=1" in out and "STRATA_PARALLEL_DRAFTS=1" in out
          and "chats   : 4 at once, their windows in RAM: on the card there is room for 1 of them" in out, out)
    code, out = rusting("run", "--main", "2", "--parallel", "2", "--kv-host", "none")
    check("... --kv-host none keeps them there, and the start says how many that leaves", "--kv-host" not in out.split("command :")[1] and "this card has room for 1 at once with 262144 tokens each" in out, out)
    code, out = rusting("run", "--main", "1", "--parallel", "6")
    check("6 GB: the start says that three of six are answered at once", "this card has room for 3 at once" in out, out)
    code, out = rusting("run", "--main", "2", "--parallel", "4", "--mtp", "0")
    check("... not with --mtp 0", "--mtp 0" in out and "PARALLEL_DRAFTS" not in out, out)
    code, out = rusting("run", "--parallel", "4")
    check("6 GB, four chats: their experts need the room of the draft layer", "--parallel 4" in out and "--mtp" not in out and "PARALLEL_DRAFTS" not in out, out)
    code, out = rusting("run", "--parallel", "4", "--mtp", "1", "--ctx", "8192")
    check("... --mtp 1 turns them on", "--mtp 1" in out and "STRATA_PARALLEL_DRAFTS=1" in out and "STRATA_MTP_WINDOW=32768" in out, out)
    code, out = rusting("run", "--parallel", "4", "--mtp", "1", "--plain")
    check("... not with --plain", "STRATA_" not in out, out)
    code, out = rusting("run", "--main", "3")
    check("24 GB: the engine decides, only what every card gets is set", not any(x in out for x in ("--kv", "--chunk", "--mtp"))
          and [out.count("STRATA_" + x) for x in ("", "KEEP_THINKING=1", "DROP_GONE=1", "CPU_STATS=1", "LOOP_GUARD=log", "READ_AHEAD=1", "WARM=1", "TRIM_LOOPS=1", "EXPERT_MAP=1")] == [8, 1, 1, 1, 1, 1, 1, 1, 1], out)
    code, out = rusting("run", "--ctx", "16384")
    check("a small window too", "--ctx 16384" in out and "--kv" not in out, out)
    check("a small window: only the switches that do not need the window in RAM", "STRATA_IQ3_FAST=1" in out and "STRATA_PF_LEND" not in out and "STRATA_KV_STEPS" not in out, out)
    code, out = rusting("run", "--", "--chunk", "256")
    check("256K: own values win", "--chunk 256" in out and "--chunk dynamic" not in out and "--kv q8" in out, out)
    code, out = rusting("run", Q4_HOST="0.0.0.0")
    check("Q4_HOST opens it to the network", "--addr 0.0.0.0:8080" in out, out)
    fib = d + "/fib"
    with open(fib, "w") as f:
        f.write("        |-- 127.0.0.1\n           /32 host LOCAL\n        |-- 192.168.1.20\n           /32 host LOCAL\n        |-- 192.168.1.255\n           /32 link BROADCAST\n")
    code, out = rusting("run", Q4_HOST="0.0.0.0", RUSTING_FIB=fib, STRATA_ALLOWED_HOSTS="pc2,10.0.0.9")
    allowed = re.search(r"STRATA_ALLOWED_HOSTS=(\S+)", out)
    allowed = allowed[1].strip("'").split(",") if allowed else []
    check("... and the engine knows this PC's address and the names given (#46)", {"192.168.1.20", "pc2", "10.0.0.9"} <= set(allowed)
          and not {"127.0.0.1", "192.168.1.255"} & set(allowed) and "http://192.168.1.20:8080/v1" in out, out)
    code, out = rusting("run", "--", "--allowed-hosts", "pc2", Q4_HOST="0.0.0.0")
    check("... own --allowed-hosts win", "STRATA_ALLOWED_HOSTS" not in out and "--allowed-hosts pc2" in out, out)
    code, out = rusting("run")
    check("... a server for this PC alone needs none", "STRATA_ALLOWED_HOSTS" not in out and "network" not in out, out)
    code, out = rusting("run", "--mtp", "0")
    check("--mtp 0 turns the draft off", "--mtp 0" in out and "--mtp 1" not in out, out)
    code, out = rusting("run", "--set", "STRATA_CACHE_DRAFT=2")
    check("drafts by the experts on the card alone (patch 08): no draft head", "--mtp" not in out, out)
    code, out = rusting("run", "--draft-skip", "20-35")
    check("--draft-skip: drafts by the model itself without those layers (patch 42), no draft head",
          code == 0 and "STRATA_DRAFT_SKIP=20-35" in out and "STRATA_CACHE_DRAFT=2" in out and "--mtp" not in out, out)
    code, out = rusting("run", "--draft-skip", "20-35", "--set", "STRATA_CACHE_DRAFT=4")
    check("--draft-skip: your number of drafts stays", code == 0 and "STRATA_CACHE_DRAFT=4" in out and "STRATA_CACHE_DRAFT=2" not in out, out)
    for wrong in (("--draft-skip", "0-5"), ("--draft-skip", "9-8"), ("--draft-skip", "20"), ("--draft-skip", "20-35", "--mtp", "1"), ("--draft-skip", "20-35", "--parallel", "2"),
                  ("--draft-skip", "20-35", "--draft-min-p", "0.5")):
        code, out = rusting("run", *wrong)
        check("--draft-skip: %s is refused" % " ".join(wrong[1:]), code != 0 and "--draft-skip is A-B" in out, out)
    code, out = rusting("run", "--main", "0", "--port", "8200", "--ctx", "4096", "--mtp", "1", "--parallel", "2", "--", "--kv", "q8")
    check("options and engine options arrive",
          code == 0 and "cards=0 " in out and "--ctx 4096" in out and ":8200" in out and "--mtp 1 --parallel 2 --prefill-cpu --kv q8" in out, out)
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
    check("--specfit: on, four drafts, without the engine's rule for their number", "--mtp 4" in out and "--spec-type" not in out and "drafts=,1," in out and "STRATA_MTP_ADAPT=0" in out, out)
    code, out = rusting("run", "--fast", "--bridge", "--specfit", "--mtp", "2")
    check("all three, own --mtp wins",
          "--mtp 2" in out and "--mtp 1" not in out and "--mtp 4" not in out and "drafts=1,1,8" in out, out)
    code, out = rusting("run")
    check("no switches unless asked", "drafts=,,\n" in out, out)
    abl = "/m/GSQ-RCO-IQ3_XXS-abliterated/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf"
    code, out = rusting("run", "--dry-run", "--model", "abliterated", Q4_MODELS="/m")
    check("--model abliterated: SC117's file by its name; it wins over RUSTING_MODEL", code == 0 and "--model " + abl in out, out)
    code, out = rusting("run", "--model", "abliterated", Q4_MODELS="/m")
    check("... a file that is not there names its download", code != 0 and "no model at " + abl in out and "bin/bun-engine download abliterated" in out, out)
    code, out = rusting("run", "--dry-run", "--model", "UD-IQ2_S", Q4_MODELS="/m")
    check("--model UD-IQ2_S: a quant of Unsloth, as QUANT_NAME names it", code == 0 and "--model /m/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf" in out, out)
    code, out = rusting("model", "abliterated", Q4_MODELS="/m")
    check("model NAME: the file that \"run --model NAME\" would load, for the other PC of a cluster", code == 0 and out.strip() == abl, out)
    code, out = rusting("run", "--deepseek", "--model", "abliterated", "--dry-run")
    check("--model is Qwen4's", code != 0 and "not with --deepseek, --muse or --other" in out, out)
    code, out = rusting("tune", "--dry-run", "--model", "abliterated", Q4_MODELS="/m")
    check("tune --model: every try runs that file", code == 0 and "rusting run --model abliterated" in out, out)
    code, out = rusting("run", "--bridge", "--mtp", "0")
    check("--bridge without the draft head is refused", code != 0 and "need the draft head" in out, out)
    code, out = rusting("run", "--specfit", "--parallel", "2")
    check("--specfit with more requests at once is refused", code != 0 and "need the draft head" in out, out)
    code, out = rusting("run", "--fast", "--mtp", "2", "--", "--kv=q8")
    check("--fast: own values win", "--mtp 2" in out and "--mtp 1" not in out and "--kv q4" not in out and "--kv=q8" in out, out)
    code, out = rusting("calibrate", "--fast")
    check("calibrate --fast: only the KV", "--kv q4" in out and "--spec-type" not in out and "--mtp" not in out, out)
    code, out = rusting("run", "--kv", "q4", "--chunk", "2048", "--spec", "ngram-mod", "--vram-margin", "256", "--pin", "--set", "STRATA_DRAFTBRIDGE=1")
    check("the engine's options without \"--\"", code == 0 and "--pin --prefill-cpu --kv q4 --kv-host all --chunk 2048 --mtp 1 --spec-type ngram-mod --vram-margin 256" in out
          and "--kv q8" not in out and "drafts=1,," in out, out)
    code, out = rusting("run", "--tail-skip", "6")
    check("--tail-skip arrives", code == 0 and "--tail-skip 6" in out, out)
    code, out = rusting("run", "--build", "any", "--dry-run")
    check("--build any without that build: the usual one runs, and it says how to make the other", code == 0 and "command : %s/engine serve" % d in out
          and "build   : there is no build for every CPU yet, so the usual one runs: bin/bun-engine rusting build --any-cpu" in out, out)
    code, out = rusting("build", "--any-cpu")
    made = d + "/state/target-any/release/rustingstrata.made-of"
    check("build --any-cpu: for x86-64-v3, into a folder of its own, and no other PC is asked", code == 0 and "--target-dir %s/state/target-any" % d in out and os.path.exists(made)
          and "\"rusting tune\" compares it" in out, out)
    os.remove(made)
    big = d + "/big.gguf"
    with open(big, "w") as f:
        f.truncate(17200000000)  # as large as UD-IQ3_XXS, and no byte on the disk
    code, out = rusting("run", RUSTING_RAM_GIB="15.5", RUSTING_MODEL=big)
    check("16 GB of RAM and the 17 GB file: less RAM for chats put aside, said in a line", "--cache-ram 1024" in out and "ram     : chats put aside get 1024 instead of 2048 MB" in out, out)
    code, out = rusting("run", "--ctx", "65536", RUSTING_RAM_GIB="15.5", RUSTING_MODEL=big)
    check("... more of it with a smaller window, because a full one needs less", "--cache-ram 1792" in out, out)
    root, own = d + "/cgroup", d + "/own-cgroup"
    os.makedirs(root + "/box/job")
    for name, text in (("box/memory.max", str(8 * 2**30)), ("box/memory.current", str(5 * 2**30)), ("box/memory.stat", "anon 1\nactive_file %d\ninactive_file %d\n" % (2**30, 2**30)), ("box/job/memory.max", "max")):
        with open(root + "/" + name, "w") as f:
            f.write(text)
    with open(own, "w") as f:
        f.write("0::/box/job\n")
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import script_folders; import ram; print(ram.group(*sys.argv[2:]), ram.group(sys.argv[2], '/nowhere'))", ROOT + "/scripts", root, own], capture_output=True, text=True)
    check("a container's limit on RAM counts, its file cache does not", r.stdout.strip() == "(8.0, 3.0) None", r.stdout + r.stderr)
    check("6 GB card: the SSD asked early, side requests leave the RAM first (patch 49)", "STRATA_SSD_ASK=1" in out and "STRATA_KEEP_LONG=2048" in out and "STRATA_RAM_SET" not in out, out)
    code, out = rusting("run", RUSTING_RAM_GIB="13", RUSTING_MODEL=big)
    check("... the model does not fit the RAM: said, with what helps", "--cache-ram 256" in out and "more than this PC has free" in out and "download UD-IQ2_S" in out, out)
    code, out = rusting("run", "--", "--cache-ram", "3000", RUSTING_RAM_GIB="13", RUSTING_MODEL=big)
    check("... your own --cache-ram wins", "--cache-ram 256" not in out and "--cache-ram 3000" in out and "chats put aside get" not in out, out)
    code, out = rusting("run", RUSTING_RAM_GIB="31", RUSTING_MODEL=big)
    check("... with 32 GB no warning, and 8 GB for chats put aside", "ram     :" not in out and "--cache-ram 8192" in out, out)
    code, out = rusting("run", "--kv-host", "none")
    check("--kv-host none leaves the window on the card", "--kv q8 --chunk dynamic" in out and "--kv-host" not in out and "STRATA_PF_LEND" not in out, out)

    # agents that go in circles
    said = lambda *x, **env: (re.findall(r"STRATA_LOOP_GUARD=(\S+)", rusting("run", *x, **env)[1]) or [None])[0]
    check("agents in circles: the same switch, words with commas", [said("--loop-guard", x) for x in ("note", "act,end", "log,rounds=5,similar=0.9")] == ["note", "act,end", "log,rounds=5,similar=0.9"])
    check("... a wrong word, and the old switch, end the start and say what to write", all(code and "rounds=N" in out for code, out in (
        rusting("run", "--loop-guard", "acts"), rusting("run", "--loop-guard", "log,rounds=1"), rusting("run", "--cycles", "note"), rusting("run", "--set", "STRATA_CYCLES=2,5"))))
    check("... --plain: nobody looks, unless you ask", said("--plain") is None and said("--plain", "--loop-guard", "note") == "note")

    # DFlash2
    draft = d + "/dflash-test.gguf"
    code, out = rusting("run", "--dflash", DFLASH_MODEL=draft)
    check("--dflash without its file: names the download", code != 0 and "download dflash2" in out, out)
    open(draft, "w").close()
    code, out = rusting("run", "--dflash", DFLASH_MODEL=draft)
    check("--dflash: the draft model in place of the MTP layer, and only the window it looks back at",
          "--draft-model " + draft in out and "--mtp 7" in out and "--mtp 1" not in out and "STRATA_DFLASH_GATE=1" in out and "STRATA_DFLASH_WINDOW=2048" in out, out)
    check("... --mtp 3: at most three", "--mtp 3" in rusting("run", "--dflash", draft, "--mtp", "3")[1])
    check("... not with other drafts, several chats or a second PC", all(rusting("run", "--dflash", draft, *x)[0] != 0 for x in (["--bridge"], ["--specfit"], ["--draft-min-p", "0.5"], ["--parallel", "2"], ["--mtp", "0"])))
    check("... without the option nothing of it", "DFLASH" not in rusting("run", DFLASH_MODEL=draft)[1] and "--draft-model" not in rusting("run", DFLASH_MODEL=draft)[1])

    # Flash-Next (#123): by its name as --other, beside DeepSeek
    for quant, name in (("IQ2_XS", "flash-next-iq2xs"), ("IQ3_XXS", "flash-next-iq3xxs")):
        code, out = rusting("run", "--other", name, "--dry-run", FLASH_NEXT_DIR=d + "/fn")
        check("--other %s: its first part, none of Qwen4's switches" % name, code == 0 and "--model %s/fn/Qwen3.8-Flash-Next-GSQ-RCO-%s-00001-of-00002.gguf " % (d, quant) in out
              and "--ctx 8192" in out and "--kv" not in out, out)
        code, out = rusting("run", "--other", name, FLASH_NEXT_DIR=d + "/fn")
        check("... without its files it names the download", code != 0 and "bin/bun-engine download " + name in out, out)

    # DeepSeek
    code, out = rusting("run", "--deepseek", DEEPSEEK_DIR=d + "/ds")
    check("--deepseek: without its files it names the download, not Qwen4's model", code != 0 and "download deepseek" in out, out)
    os.makedirs(d + "/ds", exist_ok=True)
    for name in ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf", "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"):
        open(d + "/ds/" + name, "w").close()
    code, out = rusting("run", "--deepseek", "--dry-run", DEEPSEEK_DIR=d + "/ds")
    check("--deepseek: every card, its Engram table, none of Qwen4's switches", code == 0 and "--model " + d + "/ds/DeepSeek" in out and "--ple " + d + "/ds/" in out
          and "Engram-IQ4_NL.gguf" in out and "--alias deepseek" in out and "--device 0,1,2,3 " in out and out.count("STRATA_") == out.count("STRATA_DROP_GONE=1") + out.count("STRATA_LOOP_GUARD=log") == 2 and "--kv" not in out, out)
    code, out = rusting("run", "--deepseek", "--main", "0", "--dry-run", DEEPSEEK_DIR=d + "/ds")
    check("--deepseek --main N: that card only", code == 0 and "card    : 0 " in out and "--device 0 " in out, out)
    check("--deepseek refuses Qwen4's switches", "are for Qwen4" in rusting("run", "--deepseek", "--fast", "--dry-run")[1] and "are for Qwen4" in rusting("run", "--deepseek", "--parallel", "2", "--dry-run")[1])
    code, out = rusting("run", "--deepseek", DEEPSEEK_MODEL=d + "/none.gguf")
    check("--deepseek: a missing file is named", code != 0 and "download deepseek" in out, out)

    # the first layers on another PC
    code, out = rusting("run", "--rpc", "127.0.0.1:50052", "--dry-run")
    check("--rpc: the worker's address, pieces of one size, the other PC a piece ahead, nothing borrowed for a growing piece",
          code == 0 and "--rpc 127.0.0.1:50052" in out and "--kv q8 --kv-host all --chunk 512" in out and "STRATA_RPC_AHEAD=1" in out and "STRATA_RPC_EXIT=1" in out
          and "STRATA_RPC_HISTORY=1" in out and "STRATA_RPC_PARK=1" in out and "STRATA_RPC_GUESS=auto" in out and "STRATA_KV_STEPS=1" in out and "--mtp 1" in out
          and not any(x in out for x in ("STRATA_PF_LEND", "STRATA_CHUNK_MAX", "STRATA_KEEP_TURNS", "--cache-ram", "dynamic")), out)
    code, out = rusting("run", "--rpc", "x:1", "--chunk", "1024", "--split", "36,64", "--parallel", "2", "--mtp", "1", "--dry-run", RUSTING_RAM_GIB="16")
    check("--rpc: your own piece size, the layers for the other PC and this one, several chats (none drafts beside others), 4 bits with 16 GB of RAM",
          code == 0 and "--chunk 1024" in out and "--split 36,64" in out and "--parallel 2" in out and "--chunk 512" not in out and "--kv q4" in out
          and "STRATA_PARALLEL_DRAFTS" not in out and "STRATA_RPC_GUESS" not in out, out)
    code, out = rusting("run", "--rpc", "x:1", "--plain", "--dry-run")
    check("--rpc --plain: none of our switches", code == 0 and "STRATA_" not in out and "--rpc x:1" in out and "--chunk 512" in out, out)
    refused = [rusting("run", "--rpc", "x:1", *x, "--dry-run") for x in (("--chunk", "dynamic"), ("--fast",), ("--loops", "2"), ("--bridge",))]
    check("--rpc refuses a growing piece and what was not tried with it", all(code != 0 and "--rpc" in out for code, out in refused), str(refused))
    code, out = rusting("model")
    check("model: the file that run would load, for \"cluster --rusting\" on another PC", code == 0 and out.strip() == d + "/model.gguf", out)

    # several cards: one model on both, the layers divided
    code, out = rusting("run", "--cards", "0,1", "--dry-run")
    check("--cards 0,1: one model on both, in the order given, with our switches for 6 GB", code == 0 and "cards   : 0 (NVIDIA GeForce RTX 2060), 1 (NVIDIA GeForce GTX 1660 SUPER)" in out
          and "--device 0,1 " in out and "STRATA_PF_LEND=1" in out and "--kv-host all" in out, out)
    code, out = rusting("run", "--cards", "all", "--dry-run")
    check("--cards all: the GTX 16 first, the last card computes the output", code == 0 and "cards   : 1 " in out and "--device 0,1,2,3 " in out, out)
    code, out = rusting("run", "--cards", "1,0", "--split", "40,60", "--dry-run")
    check("--split goes to the engine", code == 0 and "--split 40,60" in out and "cards   : 1 " in out, out)
    check("--split wants several cards, --cards real ones", rusting("run", "--split", "40,60", "--dry-run")[0] != 0 and "no card 7" in rusting("run", "--cards", "0,7", "--dry-run")[1]
          and rusting("run", "--cards", "0,0", "--dry-run")[0] != 0)
    code, out = rusting("run", "--cards", "0,1", "--split", "40,60", "--main", "1", "--dry-run")
    check("--main behind --cards wins, as behind start-tuned.sh", code == 0 and "card    : 1 " in out and "--device 0 " in out and "--split" not in out, out)

    # tune and check
    script(d + "/server", 'exec "%s" "%s" --serve "$@"\n' % (sys.executable, os.path.abspath(__file__)))
    fast = {"RUSTING_BIN": d + "/server", "TUNE_PROMPT_LINES": "4", "PYTHONDONTWRITEBYTECODE": "1", "TUNE_START": "engine"}
    tuned = lambda: open(d + "/state/start-tuned.sh").read() if os.path.exists(d + "/state/start-tuned.sh") else ""
    code, out = rusting("check", **fast)
    check("check before tune: says what to run", code != 0 and "rusting tune" in out, out)
    code, out = rusting("tune", "--dry-run", **fast)
    check("tune --dry-run starts nothing", code == 0 and "rusting run" in out and not tuned(), out)
    small = dict(fast, TUNE_START="")
    code, out = rusting("tune", "--tokens", "8", "--fill", "0", **small)
    first = json.load(open(d + "/state/tune.json"))[0] if code == 0 else {}
    check("tune on a small card starts from the tester's --chunk 512 (issue #23)", '"--chunk": "512"' in json.dumps(first), str(first) + out)
    check("tune from that start still tries the pieces as big as needed and their limits", all(x in out for x in ("pieces as big as each prompt needs", "up to 1024 tokens", "up to 4096 tokens", "in a buffer of their own")), out)
    check("tune: drafts without layers are tried once where they are no faster, and the routing rule with the model's two strongest is only told",
          "without its layers 20 to 35" in out and "12 to 35" not in out and "28 to 35" not in out and "the model's two strongest stay" in out
          and "DRAFT_SKIP" not in tuned() and "ROUTE_NEAR" not in tuned(), tuned() + "\n" + out)
    lots = sorted(tuned().splitlines()[-1].split()) if tuned() else []
    code, each = rusting("tune", "--tokens", "8", "--fill", "0", "--each", **small)
    check("tune --each: every setting alone, more starts, and the same settings at the end as with several in a start", code == 0 and "these " in out and "these " not in each
          and each.count("\n[") > out.count("\n[") and lots and sorted(tuned().splitlines()[-1].split()) == lots, "%s\n%s\n%s" % (lots, tuned(), each))

    code, skips = rusting("tune", "--tokens", "8", "--fill", "0", "--fresh", **dict(small, TEST_SKIP_GAIN="8"))
    check("tune: where drafts without layers write faster, a longer and a shorter range are tried and the fastest is kept, without the draft head",
          code == 0 and all(x in skips for x in ("20 to 35", "12 to 35", "28 to 35")) and "STRATA_DRAFT_SKIP=28-35" in tuned() and "STRATA_CACHE_DRAFT=2" in tuned()
          and "--mtp 0" in tuned(), tuned() + "\n" + skips)
    code, few = rusting("tune", "--quick", "--tokens", "8", "--fill", "0", "--fresh", **dict(small, RUSTING_RAM_GIB="15.5"))
    first = json.load(open(d + "/state/tune.json"))[0] if code == 0 else {}
    check("tune with 16 GB of RAM starts from the bigger pieces that \"rusting run\" sets: the 512 were measured with 31 GiB", code == 0 and "--chunk" not in json.dumps(first)
          and "512 tokens at once, in a buffer of their own" in few and "experts: change places four times as often" in few, str(first) + few)
    probe = "import sys; sys.path.insert(0, %r); import script_folders; import rusting_tune as T; a, c = T.start_config([]); t = T.tries(T.Tries(a, c, 'p', counting=True), (0, 'NVIDIA GeForce GTX 1660', 6144), 0); print([r['config']['set'] for r in t.results])"
    r = subprocess.run([sys.executable, "-c", probe % (ROOT + "/scripts")], capture_output=True, text=True, env=dict(base, RUSTING_RAM_GIB="15.5", RUSTING_DIR=d + "/probe16"))
    check("... and it does not try to keep the experts in the file cache, which costs the first prompt after a restart there", "STRATA_ADAPT_EVERY" in r.stdout and "NO_PAGEOUT" not in r.stdout, r.stdout + r.stderr)
    more = subprocess.run([sys.executable, "-c", probe % (ROOT + "/scripts")], capture_output=True, text=True, env=dict(base, RUSTING_RAM_GIB="31", RUSTING_DIR=d + "/probe31"))
    check("... nor the model file in huge pages, which wrote 8.5 instead of 34 tok/s with 15.4 GB (issue 48); with 31 GB it does", "STRATA_HUGEPAGE" not in r.stdout
          and "STRATA_HUGEPAGE" in more.stdout, r.stdout + more.stdout + more.stderr)
    check("tune: kernel blocks of 128 are not tried, they cannot be compiled (issue 48)", "'STRATA_GEMM_BK': '32'" in more.stdout and "'STRATA_GEMM_BK': '128'" not in more.stdout, more.stdout)
    ways = "import sys; sys.path.insert(0, %r); import script_folders; import rusting_tune as T; a, c = T.start_config([]); t = T.tries(T.Tries(a, c, 'p', counting=True), (0, 'NVIDIA GeForce RTX 2060', 6144), 0); print([(r['config']['args'].get('--mtp'), r['config']['set'].get(T.RULE)) for r in t.results if r['config']['args'].get('--dflash')], T.by_patch(t.ended).get('not tried here'))" % (ROOT + "/scripts")
    told = [subprocess.run([sys.executable, "-c", ways], capture_output=True, text=True, env=dict(base, RUSTING_DIR=d + "/ways", DFLASH_MODEL=x)) for x in (draft, d + "/none.gguf")]
    check("tune: DFlash2 with up to seven and three drafts, if its file is there", "[(None, None), (3, None)" in told[0].stdout and told[1].stdout.startswith("[] ") and "46" in told[1].stdout, told[0].stdout + told[0].stderr + told[1].stdout + told[1].stderr)
    # Strata's rule for drafts (patch 40) from the first try to the settings that stay, with made-up speeds: nothing is started
    probe = """import sys; sys.path.insert(0, %r)
import script_folders
import rusting_tune as T
T.running, T.profile, T.after_restart, T.last_word = [lambda *a: None] * 4
class Fake(T.Tries):
    def measure(self, label, c, fill=0, tokens=None, again=0, log=None, then=None):
        s, n = c["set"], c["args"].get("--mtp", 1)
        way = "own" if "STRATA_CACHE_DRAFT" in s else "bridge" if c["args"].get("--bridge") else "specfit" if c["args"].get("--specfit") else s.get(T.RULE, str(n))
        assert T.RULE not in s or n == 3 and way in ("0.5", "0.8", "0.3"), (label, c)
        self.seen.append(way)
        r = {"gen": self.speeds.get(way, 50.0), "prompt": 300, "label": label, "config": c, "fill": fill}
        self.results.append(dict(r, turn=T.turn(r)))
        return self.results[-1]
def run(name, speeds, quick=False):
    a, first = T.start_config(["--ctx", "32768"] + ["--quick"] * quick)
    t = Fake(a, first, "rule")
    t.speeds, t.seen, card = speeds, [], ("0", "NVIDIA GeForce RTX 3060", 12288)
    t.steady("as set up", "turn")
    T.tries(t, card, 0)
    c = t.best["config"]
    print("RULE", name, c["args"].get("--mtp"), c["set"].get(T.RULE), "0.3" in t.seen, t.seen.count("0.5"), T.by_patch(t.ended).get("turned on"))
run("one-wins", {"1": 60.0})
run("half-sure", {"0.5": 70.0})
run("a-third-sure", {"0.5": 70.0, "0.3": 80.0})
run("surer", {"0.5": 70.0, "0.8": 80.0})
run("quick", {"0.5": 70.0}, quick=True)
run("specfit-wins", {"0.5": 70.0, "specfit": 90.0})
""" % (ROOT + "/scripts")
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=dict(base, RUSTING_DIR=d + "/probe-rule", RUSTING_RAM_GIB="16"))
    got = {x.split()[1]: x.split(maxsplit=5)[2:] for x in r.stdout.splitlines() if x.startswith("RULE ")}
    check("tune: Strata's rule for drafts is kept with 3 drafts where it is faster, a looser one tried only then, no other way to draft carries it, --quick tries it too",
          {k: v[:3] for k, v in got.items()} == {"one-wins": ["None", "None", "False"], "half-sure": ["3", "0.5", "True"], "a-third-sure": ["3", "0.3", "True"], "surer": ["3", "0.8", "False"],
                                                 "quick": ["3", "0.5", "False"], "specfit-wins": ["1", "None", "True"]} and "40" in got["half-sure"][3], str(got) + "\n" + r.stdout[-900:] + r.stderr[-900:])
    # how a try is judged on a PC whose figures jump (issue 48: 4 GiB of swap in use, the short prompt read at 151 to 384 tok/s whatever was set)
    probe = """import sys; sys.path.insert(0, %r)
import script_folders
import rusting_tune as T
a, first = T.start_config([])
class Fake(T.Tries):
    def measure(self, label, c, fill=0, tokens=None, again=0, log=None, then=None):
        r = dict(zip(("gen", "prompt"), self.script[label][min(again, 1)]), label=label, config=c, fill=fill)
        self.results.append(dict(r, turn=T.turn(r)))
        return self.results[-1]
t = Fake(a, first, "jumps")
t.script = {"as set up": [(36.0, 300), (33.0, 240)], "two drafts": [(41.0, 235), (42.0, 250)], "lucky": [(50.0, 240), (36.0, 240)], "reads at half": [(60.0, 120), (60.0, 120)]}
t.steady("as set up", "turn")
print("spread %%.3f %%.3f" %% (t.spread("gen"), t.spread("prompt")))
print("drafts", t.go("two drafts", {"--mtp": 2}, **T.WRITES), "lucky", t.go("lucky", {"--threads": 3}, key="gen"), "half", t.go("reads at half", {"--threads": 5}, key="gen"))
q = Fake(a, first, "quiet")
q.script = {"as set up": [(36.0, 300), (36.0, 300)], "reads slower": [(40.0, 260), (40.0, 260)], "free": [(40.0, 260), (40.0, 260)]}
q.steady("as set up", "turn")
print("quiet %%.3f" %% q.spread("prompt"), q.go("reads slower", {"--threads": 3}, key="gen"), q.go("free", {"--threads": 5}, **T.WRITES))
""" % (ROOT + "/scripts")
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=dict(base, RUSTING_DIR=d + "/probe-jumps"))
    check("tune: how far two runs of one setting are apart is noted for writing and reading each", "spread 1.083 1.200" in r.stdout, r.stdout + r.stderr)
    check("tune on a PC that jumps: another way to draft is kept for what it writes, a lucky start is not, and reading at half the speed still counts against a gain",
          "drafts True lucky False half False" in r.stdout, r.stdout + r.stderr)
    check("tune on a quiet PC: a loss of 13 % in reading still ends a gain in writing, unless the change cannot touch reading", "quiet 1.000 False True" in r.stdout, r.stdout + r.stderr)

    def clean():
        for f in glob.glob(d + "/state/*"):
            if os.path.isfile(f):
                os.remove(f)

    clean()
    code, out = rusting("tune", "--tokens", "8", "--minutes", "0.0001", **fast)
    check("tune --minutes: when the time is up no further setting starts, and without a gain nothing is written", code == 0 and "the 0.0001 minutes are used up" in out and not tuned()
          and "no settings yet" in out and json.load(open(d + "/state/tune-state.json"))["done"] is False and out.count("\n[") < 4, out)
    code, out = rusting("tune", "--tokens", "8", "--minutes", "0.0001", **fast)
    check("... and the same command goes on from there", code == 0 and "going on: " in out, out)
    clean()
    code, out = rusting("tune", "--dry-run", "--main", "0", "--mtp", "0", **fast)
    check("tune: card 0 and 0 drafts are values, not \"off\"", code == 0 and "--main 0" in out and "--mtp 0" in out, out)
    code, out = rusting("tune", "--plain", "--tokens", "8", **fast)
    line = tuned().splitlines()[-1] if tuned() else ""
    check("tune --plain: from the engine's own way on; experts in the prompt buffer (patches 03 and 10)", code == 0 and all(x in line for x in ("--plain", "--chunk 2048", "STRATA_LEND_PREFILL=1"))
          and all(x in out for x in ("pieces as big as each prompt needs", "prompt buffer between prompts", "buffers on the card grow with the chat")) and "PF_LEND" not in line, line + "\n" + out)
    os.makedirs(d + "/state/target-any/release", exist_ok=True)
    script(d + "/state/target-any/release/rustingstrata", 'exec "%s" "%s" --serve "$@"\n' % (sys.executable, os.path.abspath(__file__)))
    code, out = rusting("run", "--build", "any", "--dry-run", **fast)
    check("--build any: the second build, of \"rusting build --any-cpu\"", code == 0 and "command : %s/state/target-any/release/rustingstrata serve" % d in out and "build   :" not in out, out)
    if os.path.exists(d + "/state/tune-jepa.json"):  # of a tune before
        os.remove(d + "/state/tune-jepa.json")
    code, out = rusting("tune", "--tokens", "8", **fast)
    line = tuned().splitlines()[-1] if tuned() else ""
    check("tune compares the second build with the usual one if it is there", "CPU: the build for every CPU with AVX2 instead of the one for this CPU" in out and "--build" not in line, line + out)
    check("tune: the settings for one chat are written before the long chats and the several users, which only some need", out.index("start it: ") < out.index("more    : ")
          < out.index("now behind a prompt of about 120000 tokens") < out.index("now with several chats at once") < out.index("patches : "), out)
    check("tune: thinking in vectors is compared last, when all settings are written", out.count("JEPA compare --seeds 0,1,2 --jobs") == 1 and out.index("patches : ") < out.index("jepa    : last step")
          and out.rstrip().splitlines()[-1].startswith("jepa    : all numbers in"), out)
    check("tune: the report to send back comes before that, with the result and without the tuner's own start values", re.search(r"^REPORT --after-tune \| [2-9]$", out, re.M)
          and out.index("patches : ") < out.index("report  : the settings are written") < out.index("REPORT") < out.index("jepa    : last step"), out)
    code, once = rusting("tune", "--report", "--ctx", "131072", **fast)
    check("tune --report: only that, with the same options", code == 0 and "REPORT --after-tune -- --ctx 131072 |" in once and "tries" not in once, once)
    code, once = rusting("tune", "--jepa", **fast)
    check("tune --jepa: only that, and not twice", code == 0 and "done before" in once and "tries" not in once, once)
    check("tune keeps what is faster", code == 0 and "--mtp" not in line and all(x in line for x in ("--bridge", "STRATA_CHUNK_MAX=1024", "STRATA_MOE_PREFETCH=1", "STRATA_CUDA_QSA_GATHER=16384")), line + "\n" + out)
    check("tune: the window search also far into a long prompt; several chats at once against a queue", "now behind a prompt of about 120000 tokens" in out and "window search: all cells, also far into a prompt" in out and "in a line : " in out, out)
    check("tune tries every switch of the patches", all(x in out for x in ("in a buffer of their own", "outside the pinned CPU threads", "in RAM while others load", "without the experts' rows fetched ahead", "without the faster way to unpack IQ3",
          "without the saved copy of the state in RAM", "without the kernels with fewer launches", "with the whole card while writing", "drafts for a chat that writes alone",
          "without a window that takes its RAM bit by bit", "without a draft head that keeps 32768",
          "n-gram table at once", "beside the next token", "experts on the card alone", "85 MB of it on the card", "43 MB of it", "170 MB of it", "in half floats", "LuckySpec", "CECAR", "--tail-skip")), out)
    summed = re.search(r"^patches : (.*)   \(", out, re.M)
    ends = {n: what for part in summed[1].split("; ") for what, got in [part.split(": ")] for n in got.split()} if summed else {}
    check("tune says of every patch what became of it", sorted(ends) == sorted(os.path.basename(p).split("-")[0] for p in glob.glob(ROOT + "/patches/rustingstrata/*.patch"))
          and [ends[n] for n in ("01", "05", "06", "07", "09", "12", "13", "16", "26", "27", "28", "29", "30", "31", "32", "33", "34", "37")]
          == ["turned on", "no gain", "not tried here", "faster, your choice", "turned on", "stays on", "always on", "stays on", "only for DeepSeek", "only with --loops", "only for DeepSeek", "only on two PCs", "stays on", "always on", "not tried here", "turned on", "always on", "faster, your choice"], str(ends) + out)
    check("tune: settings that mostly change nothing share a start, and only a lot that differs is taken apart", "these 5 at once" in out and "no difference: none of them is tried alone" in out
          and "a difference: now in two halves" in out and re.search(r"\+ experts: change places four times as often\n(.*\n)*\[\d+/\d+[^\]]*\] experts: change places four times as often", out), out)
    check("tune: where the time goes while it reads, from the engine's own clock", "the card computes experts 58 %" in out and "experts are copied to the card 9 %" in out
          and "the card's own computing takes 80 %" in out, out)
    check("tune: the chats on the SSD (patch 37) after a restart, in a folder of its own that is gone again", "the chat was back after" in out and "start rusting --shelf 8" in out
          and not os.path.exists(d + "/state/tune-shelf") and not os.path.exists(d + "/state/shelf"), out)
    check("tune: pieces of 1024 and 2048 tokens in a buffer of their own too, the engine's own way", "prompts: 1024 tokens at once, in a buffer of their own" in out
          and "prompts: 2048 tokens at once, in a buffer of their own" in out, out)
    users = open(d + "/state/start-tuned-users.sh").read().splitlines()[-1] if os.path.exists(d + "/state/start-tuned-users.sh") else ""
    check("tune: then with several chats at once, the drafts only for one that writes alone, into a file of its own", all(x in users for x in ("--parallel 4", "--mtp 1", "STRATA_CKPT=1",
          "STRATA_RIGHT_SIZE=1")) and not any(x in users for x in ("--bridge", "STEP_ROWS")) and "a short message waits" in out and "start rusting --users 4" in out, users + "\n" + out)
    check("tune: what is for several chats is not in the file for one", "--parallel" not in line and "STRATA_QUEUE" not in line, line)
    r = subprocess.run(["bash", d + "/state/start-tuned-users.sh", "--dry-run", "--parallel", "3"], capture_output=True, text=True, env=dict(base, **fast))
    check("the file for several users starts, a number of your own wins", r.returncode == 0 and "--parallel 3" in r.stdout and "STRATA_QUEUE=1" in r.stdout, r.stdout + r.stderr)
    check("tune tries the prompts layer by layer, the kernels, the CPU's part of the window", all(x in out for x in ("layer by layer, 8192", "kernels: wider loads", "window in RAM: its CPU part waits", "word by word")), out)
    # the text of rusting.py and rusting_tune.py with the parts they are cut into
    text_of = lambda *names: "".join(open(p).read() for n in names for p in sorted(glob.glob(ROOT + "/scripts/launchers/" + n)))
    known = text_of("rusting.py", "rusting_files.py", "rusting_options.py", "rusting_table.py", "rusting_tune*.py")
    # every setting of the engine: tried, set by "run", or in LEFT_OUT with the reason
    sys.path.insert(0, ROOT + "/scripts")
    import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path
    import rusting_tune  # noqa: E402
    left_out = " ".join(rusting_tune.LEFT_OUT.values()).split()
    source = ROOT + "/third_party/rustingstrata/src"
    if os.path.isdir(source):
        every = {n for p in glob.glob(source + "/**/*.rs", recursive=True) for n in re.findall(r'"STRATA_(\w+)"', open(p).read())}
        odd = sorted(n for n in every if not re.search("STRATA_" + n + r"\b", known) and not any(fnmatch.fnmatch(n, x) for x in left_out))
        check("tune: every setting of the engine is tried or left out for a reason", len(every) > 200 and not odd, str(odd))
        both = sorted(x for x in left_out if "*" not in x and x in every and re.search('"STRATA_' + x + r'"\s*:', text_of("rusting_tune*.py")))
        check("tune: nothing is tried and left out at once", not both, str(both))
    known += " " + " ".join("STRATA_" + x for x in left_out)
    names = {n for p in glob.glob(ROOT + "/patches/rustingstrata/*.patch") for n in re.findall(r'^\+.*var(?:_os)?\("(STRATA_\w+)"\)', open(p).read(), re.M)}
    known += " STRATA_DRAFTBRIDGE STRATA_SPECFIT"  # --bridge, --specfit
    known += " STRATA_LEND_CHECK STRATA_FORCE_AVX2 STRATA_IQ3_FAST_ALL STRATA_MTP_TRACE STRATA_TEST_WORKER_DELAY STRATA_TEST_RPC_GPU STRATA_RPC_QWEN4"  # for tests
    known += " STRATA_LORA_HOST STRATA_KV_WINDOW STRATA_NO_DP4A STRATA_SCALAR STRATA_DS_GPU"  # the engine's own, in a line that a patch moves
    left = sorted(n for n in names if not re.search(n + r"\b", known))
    check("run or tune knows every switch that a patch reads", len(names) > 20 and not left, "%s missing of %s" % (left, sorted(names)))
    check("tune keeps ours where they are faster, not where they are slower",
          "STRATA_KV_BLOCK_CACHE=85" in line and not any(x in line for x in ("SWAP_DEFER", "CACHE_DRAFT")), line + "\n" + out)
    check("tune: leaving experts out is only told", "STRATA_COPRUNE" not in line and "changes the answers: your choice" in out, line + "\n" + out)
    check("tune: the int8 tensor cores are not tried on a GTX 16", "tensor cores" not in out, out)
    check("tune leaves out what is slower or slows something else down", not any(x in line for x in ("--chunk", "ADAPT_EVERY", "--specfit", "STRATA_ROW_PF"))
          and "not kept: slower elsewhere" in out, line + "\n" + out)
    check("tune: what changes the answers is told, not taken", "changes the answers a little: your choice" in out and "ROUTE_NEAR" not in line and "--kv q4" not in line, line + "\n" + out)
    check("tune: a try that fails is only a result", "4096 tokens at once" in out and "failed: error: out of video memory" in out, out)
    check("tune: less room kept free is taken back where a long prompt does not fit then", "again, with the usual 512 MB kept free" in out and "--vram-margin" not in line, line + "\n" + out)
    done = [r for r in json.load(open(d + "/state/tune.json")) if "error" not in r]
    check("tune: the long prompt is unseen, none of it comes from the cache (issue #39)", all(r["long_read"][0] > 21000 for r in done if "long_read" in r)
          and any("long_read" in r for r in done), str([r.get("long_read") for r in done]))
    new, turn = next((r["live"] for r in done if "live" in r), [[0] * 5] * 2)
    check("tune ends with a running server: a new prompt and the next turn, told apart", new[0] > 15000 and new[1] == 0 and turn[1] > 12000 and turn[0] < 8000
          and "new prompt : " in out and "came from the cache" in out and "to compare : Strata" in out and "16023 new tokens at 154 and 28.3" in out, str([new, turn]) + out)
    r = subprocess.run(["bash", d + "/state/start-tuned.sh", "--dry-run", "--port", "8300"], capture_output=True, text=True, env=dict(base, **fast))
    check("the script it writes starts these settings, and takes a port", r.returncode == 0 and ":8300" in r.stdout and "STRATA_CHUNK_MAX=1024" in r.stdout, r.stdout + r.stderr)
    check("tune counts its tries, warms up first and names the goal", "[1/" in out and "to fill the file cache" in out and "not counted" in out and "noise   : " in out
          and "goal    : 30 tok/s writing and 300 reading: reached" in out, out)
    state = d + "/state/tune-state.json"
    check("tune: a finished run is not used again", json.load(open(state))["done"] is True and "going on" not in rusting("tune", "--quick", "--tokens", "8", "--fill", "0", **fast)[1], out)
    p = subprocess.Popen([sys.executable, ROOT + "/scripts/launchers/rusting.py", "tune", "--tokens", "8"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(base, **fast))
    seen = []
    for text in p.stdout:
        seen.append(text)
        if text.startswith("[4/"):
            p.send_signal(signal.SIGTERM)
            break
    rest = p.communicate(timeout=60)[0]
    left = subprocess.run(["pgrep", "-f", d + "/model.gguf"], capture_output=True, text=True).stdout
    check("tune stopped with kill: ends its engine and says how to go on", p.returncode == 130 and "stopped : " in rest and "rusting tune --tokens 8" in rest and not left, "".join(seen) + rest + left)
    check("... and leaves \"start rusting\" the best so far; the settings of the finished run before are kept beside it", "uses the best so far" in rest and "so far, the run is not finished" in tuned()
          and "STRATA_CHUNK_MAX=1024" in tuned() and "--bridge" not in tuned() and "--bridge" in open(d + "/state/start-tuned.sh.before").read(), rest + tuned())
    r = subprocess.run(["bash", d + "/state/start-tuned.sh", "--dry-run"], capture_output=True, text=True, env=dict(base, **fast))
    check("... as a file that starts", r.returncode == 0 and "STRATA_CHUNK_MAX=1024" in r.stdout, r.stdout + r.stderr)
    before = sum("error" not in x for x in json.load(open(state))["tries"].values())  # what failed is tried again
    code, again = rusting("tune", "--tokens", "8", **fast)
    check("tune: the same command goes on from there and ends the same way", code == 0 and before >= 4 and "going on: %d results" % before in again and "STRATA_CHUNK_MAX=1024" in tuned()
          and "--bridge" in tuned() and "so far" not in tuned(), again)
    json.dump(dict(json.load(open(state)), done=False), open(state, "w"))
    code, again = rusting("tune", "--tokens", "8", "--fresh", **fast)
    check("tune --fresh starts over", code == 0 and "going on" not in again, again)
    json.dump(dict(json.load(open(state)), done=False), open(state, "w"))
    with open(d + "/vmstat", "w") as f:
        f.write("pgmajfault 0\n")
    code, short = rusting("tune", "--quick", "--tokens", "8", "--fresh", **dict(fast, TUNE_VMSTAT=d + "/vmstat"))
    check("tune counts how often the PC waits for the SSD while a setting is measured, and says so", code == 0 and "waits for the SSD" in short, short)
    code, again = rusting("tune", "--quick", "--tokens", "8", "--fresh", **fast)
    check("tune --quick: only the few tries that matter", code == 0 and "CPU: " not in again
          and all(x in again for x in ("DraftBridge", "4096 tokens at once", "2048 tokens at once, in a buffer of their own", "beside the next token", "up to 2 at once", "50 % sure", "checked only if it is likely", "85 MB of it", "a running server"))
          and "these " not in again and "after a restart" not in again and again.count("\n[") < 23, again)
    measured = sum("error" not in x for x in json.load(open(state))["tries"].values())
    code, again = rusting("tune", "--tokens", "8", **fast)
    check("tune after a finished --quick: its results are used again", code == 0 and "going on: %d results" % measured in again, again)
    code, out = rusting("tune", "--prompt", "--tokens", "8", "--goal", "5000", **fast)
    check("tune --prompt: from start-tuned.sh, says where the time goes and that the goal is missed",
          code == 0 and "from    : the settings of start-tuned.sh" in out and "qsa_attn 80 %, gemm_iq3 20 %" in out and "NOT reached" in out, out)
    check("tune --prompt keeps the tuned settings that it did not beat", "--bridge" in tuned() and "STRATA_CHUNK_MAX=1024" in tuned(), tuned() + out)
    code, out = rusting("tune", "--prompt", "--tokens", "8", "--goal", "100", **fast)
    check("tune --prompt stops at the goal", code == 0 and "goal    : reached" in out and "tokens at once" not in out, out)
    before = tuned()
    code, out = rusting("tune", "--prompt", "--main", "0", "--tokens", "8", **fast)
    check("tune --prompt on an RTX 2060: keeps the int8 tensor cores where they are faster", code == 0 and "prompts on int8 tensor cores" in out and "without tensor cores" in out
          and "STRATA_TURING_I8=1" in tuned() and "GEMM_FMA" not in tuned(), tuned() + out)
    code, out = rusting("tune", "--quick", "--cards", "0,1", "--tokens", "8", "--fill", "0", **fast)
    check("tune --cards: both cards, also the share of the layers, and start-tuned.sh keeps them", code == 0 and "card    : 0,1 (NVIDIA GeForce RTX 2060 + NVIDIA GeForce GTX 1660 SUPER)" in out
          and "60 and 40 %" in out and "--cards 0,1" in tuned(), tuned() + out)
    code, out = rusting("tune", "--quick", "--tokens", "8", "--fill", "0", "--fresh", **dict(fast, **free))
    check("tune with a free second card: starts with both, tries each one alone, and start-tuned.sh names the cards", code == 0
          and "card    : 1,0 (NVIDIA GeForce GTX 1660 SUPER + NVIDIA GeForce RTX 2060)" in out and "only the GTX 1660 SUPER (--main 1)" in out and "only the RTX 2060 (--main 0)" in out
          and ("--cards 1,0" in tuned() or "--main" in tuned()), tuned() + out)
    code, out = rusting("tune", "--dry-run", **free)
    check("... and says so before it starts", code == 0 and "--cards 1,0" in out, out)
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

    # tune --lossy: what changes the answers is taken where it is faster, and every file and start says so
    changers = ("STRATA_ROUTE_NEAR=1.5", "STRATA_COPRUNE=1", "--kv q4")
    header = lambda: tuned().splitlines()[1] if tuned() else ""
    clean()
    code, out = rusting("tune", "--quick", "--lossy", "--tokens", "8", **fast)
    check("tune --quick --lossy: takes what is faster and changes answers, and names it in the result and the file", code == 0 and all(x in tuned() for x in changers)
          and "answers : can differ" in out and "answers can differ: " in header() and "(--lossy)" in header() and "BUN_ENGINE_LOSSY=" in tuned(), tuned() + out)
    r = subprocess.run(["bash", d + "/state/start-tuned.sh", "--dry-run"], capture_output=True, text=True, env=dict(base, **fast))
    check("... and a start of that file says that answers can differ", r.returncode == 0 and "answers : can differ" in r.stdout and "STRATA_COPRUNE=1" in r.stdout, r.stdout + r.stderr)
    code, out = rusting("check", **fast)
    check("check leaves out what was taken with --lossy", code == 0 and "left out here" in out and "same answers" in out, out)
    code, out = rusting("tune", "--prompt", "--tokens", "8", **fast)
    check("tune --prompt without --lossy starts without what changes answers", code == 0 and "without those that change answers" in out and tuned()
          and not any(x in tuned() for x in changers + ("BUN_ENGINE_LOSSY", "answers can differ", "--lossy")), tuned() + out)
    with open(d + "/state/start-tuned-users.sh", "w") as f:
        f.write("#!/usr/bin/env bash\n# x\nBUN_ENGINE_LOSSY='STRATA_SK=4' exec bin/bun-engine rusting run --parallel 4 --set STRATA_SK=4 \"$@\"\n")
    code, out = rusting("tune", "--quick", "--tokens", "8", **fast)
    check("a later tune without --lossy takes none of it, and sets the file for several chats from before aside", code == 0 and tuned()
          and not any(x in tuned() + out for x in changers[:2] + ("BUN_ENGINE_LOSSY", "answers : ", "lossy   :")) and not os.path.exists(d + "/state/start-tuned-users.sh")
          and os.path.exists(d + "/state/start-tuned-users.sh.before"), tuned() + out)
    probe = """import sys; sys.path.insert(0, %r)
import script_folders
import rusting as R, rusting_tune as T
T.pools.this_pc = lambda: ({0: 6144}, 2, [])
for lib in ("/", __file__ if "__file__" in globals() else sys.executable):
    R.BOARDS = lib
    a, first = T.start_config([])
    t = T.Tries(a, first, "probe", counting=lib != "/")
    if lib == "/": print(T.boards(t)); continue
    T.tries(t, (0, "GTX 1660", 6144), 0)
    print([x for x in t.ended if "board" in x[0]], T.by_patch(t.ended))""" % (ROOT + "/scripts")
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=dict(os.environ, RUSTING_DIR=d + "/probe"))
    check("tune tries one board and all of them, and only with their library", r.stdout.startswith("FPGA    : 2 board(s) here, not tried") and "1 FPGA board computes" in r.stdout
          and "2 FPGA boards compute " in r.stdout and re.search(r"'no gain': \[1[^\]]*\b25\b", r.stdout), r.stdout + r.stderr)
    source = text_of("rusting_tune*.py")
    check("... with the warning about the answers", "offer=WORSE" in source and "answers can get worse" in source)
    code, out = rusting("run", "--boards", "2", "--dry-run", **fast)
    check("--boards: the library and the boards", code == 0 and "libbun-engine-experts.so" in out and "BUN_ENGINE_FPGA='--fpga --fpga-cards 2'" in out, out)
    code, out = rusting("run", "--boards", "1", "--dry-run", BUN_ENGINE_FPGA="--fpga --fpga-first 1", **fast)
    check("... those that the pool names", "BUN_ENGINE_FPGA='--fpga --fpga-first 1 --fpga-cards 1'" in out, out)
    code, out = rusting("run", "--boards", "1", **fast)
    check("... not without the library", code != 0 and "rusting build --boards" in out, out)
    reader = d + "/mmproj.gguf"
    code, out = rusting("run", "--dry-run", "--vision", reader, **fast)
    check("--vision FILE: pictures", code == 0 and "--mmproj " + reader in out and "pictures: on, " + reader in out, out)
    check("... not without the file", rusting("run", "--vision", reader, **fast)[0] != 0 and "download vision" in rusting("run", "--vision", reader, **fast)[1])
    code, out = rusting("run", "--dry-run", RUSTING_VISION=reader, **fast)
    check("pictures: on by itself when the file is known", code == 0 and "--mmproj " + reader in out, out)
    code, out = rusting("run", "--dry-run", "--vision", "off", RUSTING_VISION=reader, **fast)
    check("--vision off: none, also not a file beside the model", code == 0 and "--mmproj none" in out and "pictures: off" in out, out)
    code, out = rusting("run", "--dry-run", RUSTING_VISION=reader, *("--", "--mmproj", "/x.gguf"), **fast)
    check("your own --mmproj wins", code == 0 and out.count("--mmproj") == 1 and "/x.gguf" in out, out)
    code, out = rusting("run", "--dry-run", "--rpc", "10.0.0.2:50052", RUSTING_VISION=reader, **fast)
    check("pictures over the network: the main PC has the reader", code == 0 and "--mmproj " + reader in out and "pictures: on" in out, out)
    code, out = rusting("run", "--deepseek", "--vision", reader, "--dry-run", **fast)
    check("--vision is Qwen4's", code != 0 and "are for Qwen4" in out, out)
    loops = d + "/loops"
    code, out = rusting("run", "--loops", "3", "--dry-run", RUSTING_LOOPS=loops, **fast)
    check("--loops 3: the adapter for three loops, and what to expect", code == 0 and "--loop-adapter %s/3" % loops in out and "slower, other answers" in out, out)
    code, out = rusting("run", "--dry-run", **fast)
    check("... nothing of it without the option", code == 0 and "loop" not in out, out)
    code, out = rusting("run", "--loops", "4", "--dry-run", **fast)
    check("... two or three", code != 0 and "invalid choice" in out, out)
    code, out = rusting("run", "--loops", "2", RUSTING_LOOPS=loops, **fast)
    check("... not without the adapter", code != 0 and "download loops" in out, out)
    code, out = rusting("build")
    check("build: locked, inside the source folder", code == 0 and "build --release --locked" in out and "/source" in out, out)
    code, out = rusting("build", FAKE_RUST="1.86.0")
    check("an old Rust is refused", code != 0 and "too old" in out, out)

sys.exit("rusting_check: %d failed" % len(failed) if failed else 0)

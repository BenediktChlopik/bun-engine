#!/usr/bin/env python3
"""RustingStrata's CUDA path without a graphics card: a stand-in for NVIDIA's driver and kernel compiler that runs the kernels on the CPU.

usage: run.py plan ENGINE [--mem MB] [--used MB] [--ctx N] [--prompt N] [--chats N] [-- engine options]
           how the engine divides a card's memory for the real model, whose shapes come from an empty file (30 GB on paper, 5 MB on disk).
           Computes nothing. Default: 6144 MB, 250 of them used by other programs, 256K, a prompt of 30000 tokens
           --chats N: the server for N chats at once (--parallel), as it starts, without a prompt
       run.py sessions PROGRAM [CTX CHUNK DRAFTS SLOTS]
           several chats, one after the other and two at once, on a tiny random model. PROGRAM is the engine's example "session_check"
           (cargo build --example session_check). Same lines as with other settings = same results. Takes minutes
           LOOPS=FOLDER: with a loop adapter (patch 27) that loops.py made
           Pictures instead of text: PROGRAM is picture_check.rs of this folder. Copy it to examples/ of the engine's source (runs/rusting/src)
           and build it there with "cargo build --release --example picture_check". It also says how far the card is from the CPU
       run.py users ENGINE [-- engine options]
           its server with 4 slots on the tiny model: two chats write, one sends a long prompt, one a short message a little later, one the
           long prompt again with another end; then one chat alone, and its next turn. Prints the answers, then who was answered when.
           Same answers = same results. ONLY=alone: only that one
       run.py cluster ENGINE [-- engine options]
           as "users", but a second process of the engine computes the first layers (rpc-worker and --rpc), as a second PC does. The
           same answers as "users ENGINE -- --device 0,1" with FK_NAME="a;b" = the same results. WORKERS=2: two of them, as three
           PCs ("users ENGINE -- --device 0,1,2", FK_NAME="a;b;c"). --kv and --kv-host go to all. Each
           process computes on one CPU core, so the seconds also show whether both work at the same time (STRATA_RPC_AHEAD=0 before it:
           one after the other)
       run.py stages ENGINE [-- engine options]
           as "cluster" with two workers and six chats that write at once, with STRATA_RPC_STAGES unset, 1 and 2 (patches 66, 73). Every kernel
           takes FK_SLOW_US microseconds longer (300), asleep, so the three processes can overlap on few cores. Fails unless the answers are the
           same; the seconds and the lines of STRATA_RPC_TIMES (patch 71) say how much the PCs worked at the same time. Made-up speeds.
           With FK_DRY=1 nothing is computed, only the sleeping is left: that times the schedule alone, and the answers say nothing
       run.py turns ENGINE [-- engine options]
           its server and three turns of a chat with thinking, for a program that sends the thinking back, one that leaves it out, and one that
           speaks the Messages API: how many tokens each turn reads. Compare STRATA_KEEP_THINKING=0, 1 and 2 (patch 34)
       run.py restart ENGINE [-- engine options]
           its server with STRATA_SHELF (patch 37): two turns of a chat with a system prompt, then the server ends, and another one goes on with
           the third turn and with a new chat behind the same system prompt. Beside it the same requests to one server without the shelf:
           how many tokens each reads, and whether the answers are the same. Fails unless they are
       run.py gone ENGINE [-- engine options]
           its server, where a program hangs up while its long prompt is being read, and another one while it waits (patch 39). Says how long the
           next chat waited and how much of the long prompt the second try still read. The same answers as with ONLY=calm, where nobody
           hangs up, = the same results. Compare STRATA_DROP_GONE=0 and 1
       run.py long ENGINE [-- engine options]
           its server with STRATA_ENDLESS and a window of 768 tokens (patch 47): four turns of a chat that grows past it, and a new chat.
           Says how long the chat got, how much each turn read and what the engine gave back. CLUSTER=1: the first layers on a worker
       run.py waits ENGINE [-- engine options]
           its server with 2 slots: a long prompt, and 1.5 seconds later a short message. How long each waited (patch 50). 2 minutes
       run.py parks ENGINE [-- engine options]
           its server and two chats in turn on one place: every chat that comes back had to leave it. Prints the answers, and to stderr how many
           tokens each turn read. With WORKERS=1 and STRATA_RPC_PARK=1 (patch 55): the same answers as without a worker, and as few tokens read
       run.py store ENGINE [-- engine options]
           "parks" with three chats, a worker and STRATA_RPC_PARK=1, twice: with all the RAM it wants, and with a --cache-ram that holds
           one parked chat, so that others go to the store of parked chats (patch 70, scripts/servers/kv_store.py). Fails unless the
           answers and the tokens read are the same and a chat went to the store and came back. 5 minutes
       run.py rest ENGINE [-- engine options]
           its server with STRATA_REST (patch 51): three turns of a chat with a pause between them, in which it leaves the RAM for the SSD.
           Beside it the same turns without: how many tokens each reads, and whether the answers are the same. Fails unless they are
       run.py warm ENGINE [-- engine options]
           its server with STRATA_WARM (patch 51): while nobody asks it reads the experts that are not on the card into the RAM, in quarters by use,
           each quarter in the order of the file (patch 62). warm.cpp, loaded into the engine, says that none of them is cached and notes what the
           warm-up asks for. Fails unless that is the order of patch 62 and the answer is the same as without STRATA_WARM
       run.py prompt ENGINE [-- engine options]
           "score" of a prompt of 600 tokens in pieces of 128, with all its logits, without and with the switches of patches 84 to 87 and 93 and 94. Fails unless
           STRATA_STAGE_PREDICT, STRATA_COPY_READY (with some experts counting as not in RAM), STRATA_STAGE_EARLY with STRATA_STAGE_MIN and
           STRATA_PF_IDLE give the same bits, and unless STRATA_APTO stays as close to them as --prefill-cpu can, computes every expert once and
           gives the CPU some, and unless STRATA_PF_STATS gives the same bits and one line per prompt
       run.py ahead ENGINE [-- engine options]
           its server and a chat with a loop of "tools" whose thinking disappears with the user's next message (patch 44), once because the
           request says preserve_thinking false, once because the program leaves it out; then the same with a title asked in between, and with
           a message that comes while the chat is being read ahead. How many tokens the next message still reads. Compare
           STRATA_READ_AHEAD=0 and 8 (8: read ahead from 8 tokens on, this chat is short). Answers can differ, because the pieces of the
           prompt end elsewhere. ONLY="a title in between": only that one. 10 minutes each
       run.py scores PROGRAM
           PROGRAM is ahead_check.rs of this folder, built in the engine's source: whether what is read ahead gives the same bits
       run.py cycles ENGINE [-- engine options]
           its server and an agent that calls the same tool again and again with the same result, turn after turn (patch 43, STRATA_LOOP_GUARD). Says for
           off, log, note and end, each from the second round on, what the server noticed, how many tokens each turn read, and how it ended with "end" in every form
           of reply. "read" must stay small with note and end as well: the notes to the model must not cost what was read before them. Fails if
           log gives other answers than off
       run.py drafts ENGINE [-- engine options]
           its server and two turns without drafts, with DFlash2, and with DFlash2 that keeps the last 64 positions (patch 46,
           STRATA_DFLASH_WINDOW), which is all its tiny model looks back at: the same replies, and the same drafts with the window as without.
           Fails if not
       run.py experts ENGINE [-- engine options]
           its server with 3 MTP drafts a step on the tiny model, experts partly on the card: as it is, with the counts (STRATA_DRAFT_MISSES,
           patch 80, and STRATA_DRAFT_EXPERTS, 82) and STRATA_DRAFT_PRELOAD (83), and with the counts and STRATA_DRAFT_CUT (81). Fails unless
           the replies are the same all three times, the drafts the same without the cut, and each switch reports. Slow: about 170 checks
       run.py pictures ENGINE [-- engine options]
           its server with a tiny image reader (projector.py), which the card runs too: a picture, the same one again, the next turn, another
           picture of that size, a bigger one behind other text, text alone, the first picture once more; with "--parallel 2" also a picture
           while another chat writes. Prints the answers and how many tokens were read anew. Same answers = same results.
           ON=cpu: the engine without a card, to compare with
       run.py calls ENGINE [-- engine options]
           its server with STRATA_TOOL_CHECK (patch 64) on the model whose drafts are often right, with one of its words renamed to <tool_call>:
           a reply that begins before it, without and with drafts (patch 67). Fails unless the replies are the same, the call opened, <tool_call>
           was a draft and nothing was drafted after it
       run.py test BINARY [test options]
           an integration test of the engine that wants a card and a Qwen4 (tests/rpc.rs: "cargo test --test rpc --no-run" names the binary):
           it gets the tiny model as STRATA_RPC_QWEN4 and the stand-in as its only backend. 20 minutes for tests/rpc.rs
Drafts by DFlash2: dflash.py makes its files; "plan" and the servers take them with "-- --draft-model FILE --mtp 7".
STRATA_... variables reach the engine. FK_NAME="NVIDIA GeForce RTX 2060" is that card; more in cuda.cpp. One model on two cards:
FK_NAME="NVIDIA GeForce GTX 1660;NVIDIA GeForce RTX 2060" with "--device 0,1" for plan and DEVICES=2 for sessions.
FK_HCQ8=1: the hyper-connection matrices are Q8_0, which the kernels of STRATA_HC_FUSE need (model.py --q8hc).
FK_ECHO=1: sessions and users with a model whose drafts are often right (model.py --echo); the random one never takes one.
It shows that something is computed right and that it fits, never how fast it is, and no fault of a real card or driver.
Needs clang++ (or CXX), Python with numpy, and 5 minutes for the first run of every kernel version. Files: runs/standin_cuda.
"""
import array
import base64
import contextlib
import glob
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.environ.get("STANDIN_DIR") or ROOT + "/runs/standin_cuda"
SHOW = re.compile(r"arena \d+ MB|K/V|GPU memory|prefill chunk|prefill buffer|slots for|rror|no room|peak|crosses|not device")


def newer(target, *sources):
    return os.path.exists(target) and all(os.path.getmtime(target) >= os.path.getmtime(s) for s in sources)


def compiler():
    """CXX, else clang++, else the newest clang++-N; the kernels need clang (cc.sh reads CXX too)"""
    if "CXX" not in os.environ:
        versions = sorted(glob.glob("/usr/bin/clang++-[0-9]*"), key=lambda p: int(p.rsplit("-", 1)[1]))
        found = shutil.which("clang++") or (versions[-1] if versions else None)
        if not found:
            sys.exit("run.py needs clang++ (Debian: sudo apt-get install clang; NixOS: nix-shell); CXX names another one")
        os.environ["CXX"] = found
    return os.environ["CXX"].split()


def prepare(hole):
    os.makedirs(OUT + "/cache", exist_ok=True)
    cxx = compiler()
    for source, lib, more in (("cuda.cpp", "libcuda.so.1", ["-lpthread"]), ("nvrtc.cpp", "libnvrtc.so", [])):
        if not newer(OUT + "/" + lib, HERE + "/" + source):
            subprocess.run(cxx + ["-O2", "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden", HERE + "/" + source, "-o", OUT + "/" + lib, "-ldl"] + more, check=True)
    for so in glob.glob(OUT + "/cache/*.so"):  # kernels that an older version of these files made
        if not newer(so, *(HERE + "/" + f for f in ("cc.sh", "gen.py", "host.h", "runtime.inc"))):
            os.remove(so)
    for made in glob.glob(OUT + "/cache/rusting_strata/*.cubin"):  # what the engine keeps of them is the path of such a file
        with open(made, "rb") as f:
            if not os.path.exists(f.read().strip(b"\0").decode(errors="replace")):
                os.remove(made)
    if not os.path.islink(OUT + "/libcuda.so"):  # the engine asks for this name first, and a PC with CUDA has one of its own
        os.symlink("libcuda.so.1", OUT + "/libcuda.so")
    echo = not hole and os.environ.get("FK_ECHO") == "1"
    q8 = not hole and os.environ.get("FK_HCQ8") == "1"
    model = OUT + ("/shapes.gguf" if hole else ("/echo" if echo else "/tiny") + "-q8hc" * q8 + ".gguf")
    if not newer(model, HERE + "/model.py"):
        subprocess.run([sys.executable, "-I", HERE + "/model.py", ROOT + "/tests/checks/make_synthetic_model.py", model] + ["--hole"] * hole + ["--echo"] * echo + ["--q8hc"] * q8, check=True)
    env = dict(os.environ, LD_LIBRARY_PATH=OUT, STRATA_NVRTC=OUT + "/libnvrtc.so", XDG_CACHE_HOME=OUT + "/cache", FK_SRC=HERE, FK_CACHE=OUT + "/cache")
    return model, env


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def server(program, model, env, options, name, ctx=1024, card=("--gpu", "--backend", "cuda", "--vram-margin", "256"), cluster=False, wait=1500):
    """the engine's server on the tiny model; gives a function that sends it a request. Its output: NAME.log.
    cluster: so many more processes of the engine compute the first layers, as a second and third PC do (worker.log, worker2.log)"""
    port = free_port()
    open_url = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    env.setdefault("STRATA_FIXED_EXPERTS", "1")
    env.setdefault("FK_MEM", "2000")
    env.setdefault("STRATA_EXPERT_MB", "40")
    log = open("%s/%s.log" % (OUT, name), "w")
    workers, at = [], []
    if cluster:
        env.setdefault("STRATA_RPC_AHEAD", "1")  # as "rusting run --rpc" sets it
        both = [x for i, x in enumerate(options) if x in ("--kv", "--kv-host") or i and options[i - 1] in ("--kv", "--kv-host")]  # the window: the same on all
    for n in range(int(cluster)):
        at.append("127.0.0.1:%d" % free_port())
        wlog = open("%s/worker%s.log" % (OUT, n + 1 if n else ""), "w")
        workers.append(subprocess.Popen([program, "rpc-worker", "--backend", "cuda", "--model", model, "--addr", at[-1], "--vram-margin", "256"] + both, env=env, stdout=wlog, stderr=wlog))
        while "listening on" not in open(wlog.name).read():
            if workers[-1].poll() is not None:
                sys.exit("the worker ended: see " + wlog.name)
            time.sleep(0.2)
    if at:
        options = ["--rpc", ",".join(at)] + options
    p = subprocess.Popen([program, "serve", *card, "--model", model, "--ctx", str(ctx), "--chunk", "64",
                          "--addr", "127.0.0.1:%d" % port, "--no-webui"] + ([] if "--mtp" in options else ["--mtp", "0"]) + options, env=env, stdout=log, stderr=log)

    def send(path, body=None):
        body = None if body is None else json.dumps(body).encode()
        return json.load(open_url(urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), body, {"Content-Type": "application/json"}), timeout=wait if body else 2))

    try:
        while True:
            if p.poll() is not None:
                sys.exit("the server ended: see %s/%s.log" % (OUT, name))
            try:
                if send("/health").get("status") == "ok":
                    break
            except OSError:
                pass
            time.sleep(0.5)
        send.port = port
        yield send
    finally:
        p.terminate()
        p.wait()
        for worker in workers:
            worker.terminate()
            worker.wait()


def stages(program, model, env, options):
    r = random.Random(3)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    chats, env = [words(12) for _ in range(6)], dict(env)
    env.setdefault("FK_SLOW_US", "300")
    seen = []
    for mode in ("0", "1", "2"):
        got = [None] * len(chats)

        def ask(i, send):
            a = send("/v1/chat/completions", {"messages": [{"role": "user", "content": chats[i]}], "max_tokens": 80, "temperature": 0, "ignore_eos": True})
            got[i] = a["choices"][0]["message"]

        with server(program, model, dict(env, STRATA_RPC_STAGES=mode, STRATA_RPC_TIMES="120"), ["--parallel", "6"] + options, "stages-" + mode, cluster=2) as send:
            threads = [threading.Thread(target=ask, args=(i, send)) for i in range(len(chats))]
            began = time.time()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            took = time.time() - began
        seen.append(got)
        with open("%s/stages-%s.log" % (OUT, mode), errors="replace") as f:
            told = [x.rstrip() for x in f if "rpc-times:" in x]
        print("STRATA_RPC_STAGES=%s: %d answers in %.1f s, %s" % (mode, sum(x is not None for x in got), took,
                                                              "same as with 0" if got == seen[0] else "DIFFERENT from 0"), flush=True)
        print("\n".join(told[:8]), flush=True)
    sys.exit(0 if all(x == seen[0] for x in seen) and None not in seen[0] else 1)


def turns(program, model, env, options):
    r = random.Random(3)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    asked = [words(12), words(4), words(4)]
    with server(program, model, env, options, "turns", 4096) as send:  # the random words of this model become many more tokens when they are cut again
        for way in ("thinking sent back", "thinking left out", "Messages API"):
            said, read = [], []
            for i, text in enumerate(asked):
                said.append({"role": "user", "content": way + " " + text})
                body = {"messages": said, "max_tokens": 24, "temperature": 0, "ignore_eos": True}
                if way == "Messages API":
                    a = send("/v1/messages", dict(body, thinking={"type": "enabled", "budget_tokens": 16}))
                    said.append({"role": "assistant", "content": a["content"]})
                    use = (a["usage"]["input_tokens"], a["usage"]["cache_read_input_tokens"])
                else:
                    a = send("/v1/chat/completions", dict(body, thinking_budget=16))
                    m = a["choices"][0]["message"]
                    said.append({k: v for k, v in m.items() if k != "reasoning_content" or way == "thinking sent back"})
                    use = (a["timings"]["prompt_n"], a["timings"]["cache_n"])
                read.append("%d of %d" % (use[0], sum(use)))
            print("%-19s tokens read: turn 1 %s, turn 2 %s, turn 3 %s" % (way, *read))


def restart(program, model, env, options):
    r = random.Random(7)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    system, asked, other = {"role": "system", "content": words(400)}, [words(12), words(6), words(6)], words(9)
    env = dict(env, STRATA_KEEP_THINKING="1")
    env.setdefault("STRATA_FIXED_EXPERTS", "1")

    def turn(send, said, text):
        said.append({"role": "user", "content": text})
        a = send("/v1/chat/completions", {"messages": said, "max_tokens": 24, "temperature": 0, "ignore_eos": True, "thinking_budget": 16})
        said.append(a["choices"][0]["message"])
        return a["timings"]["prompt_n"], a["timings"]["prompt_n"] + a["timings"]["cache_n"], json.dumps(said[-1], sort_keys=True)

    def ask(env, parts):
        said, got = [system], []
        for i, part in enumerate(parts):
            with server(program, model, env, options, "restart%d" % i, 4096) as send:
                for job in part:
                    got.append(turn(send, said, asked[job]) if job is not None else turn(send, [system], other))
        return got

    shutil.rmtree(OUT + "/shelf", ignore_errors=True)
    one = ask(dict(env), [[0, 1, 2, None]])
    two = ask(dict(env, STRATA_SHELF=OUT + "/shelf", STRATA_SHELF_EVERY="256"), [[0, 1], [2, None]])
    for name, a, b in zip(("turn 1", "turn 2", "turn 3", "new chat"), one, two):
        print("%-8s one server read %d of %d tokens, with a restart before turn 3: %d of %d. %s" % (name, *a[:2], *b[:2], "The same answer" if a[2] == b[2] else "ANOTHER ANSWER"))
    sys.exit(any(a[2] != b[2] for a, b in zip(one, two)))


def waits(program, model, env, options):
    r = random.Random(9)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    env.setdefault("STRATA_QUEUE", "1")
    got = {}
    with server(program, model, env, ["--parallel", "2"] + options, "waits") as send:
        def ask(name, text):
            t = time.time()
            a = send("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 2, "temperature": 0, "ignore_eos": True})
            got[name] = (time.time() - t, a["timings"]["prompt_n"], a["choices"][0]["message"])
        ask("warm-up", words(8))
        long = threading.Thread(target=ask, args=("long", words(int(os.environ.get("WORDS", "60")))))
        long.start()
        time.sleep(1.5)  # by now it is being read
        ask("short", words(6))
        between = long.is_alive()
        long.join()
        for name in ("long", "short"):
            print("%-5s %4d tokens, answered after %5.1f s   %s" % (name, got[name][1], got[name][0], json.dumps(got[name][2], sort_keys=True)))
        print("the short message was answered %s the long prompt" % ("while the engine still read" if between else "only after"))


def rest(program, model, env, options):
    r = random.Random(7)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    texts = [words(140), words(6), words(6)]  # 512 tokens and more go to the SSD
    env = dict(env, STRATA_KEEP_THINKING="1", STRATA_KEEP_TURNS="1")

    def run(more, name):
        said, got = [], []
        with server(program, model, dict(env, **more), options, name, 4096) as send:
            for i, text in enumerate(texts):
                said.append({"role": "user", "content": text})
                a = send("/v1/chat/completions", {"messages": said, "max_tokens": 12, "temperature": 0, "ignore_eos": True, "thinking_budget": 8})
                said.append(a["choices"][0]["message"])
                got.append((a["timings"]["prompt_n"], a["timings"]["prompt_n"] + a["timings"]["cache_n"], json.dumps(said[-1], sort_keys=True)))
                if more and i < 2:
                    time.sleep(6)
        return got

    shutil.rmtree(OUT + "/shelf", ignore_errors=True)
    one = run({}, "rest0")
    two = run(dict(STRATA_SHELF=OUT + "/shelf", STRATA_SHELF_EVERY="256", STRATA_REST="3"), "rest")
    for i, (a, b) in enumerate(zip(one, two)):
        print("turn %d   always in RAM: read %d of %d tokens, with a rest before it: %d of %d. %s" % (i + 1, *a[:2], *b[:2], "The same answer" if a[2] == b[2] else "ANOTHER ANSWER"))
    print("".join(x for x in open(OUT + "/rest.log") if "rest:" in x or "shelf:" in x), end="")
    sys.exit(any(a[2] != b[2] for a, b in zip(one, two)))


def in_quarters(read):
    """whether these addresses, in the order in which they were asked for, are what patch 62 makes of them: four parts of one size (the last one
    the rest), each in the order of the file, and not all of them in one"""
    quarter = max(-(-len(read) // 4), 1)
    return all(read[i] <= read[i + 1] for i in range(len(read) - 1) if (i + 1) % quarter) and read != sorted(read)


def warm(program, model, env, options):
    shim, noted = OUT + "/warm.so", OUT + "/warm.txt"
    if not newer(shim, HERE + "/warm.cpp"):
        subprocess.run(compiler() + ["-O2", "-std=c++17", "-shared", "-fPIC", HERE + "/warm.cpp", "-o", shim, "-lpthread"], check=True)
    env.setdefault("STRATA_WARMUP", "0")
    env["STRATA_PRELOAD"] = "0"  # as with a model that does not fit in RAM, else there is nothing to warm
    if os.path.exists(noted):
        os.remove(noted)
    said = []
    for name, more in (("warm-without", {}), ("warm", {"STRATA_WARM": "1", "LD_PRELOAD": shim, "FK_WARM_LOG": noted})):
        with server(program, model, dict(env, **more), options, name, 4096) as send:
            a = send("/v1/chat/completions", {"messages": [{"role": "user", "content": "tide"}], "max_tokens": 4, "temperature": 0, "ignore_eos": True,
                                              "chat_template_kwargs": {"enable_thinking": False}})
            said.append(a["choices"][0]["message"])
            size, since, end = -1, time.time(), time.time() + 120
            while more and time.time() < end and (size <= 0 or time.time() - since < 5):  # until it has asked for nothing more for a while
                now = os.path.getsize(noted) if os.path.exists(noted) else 0
                if now != size:
                    size, since = now, time.time()
                time.sleep(0.5)
    rows = [x.split() for x in open(noted)] if os.path.exists(noted) else []
    read = [int(x[1]) for x in rows if x[0] == rows[-1][0]]  # the last warm-up: one that a request stopped is not a whole list
    # fewer than 64 say nothing: one of each of the model's 8 layers in turn, as it was before patch 62, ascends for 8 in a row too
    ordered = len(read) >= 64 and in_quarters(read)
    down = sum(a > b for a, b in zip(read, read[1:]))
    print("the warm-up asked for %d experts, %d times back in the file: %s" % (len(read), down, "in quarters, each in the order of the file" if ordered else "NOT as patch 62 reads"))
    print("with and without STRATA_WARM %s" % ("the same answer" if said[0] == said[1] else "ANOTHER ANSWER"))
    sys.exit(not (ordered and said[0] == said[1]))


def long(program, model, env, options):
    r = random.Random(5)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    env.update(STRATA_ENDLESS="1", STRATA_WARMUP="0")
    env.setdefault("STRATA_MTP_WINDOW", "32768")
    env.setdefault("STRATA_RPC_HISTORY", "1")  # as "rusting run --rpc" sets it: the words of this model do not come back as the tokens it wrote
    with server(program, model, env, options, "long", 768, cluster=os.environ.get("CLUSTER") == "1") as send:
        chat, most = [{"role": "system", "content": words(12)}], 0
        for i, n in enumerate((110, 35, 30, 30, 0)):
            if not n:  # another chat
                chat, n = chat[:1], 10
            chat.append({"role": "user", "content": words(n)})
            t, a = time.time(), send("/v1/chat/completions", {"messages": chat, "max_tokens": 24, "temperature": 1.5, "top_k": 0, "top_p": 1, "seed": 7 + i, "ignore_eos": True,
                                                              "chat_template_kwargs": {"enable_thinking": False}})
            m, use = a["choices"][0]["message"], a["timings"]
            size = use["prompt_n"] + use["cache_n"] + use["predicted_n"]
            most = max(most, size)
            print("turn %d: %4d tokens, %4d of them new, %2d written, %3.0f s  %s" % (i + 1, size, use["prompt_n"], use["predicted_n"], time.time() - t, json.dumps(m["content"])[:60]), flush=True)
            chat.append({"role": "assistant", "content": m["content"]})
    lines = [x.rstrip() for x in open(OUT + "/long.log") if "endless" in x or "error" in x.lower()]
    print("\n".join(lines))
    ok = most > 768 and sum("window" in x and "->" in x for x in lines) and not any("error" in x.lower() for x in lines)
    print("a chat of %d tokens in a window of 768: %s" % (most, "ok" if ok else "NOT as expected"))
    sys.exit(not ok)


def ahead(program, model, env, options):
    r = random.Random(5)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    env.setdefault("STRATA_WARMUP", "0")
    env.setdefault("STRATA_KEEP_THINKING", "1")
    env.setdefault("STRATA_KEEP_TURNS", "1")
    env.setdefault("STRATA_READ_AHEAD", "8")
    on = env["STRATA_READ_AHEAD"] != "0"
    text = {"system": words(12), "user": words(8), "tools": [words(8) for _ in range(3)], "title": words(6), "next": words(5), "last": words(4)}
    with server(program, model, env, options, "ahead" + env["STRATA_READ_AHEAD"], 4096) as send:
        log = lambda: open(OUT + "/ahead%s.log" % env["STRATA_READ_AHEAD"]).read()

        def ask(said, preserve=None, n=24):
            body = {"messages": said, "max_tokens": n, "temperature": 1.5, "top_k": 0, "top_p": 1, "seed": 7, "ignore_eos": True, "thinking_budget": n // 2}
            if preserve is not None:
                body["chat_template_kwargs"] = {"preserve_thinking": preserve}
            a = send("/v1/chat/completions", body)
            return a["choices"][0]["message"], a["timings"]

        def until(what, true, most=900):
            end = time.time() + most
            while not true():
                if time.time() > end:
                    sys.exit("did not happen: " + what)
                time.sleep(0.05)

        for way in ("preserve_thinking false", "left out by the program", "a title in between", "a message meanwhile"):
            if os.environ.get("ONLY", way) != way:
                continue
            preserve = None if way == "left out by the program" else False
            said = [{"role": "system", "content": way + " " + text["system"]}, {"role": "user", "content": text["user"]}]
            for tool in text["tools"]:
                m, _ = ask(said, preserve)
                said += [m, {"role": "tool", "content": tool}]
            m, _ = ask(said, preserve)
            said.append(m)
            answers, reads = [], []
            for turn in ("next", "last"):
                if preserve is None:  # the program drops it with the user's message; the first time the server cannot know that yet
                    said = [{k: v for k, v in x.items() if k != "reasoning_content"} for x in said]
                seen = log().count("read ahead: ")
                if way == "a title in between":
                    ask([{"role": "user", "content": text["title"]}], preserve, 4)
                if on and way == "a message meanwhile":
                    time.sleep(2.5)
                elif on and not (preserve is None and turn == "next"):
                    until("read ahead", lambda: log().count("read ahead: ") > seen)
                said.append({"role": "user", "content": text[turn]})
                m, t = ask(said, preserve)
                said.append(m)
                answers.append(m)
                reads.append("%d of %d" % (t["prompt_n"], t["prompt_n"] + t["cache_n"]))
            print("%-24s the next message read %s tokens, the one after it %s" % (way, *reads), file=sys.stderr, flush=True)
            print(way, json.dumps(answers), flush=True)
        for line in log().splitlines():
            if "read ahead" in line:
                print("   " + line[line.index("read ahead"):], file=sys.stderr)


def gone(program, model, env, options):
    r = random.Random(3)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    first, long, short, last, calm = words(8), words(80), words(4), words(3), os.environ.get("ONLY") == "calm"
    env.setdefault("STRATA_WARMUP", "0")
    with server(program, model, env, options, "gone", 4096) as send:
        def body(*said):  # drawn with a fixed seed: the most probable words of this model hardly depend on the prompt, the drawn ones do
            return {"messages": list(said), "max_tokens": 12, "temperature": 1.5, "top_k": 0, "top_p": 1, "seed": 7, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}

        def ask(name, *said):
            t, a = time.time(), send("/v1/chat/completions", body(*said))
            m, use = a["choices"][0]["message"], a["timings"]
            print("%-6s %4s new, %4s kept  %s" % (name, use["prompt_n"], use["cache_n"], json.dumps(m["content"])), flush=True)
            return m, time.time() - t

        def call(*said):
            """a program that can hang up: its connection"""
            data, s = json.dumps(body(*said)).encode(), socket.create_connection(("127.0.0.1", send.port))
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(data), data))
            return s

        def until(what, true, most=600):
            end = time.time() + most
            while not true():
                if time.time() > end:
                    sys.exit("did not happen: " + what)
                time.sleep(0.1)

        say = lambda text: {"role": "user", "content": text}
        reply, _ = ask("first", say(first))
        if calm:
            ask("short", say(short))
        else:
            reading = lambda: max(x["n_prompt_tokens_processed"] for x in send("/slots")["slots"] if x["is_processing"]) if any(x["is_processing"] for x in send("/slots")["slots"]) else 0
            a = call(say(long))
            until("two pieces of the long prompt are read", lambda: reading() >= 128)
            b = call(say(last))
            until("both are there", lambda: send("/health")["waiting"] == 2)
            got = []
            c = threading.Thread(target=lambda: got.append(ask("short", say(short))))
            c.start()
            until("three are there", lambda: send("/health")["waiting"] == 3)
            b.close()
            t = time.time()
            until("the one that waited is off the queue", lambda: send("/health")["waiting"] == 2 or got)
            print("hung up while waiting: %s" % ("still in the queue when the next one was answered" if got else "out of the queue after %.1f s" % (time.time() - t)), file=sys.stderr)
            a.close()
            c.join()
            print("the next chat waited %.0f s" % got[0][1], file=sys.stderr)
        ask("again", say(short))
        ask("long", say(long))
        ask("turn", say(first), reply, say(last))
        until("the queue is empty", lambda: send("/health")["waiting"] == 0, 5)


def cycles(program, model, env, options):
    call = lambda i: {"role": "assistant", "content": "", "tool_calls": [{"id": "c%d" % i, "type": "function", "function": {"name": "search", "arguments": "{\"q\": \"tide\"}"}}]}
    chat = lambda n: [{"role": "user", "content": "find it"}] + [m for i in range(n) for m in (call(i), {"role": "tool", "tool_call_id": "c%d" % i, "content": "nothing found"})]
    answers = {}
    env.setdefault("STRATA_WARMUP", "0")
    for mode, asked in enumerate(("off", "log,rounds=2", "note,rounds=2", "end,rounds=2")):
        with server(program, model, dict(env, STRATA_LOOP_GUARD=asked), options, "cycles%d" % mode, 4096) as send:
            body = lambda n: {"messages": chat(n), "max_tokens": 2, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
            rows, said = [], []
            for n in range(1, 5):
                a = send("/v1/chat/completions", body(n))
                t, m = a["timings"], a["choices"][0]
                said.append(m["message"]["content"])
                rows.append("ended" if t.get("prompt_n") is None else "%s%d" % ("%d in a row, " % t["cycle"]["rounds"] if "cycle" in t else "", t["prompt_n"]))
            answers[mode] = said
            print("STRATA_LOOP_GUARD=%s  tokens read by turn: %s\n                 counted: %s" % (asked, " | ".join(rows), json.dumps(send("/api/stats").get("cycles"))), flush=True)
            if mode == 3:
                print("the end as chat :", json.dumps(a["choices"][0]))
                url = "http://127.0.0.1:%d" % send.port
                blocks = [{"role": "user", "content": "find it"}] + [m for i in range(4) for m in (
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "c%d" % i, "name": "search", "input": {"q": "tide"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c%d" % i, "content": "nothing found"}]})]
                for name, path, what in (("chat, stream", "/v1/chat/completions", dict(body(4), stream=True)), ("Messages", "/v1/messages", {"messages": blocks, "max_tokens": 6}),
                                         ("Messages, stream", "/v1/messages", {"messages": blocks, "max_tokens": 6, "stream": True})):
                    r = urllib.request.Request(url + path, json.dumps(what).encode(), {"Content-Type": "application/json"})
                    print("the end as %s:\n%s" % (name, urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=60).read().decode().strip()))
    print("only told, the answers are the same: %s" % (answers[0] == answers[1]))
    sys.exit(answers[0] != answers[1])


def drafts(program, model, env, options):
    """the same request without drafts, with DFlash2, and with DFlash2 that keeps the last 64 positions only, which is all its tiny model is
    made to see: the reply must be the same three times, and every draft of the third as in the second"""
    small = OUT + "/dflash-tiny.gguf"
    if not newer(small, HERE + "/dflash.py"):
        subprocess.run([sys.executable, HERE + "/dflash.py", small], check=True)
    env.setdefault("STRATA_WARMUP", "0")
    said, guessed = [], []
    for name, more, opts in (("without", {}, []), ("whole", {}, 1), ("window", {"STRATA_DFLASH_WINDOW": "64"}, 1)):
        with server(program, model, dict(env, STRATA_MTP_TRACE="1", **more), options + (["--draft-model", small, "--mtp", "7"] if opts else []), "drafts-" + name) as send:
            chat, texts = [], []
            for ask in ("tide " * 40, "and then"):  # 230 tokens, then a turn that goes on from there
                chat.append({"role": "user", "content": ask})
                a = send("/v1/chat/completions", {"messages": chat, "max_tokens": 45, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}})
                texts.append(a["choices"][0]["message"]["content"])
                chat.append({"role": "assistant", "content": texts[-1]})
        said.append(texts)
        guessed.append([l for l in open("%s/drafts-%s.log" % (OUT, name), errors="replace") if l.startswith("dflash-trace")])
        print("%-8s %3d drafts, %s" % (name, len(guessed[-1]), json.dumps(texts)[:70]), flush=True)
    print("the replies are the same: %s\nthe drafts are the same with the window: %s" % (said[0] == said[1] == said[2], guessed[1] == guessed[2]))
    first = next((i for i, (x, y) in enumerate(zip(guessed[1], guessed[2])) if x != y), None)
    if first is not None:
        print("first difference, draft %d:\n  %s  %s" % (first, guessed[1][first], guessed[2][first]))
    sys.exit(not (said[0] == said[1] == said[2] and guessed[1] == guessed[2]))


def experts(program, model, env, options):
    """the switches of patches 80 to 83 change no reply (and no draft, but for the cut), and each says what it counted"""
    env.update(STRATA_MTP_ADAPT="0", STRATA_MTP_TRACE="1")
    env.setdefault("STRATA_WARMUP", "0")
    counts = {"STRATA_DRAFT_MISSES": "16", "STRATA_DRAFT_EXPERTS": "16"}
    runs = (("off", {}), ("counts", dict(counts, STRATA_DRAFT_PRELOAD="4")), ("cut", dict(counts, STRATA_DRAFT_CUT="100")))
    said, drafted, reports = [], [], []
    for name, more in runs:
        with server(program, model, dict(env, **more), options + ["--mtp", "3"], "experts-" + name, wait=7200) as send:  # a check takes seconds on the stand-in
            a = send("/v1/chat/completions", {"messages": [{"role": "user", "content": "tide wind north"}], "max_tokens": 56, "temperature": 0,
                                              "chat_template_kwargs": {"enable_thinking": False}})
            texts = [a["choices"][0]["message"]["content"]]
        lines = open("%s/experts-%s.log" % (OUT, name), errors="replace").readlines()
        said.append(texts)
        drafted.append([l for l in lines if l.startswith("mtp-trace")])
        reports.append([l.rstrip() for l in lines if "draft misses after" in l or "experts of drafts" in l])
        print("%-8s %4d checks with drafts, %s" % (name, len(drafted[-1]), json.dumps(texts)[:60]), flush=True)
        for line in {next((w for w in ("draft misses after", "drafts guessed", "loaded ahead") if w in l), ""): l for l in reports[-1]}.values():
            print("    " + line)
    last = lambda name, words: next((l for l in reversed(reports[[r[0] for r in runs].index(name)]) if words in l), "")
    number = lambda line, words: int(next(iter(re.findall(words, line)), 0))
    good = {"the replies are the same": all(s == said[0] for s in said),
            "the drafts are the same with the counts and the preload": drafted[0] == drafted[1] and drafted[0],
            "nothing is reported without a switch": not reports[0],
            "experts are missed and counted": "draft 1 " in last("counts", "draft misses"),
            "experts are guessed": number(last("counts", "drafts guessed"), r"of the (\d+) named"),
            "experts of drafts are named for loading": number(last("counts", "loaded ahead"), r"(\d+) named that were not on the card"),
            "drafts are cut": number(last("cut", "draft misses"), r"(\d+) drafts not checked")}
    for what, ok in good.items():
        print("%s %s" % ("ok  " if ok else "FAIL", what))
    sys.exit(not all(good.values()))


def pictures(program, model, env, options):
    sys.path.insert(0, HERE)
    import projector
    reader = OUT + "/mmproj-tiny.gguf"
    if not newer(reader, HERE + "/projector.py"):
        projector.write(reader, 512)
    show = lambda text, *shape: {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(projector.png(*shape)).decode()}},
                                                             {"type": "text", "text": text}]}
    say = lambda text: {"role": "user", "content": text}
    r = random.Random(5)
    first, long = show("what is this", 160, 96, 1), " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(24))
    with server(program, model, env, ["--mmproj", reader] + options, "pictures", 2048, *([()] if os.environ.get("ON") == "cpu" else [])) as send:
        def ask(name, messages, n=16, quiet=False):
            a = send("/v1/chat/completions", {"messages": messages, "max_tokens": n, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}})
            t, reply = a.get("timings", {}), a["choices"][0]["message"]
            if not quiet:
                print("%-7s %4s new, %4s kept  %s" % (name, t.get("prompt_n"), t.get("cache_n"), json.dumps(reply.get("content"))), flush=True)
            return reply

        reply = ask("first", [first])
        ask("again", [first])
        ask("turn", [first, reply, say("and now")])
        ask("other", [show("what is this", 160, 96, 2)])  # the same words and size: only the pixels differ
        ask("big", [say(long), {"role": "assistant", "content": "yes"}, show("and this", 352, 320, 3)])
        ask("text", [say(long)])
        ask("first", [first])
        if "--parallel" in options:
            got = {}
            writes = threading.Thread(target=lambda: got.update(beside=ask("", [say(long)], 48, True)))
            writes.start()
            time.sleep(3)
            got["picture"] = ask("", [first], 16, True)
            writes.join()
            for name in sorted(got):
                print("%-7s with the other: %s" % (name, json.dumps(got[name].get("content"))))


def parks(program, model, env, options, cluster=0, long=20, name="parks", who="ab"):
    """two chats in turn on one place: whoever comes back had to leave it (patch 55 keeps it with --rpc too)"""
    r = random.Random(3)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    chats = {name: [{"role": "user", "content": name + " " + words(long)}] for name in who}
    seen = []
    with server(program, model, env, options, name, 4096, cluster=cluster) as send:
        for turn in range(2):
            for name, said in chats.items():
                if turn:
                    said.append({"role": "user", "content": words(4)})
                a = send("/v1/chat/completions", {"messages": said, "max_tokens": 8, "temperature": 1.5, "top_k": 0, "top_p": 1, "seed": 7, "ignore_eos": True,
                                                  "chat_template_kwargs": {"enable_thinking": False}})
                said.append(a["choices"][0]["message"])
                print("%s %d %s" % (name, turn + 1, json.dumps(said[-1]["content"])), flush=True)
                t = a["timings"]
                print("%s %d read %d of %d" % (name, turn + 1, t["prompt_n"], t["prompt_n"] + t["cache_n"]), file=sys.stderr, flush=True)
                seen.append((said[-1]["content"], t["prompt_n"], t["cache_n"]))
    return seen


def store(program, model, env, options):
    """the store of parked chats (patch 70): what --cache-ram drops comes back from it, the workers' share too"""
    env.update(STRATA_RPC_PARK="1", STRATA_KEEP_THINKING="1", STRATA_VERBOSE="1")  # as "rusting run --rpc" sets them
    script = os.environ.get("KV_STORE_PY") or ROOT + "/scripts/servers/kv_store.py"
    large = parks(program, model, dict(env), options, 1, 20, "store-without", "abc")
    with open(OUT + "/store-without.log", errors="replace") as f:  # two parked chats at most: a --cache-ram between one and two of them
        cap = max(map(int, re.findall(r"park: 2 states, (\d+) of", f.read()))) * 3 // 5 // (1 << 20) + 1
    port = free_port()
    kept = subprocess.Popen([sys.executable, script, "--port", str(port)], env=dict(env, FK_MEM="2000", SHARE_DIR=OUT + "/share"),
                            stdout=subprocess.PIPE, text=True)
    try:
        line = kept.stdout.readline()
        while line and "listening on" not in line:
            line = kept.stdout.readline()
        if not line:
            sys.exit("the store ended")
        small = parks(program, model, dict(env, STRATA_KV_STORE="127.0.0.1:%d" % port), ["--cache-ram", str(cap)] + options, 1, 20, "store-with", "abc")
    finally:
        kept.terminate()
        kept.wait()
    log = open(OUT + "/store-with.log", errors="replace").read()
    put, got = len(re.findall(r"kv-store: put ", log)), len(re.findall(r"kv-store: got ", log))
    print("the same answers and tokens read: %s; chats put into the store: %d, got back: %d" % (small == large, put, got))
    sys.exit(not (small == large and put and got))


def calls(program, model, env, options):
    """drafts end at <tool_call> and start again behind the call (patch 67). The random model cannot be told to call a tool, but this one writes
    the word after the last one: a word is renamed to <tool_call>, and the reply is begun two words before it, so it comes as a draft.
    Fails unless the replies without and with drafts are the same, what follows <tool_call> fits the call's grammar (whitespace alone does), <tool_call> was a draft and
    nothing was drafted after it (not checked: drafting again behind a finished call)"""
    def word(token):  # words(n) of model.py counts a..z, aa..zz, aaa.. from token 256 on
        n, w = token - 255, ""
        while n:
            n, c = divmod(n - 1, 26)
            w = chr(ord("a") + c) + w
        return w

    first = 2002  # not a multiple of 3, nor is the next one: after both the model goes on with the following word
    token = first + 2
    tools = [{"type": "function", "function": {"name": "note", "parameters": {"type": "object", "properties": {}}}}]
    body = {"messages": [{"role": "user", "content": "tide"}, {"role": "assistant", "content": "tide " + word(first)}], "tools": tools,
            "max_tokens": 24, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
    env.setdefault("STRATA_WARMUP", "0")
    called = OUT + "/echo-call.gguf"
    subprocess.run([sys.executable, "-I", HERE + "/model.py", ROOT + "/tests/checks/make_synthetic_model.py", called, "--echo", "--call=" + word(token)], check=True)

    def ask(name, drafts):
        with server(program, called, dict(env, STRATA_TOOL_CHECK="1", STRATA_MTP_TRACE="1"), options + (["--mtp", "3"] if drafts else []), name, 4096) as send:
            a = send("/v1/chat/completions", body)
        m = a["choices"][0]["message"]
        for call in m.get("tool_calls") or []:
            call.pop("id", None)
        log = open("%s/%s.log" % (OUT, name), errors="replace").read()
        return m, [[int(x) for x in ids.split(",") if x.strip()] for ids in re.findall(r"mtp-trace pos \d+ drafts \[([^\]]*)\]", log)]

    one, none = ask("calls-without", False)
    print("without drafts: %s" % json.dumps(one)[:300], flush=True)
    two, made = ask("calls-with", True)
    print("with drafts:    %s" % json.dumps(two)[:300])
    text = two.get("content") or ""
    after = text.split("<tool_call>", 1)[1].lstrip() if "<tool_call>" in text else None
    opened = [c["function"]["name"] for c in two.get("tool_calls") or []] == ["note"] or after is not None and (
        after.startswith("<function=note>") or "<function=note>".startswith(after))
    at = next((i for i, ids in enumerate(made) if token in ids), None)
    ended = at is not None and ("</function>" in text or not any(made[at + 1:]))
    print("draft passes: %s" % made[:6])
    print("the replies are the same: %s; the call opened: %s; <tool_call> was drafted: %s; no drafts inside: %s" % (one == two, opened, at is not None, ended))
    sys.exit(not (one == two and not none and opened and ended))


def pf_idle_experts(log):
    """{(layer, position): (experts on the card, on the CPU)} from the lines of STRATA_PF_IDLE"""
    return {(int(x[1]), int(x[2])): (int(x[3]), int(x[4])) for x in re.finditer(r"pf_idle L(\d+) pos (\d+) t \d+: .*?experts: card (\d+), cpu (\d+)", log)}


def prompt(program, model, env, options):
    for name, value in dict(STRATA_FIXED_EXPERTS="1", FK_MEM="2000", STRATA_EXPERT_MB="40", STRATA_PRELOAD="0").items():
        env.setdefault(name, value)
    shim, given = OUT + "/warm.so", OUT + "/prompt-switches.json"
    if not newer(shim, HERE + "/warm.cpp"):
        subprocess.run(compiler() + ["-O2", "-std=c++17", "-shared", "-fPIC", HERE + "/warm.cpp", "-o", shim, "-lpthread"], check=True)
    r = random.Random(7)
    with open(given, "w") as f:
        json.dump({"prompt": [r.randrange(300, 3000) for _ in range(600)], "continuation": [5, 6, 7, 8]}, f)

    def score(name, more, extra=()):
        out = "%s/prompt-%s.logits" % (OUT, name)
        if os.path.exists(out):
            os.remove(out)
        p = subprocess.run([program, "score", "--gpu", "--backend", "cuda", "--vram-margin", "256", "--model", model, "--ctx", "1024", "--chunk", "128", "--mtp", "0",
                            "--input", given, "--full-logits", out, *extra, *options], env=dict(env, **more), capture_output=True, text=True)
        if p.returncode:
            sys.exit("%s failed:\n%s" % (name, p.stderr[-2000:]))
        with open(out, "rb") as f:
            return array.array("f", f.read()), p.stderr

    far = lambda a, b: max(abs(x - y) for x, y in zip(a, b))
    failed = []

    def check(what, ok):
        print("%s %s" % ("ok  " if ok else "FAIL", what))
        if not ok:
            failed.append(what)

    off, quiet = score("off", {})
    check("without a switch no line of STRATA_PF_IDLE or STRATA_PF_STATS", "pf_idle" not in quiet and "pf_stats" not in quiet)
    stats = lambda log: [tuple(map(float, x)) for x in re.findall(r"pf_stats: (\d+) tokens read anew, (\d+) reused, in [\d.]+ s \| CPU experts ([\d.]+) ms \| copies to the card [\d.]+ ms on the host, "
                                                                r"([\d.]+) MiB \| card waited for copies [\d.]+ ms \((\d+) timed waits\)", log)]
    got, log = score("stats", {"STRATA_PF_STATS": "1", "STRATA_STAGE_EARLY": "256", "STRATA_STAGE_MIN": "64"})
    lines = stats(log)
    check("STRATA_PF_STATS: the same bits; (new, reused, CPU ms, MiB, waits) per prompt: %s" % lines,
          got == off and bool(lines) and sum(x[0] + x[1] for x in lines) >= 600 and sum(x[3] for x in lines) > 0 and sum(x[4] for x in lines) > 0)
    idle, log = score("idle", {"STRATA_PF_IDLE": "1"})
    plain = pf_idle_experts(log)
    check("STRATA_PF_IDLE: the same bits, and a line for each layer of each piece (%d)" % len(plain), idle == off and len(plain) >= 16 and "pf_idle piece" in log)
    for name, more in (("predict", {"STRATA_STAGE_PREDICT": "1"}), ("ready", {"STRATA_COPY_READY": "1", "LD_PRELOAD": shim, "FK_COLD": "1"}),
                       ("early", {"STRATA_STAGE_EARLY": "256", "STRATA_STAGE_MIN": "64"}),
                       ("all", {"STRATA_STAGE_PREDICT": "1", "STRATA_COPY_READY": "1", "STRATA_SSD_ASK": "1", "STRATA_STAGE_EARLY": "256", "STRATA_STAGE_MIN": "64",
                                "LD_PRELOAD": shim, "FK_COLD": "1"})):
        check("%s: the same bits" % name, score(name, more)[0] == off)
    cpu = ("--prefill-cpu",)
    every = far(score("cpu-all", {}, cpu + ("--cpu-frac", "1"))[0], off)
    usual = far(score("cpu", {}, cpu)[0], off)
    print("     largest difference of a logit from the card alone: --prefill-cpu %.5f, with the CPU computing every missing expert %.5f" % (usual, every))
    for name, more in (("apto", {"STRATA_APTO": "1", "STRATA_PF_IDLE": "1", "STRATA_PF_STATS": "1"}),
                       ("apto-all", {"STRATA_APTO": "1", "STRATA_PF_IDLE": "1", "STRATA_STAGE_PREDICT": "1", "STRATA_COPY_READY": "1", "STRATA_STAGE_EARLY": "16",
                                     "STRATA_STAGE_MIN": "64", "LD_PRELOAD": shim, "FK_COLD": "1"})):
        got, log = score(name, more, cpu)
        lines = pf_idle_experts(log)
        d, on_cpu = far(got, off), sum(x[1] for x in lines.values())
        first = [k for k in plain if k[1] == min(p for _, p in plain)]  # later pieces route by sums that differ in the last bit
        check("%s: %.5f from the card alone" % (name, d), d <= 2 * every + 1e-3)
        check("%s: the CPU computed %d experts, the card %d" % (name, on_cpu, sum(x[0] for x in lines.values())), on_cpu > 0)
        check("%s: every expert of the first piece once" % name, all(sum(lines.get(k, (0, 0))) == sum(plain[k]) for k in first))
        if "STRATA_PF_STATS" in more:
            check("%s: STRATA_PF_STATS books the CPU's time" % name, sum(x[2] for x in stats(log)) > 0)
    sys.exit(1 if failed else 0)


def users(program, model, env, options, cluster=False):
    r = random.Random(3)
    words = lambda n: " ".join(r.choice(("wind", "rain", "north", "seven", "station", "low", "tide", "report")) for _ in range(n))
    long = words(85)
    chats = [] if os.environ.get("ONLY") == "alone" else [("a", 0, words(20), 24), ("b", 0, words(24), 24), ("long", 1, long + " one", 4), ("short", 8, words(12), 4), ("again", 14, long + " two " + words(3), 4)]
    got, began, send = {}, 0, None

    def ask(name, after, text, n, before=(), think=True):
        time.sleep(after)
        body = {"messages": [*before, {"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": think}}
        t = time.time()
        try:
            a = send("/v1/chat/completions", body)
            got[name] = (a["choices"][0]["message"], a.get("timings", {}), t - began, time.time() - began)
        except Exception as e:
            got[name] = (str(e), {}, t - began, time.time() - began)

    with server(program, model, env, ["--parallel", "4"] + options, "users", cluster=cluster) as send:
        began = time.time()
        threads = [threading.Thread(target=ask, args=c) for c in chats]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        alone = words(16)  # one chat that writes while no other one does, and its next turn, which holds the reply (no thoughts, those are left out)
        chats += [("alone",), ("turn",)]
        ask("alone", 0, alone, 40, think=False)
        ask("turn", 0, words(5), 24, [{"role": "user", "content": alone}, got["alone"][0]] if isinstance(got["alone"][0], dict) else (), think=False)
        took = time.time() - began
    for name, *_ in chats:
        print("%-6s %s" % (name, json.dumps(got[name][0], sort_keys=True)))
    print("answered, seconds after it was sent: " + ", ".join("%s %.0f (%s of %s tokens new)" % (n, g[3] - g[2], g[1].get("prompt_n"), (g[1].get("prompt_n") or 0) + (g[1].get("cache_n") or 0))
                                                             for n, g in sorted(got.items(), key=lambda x: x[1][3])) + "; all after %.0f" % took, file=sys.stderr)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("plan", "sessions", "users", "cluster", "turns", "restart", "ahead", "scores", "gone", "cycles", "long", "drafts", "pictures", "waits", "rest", "parks", "test", "calls", "store", "stages", "warm", "experts", "prompt"):
        sys.exit(__doc__)
    what, program, rest = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3:]
    if what == "calls":
        os.environ["FK_ECHO"] = "1"  # drafts that are accepted
    model, env = prepare(what == "plan")
    if what == "cluster":
        return users(program, model, env, rest[1:] if rest[:1] == ["--"] else rest, int(os.environ.get("WORKERS", "1")))
    if what == "parks":
        return parks(program, model, env, rest[1:] if rest[:1] == ["--"] else rest, int(os.environ.get("WORKERS", "0")))
    if what in ("users", "turns", "restart", "ahead", "gone", "cycles", "long", "drafts", "pictures", "waits", "rest", "calls", "store", "stages", "warm", "experts", "prompt"):
        return globals()[what](program, model, env, rest[1:] if rest[:1] == ["--"] else rest)
    if what == "test":
        env.setdefault("STRATA_FIXED_EXPERTS", "1")
        env.setdefault("FK_MEM", "2000")
        env.update(STRATA_RPC_QWEN4=model, STRATA_TEST_BACKENDS="cuda")
        sys.exit(subprocess.run([program] + rest, env=env).returncode)
    if what == "scores":
        for name, value in dict(STRATA_FIXED_EXPERTS="1", FK_MEM="2000", STRATA_EXPERT_MB="40", STRATA_READ_AHEAD="1", STRATA_KEEP_TURNS="1").items():
            env.setdefault(name, value)
        sys.exit(subprocess.run([program, model] + rest, env=env).returncode)
    if what == "sessions":
        env.setdefault("STRATA_FIXED_EXPERTS", "1")
        env.setdefault("FK_MEM", "2000")  # the engine fills the whole card, and here that is RAM
        sys.exit(subprocess.run([program, model] + (rest or ["1024", "64", "1", "1"]), env=env).returncode)
    cut = rest.index("--") if "--" in rest else len(rest)
    a = dict({"--mem": "6144", "--used": "250", "--ctx": "262144", "--prompt": "30000", "--chats": "1"}, **dict(zip(rest[:cut:2], rest[1:cut:2])))
    r = random.Random(1)
    with open(OUT + "/prompt.json", "w") as f:
        json.dump({"prompt": [r.randrange(33, 3000) for _ in range(int(a["--prompt"]))], "continuation": [5, 6, 7]}, f)
    env.update(FK_DRY="1", FK_LOG="1", FK_MEM=a["--mem"], FK_USED=a["--used"])
    if a["--chats"] != "1":
        p = subprocess.Popen([program, "serve", "--gpu", "--backend", "cuda", "--model", model, "--ctx", a["--ctx"], "--parallel", a["--chats"], "--addr", "127.0.0.1:0", "--no-webui", *rest[cut + 1:]],
                             env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        for line in p.stderr:
            if SHOW.search(line) and "shared memory" not in line:
                print(re.sub(r"^\[[\d:]+\] ", "", line.rstrip())[:230])
            if "GPU memory:" in line:
                break
        p.kill()
        sys.exit(0)
    p = subprocess.run([program, "score", "--gpu", "--model", model, "--input", OUT + "/prompt.json", "--ctx", a["--ctx"], *rest[cut + 1:]], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    for line in dict.fromkeys(p.stderr.splitlines()):
        if SHOW.search(line) and "shared memory" not in line:
            print(re.sub(r"^\[[\d:]+\] ", "", line)[:230])
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
